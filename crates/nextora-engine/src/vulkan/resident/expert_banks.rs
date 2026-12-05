use super::*;

/// An opt-in prefix of layers whose complete GGUF expert tensors are bound
/// once per sequence. All other layers keep their normal evictable cache.
#[derive(Debug, Default)]
pub(super) struct ExpertBanks {
    pub(super) gpu: usize,
    pub(super) ram: usize,
    pub(super) gpu_bytes: u64,
    pub(super) ram_bytes: u64,
}

impl ExpertBanks {
    pub(super) fn requested(options: &DeviceOptions) -> Result<Self> {
        use crate::memory::requested_bank_layers;
        Ok(Self {
            gpu: match options.gpu_expert_bank_layers {
                Some(layers) => layers,
                None => requested_bank_layers("NEXTORA_GPU_EXPERT_BANK_LAYERS")?,
            },
            ram: requested_bank_layers("NEXTORA_RAM_EXPERT_BANK_LAYERS")?,
            ..Self::default()
        })
    }

    pub(super) fn layers(&self) -> usize {
        self.gpu.saturating_add(self.ram)
    }
}

impl GpuModel {
    pub(super) fn install_expert_banks(
        &mut self,
        requested: ExpertBanks,
        options: &DeviceOptions,
        progress: super::super::UploadProgress<'_>,
    ) -> Result<()> {
        // Measure the existing sequence's fixed allocations before pinning
        // weights. Reserve space for a full configured KV and its growth
        // overlap even when F32 KV itself is allocated lazily.
        let gpu_weights = self.device.reserved();
        let host_weights = self.device.host_reserved();
        let initial_slots = self.device.available_allocation_slots();
        let probe = self.new_sequence()?;
        let initial_kv = self.kv_plan.bytes_per_token * probe.kv_capacity as u64;
        let kv_remaining = self.kv_plan.minimum_peak(0)?.saturating_sub(initial_kv);
        let kv_in_gpu = self.device.kv_placement.is_gpu();
        let slots = options.state_slots.max(1);
        let gpu_state = (self.device.reserved() - gpu_weights).saturating_add(if kv_in_gpu {
            kv_remaining
        } else {
            0
        });
        let host_state = (self.device.host_reserved() - host_weights)
            .saturating_add(if kv_in_gpu { 0 } else { kv_remaining });
        let mut gpu_room = self
            .device
            .budget
            .saturating_sub(gpu_weights)
            .saturating_sub(gpu_state.saturating_mul(slots as u64))
            .saturating_sub(128 * 1024);
        let mut ram_room = self
            .device
            .host_budget()
            .saturating_sub(host_weights)
            .saturating_sub(host_state.saturating_mul(slots as u64))
            .min(options.ram_expert_bank_budget_bytes.unwrap_or(u64::MAX));
        let sequence_buffers = initial_slots - self.device.available_allocation_slots();
        let free_buffers = initial_slots
            .saturating_sub(sequence_buffers.saturating_mul(slots))
            .saturating_sub(2);
        let free_layer_slots = free_buffers / 3;
        drop(probe);
        // Retain one complete active route per unbanked tail layer and slot.
        // This permits genuinely GPU-served misses even with the full KV live.
        let mut tail_bytes = vec![0u64; self.config.block_count + 1];
        for (layer, stack) in self.expert_stacks.iter().enumerate().rev() {
            let active = stack
                .iter()
                .map(|matrix| matrix.matrix_bytes as u64)
                .sum::<u64>()
                .saturating_mul(self.config.experts_per_token as u64)
                .saturating_mul(slots as u64);
            tail_bytes[layer] = tail_bytes[layer + 1].saturating_add(active);
        }
        let target = requested.layers().min(self.config.block_count);
        for (in_ram, limit) in [(false, requested.gpu), (true, requested.ram)] {
            if in_ram && self.device.info()["ram_context_storage_available"] != true {
                continue;
            }
            let end = self
                .banks
                .layers()
                .saturating_add(limit)
                .min(self.config.block_count)
                .min(free_layer_slots);
            'layer: for layer in self.banks.layers()..end {
                if layer + 1 < self.config.block_count
                    && free_buffers.saturating_sub((layer + 1) * 3)
                        < self
                            .config
                            .experts_per_token
                            .saturating_mul(3)
                            .saturating_mul(slots)
                {
                    break;
                }
                let stack = &self.expert_stacks[layer];
                let mut payload = 0u64;
                let mut largest = 0usize;
                for matrix in stack {
                    let bytes = matrix
                        .matrix_bytes
                        .checked_mul(matrix.shape.experts)
                        .context("expert bank matrix size overflow")?;
                    largest = largest.max(bytes);
                    payload = payload
                        .checked_add(bytes as u64)
                        .context("expert bank size overflow")?;
                }
                let room = if in_ram { &mut ram_room } else { &mut gpu_room };
                let available = room.saturating_sub(if in_ram { 0 } else { tail_bytes[layer + 1] });
                if payload > available
                    || largest > self.device.properties.limits.max_storage_buffer_range as usize
                {
                    break;
                }
                // Publish all three projections together. This also catches
                // device-specific allocation alignment beyond the payload.
                let before = if in_ram {
                    self.device.host_reserved()
                } else {
                    self.device.reserved()
                };
                let mut buffers = Vec::with_capacity(3);
                for matrix in stack {
                    let name = &matrix.name;
                    let view = self.source.tensor(name)?;
                    let allocation = if in_ram {
                        self.device.host_storage(view.bytes().len())
                    } else {
                        self.device.upload(view.bytes())
                    };
                    let buffer = match allocation {
                        Ok(buffer) => buffer,
                        Err(error)
                            if error.is::<super::super::context::BudgetExceeded>()
                                || error.is::<super::super::context::RamStorageUnavailable>()
                                || matches!(
                                    error.downcast_ref::<vk::Result>().copied(),
                                    Some(
                                        vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
                                            | vk::Result::ERROR_OUT_OF_HOST_MEMORY
                                    )
                                ) =>
                        {
                            break 'layer;
                        }
                        Err(error) => {
                            return Err(error).with_context(|| format!("load expert bank {name}"));
                        }
                    };
                    if in_ram {
                        buffer.write(0, view.bytes())?;
                    }
                    buffers.push(buffer);
                }
                let after = if in_ram {
                    self.device.host_reserved()
                } else {
                    self.device.reserved()
                };
                let allocated = after
                    .checked_sub(before)
                    .context("expert bank allocation accounting")?;
                if allocated > available {
                    break;
                }
                *room -= allocated;
                if in_ram {
                    self.banks.ram += 1;
                    self.banks.ram_bytes += allocated;
                    self.device.uploads.fetch_add(payload, Ordering::Relaxed);
                } else {
                    self.banks.gpu += 1;
                    self.banks.gpu_bytes += allocated;
                }
                self.weight_bytes = self
                    .weight_bytes
                    .checked_add(usize::try_from(payload)?)
                    .context("resident weight size overflow")?;
                self.weights
                    .extend(stack.iter().map(|matrix| matrix.name.clone()).zip(buffers));
                progress(
                    "Loading device-routed expert banks",
                    "layers",
                    self.banks.layers(),
                    target,
                    self.device.uploads.load(Ordering::Relaxed),
                );
            }
        }
        let loaded = self.banks.layers();
        if loaded < target {
            progress(
                "Finished loading the expert banks that fit",
                "layers",
                loaded,
                loaded,
                self.device.uploads.load(Ordering::Relaxed),
            );
        }
        Ok(())
    }
}
