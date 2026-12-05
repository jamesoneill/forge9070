//! Process-local admission for a bounded cache of native dense runtimes.
//! Host bytes are conservative planning allowances, not measured RSS or an OS
//! reservation. Shared Vulkan buffer allocations retain their existing hard cap.
use super::*;
use crate::gguf::Value as GgufValue;
use crate::vulkan::{Device, managed::ManagedGpuPlan};
use serde_json::{Value, json};
use std::{
    path::PathBuf,
    sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Instant, SystemTime},
};

const MIB: u64 = 1024 * 1024;

#[derive(Default)]
struct ResourceState {
    host_reserved: u64,
    device_reserved: u64,
    allocation_reserved: usize,
    models: usize,
    os_margins: std::collections::BTreeMap<u64, usize>,
    device: Option<Arc<Device>>,
}

pub(crate) struct ManagedResources {
    identity: Arc<()>,
    host_budget: u64,
    configured_device_budget: u64,
    state: Mutex<ResourceState>,
    // Keep cold loads bounded even if a caller bypasses the server's load gate.
    loading: Mutex<()>,
}

/// Owns the exact mapped source used for loading. Paths are checked for mutation
/// but are never reopened as a replacement weight source after preflight.
pub(crate) struct ManagedPlan {
    pub backend: Backend,
    pub host_reserve_bytes: u64,
    pub device_reserve_bytes: u64,
    pub state_slots: usize,
    manager: Arc<()>,
    source: Arc<Gguf>,
    config: Config,
    selection: BackendSelection,
    host_plan: crate::memory::HostMemoryPlan,
    gpu_plan: Option<ManagedGpuPlan>,
    device: Option<Arc<Device>>,
    stamps: Vec<SourceStamp>,
    os_margin: u64,
    preflight_ms: f64,
}
impl ManagedPlan {
    pub fn report(&self) -> Value {
        json!({"backend":self.backend,"architecture":self.config.architecture,
            "context_tokens":self.config.context_length,"state_slots":self.state_slots,
            "host_reserve_bytes":self.host_reserve_bytes,"device_reserve_bytes":self.device_reserve_bytes,
            "gpu_plan":self.gpu_plan,"host_measurement":"planned_allowance_not_process_rss",
            "native_host_plan_available_bytes_is_planning_allowance":true,
            "policy":"native_dense_all_promised_states_and_load_peak"})
    }
}

#[derive(Debug, PartialEq, Eq)]
struct SourceStamp {
    path: PathBuf,
    canonical: PathBuf,
    length: u64,
    modified: SystemTime,
    #[cfg(unix)]
    device: u64,
    #[cfg(unix)]
    inode: u64,
}
impl SourceStamp {
    fn read(path: &Path) -> Result<Self> {
        let canonical = std::fs::canonicalize(path).context("resolve managed model shard")?;
        let metadata = std::fs::metadata(&canonical).context("inspect managed model shard")?;
        ensure!(
            metadata.is_file(),
            "managed model shard is not a regular file"
        );
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;
        Ok(Self {
            path: path.to_path_buf(),
            canonical,
            length: metadata.len(),
            modified: metadata
                .modified()
                .context("inspect managed shard modification time")?,
            #[cfg(unix)]
            device: metadata.dev(),
            #[cfg(unix)]
            inode: metadata.ino(),
        })
    }
    fn validate(&self) -> Result<()> {
        ensure!(
            *self == Self::read(&self.path)?,
            "managed model shard changed after preflight; retry with a fresh plan"
        );
        Ok(())
    }
}

/// Last field of RuntimeModel and retained by every managed sequence. Its drop
/// occurs only after the runtime's buffers/mappings or the last sequence release.
pub(crate) struct ManagedReservation {
    resources: Arc<ManagedResources>,
    host: u64,
    device: u64,
    allocations: usize,
    slots: usize,
    os_margin: u64,
    sequences: AtomicUsize,
    plan_report: Value,
}
impl ManagedReservation {
    pub(super) fn lease(self: &Arc<Self>) -> Result<ManagedSequenceLease> {
        self.sequences
            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                n.checked_add(1).filter(|n| *n <= self.slots)
            })
            .map_err(|_| anyhow::anyhow!("managed model has no free promised sequence slot"))?;
        Ok(ManagedSequenceLease {
            reservation: Arc::clone(self),
        })
    }
    pub(super) fn report(&self) -> Value {
        json!({"host_reserve_bytes":self.host,"device_reserve_bytes":self.device,
            "state_slots":self.slots,"live_sequences":self.sequences.load(Ordering::Acquire),
            "plan":self.plan_report,
            "allocation_scope":"per_model_reservation_not_actual_rss_or_device_usage"})
    }
}
impl Drop for ManagedReservation {
    fn drop(&mut self) {
        let mut state = self
            .resources
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        state.host_reserved -= self.host;
        state.device_reserved -= self.device;
        state.allocation_reserved -= self.allocations;
        state.models -= 1;
        if let Some(count) = state.os_margins.get_mut(&self.os_margin) {
            *count -= 1;
            if *count == 0 {
                state.os_margins.remove(&self.os_margin);
            }
        }
    }
}
pub(crate) struct ManagedSequenceLease {
    reservation: Arc<ManagedReservation>,
}
impl Drop for ManagedSequenceLease {
    fn drop(&mut self) {
        self.reservation.sequences.fetch_sub(1, Ordering::AcqRel);
    }
}

impl ManagedResources {
    /// GPU zero chooses the ordinary conservative cap lazily on first use. The
    /// host limit is an explicit aggregate planning ceiling, not an RSS limiter.
    pub fn new(host_budget_bytes: u64, gpu_budget_bytes: u64) -> Result<Arc<Self>> {
        ensure!(
            host_budget_bytes > 0 && host_budget_bytes <= usize::MAX as u64,
            "managed host budget must be positive and fit the address space"
        );
        ensure!(
            gpu_budget_bytes == 0
                || (gpu_budget_bytes >= MIB && gpu_budget_bytes <= usize::MAX as u64),
            "managed GPU budget must be zero or at least 1 MiB and fit the address space"
        );
        Ok(Arc::new(Self {
            identity: Arc::new(()),
            host_budget: host_budget_bytes,
            configured_device_budget: gpu_budget_bytes,
            state: Mutex::new(ResourceState::default()),
            loading: Mutex::new(()),
        }))
    }

    pub fn preflight(
        &self,
        path: &Path,
        context: usize,
        options: &BackendArgs,
    ) -> Result<ManagedPlan> {
        let start = Instant::now();
        ensure!(
            (1..=4).contains(&options.state_slots),
            "managed state_slots must be in 1..=4"
        );
        ensure!(
            options.selected()? != Backend::Hybrid,
            "managed residency supports CPU or resident Vulkan; hybrid remains available in single-model mode"
        );
        ensure!(
            options.gpu_expert_bank_layers.unwrap_or(0) == 0,
            "managed residency requires dense models and cannot use GPU expert banks"
        );
        ensure!(
            !options.fast_math
                && options.direct_experts != Some(true)
                && options.kv_precision == KvPrecision::F32
                && options.kv_placement == KvPlacement::Gpu
                && options.kv_ram_mib.is_none(),
            "managed residency currently requires standard arithmetic and F32 GPU KV; use single-model mode for other policies"
        );
        let initial_stamp = SourceStamp::read(path)?;
        let source = Arc::new(Gguf::open(&initial_stamp.canonical)?);
        initial_stamp.validate()?;
        let architecture = source.meta.get("general.architecture")
            .and_then(GgufValue::as_str).context("managed model has no architecture")?;
        ensure!(matches!(architecture, "qwen3" | "qwen35"),
            "managed residency supports dense qwen3 and qwen35; other architectures remain available in single-model mode");
        let checked = Model::load(Arc::clone(&source), context)?;
        let config = checked.config().clone();
        ensure!(
            config.expert_count == 0,
            "managed residency requires a dense checkpoint"
        );
        drop(checked);
        let mut stamps = source
            .shard_paths()
            .iter()
            .map(|p| SourceStamp::read(p))
            .collect::<Result<Vec<_>>>()?;
        // Also retain the originally selected name, detecting a changed symlink.
        if !stamps.iter().any(|stamp| stamp.path == initial_stamp.path) {
            stamps.push(initial_stamp);
        }
        let mut effective = options.clone();
        {
            let state = self
                .state
                .lock()
                .map_err(|_| anyhow::anyhow!("managed resources lock poisoned"))?;
            if let Some(device) = &state.device {
                let index = device.info()["index"]
                    .as_u64()
                    .context("shared device has no index")? as usize;
                ensure!(
                    effective.device.is_none_or(|requested| requested == index),
                    "managed models must use the same Vulkan adapter"
                );
                if effective.selected()? != Backend::Cpu {
                    effective.device = Some(index);
                }
            }
        }
        let mut resolved = effective.resolve_for_architecture(architecture)?;
        let backend = resolved.selection.selected;
        ensure!(
            matches!(backend, Backend::Cpu | Backend::Vulkan),
            "unsupported managed backend"
        );
        let mut host_plan = crate::memory::plan_for_managed_residency(
            &source,
            context,
            options.state_slots,
            backend == Backend::Cpu,
            options.ram_margin_mib,
            self.host_budget,
        )?;
        let (device, gpu_plan) = if backend == Backend::Vulkan {
            let mut state = self
                .state
                .lock()
                .map_err(|_| anyhow::anyhow!("managed resources lock poisoned"))?;
            let requested_cap = options
                .vram_mib
                .checked_mul(1024 * 1024)
                .context("managed VRAM cap overflow")? as u64;
            if self.configured_device_budget != 0 {
                ensure!(
                    requested_cap == 0 || requested_cap == self.configured_device_budget,
                    "per-model VRAM cap differs from the managed global cap"
                );
                resolved.device.memory_budget_bytes = self.configured_device_budget as usize;
            }
            resolved.device.host_memory_budget_bytes = self.host_budget as usize;
            let device = if let Some(device) = &state.device {
                ensure!(
                    requested_cap == 0 || requested_cap == device.budget,
                    "managed models must share one global Vulkan allocation cap"
                );
                ensure!(
                    options.allow_software_vulkan || device.info()["software"] != true,
                    "managed software Vulkan requires explicit permission for every model"
                );
                Arc::clone(device)
            } else {
                let device = Device::new(&resolved.device)?;
                state.device = Some(Arc::clone(&device));
                device
            };
            drop(state);
            let gpu = crate::vulkan::managed::plan(&device, &source, &config, options.state_slots)?;
            (Some(device), Some(gpu))
        } else {
            (None, None)
        };
        let host = host_reserve(
            &source,
            &config,
            options.state_slots,
            backend,
            &host_plan,
            gpu_plan.as_ref(),
        )?;
        host_plan.state_reserve_bytes = host.state;
        let device_reserve_bytes = gpu_plan
            .as_ref()
            .map_or(0, |plan| plan.device_reserve_bytes);
        Ok(ManagedPlan {
            backend,
            host_reserve_bytes: host.total,
            device_reserve_bytes,
            state_slots: options.state_slots,
            manager: Arc::clone(&self.identity),
            source,
            config,
            selection: resolved.selection,
            host_plan,
            gpu_plan,
            device,
            stamps,
            os_margin: (options.ram_margin_mib as u64)
                .checked_mul(MIB)
                .context("managed margin overflow")?,
            preflight_ms: start.elapsed().as_secs_f64() * 1000.0,
        })
    }

    pub fn can_admit(&self, plan: &ManagedPlan) -> Result<bool> {
        ensure!(
            Arc::ptr_eq(&self.identity, &plan.manager),
            "managed plan belongs to a different resource owner"
        );
        let state = self
            .state
            .lock()
            .map_err(|_| anyhow::anyhow!("managed resources lock poisoned"))?;
        Ok(self.fits(&state, plan)
            && Self::host_headroom(&state, plan, crate::memory::available_memory()?))
    }
    fn fits(&self, state: &ResourceState, plan: &ManagedPlan) -> bool {
        let host = state
            .host_reserved
            .checked_add(plan.host_reserve_bytes)
            .is_some_and(|n| n <= self.host_budget);
        let gpu = plan.device.as_ref().is_none_or(|device| {
            state
                .device_reserved
                .checked_add(plan.device_reserve_bytes)
                .is_some_and(|n| n <= device.budget)
                && state
                    .allocation_reserved
                    .checked_add(
                        plan.gpu_plan
                            .as_ref()
                            .map_or(0, |p| p.allocation_count_reserve),
                    )
                    .is_some_and(|n| {
                        n <= device.properties.limits.max_memory_allocation_count as usize
                    })
        });
        host && gpu
    }
    fn host_headroom(state: &ResourceState, plan: &ManagedPlan, available: u64) -> bool {
        let margin = state
            .os_margins
            .last_key_value()
            .map_or(plan.os_margin, |(&margin, _)| margin.max(plan.os_margin));
        state
            .host_reserved
            .checked_add(plan.host_reserve_bytes)
            .and_then(|n| n.checked_add(margin))
            .is_some_and(|n| n <= available)
    }

    pub fn load(
        self: &Arc<Self>,
        plan: ManagedPlan,
        progress: impl Fn(LoadStep),
    ) -> Result<RuntimeModel> {
        ensure!(
            Arc::ptr_eq(&self.identity, &plan.manager),
            "managed plan belongs to a different resource owner"
        );
        let _loading = self
            .loading
            .lock()
            .map_err(|_| anyhow::anyhow!("managed load lock poisoned"))?;
        for stamp in &plan.stamps {
            stamp.validate()?;
        }
        let reservation = {
            let mut state = self
                .state
                .lock()
                .map_err(|_| anyhow::anyhow!("managed resources lock poisoned"))?;
            ensure!(
                self.fits(&state, &plan),
                "managed aggregate memory budget exceeded; evict an idle model or reduce model/context/slots"
            );
            ensure!(
                Self::host_headroom(&state, &plan, crate::memory::available_memory()?),
                "managed planned host reservations and OS margin exceed currently available RAM; evict an idle model or reduce context/slots"
            );
            let allocations = plan
                .gpu_plan
                .as_ref()
                .map_or(0, |p| p.allocation_count_reserve);
            state.host_reserved += plan.host_reserve_bytes;
            state.device_reserved += plan.device_reserve_bytes;
            state.allocation_reserved += allocations;
            state.models += 1;
            *state.os_margins.entry(plan.os_margin).or_default() += 1;
            Arc::new(ManagedReservation {
                resources: Arc::clone(self),
                host: plan.host_reserve_bytes,
                device: plan.device_reserve_bytes,
                allocations,
                slots: plan.state_slots,
                os_margin: plan.os_margin,
                sequences: AtomicUsize::new(0),
                plan_report: plan.report(),
            })
        };
        // Local creation order is deliberate: failed execution/tokenizer locals
        // drop before the reservation; successful RuntimeModel owns it last.
        let plan = plan;
        let started = Instant::now();
        progress(LoadStep::Stage(
            "tokenizer",
            "Building the selected model tokenizer",
        ));
        let tokenizer = Tokenizer::from_gguf(&plan.source)?;
        ensure!(
            tokenizer.vocab_size() == plan.config.vocab_size,
            "tokenizer vocabulary and managed model disagree"
        );
        progress(LoadStep::Stage(
            "initializing",
            "Loading the admitted model",
        ));
        let uploaded = |message, unit, completed, total, bytes| {
            progress(LoadStep::Upload {
                message,
                unit,
                completed,
                total,
                bytes,
            })
        };
        let execution = match plan.backend {
            Backend::Cpu => Execution::Cpu(Model::load(
                Arc::clone(&plan.source),
                plan.config.context_length,
            )?),
            Backend::Vulkan => Execution::Vulkan(GpuModel::load_on_device(
                Arc::clone(&plan.source),
                plan.config.context_length,
                Arc::clone(
                    plan.device
                        .as_ref()
                        .context("managed Vulkan plan has no device")?,
                ),
                &uploaded,
            )?),
            _ => bail!("unsupported managed backend"),
        };
        for stamp in &plan.stamps {
            stamp.validate()?;
        }
        Ok(RuntimeModel {
            execution,
            source: plan.source,
            tokenizer,
            backend: plan.backend,
            selection: plan.selection,
            host_plan: plan.host_plan,
            warmup: json!({"enabled":false,"reason":"dense_model"}),
            load_timings_ms: json!({"managed_preflight":plan.preflight_ms,"runtime_initialization":started.elapsed().as_secs_f64()*1000.0,"unit":"milliseconds"}),
            managed: Some(reservation),
        })
    }

    pub fn report(&self) -> Value {
        match self.state.lock() {
            Ok(state) => {
                json!({"host_budget_bytes":self.host_budget,"host_reserved_bytes":state.host_reserved,
                "device_budget_bytes":state.device.as_ref().map_or(self.configured_device_budget, |d| d.budget),
                "device_reserved_bytes":state.device_reserved,"allocation_count_reserved":state.allocation_reserved,
                "resident_models":state.models,"shared_device":state.device.as_ref().map(|d|d.stats()),
                "adapter":state.device.as_ref().map(|d|d.info()),
                "host_measurement":"planned_allowance_not_process_rss",
                "host_headroom_policy":"MemAvailable must cover all admitted host reservations, the incoming plan and largest OS margin; already live allocations are intentionally counted conservatively again",
                "os_margin_bytes":state.os_margins.last_key_value().map_or(0, |(&margin, _)| margin),
                "device_measurement":"one_shared_owned_allocation_counter; physical_free_memory_is_only_a_snapshot",
                "policy":"native_dense_checked_aggregate_reservations"})
            }
            Err(_) => json!({"error":"managed resources lock poisoned"}),
        }
    }
}

struct HostReserve {
    total: u64,
    state: u64,
}
fn host_reserve(
    source: &Gguf,
    c: &Config,
    slots: usize,
    backend: Backend,
    native: &crate::memory::HostMemoryPlan,
    gpu: Option<&ManagedGpuPlan>,
) -> Result<HostReserve> {
    fn value_size(value: &GgufValue) -> Result<u128> {
        Ok(64
            + match value {
                GgufValue::String(text) => text.len() as u128,
                GgufValue::Array(items) => items.iter().try_fold(0u128, |n, item| {
                    n.checked_add(value_size(item)?)
                        .context("managed metadata reserve overflow")
                })?,
                _ => 0,
            })
    }
    let metadata = source.meta.iter().try_fold(0u128, |n, (name, value)| {
        n.checked_add(name.len() as u128)
            .and_then(|v| v.checked_add(value_size(value).ok()?))
            .context("managed metadata reserve overflow")
    })?;
    let decoded_vectors = source
        .tensors
        .values()
        .filter(|t| t.dims.len() == 1)
        .try_fold(0u128, |n, t| {
            n.checked_add(t.dims[0] as u128 * 4)
                .context("managed vector reserve overflow")
        })?;
    // Metadata/BPE construction can retain several owned maps and strings. This
    // explicit allowance includes its construction peak and per-tensor metadata.
    let model = (source.mapped_bytes() as u128)
        .checked_add(
            metadata
                .checked_mul(32)
                .context("managed tokenizer reserve overflow")?,
        )
        .and_then(|n| n.checked_add(source.tensors.len() as u128 * 4096))
        .and_then(|n| n.checked_add(decoded_vectors * 2))
        .and_then(|n| n.checked_add(64 * MIB as u128))
        .context("managed host model reserve overflow")?;
    let e = c.embedding_length as u128;
    let q = c.head_count as u128 * c.head_dim as u128;
    let k = c.head_count_kv as u128 * c.head_dim as u128;
    let t = c.context_length as u128;
    let f = c.feed_forward_length as u128;
    // Two copies of full CPU KV account for Vec growth. Scratch includes model
    // vectors, attention, output/sampling, token history and graph bookkeeping.
    let kv = if backend == Backend::Cpu {
        k * t * c.block_count as u128 * 16
    } else {
        0
    };
    let scratch = (4 * e + 2 * q + 2 * k + 2 * f + c.rope_dimension_count as u128) * 4
        + c.head_count as u128 * t * 4
        + c.vocab_size as u128 * 32
        + t * 32
        + c.block_count as u128 * 24 * 4096
        + c.head_dim as u128 * 32 * 4;
    let decision = if source.meta.get("qwen35.attention.causal")
        .is_some_and(|v| v.as_bool() == Some(false) || v.as_u64() == Some(0)) {
        crate::qwen35::decision::workspace_bytes(c, c.context_length)? as u128
    } else { 0 };
    let state =
        ((64 * MIB as u128 + kv + scratch) * slots as u128).max(native.state_reserve_bytes as u128)
        .checked_add(decision * slots as u128).context("managed decision state overflow")?;
    let buffers = gpu.map_or(0, |p| p.host_buffer_reserve_bytes) as u128
        + gpu.map_or(0, |p| p.device_local_host_charge_bytes) as u128;
    let total = model
        .checked_add(state)
        .and_then(|n| n.checked_add(buffers))
        .context("managed host total overflow")?;
    Ok(HostReserve {
        total: u64::try_from(total).context("managed host reserve exceeds u64")?,
        state: u64::try_from(state).context("managed host state reserve exceeds u64")?,
    })
}

#[cfg(test)]
#[path = "runtime_managed_tests.rs"]
mod tests;
