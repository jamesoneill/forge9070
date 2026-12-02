//! Buffer admission for the deliberately narrow managed dense-Qwen3 path.
//! Uses actual VkBuffer memory requirements, including alignment and the selected
//! heap. All promised states use full F32 GPU KV, so no KV growth peak is hidden.
use super::{Device, KvPlacement, KvPrecision, context::AllocationRequirements};
use crate::{gguf::Gguf, model::Config};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::collections::HashMap;

#[derive(Clone, Debug, Default, Serialize)]
pub(crate) struct ManagedGpuPlan {
    pub device_reserve_bytes: u64,
    pub host_buffer_reserve_bytes: u64,
    pub weight_device_bytes: u64,
    pub state_device_bytes: u64,
    pub state_host_bytes: u64,
    pub upload_device_peak_bytes: u64,
    pub upload_host_peak_bytes: u64,
    pub device_overhead_allowance_bytes: u64,
    /// Additional host planning charge for device-local storage on integrated,
    /// software, virtual or unclassified adapters. Actual counters stay separate.
    pub device_local_host_charge_bytes: u64,
    pub allocation_count_reserve: usize,
}

struct Planner<'a> {
    device: &'a Device,
    queries: HashMap<(usize, bool), AllocationRequirements>,
}
impl Planner<'_> {
    fn buffer(&mut self, bytes: usize, host: bool) -> Result<AllocationRequirements> {
        if let Some(value) = self.queries.get(&(bytes, host)) {
            return Ok(*value);
        }
        let requirements = self.device.buffer_requirements(bytes, host)?;
        self.queries.insert((bytes, host), requirements);
        Ok(requirements)
    }
}
fn add(total: &mut u64, bytes: u64) -> Result<()> {
    *total = total
        .checked_add(bytes)
        .context("managed Vulkan reserve overflow")?;
    Ok(())
}
fn bytes(elements: usize) -> Result<usize> {
    elements
        .checked_mul(4)
        .context("managed Vulkan shape overflow")
}

fn device_local_host_charge(kind: ash::vk::PhysicalDeviceType, software: bool, bytes: u64) -> u64 {
    if kind == ash::vk::PhysicalDeviceType::DISCRETE_GPU && !software {
        0
    } else {
        bytes
    }
}

pub(crate) fn plan(
    device: &Device,
    source: &Gguf,
    c: &Config,
    slots: usize,
) -> Result<ManagedGpuPlan> {
    ensure!(
        c.architecture == "qwen3" && c.expert_count == 0,
        "managed Vulkan residency currently supports dense qwen3 only"
    );
    ensure!(
        (1..=4).contains(&slots),
        "managed state_slots must be in 1..=4"
    );
    ensure!(
        !device.fast_math
            && !device.direct_experts
            && device.kv_precision == KvPrecision::F32
            && device.kv_placement == KvPlacement::Gpu,
        "managed Vulkan residency requires F32 GPU KV and standard arithmetic"
    );
    let mut p = Planner {
        device,
        queries: HashMap::new(),
    };
    let mut out = ManagedGpuPlan::default();
    let mut weight_host = 0u64;
    for tensor in source.tensors.values() {
        ensure!(
            super::supports_quant(tensor.ty.id()),
            "managed Vulkan tensor uses unsupported GGML type {}",
            tensor.ty.id()
        );
        let size = if tensor.dims.len() == 1 {
            usize::try_from(tensor.dims[0])
                .context("managed vector exceeds address range")?
                .checked_mul(4)
                .context("managed vector byte overflow")?
        } else {
            tensor.byte_len
        };
        ensure!(
            size <= u32::MAX as usize,
            "managed tensor exceeds packed-address bound"
        );
        let weight = p.buffer(size, false)?;
        add(&mut out.weight_device_bytes, weight.gpu_bytes)?;
        add(&mut weight_host, weight.host_bytes)?;
        let staging = p.buffer(size.min(16 * 1024 * 1024), true)?;
        out.upload_device_peak_bytes = out.upload_device_peak_bytes.max(staging.gpu_bytes);
        out.upload_host_peak_bytes = out.upload_host_peak_bytes.max(staging.host_bytes);
    }
    let query = c
        .head_count
        .checked_mul(c.head_dim)
        .context("managed query overflow")?;
    let kv = c
        .head_count_kv
        .checked_mul(c.head_dim)
        .context("managed KV width overflow")?;
    let scores = c
        .head_count
        .checked_mul(c.context_length)
        .context("managed scores overflow")?;
    // Mirrors resident::new_sequence's standard dense graph; the software Vulkan
    // test asserts actual allocations remain inside the reservation for all slots.
    let shapes = [
        1,
        1,
        c.embedding_length,
        c.embedding_length,
        query,
        kv,
        kv,
        query,
        c.embedding_length,
        c.feed_forward_length,
        c.feed_forward_length,
        c.embedding_length,
        1,
        1,
        2,
        scores,
        c.vocab_size,
        c.embedding_length,
    ];
    for elements in shapes {
        let allocation = p.buffer(bytes(elements)?, false)?;
        add(&mut out.state_device_bytes, allocation.gpu_bytes)?;
        add(&mut out.state_host_bytes, allocation.host_bytes)?;
    }
    let readback = p.buffer(
        bytes(
            c.vocab_size
                .checked_add(c.embedding_length)
                .and_then(|n| n.checked_add(1))
                .context("managed readback overflow")?,
        )?,
        true,
    )?;
    add(&mut out.state_device_bytes, readback.gpu_bytes)?;
    add(&mut out.state_host_bytes, readback.host_bytes)?;
    let kv_buffer = p.buffer(
        bytes(
            kv.checked_mul(c.context_length)
                .context("managed KV capacity overflow")?,
        )?,
        false,
    )?;
    let kv_buffers = c
        .block_count
        .checked_mul(2)
        .context("managed KV buffer count overflow")?;
    add(
        &mut out.state_device_bytes,
        kv_buffer
            .gpu_bytes
            .checked_mul(kv_buffers as u64)
            .context("managed KV device reserve overflow")?,
    )?;
    add(
        &mut out.state_host_bytes,
        kv_buffer
            .host_bytes
            .checked_mul(kv_buffers as u64)
            .context("managed KV host reserve overflow")?,
    )?;
    let rope_buffers = if c.rope_scaling.is_some() {
        let size = bytes(
            c.head_dim
                .checked_mul(32)
                .context("managed RoPE overflow")?,
        )?;
        for host in [false, true] {
            let allocation = p.buffer(size, host)?;
            add(&mut out.state_device_bytes, allocation.gpu_bytes)?;
            add(&mut out.state_host_bytes, allocation.host_bytes)?;
        }
        2
    } else {
        0
    };
    // Additional margin for driver-owned graph/pipeline objects, not reported as
    // measured allocation bytes. The hard allocator separately bounds buffers.
    out.device_overhead_allowance_bytes = 16 * 1024 * 1024;
    out.device_reserve_bytes = out.weight_device_bytes;
    add(
        &mut out.device_reserve_bytes,
        out.state_device_bytes
            .checked_mul(slots as u64)
            .context("managed slot device reserve overflow")?,
    )?;
    add(&mut out.device_reserve_bytes, out.upload_device_peak_bytes)?;
    add(
        &mut out.device_reserve_bytes,
        out.device_overhead_allowance_bytes,
    )?;
    // Device-local is a Vulkan heap property, not proof of separate physical
    // VRAM. Charge both planning budgets unless the actual adapter is discrete.
    out.device_local_host_charge_bytes = device_local_host_charge(
        device.properties.device_type,
        device.info()["software"] == true,
        out.device_reserve_bytes,
    );
    out.host_buffer_reserve_bytes = weight_host;
    add(
        &mut out.host_buffer_reserve_bytes,
        out.state_host_bytes
            .checked_mul(slots as u64)
            .context("managed slot host reserve overflow")?,
    )?;
    add(
        &mut out.host_buffer_reserve_bytes,
        out.upload_host_peak_bytes,
    )?;
    out.allocation_count_reserve = (shapes.len() + 1 + kv_buffers + rope_buffers)
        .checked_mul(slots)
        .and_then(|n| n.checked_add(source.tensors.len()))
        .and_then(|n| n.checked_add(1))
        .context("managed allocation count overflow")?;
    ensure!(
        out.allocation_count_reserve
            <= device.properties.limits.max_memory_allocation_count as usize,
        "managed model and promised states exceed the adapter allocation-count limit"
    );
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn managed_uma_host_charge_uses_device_type_without_changing_gpu_bytes() {
        use ash::vk::PhysicalDeviceType as Kind;
        let reserve = 5 * 1024 * 1024 * 1024;
        assert_eq!(
            device_local_host_charge(Kind::DISCRETE_GPU, false, reserve),
            0
        );
        assert_eq!(
            device_local_host_charge(Kind::DISCRETE_GPU, true, reserve),
            reserve
        );
        for kind in [
            Kind::INTEGRATED_GPU,
            Kind::CPU,
            Kind::VIRTUAL_GPU,
            Kind::OTHER,
        ] {
            assert_eq!(device_local_host_charge(kind, false, reserve), reserve);
            assert_eq!(device_local_host_charge(kind, true, reserve), reserve);
        }
    }
}
