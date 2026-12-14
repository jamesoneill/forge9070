//! Ordinary Qwen3 execution with GPU-resident state and bounded MoE weights.
//! Dense weights stay resident; selected experts use the shared packed cache.
#[cfg(test)]
#[path = "speculative_gpu_tests.rs"]
mod speculative_gpu_tests;
#[cfg(test)]
#[path = "target_tap_gpu_tests.rs"]
mod target_tap_gpu_tests;
mod expert_banks;
use expert_banks::ExpertBanks;
use super::context::{
    Buffer, Commands, Device, DeviceOptions, HEAD_NORM_ROPE, KvPlacement, Operation, Push, bytes_of_f32,
    bytes_of_f32_mut, float_bytes,
};
use crate::{
    gguf::{Gguf, Tensor, TensorInfo, TensorKey},
    math,
    model::{Config, Model, Step, TappedStep, target_tap_block_bytes},
};
use anyhow::{Context, Result, ensure};
use ash::vk;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

#[derive(Clone, Debug)]
struct Shape {
    width: usize,
    rows: usize,
    experts: usize,
    ty: u32,
    row_bytes: usize,
}
#[derive(Debug)]
struct ExpertStack {
    name: String,
    key: TensorKey,
    shape: Shape,
    matrix_bytes: usize,
}
#[derive(Debug)]
pub struct GpuModel {
    device: Arc<Device>,
    cache: Option<super::hybrid::GpuMatvecExecutor>,
    banks: ExpertBanks,
    bank_layer_steps: AtomicU64,
    source: Arc<Gguf>,
    cpu_experts: AtomicU64,
    gpu_experts: AtomicU64,
    packed_layers: AtomicU64,
    packed_bytes: AtomicU64,
    direct_layers: AtomicU64,
    direct_source_bytes: AtomicU64,
    sparse_profile: SparseProfile,
    routing_poll_budget: std::time::Duration,
    long_routing_poll: bool,
    long_poll_hits: AtomicU64,
    long_poll_misses: AtomicU64,
    long_poll_skips: AtomicU64,
    routing_poll_hits: AtomicU64,
    routing_poll_misses: AtomicU64,
    routing_poll_ns: AtomicU64,
    reuse_packed_graphs: bool,
    packed_graph_builds: AtomicU64,
    packed_graph_reuses: AtomicU64,
    config: Config,
    weights: BTreeMap<String, Arc<Buffer>>,
    shapes: BTreeMap<String, Shape>,
    expert_stacks: Vec<[ExpertStack; 3]>,
    owner: Arc<()>,
    weight_bytes: usize,
    output: String,
    rope_frequencies: Option<Vec<f32>>,
    kv_plan: KvMemoryPlan,
    kv_growths: AtomicU64,
    kv_migration_bytes: AtomicU64,
    kv_migration_submissions: AtomicU64,
    full_context_minimum_peak: AtomicU64,
    full_context_ram_peak: AtomicU64,
}
/// Optional host-wall timings. GPU submit includes the fence wait, so graph
/// recording/allocation costs remain separate from device execution/latency.
#[derive(Debug, Default)]
struct SparsePhaseProfile {
    tokens: AtomicU64,
    layers: AtomicU64,
    cpu_experts: AtomicU64,
    total_ns: AtomicU64,
    lookup_ns: AtomicU64,
    prepare_ns: AtomicU64,
    graph_ns: AtomicU64,
    cpu_expert_ns: AtomicU64,
    record_ns: AtomicU64,
    submit_ns: AtomicU64,
    commit_ns: AtomicU64,
    routing_ns: AtomicU64,
}
impl SparsePhaseProfile {
    fn stats(&self) -> Value {
        let ms = |value: &AtomicU64| value.load(Ordering::Relaxed) as f64 / 1_000_000.0;
        json!({
            "tokens": self.tokens.load(Ordering::Relaxed),
            "layers": self.layers.load(Ordering::Relaxed),
            "cpu_experts": self.cpu_experts.load(Ordering::Relaxed),
            "total_ms": ms(&self.total_ns),
            "cache_lookup_and_host_weights_ms": ms(&self.lookup_ns),
            "upload_prepare_and_descriptor_reset_ms": ms(&self.prepare_ns),
            "expert_graph_build_ms": ms(&self.graph_ns),
            "cpu_expert_compute_ms": ms(&self.cpu_expert_ns),
            "command_record_ms": ms(&self.record_ns),
            "submit_and_fence_ms": ms(&self.submit_ns),
            "cache_commit_and_lease_release_ms": ms(&self.commit_ns),
            "routing_readback_ms": ms(&self.routing_ns),
        })
    }
}
#[derive(Debug)]
struct SparseProfile {
    enabled: bool,
    decode: SparsePhaseProfile,
    prefill: SparsePhaseProfile,
}
impl SparseProfile {
    fn new() -> Self {
        Self {
            enabled: std::env::var_os("NEXTORA_PROFILE_SPARSE").is_some_and(|value| value != "0"),
            decode: SparsePhaseProfile::default(),
            prefill: SparsePhaseProfile::default(),
        }
    }
    fn phase(&self, decode: bool) -> &SparsePhaseProfile {
        if decode { &self.decode } else { &self.prefill }
    }
    fn start(&self) -> Option<std::time::Instant> {
        self.enabled.then(std::time::Instant::now)
    }
    fn finish(start: Option<std::time::Instant>, counter: &AtomicU64) {
        if let Some(start) = start {
            counter.fetch_add(
                start.elapsed().as_nanos().min(u64::MAX as u128) as u64,
                Ordering::Relaxed,
            );
        }
    }
}
#[derive(Clone, Copy, Debug)]
enum Dynamic {
    Fixed,
    Embedding,
    Rope,
    Store,
    Scores,
    Attention,
    CompactScores,
    CompactAttention,
    Experts,
}
#[derive(Debug)]
struct GraphOp {
    operation: Operation,
    dynamic: Dynamic,
    continues_barrier_group: bool,
}

#[derive(Debug)]
pub struct GpuSequence {
    // Commands are destroyed before resource ownership, including on errors.
    commands: Commands,
    owner: Arc<()>,
    position: usize,
    poisoned: bool,
    forward: Vec<GraphOp>,
    // Graph boundaries and an existing buffer lease; ordinary execution adds
    // no tap allocations, copies or barriers.
    block_ends: Vec<usize>,
    residual: Arc<Buffer>,
    sparse: Option<SparseSequence>,
    kv_capacity: usize,
    gpu_kv_growth: Option<super::hybrid::KvGrowthLease>,
    kv_operations: Vec<std::ops::Range<usize>>,
    rope: Option<RopeTables>,
    project: Vec<GraphOp>,
    logits: Arc<Buffer>,
    hidden: Arc<Buffer>,
    status: Arc<Buffer>,
    readback: Arc<Buffer>,
    // Lazily allocated only for explicit bounded block verification.
    verification_readback: Option<Arc<Buffer>>,
    keys: Vec<Arc<Buffer>>,
    values: Vec<Arc<Buffer>>,
    kv_width: usize,
    vocabulary: usize,
    embedding: usize,
}
/// Each sequence owns its current token/chunk table; concurrent requests cannot
/// overwrite one another's angles. All layers share these already-scaled values.
#[derive(Debug)]
struct RopeTables {
    device: Arc<Buffer>,
    upload: Arc<Buffer>,
    values: Vec<f32>,
}

#[derive(Clone, Debug)]
struct QuantScratch {
    packed: Arc<Buffer>,
    scales: Arc<Buffer>,
}

#[derive(Debug)]
struct SparseSequence {
    commands: Commands,
    // This pool only owns immutable packed-graph descriptors. The submitting
    // commands above are destroyed first, before any recorded set can disappear.
    packed_commands: Commands,
    packed_graphs: Vec<Option<Arc<[GraphOp]>>>,
    dynamic_descriptors_used: bool,
    routes: Vec<usize>,
    // Each host-routed layer learns its own fence latency for this request.
    route_poll: Vec<RoutePoll>,
    dummy: Arc<Buffer>,
    input: Arc<Buffer>,
    gate: Arc<Buffer>,
    up: Arc<Buffer>,
    output: Arc<Buffer>,
    projected: Arc<Buffer>,
    selection: Arc<Buffer>,
    upload: Arc<Buffer>,
    routing_readback: Arc<Buffer>,
    quant: Option<QuantScratch>,
    packed_weights: Option<[Arc<Buffer>; 3]>,
    packed_selection: Arc<Buffer>,
    packed_leases: Vec<Option<Arc<Buffer>>>,
    weight_staging: Arc<Buffer>,
    pending_upload: Option<super::hybrid::PreparedBatch>,
    // Pairs of (expert id, weight), followed by the shader status word.
    route_packet: Vec<f32>,
    recent_cpu_fallback: Vec<bool>,
    cpu_input: Vec<f32>,
    cpu_gate: Vec<f32>,
    cpu_up: Vec<f32>,
    cpu_output: Vec<f32>,
    selected: Vec<usize>,
}

#[derive(Clone, Copy, Debug, Default)]
struct RoutePoll {
    misses: u8,
    skip: u8,
}

impl RoutePoll {
    fn should_sample(&mut self) -> bool {
        if self.skip == 0 { return true; }
        self.skip -= 1;
        false
    }

    fn observe(&mut self, signaled: bool) {
        if signaled {
            *self = Self::default();
        } else {
            // Retry a single miss immediately, then sample every 2, 4, 8,
            // 16 or 32 decode tokens. A sampled hit restores polling at once.
            self.misses = self.misses.saturating_add(1).min(6);
            self.skip = (1 << (self.misses - 1)) - 1;
        }
    }
}

impl GpuSequence {
    pub fn position(&self) -> usize {
        self.position
    }
    pub fn reset(&mut self) -> Result<()> {
        ensure!(
            !self.poisoned,
            "GPU sequence failed during submission and must be recreated"
        );
        self.position = 0;
        if let Some(sparse) = &mut self.sparse {
            sparse.route_poll.fill(RoutePoll::default());
        }
        Ok(())
    }
    /// Diagnostic snapshot of the initialized F32 attention-cache prefix. Normal
    /// generation does not transfer KV state back to the host.
    pub fn read_kv(&mut self, layer: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        ensure!(!self.poisoned, "GPU sequence is poisoned");
        let key = self.keys.get(layer).context("KV layer outside model")?;
        let value = &self.values[layer];
        let elements = self
            .position
            .checked_mul(self.kv_width)
            .context("KV snapshot size overflow")?;
        if elements == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let bytes = self
            .commands
            .device
            .kv_precision
            .row_bytes(self.kv_width)?
            .checked_mul(self.position)
            .context("KV snapshot byte overflow")?;
        let host = self
            .commands
            .device
            .host(bytes.checked_mul(2).context("KV snapshot byte overflow")?)?;
        self.commands.begin()?;
        self.commands.compute_to_transfer();
        unsafe {
            self.commands.device.raw.cmd_copy_buffer(
                self.commands.raw,
                key.raw,
                host.raw,
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: bytes as u64,
                }],
            );
            self.commands.device.raw.cmd_copy_buffer(
                self.commands.raw,
                value.raw,
                host.raw,
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: bytes as u64,
                    size: bytes as u64,
                }],
            );
        }
        self.commands.transfer_to_host();
        self.commands.submit()?;
        let (k, v) = if self.commands.device.kv_precision.is_compact() {
            let mut key_bytes = vec![0; bytes];
            let mut value_bytes = vec![0; bytes];
            host.read(0, &mut key_bytes)?;
            host.read(bytes, &mut value_bytes)?;
            (
                decode_q4_64_prefix(&key_bytes, self.position, self.kv_width)?,
                decode_q4_64_prefix(&value_bytes, self.position, self.kv_width)?,
            )
        } else {
            let mut k = vec![0.0; elements];
            let mut v = vec![0.0; elements];
            host.read(0, bytes_of_f32_mut(&mut k))?;
            host.read(bytes, bytes_of_f32_mut(&mut v))?;
            (k, v)
        };
        self.commands
            .device
            .readbacks
            .fetch_add((bytes * 2) as u64, Ordering::Relaxed);
        Ok((k, v))
    }
}

/// Diagnostic/reference decode; execution dequantizes directly in attention.
fn decode_q4_64_prefix(bytes: &[u8], rows: usize, width: usize) -> Result<Vec<f32>> {
    let row_bytes = width
        .div_ceil(128)
        .checked_mul(68)
        .context("compact KV row overflow")?;
    ensure!(
        bytes.len()
            == row_bytes
                .checked_mul(rows)
                .context("compact KV snapshot overflow")?,
        "compact KV snapshot byte count mismatch"
    );
    let mut decoded = vec![
        0.0;
        rows.checked_mul(width)
            .context("compact KV element overflow")?
    ];
    for (row, output) in decoded.chunks_mut(width).enumerate() {
        for (col, value) in output.iter_mut().enumerate() {
            let block = row * row_bytes + (col / 128) * 68;
            let scale_offset = block + ((col % 128) / 64) * 2;
            let scale = half::f16::from_bits(u16::from_le_bytes(
                bytes[scale_offset..scale_offset + 2].try_into().unwrap(),
            ))
            .to_f32();
            let word_offset = block + 4 + ((col % 128) / 8) * 4;
            let word = u32::from_le_bytes(bytes[word_offset..word_offset + 4].try_into().unwrap());
            let code = ((word >> ((col % 8) * 4)) & 15) as i32;
            *value = (if code >= 8 { code - 16 } else { code }) as f32 * scale;
        }
    }
    Ok(decoded)
}

// One descriptor set per recorded operation. Budget for every possible
// activation quantisation, even if consecutive matrix calls share one.
// Sparse tail experts use their own command pools.
fn graph_descriptor_bound(
    layers: usize, banked: usize, moe: bool, fast: bool, fused: bool,
) -> Result<usize> {
    ensure!(banked <= layers && (moe || banked == 0), "invalid expert bank count");
    let matrix = if fast { 2 } else { 1 };
    // Input norm, Q/K/V, head transforms, KV store, two attention passes,
    // output projection, residual, FFN norm, final residual.
    let common = 1 + 3 * matrix + (if fused { 2 } else { 4 }) + 1 + 2 + matrix + 3;
    let per_layer = common + if moe { matrix + 1 } else { 3 * matrix + 1 };
    let bank_extra = 3 * matrix + 2; // gate/up/down, activation and weighted sum
    layers.checked_mul(per_layer)
        .and_then(|n| n.checked_add(banked.checked_mul(bank_extra)?))
        .and_then(|n| n.checked_add(2 + matrix)) // embedding, output norm and projection
        .context("graph descriptor bound overflow")
}

fn bindings(
    dummy: &Arc<Buffer>,
    weight: &Arc<Buffer>,
    a: &Arc<Buffer>,
    b: &Arc<Buffer>,
    c: &Arc<Buffer>,
    d: &Arc<Buffer>,
    e: &Arc<Buffer>,
    status: &Arc<Buffer>,
) -> [Arc<Buffer>; 7] {
    let _ = dummy;
    [
        Arc::clone(weight),
        Arc::clone(a),
        Arc::clone(b),
        Arc::clone(c),
        Arc::clone(d),
        Arc::clone(e),
        Arc::clone(status),
    ]
}
fn append(
    commands: &mut Commands,
    graph: &mut Vec<GraphOp>,
    push: Push,
    buffers: [Arc<Buffer>; 7],
    groups: [usize; 3],
    dynamic: Dynamic,
) -> Result<()> {
    let operation = commands.operation(push, buffers, groups)?;
    let mut continues_barrier_group = false;
    if commands.device.group_compute_barriers && matches!(operation.push.0[0], 0..=2 | HEAD_NORM_ROPE) {
        // GEMV, RMS and RoPE each write just binding 3. Binding 6 is a
        // separate status word updated only with atomic OR. Direct weights
        // rebound at binding 0 are immutable cache allocations distinct from
        // all graph scratch buffers. Treat every other binding as accessed.
        for previous in graph.iter().rev() {
            let earlier = &previous.operation;
            if !matches!(earlier.push.0[0], 0..=2 | HEAD_NORM_ROPE)
                || earlier.buffers.iter().any(|buffer| Arc::ptr_eq(buffer, &operation.buffers[3]))
                || operation.buffers.iter().any(|buffer| Arc::ptr_eq(buffer, &earlier.buffers[3]))
            {
                break;
            }
            if !previous.continues_barrier_group {
                continues_barrier_group = true;
                break;
            }
        }
    }
    graph.push(GraphOp { operation, dynamic, continues_barrier_group });
    Ok(())
}
fn elements_groups(commands: &Commands, count: usize) -> Result<[usize; 3]> {
    commands.groups(count.div_ceil(128))
}

fn routed_expert(name: &str) -> bool {
    name.ends_with(".ffn_gate_exps.weight")
        || name.ends_with(".ffn_up_exps.weight")
        || name.ends_with(".ffn_down_exps.weight")
}

// This is a lower bound: Vulkan alignment, upload staging and request state
// need additional memory. Check it before uploading any checkpoint tensors.
fn resident_weight_bytes<'a>(tensors: impl IntoIterator<Item = &'a TensorInfo>) -> Result<u64> {
    tensors.into_iter().try_fold(0u64, |total, info| {
        let bytes = if info.dims.len() == 1 {
            // The resident loader expands vectors (including F16/BF16) to F32.
            info.dims[0]
                .checked_mul(4)
                .context("resident vector size overflow")?
        } else {
            u64::try_from(info.byte_len).context("resident tensor size overflow")?
        };
        total
            .checked_add(bytes)
            .context("resident weight size overflow")
    })
}

fn check_resident_weight_budget(weight_bytes: u64, budget: u64) -> Result<()> {
    const GIB: f64 = (1024 * 1024 * 1024) as f64;
    ensure!(
        weight_bytes <= budget,
        "resident Vulkan fixed GPU weights need at least {:.2} GiB \
({weight_bytes} bytes), exceeding the {:.2} GiB owned-allocation budget ({budget} bytes). \
Choose the Hybrid backend (--backend hybrid) to use bounded GPU weight caching, or a \
smaller checkpoint. Upload staging and request state need additional memory; increasing \
the cap cannot make a model larger than the GPU fit",
        weight_bytes as f64 / GIB,
        budget as f64 / GIB,
    );
    Ok(())
}

/// Payload accounting excludes evictable expert weights. A growing contiguous
/// cache can temporarily retain one old key or value buffer at its peak.
#[derive(Clone, Copy, Debug)]
struct KvMemoryPlan {
    row_bytes: usize,
    bytes_per_token: u64,
    full_payload: u64,
    attention_scratch: u64,
    growth_overlap: u64,
}
impl KvMemoryPlan {
    fn new(config: &Config, row_bytes: usize, compact: bool) -> Result<Self> {
        let context = config.context_length;
        let bytes_per_token = (row_bytes as u64)
            .checked_mul(config.block_count as u64)
            .and_then(|n| n.checked_mul(2))
            .context("KV token size overflow")?;
        let full_payload = bytes_per_token
            .checked_mul(context as u64)
            .context("full context KV byte overflow")?;
        let attention_elements = if compact {
            config
                .head_count
                .checked_mul(context.div_ceil(1024))
                .and_then(|n| n.checked_mul(config.head_dim.checked_add(2)?))
        } else {
            config.head_count.checked_mul(context)
        }
        .context("full context attention scratch overflow")?;
        let mut capacity = context.min(256);
        let mut old_capacity = 0;
        while capacity < context {
            old_capacity = capacity;
            capacity = crate::memory::next_kv_capacity(capacity, bytes_per_token, context);
        }
        let growth_overlap = (row_bytes as u64)
            .checked_mul(old_capacity as u64)
            .context("KV growth overlap overflow")?;
        Ok(Self {
            row_bytes,
            bytes_per_token,
            full_payload,
            attention_scratch: float_bytes(attention_elements)? as u64,
            growth_overlap,
        })
    }
    fn capacity_for(&self, mut current: usize, required: usize, context: usize) -> usize {
        debug_assert!(current > 0 && required <= context);
        while current < required {
            current = crate::memory::next_kv_capacity(current, self.bytes_per_token, context);
        }
        current
    }

    fn next_growth_bytes(&self, current: usize, context: usize) -> u64 {
        if current >= context { return 0; }
        let next = crate::memory::next_kv_capacity(current, self.bytes_per_token, context);
        // One old buffer can overlap the final allocation during migration.
        self.bytes_per_token.saturating_mul((next - current) as u64)
            .saturating_add((self.row_bytes as u64).saturating_mul(current as u64))
    }

    // While some buffers are still small, their unallocated growth pays for
    // keeping more than one source buffer alive. Never exceed the payload
    // peak of growing one buffer at a time (final payload + one old buffer).
    fn migration_buffers(old: usize, new: usize, remaining: usize) -> usize {
        1 + (((remaining - 1) as u128 * (new - old) as u128) / new as u128) as usize
    }

    fn minimum_peak(&self, fixed_bytes: u64) -> Result<u64> {
        fixed_bytes
            .checked_add(self.full_payload)
            .and_then(|n| n.checked_add(self.growth_overlap))
            .context("full context memory plan overflow")
    }
    fn check(&self, fixed_bytes: u64, budget: u64) -> Result<u64> {
        self.check_location(fixed_bytes, budget, "GPU")
    }
    fn check_location(&self, fixed_bytes: u64, budget: u64, location: &str) -> Result<u64> {
        let peak = self.minimum_peak(fixed_bytes)?;
        ensure!(
            peak <= budget,
            "full context requires at least {peak} {location} bytes ({:.3} GiB), including all KV history, fixed state, and growth overlap; allocation budget is {budget} bytes ({:.3} GiB)",
            peak as f64 / (1024.0 * 1024.0 * 1024.0),
            budget as f64 / (1024.0 * 1024.0 * 1024.0)
        );
        Ok(peak)
    }
}

impl GpuModel {
    pub fn load(
        source: Arc<Gguf>,
        context: usize,
        options: DeviceOptions,
        progress: super::UploadProgress<'_>,
    ) -> Result<Self> {
        let requested = if source.meta.get("general.architecture").and_then(|v| v.as_str()) == Some("qwen3moe") {
            ExpertBanks::requested(&options)?
        } else {
            ExpertBanks::default()
        };
        Self::load_impl(source, context, options, progress, requested, None)
    }

    pub(crate) fn load_on_device(
        source: Arc<Gguf>,
        context: usize,
        device: Arc<Device>,
        progress: super::UploadProgress<'_>,
    ) -> Result<Self> {
        ensure!(!device.fast_math && !device.direct_experts
            && device.kv_precision == super::KvPrecision::F32
            && device.kv_placement == KvPlacement::Gpu,
            "managed Vulkan residency requires F32 GPU KV and standard arithmetic");
        Self::load_impl(source, context, DeviceOptions::default(), progress, ExpertBanks::default(), Some(device))
    }

    fn load_impl(
        source: Arc<Gguf>,
        context: usize,
        options: DeviceOptions,
        progress: super::UploadProgress<'_>,
        requested: ExpertBanks,
        shared: Option<Arc<Device>>,
    ) -> Result<Self> {
        // Reuse the independent loader's geometry/semantic validation, never
        // inference or weights from the compatibility engine.
        let checked = Model::load(Arc::clone(&source), context)?;
        let config = checked.config().clone();
        ensure!(
            matches!(config.architecture.as_str(), "qwen3" | "qwen3moe"),
            "resident Vulkan graph supports ordinary qwen3/qwen3moe; use the explicit hybrid engine for extended architectures"
        );
        drop(checked);
        ensure!(shared.is_none() || (config.architecture == "qwen3" && config.expert_count == 0),
            "managed Vulkan residency currently supports dense qwen3 only");
        let cache = if config.expert_count > 0 {
            Some(super::hybrid::GpuMatvecExecutor::new(options.clone())?)
        } else {
            None
        };
        let device = if let Some(device) = shared {
            device
        } else if let Some(cache) = &cache {
            cache.device()
        } else {
            Device::new(&options)?
        };
        check_resident_weight_budget(
            resident_weight_bytes(
                source
                    .tensors
                    .iter()
                    .filter(|(name, _)| !routed_expert(name))
                    .map(|(_, info)| info),
            )?,
            device.budget,
        )?;
        let compact = device.kv_precision.is_compact();
        let ram = device.kv_placement == KvPlacement::Ram;
        let kv_width = config
            .head_count_kv
            .checked_mul(config.head_dim)
            .context("KV width overflow")?;
        let kv_plan =
            KvMemoryPlan::new(&config, device.kv_precision.row_bytes(kv_width)?, compact)?;
        let fixed_minimum = resident_weight_bytes(
            source
                .tensors
                .iter()
                .filter(|(name, _)| !routed_expert(name))
                .map(|(_, info)| info),
        )?
        .checked_add(kv_plan.attention_scratch)
        .context("context fixed-state overflow")?;
        let (minimum_peak, ram_peak) = if ram {
            ensure!(
                fixed_minimum <= device.budget,
                "fixed GPU model and attention state exceed GPU allocation budget"
            );
            (
                fixed_minimum,
                kv_plan.check_location(0, device.host_budget(), "RAM")?,
            )
        } else if compact {
            (kv_plan.check(fixed_minimum, device.budget)?, 0)
        } else {
            (0, 0)
        };
        ensure!(
            (if compact {
                context.div_ceil(1024)
            } else {
                context
            }) <= device.properties.limits.max_compute_work_group_count[0] as usize,
            "context exceeds this graph's Vulkan attention dispatch limit"
        );
        ensure!(
            config.head_count <= device.properties.limits.max_compute_work_group_count[1] as usize,
            "attention head count exceeds dispatch limit"
        );
        ensure!(
            config.experts_per_token.max(1)
                <= device.properties.limits.max_compute_work_group_count[2] as usize,
            "selected expert count exceeds dispatch limit"
        );
        let weight_count = source
            .tensors
            .keys()
            .filter(|name| !routed_expert(name))
            .count();
        progress(
            "Uploading resident GPU weights",
            "tensors",
            0,
            weight_count,
            0,
        );
        let mut weights = BTreeMap::new();
        let mut shapes = BTreeMap::new();
        let mut weight_bytes = 0usize;
        for (name, info) in &source.tensors {
            let tensor = source.tensor(name)?;
            ensure!(
                super::supports_quant(tensor.quant_type().id()),
                "resident Vulkan tensor {name} uses unsupported GGML type {}",
                tensor.quant_type().id()
            );
            ensure!(
                tensor.bytes().len() <= u32::MAX as usize,
                "tensor {name} exceeds the 32-bit packed-address bound"
            );
            let shape = Shape {
                width: tensor.width(),
                rows: if info.dims.len() == 3 {
                    info.dims[1] as usize
                } else {
                    tensor.rows()
                },
                experts: if info.dims.len() == 3 {
                    info.dims[2] as usize
                } else {
                    1
                },
                ty: tensor.quant_type().id(),
                row_bytes: tensor.quant_type().row_bytes(tensor.width())?,
            };
            if config.expert_count > 0 && routed_expert(name) {
                shapes.insert(name.clone(), shape);
                continue;
            }
            let uploaded = if info.dims.len() == 1 {
                let values = tensor.row(0)?;
                device.upload(bytes_of_f32(&values))?
            } else {
                device.upload(tensor.bytes())?
            };
            weight_bytes = weight_bytes
                .checked_add(uploaded.size as usize)
                .context("resident weight size overflow")?;
            shapes.insert(name.clone(), shape);
            weights.insert(name.clone(), uploaded);
            progress(
                "Uploading resident GPU weights",
                "tensors",
                weights.len(),
                weight_count,
                device.uploads.load(Ordering::Relaxed),
            );
        }
        let output = if source.tensors.contains_key("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        }
        .to_string();
        let rope_frequencies = if compact || config.rope_scaling.is_some() {
            Some(config.rope_frequencies()?)
        } else {
            None
        };
        // Short sparse routing passes can finish before the Windows AMD
        // driver wakes a sleeping worker. Bound the polling cost per fence.
        let routing_poll_budget = if cfg!(windows) && device.group_compute_barriers
            && device.properties.vendor_id == 0x1002
        {
            std::time::Duration::from_micros(750)
        } else {
            std::time::Duration::ZERO
        };
        let mut expert_stacks = Vec::new();
        if config.expert_count > 0 {
            for layer in 0..config.block_count {
                let stack = |projection: &str| -> Result<ExpertStack> {
                    let name = format!("blk.{layer}.ffn_{projection}_exps.weight");
                    let tensor = source.tensor(&name)?;
                    let shape = shapes[&name].clone();
                    let matrix_bytes = tensor.expert(0)?.bytes().len();
                    Ok(ExpertStack {
                        name,
                        key: tensor.cache_key(),
                        shape,
                        matrix_bytes,
                    })
                };
                expert_stacks.push([stack("gate")?, stack("up")?, stack("down")?]);
            }
        }
        let mut model = Self {
            rope_frequencies,
            kv_plan,
            kv_growths: AtomicU64::new(0),
            kv_migration_bytes: AtomicU64::new(0),
            kv_migration_submissions: AtomicU64::new(0),
            full_context_minimum_peak: AtomicU64::new(minimum_peak),
            full_context_ram_peak: AtomicU64::new(ram_peak),
            device,
            cache,
            banks: ExpertBanks::default(),
            bank_layer_steps: AtomicU64::new(0),
            source,
            cpu_experts: AtomicU64::new(0),
            gpu_experts: AtomicU64::new(0),
            packed_layers: AtomicU64::new(0),
            packed_bytes: AtomicU64::new(0),
            direct_layers: AtomicU64::new(0),
            direct_source_bytes: AtomicU64::new(0),
            sparse_profile: SparseProfile::new(),
            routing_poll_budget,
            long_routing_poll: std::env::var_os("NEXTORA_ADAPTIVE_ROUTING_POLL").is_none_or(|value| value != "0"),
            long_poll_hits: AtomicU64::new(0),
            long_poll_misses: AtomicU64::new(0),
            long_poll_skips: AtomicU64::new(0),
            routing_poll_hits: AtomicU64::new(0),
            routing_poll_misses: AtomicU64::new(0),
            routing_poll_ns: AtomicU64::new(0),
            reuse_packed_graphs: std::env::var_os("NEXTORA_REUSE_EXPERT_GRAPH")
                .is_none_or(|value| value != "0"),
            packed_graph_builds: AtomicU64::new(0),
            packed_graph_reuses: AtomicU64::new(0),
            config,
            weights,
            shapes,
            expert_stacks,
            owner: Arc::new(()),
            weight_bytes,
            output,
        };
        if model.config.expert_count > 0 && requested.layers() > 0 {
            model.install_expert_banks(requested, &options, progress)?;
        }
        if let Some(limit) = options.ram_expert_bank_budget_bytes.filter(|limit| *limit > 0) {
            ensure!(limit <= model.device.host_budget(), "expert RAM partition exceeds the Vulkan host budget");
            let unused = limit.checked_sub(model.banks.ram_bytes).context("RAM expert bank partition exceeded")?;
            model.device.return_bank_headroom(unused);
        }
        if compact || ram {
            // A service must not advertise Ready before validating the actual
            // fixed graph/scratch cost as well as the complete future KV cache.
            progress(
                "Validating full context memory",
                "tokens",
                0,
                context,
                model.device.uploads.load(Ordering::Relaxed),
            );
            let probe = model.new_sequence().map_err(|error| {
                anyhow::anyhow!("Vulkan context {context} memory validation failed: {error:#}")
            })?;
            drop(probe);
            progress(
                "Validating full context memory",
                "tokens",
                context,
                context,
                model.device.uploads.load(Ordering::Relaxed),
            );
        }
        Ok(model)
    }
    /// Capacity proof only: writes every allocated KV byte, without claiming
    /// that a synthetic zero history tests model quality at that length.
    pub fn probe_capacity(&self) -> Result<Value> {
        let mut sequence = self.new_sequence()?;
        self.ensure_capacity(&mut sequence, self.context())?;
        sequence.commands.begin()?;
        for buffer in sequence.keys.iter().chain(&sequence.values) {
            unsafe {
                self.device.raw.cmd_fill_buffer(
                    sequence.commands.raw,
                    buffer.raw,
                    0,
                    buffer.size,
                    0,
                );
            }
        }
        sequence.commands.transfer_to_compute();
        sequence.commands.submit()?;
        let report = json!({
            "capacity_proof":"full_kv_allocated_and_touched",
            "context_tokens":self.context(),"kv_precision":self.device.kv_precision.as_str(),
            "kv_placement":self.device.kv_placement.as_str(),
            "kv_payload_bytes":self.kv_plan.full_payload,
            "kv_buffers_on_system_ram":sequence.keys.iter().chain(&sequence.values).all(|buffer| buffer.is_system_ram()),
            "software_ram_simulation":self.device.info()["software"],
            "history_tokens_processed":0,"long_context_quality_verified":false,
            "memory":self.memory_stats(),
        });
        drop(sequence);
        Ok(report)
    }
    pub(crate) fn fit_memory_report(
        config: &Config,
        source: &Gguf,
        options: &DeviceOptions,
    ) -> Result<Value> {
        let row = options
            .kv_precision
            .row_bytes(config.head_count_kv * config.head_dim)?;
        let plan = KvMemoryPlan::new(config, row, options.kv_precision.is_compact())?;
        let dense = resident_weight_bytes(
            source
                .tensors
                .iter()
                .filter(|(name, _)| !routed_expert(name))
                .map(|(_, info)| info),
        )?;
        let fixed_minimum = dense
            .checked_add(plan.attention_scratch)
            .context("fit fixed-state overflow")?;
        let banks = if config.expert_count > 0 { ExpertBanks::requested(options)? } else { ExpertBanks::default() };
        Ok(json!({
            "estimate":"payload_lower_bound; load validates actual fixed graph and working buffers",
            "configured_context_tokens":config.context_length,
            "kv_precision":options.kv_precision.as_str(),"kv_placement":options.kv_placement.as_str(),
            "kv_payload_bytes":plan.full_payload,"kv_growth_overlap_bytes":plan.growth_overlap,
            "attention_scratch_bytes":plan.attention_scratch,"resident_dense_weight_bytes":dense,
            "requested_gpu_expert_bank_layers":banks.gpu, "requested_ram_expert_bank_layers":banks.ram,
            "gpu_minimum_peak_bytes":if options.kv_placement.is_gpu() { plan.minimum_peak(fixed_minimum)? } else { fixed_minimum },
            "ram_context_minimum_peak_bytes":if options.kv_placement == KvPlacement::Ram { plan.minimum_peak(0)? } else { 0 },
        }))
    }
    pub fn config(&self) -> &Config {
        &self.config
    }
    pub(super) fn expert_bank_usage(&self) -> (usize, u64) {
        (self.banks.layers(), self.banks.ram_bytes)
    }
    pub fn context(&self) -> usize {
        self.config.context_length
    }
    pub fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }
    pub fn adapter_info(&self) -> Value {
        self.device.info()
    }
    pub fn memory_stats(&self) -> Value {
        let mut stats = self.device.stats();
        stats["resident_weight_payload_bytes"] = json!(self.weight_bytes);
        stats["kv_precision"] = json!(self.device.kv_precision.as_str());
        stats["fused_head_norm_rope"] = json!(self.use_fused_head_transform());
        stats["kv_growths"] = json!(self.kv_growths.load(Ordering::Relaxed));
        stats["kv_migration_bytes"] = json!(self.kv_migration_bytes.load(Ordering::Relaxed));
        stats["kv_migration_submissions"] = json!(self.kv_migration_submissions.load(Ordering::Relaxed));
        stats["full_context_kv_payload_bytes"] = json!(self.kv_plan.full_payload);
        stats["full_context_attention_scratch_bytes"] = json!(self.kv_plan.attention_scratch);
        stats["full_context_kv_growth_overlap_bytes"] = json!(self.kv_plan.growth_overlap);
        stats["full_context_minimum_peak_bytes"] =
            json!(self.full_context_minimum_peak.load(Ordering::Relaxed));
        stats["full_context_peak_bytes"] =
            json!(self.full_context_minimum_peak.load(Ordering::Relaxed));
        stats["full_context_gpu_peak_bytes"] =
            json!(self.full_context_minimum_peak.load(Ordering::Relaxed));
        stats["full_context_ram_peak_bytes"] =
            json!(self.full_context_ram_peak.load(Ordering::Relaxed));
        stats["kv_placement"] = json!(self.device.kv_placement.as_str());
        stats["configured_context_tokens"] = json!(self.context());
        stats["attention_history"] = json!("all_initialized_tokens");
        if !self.routing_poll_budget.is_zero() {
            stats["routing_fence_poll"] = json!({
                "budget_us": self.routing_poll_budget.as_micros() as u64,
                "adaptive_long_decode": self.long_routing_poll,
                "long_completed": self.long_poll_hits.load(Ordering::Relaxed),
                "long_blocked_after_poll": self.long_poll_misses.load(Ordering::Relaxed),
                "long_backoff_waits": self.long_poll_skips.load(Ordering::Relaxed),
                "completed": self.routing_poll_hits.load(Ordering::Relaxed),
                "blocked_after_poll": self.routing_poll_misses.load(Ordering::Relaxed),
                "host_poll_ms": self.routing_poll_ns.load(Ordering::Relaxed) as f64 / 1e6,
            });
        }
        stats["rope_rotation"] = json!(if self.rope_frequencies.is_some() {
            "cpu_precomputed_scaled_tables"
        } else {
            "gpu_trigonometry"
        });
        stats["execution"] = json!(if self.cache.is_some() {
            "ordinary_gpu_state_with_bounded_expert_cache"
        } else {
            "resident_gpu_graph"
        });
        if let Some(cache) = &self.cache {
            stats["expert_cache"] = cache.stats();
        }
        stats["cpu_expert_fallbacks"] = json!(self.cpu_experts.load(Ordering::Relaxed));
        stats["gpu_expert_executions"] = json!(self.gpu_experts.load(Ordering::Relaxed));
        stats["selected_experts_omitted"] = json!(0);
        stats["expert_banks"] = json!({
            "gpu_layers": self.banks.gpu,
            "ram_layers": self.banks.ram,
            "gpu_bytes": self.banks.gpu_bytes,
            "ram_bytes": self.banks.ram_bytes,
            "device_routed_layer_steps": self.bank_layer_steps.load(Ordering::Relaxed),
        });
        stats["batched_expert_layers"] = json!(self.packed_layers.load(Ordering::Relaxed));
        stats["gpu_expert_pack_bytes"] = json!(self.packed_bytes.load(Ordering::Relaxed));
        stats["direct_expert_layers"] = json!(self.direct_layers.load(Ordering::Relaxed));
        stats["direct_expert_source_bytes"] =
            json!(self.direct_source_bytes.load(Ordering::Relaxed));
        stats["gpu_expert_pack_bytes_avoided"] =
            json!(self.direct_source_bytes.load(Ordering::Relaxed));
        stats["packed_graph_reuse_enabled"] = json!(self.reuse_packed_graphs);
        stats["packed_graph_builds"] = json!(self.packed_graph_builds.load(Ordering::Relaxed));
        stats["packed_graph_reuses"] = json!(self.packed_graph_reuses.load(Ordering::Relaxed));
        stats["fast_math"] = json!(self.device.fast_math);
        stats["activation_precision"] = json!(if self.device.fast_math { "Q8" } else { "F32" });
        if self.sparse_profile.enabled {
            stats["sparse_profile"] = json!({
                "timing": "host_wall_time; submit includes GPU fence wait; graph time includes CPU expert compute",
                "prefill": self.sparse_profile.prefill.stats(),
                "decode": self.sparse_profile.decode.stats(),
            });
        }
        stats["kv_allocation"] = json!("grows_with_initialized_context");
        stats["cpu_projection_fallbacks"] = json!(0);
        stats
    }
    fn weight(&self, name: &str) -> Result<&Arc<Buffer>> {
        self.weights
            .get(name)
            .with_context(|| format!("missing resident weight {name}"))
    }
    fn shape(&self, name: &str) -> Result<&Shape> {
        self.shapes
            .get(name)
            .with_context(|| format!("missing resident shape {name}"))
    }
    fn quantize(
        &self,
        commands: &mut Commands,
        graph: &mut Vec<GraphOp>,
        quant: &QuantScratch,
        input: &Arc<Buffer>,
        status: &Arc<Buffer>,
        offset: usize,
        count: usize,
    ) -> Result<()> {
        let reused = graph.last().is_some_and(|last| {
            last.operation.push.0[0] == 0
                && last.operation.push.0[15] & 32 != 0
                && last.operation.push.0[1] as usize == count
                && last.operation.push.0[11] as usize == offset
                && Arc::ptr_eq(&last.operation.buffers[1], input)
                && !Arc::ptr_eq(&last.operation.buffers[3], input)
                && Arc::ptr_eq(&last.operation.buffers[2], &quant.packed)
        });
        if reused {
            return Ok(());
        }
        ensure!(
            offset % 32 == 0 && count % 32 == 0,
            "Q8 activation span must be 32-aligned"
        );
        let mut push = Push::new(16).n(0, count)?;
        push.0[10] = u32::try_from(offset)?;
        push.0[11] = u32::try_from(offset / 4)?;
        push.0[13] = u32::try_from(offset / 32)?;
        let groups = commands.groups(count.div_ceil(32))?;
        append(
            commands,
            graph,
            push,
            bindings(
                status,
                status,
                input,
                &quant.packed,
                status,
                &quant.scales,
                status,
                status,
            ),
            groups,
            Dynamic::Fixed,
        )
    }

    fn matrix(
        &self,
        commands: &mut Commands,
        graph: &mut Vec<GraphOp>,
        name: &str,
        input: &Arc<Buffer>,
        output: &Arc<Buffer>,
        selection: &Arc<Buffer>,
        status: &Arc<Buffer>,
        dummy: &Arc<Buffer>,
        selected: bool,
        individual_inputs: bool,
        quant: Option<&QuantScratch>,
    ) -> Result<()> {
        let s = self.shape(name)?;
        let mut groups = commands.groups(s.rows)?;
        groups[2] = if selected {
            self.config.experts_per_token
        } else {
            1
        };
        let mut p = Push::new(0)
            .n(0, s.width)?
            .n(1, s.rows)?
            .n(2, s.ty as usize)?
            .n(3, s.row_bytes)?
            .n(4, s.experts)?
            .flags(u32::from(selected) | u32::from(individual_inputs) * 2);
        let quant = quant.filter(|_| matches!(s.ty, 12 | 14) && s.width % 256 == 0);
        if let Some(quant) = quant {
            let count = s.width.checked_mul(if individual_inputs { groups[2] } else { 1 })
                .context("expert activation span overflow")?;
            self.quantize(commands, graph, quant, input, status, 0, count)?;
            p.0[15] |= 32;
        }
        if selected && self.use_direct_experts() {
            // Pick the same array-layout shader as the sparse Direct graph.
            // With bit 512 clear, its binding zero addresses a single bank
            // and its shader reads the expert ID from the router.
            p.0[15] |= super::context::BANK_WEIGHT_ARRAY;
        }
        append(
            commands,
            graph,
            p,
            bindings(
                dummy,
                self.weight(name)?,
                input,
                quant.map(|q| &q.packed).unwrap_or(dummy),
                output,
                quant.map(|q| &q.scales).unwrap_or(dummy),
                selection,
                status,
            ),
            groups,
            Dynamic::Fixed,
        )
    }
    fn use_fused_head_transform(&self) -> bool {
        self.device.fused_head_norm_rope()
            && self.config.head_dim == 128
            && self.rope_frequencies.is_none()
    }

    pub fn new_sequence(&self) -> Result<GpuSequence> {
        let c = &self.config;
        let compact = self.device.kv_precision.is_compact();
        let ram = self.device.kv_placement == KvPlacement::Ram;
        let kv_capacity = if self.cache.is_some() || compact || ram {
            c.context_length.min(256)
        } else {
            c.context_length
        };
        let fused = self.use_fused_head_transform();
        let descriptor_bound = graph_descriptor_bound(
            c.block_count, self.banks.layers(), c.expert_count > 0, self.device.fast_math, fused,
        )?;
        let mut commands = Commands::new(Arc::clone(&self.device), descriptor_bound)?;
        let storage = |n: usize| {
            let bytes = float_bytes(n)?;
            if let Some(cache) = &self.cache {
                cache.make_room(
                    bytes
                        .checked_add(128 * 1024)
                        .context("sequence reserve overflow")?,
                )?;
            }
            self.device.storage(bytes)
        };
        let host = |bytes: usize| self.device.host(bytes);
        let dummy = storage(1)?;
        let status = storage(1)?;
        let residual = storage(c.embedding_length)?;
        let normalized = storage(c.embedding_length)?;
        let query = storage(c.head_count * c.head_dim)?;
        let key = storage(c.head_count_kv * c.head_dim)?;
        let value = storage(c.head_count_kv * c.head_dim)?;
        let attention = storage(c.head_count * c.head_dim)?;
        let projected = storage(c.embedding_length)?;
        let ffn = if c.expert_count == 0 {
            c.feed_forward_length
        } else {
            c.expert_feed_forward_length
        };
        let slots = c.experts_per_token.max(1);
        let gate = storage(
            ffn.checked_mul(slots)
                .context("selected expert scratch overflow")?,
        )?;
        let up = storage(ffn * slots)?;
        let expert_output = storage(
            c.embedding_length
                .checked_mul(slots)
                .context("expert output scratch overflow")?,
        )?;
        let router = storage(c.expert_count.max(1))?;
        let probabilities = storage(c.expert_count.max(1))?;
        let selection = storage(slots * 2)?;
        let max_chunks = c.context_length.div_ceil(1024);
        let scores = storage(
            if compact {
                c.head_count
                    .checked_mul(max_chunks)
                    .and_then(|n| n.checked_mul(c.head_dim.checked_add(2)?))
            } else {
                c.head_count.checked_mul(c.context_length)
            }
            .context("attention scratch overflow")?,
        )?;
        let logits = storage(c.vocab_size)?;
        let hidden = storage(c.embedding_length)?;
        let readback = host(float_bytes(
            c.vocab_size
                .checked_add(c.embedding_length)
                .and_then(|n| n.checked_add(1))
                .context("readback overflow")?,
        )?)?;
        let kv_width = c.head_count_kv * c.head_dim;
        let kv_bytes = self
            .kv_plan
            .row_bytes
            .checked_mul(kv_capacity)
            .context("KV capacity overflow")?;
        let mut keys = Vec::with_capacity(c.block_count);
        let mut values = Vec::with_capacity(c.block_count);
        for _ in 0..c.block_count {
            if ram {
                keys.push(self.device.host_storage(kv_bytes)?);
                values.push(self.device.host_storage(kv_bytes)?);
            } else {
                keys.push(storage(kv_bytes / 4)?);
                values.push(storage(kv_bytes / 4)?);
            }
        }
        if ram {
            ensure!(
                keys.iter()
                    .chain(&values)
                    .all(|buffer| buffer.is_system_ram()),
                "RAM context buffers must use system memory, not host-visible VRAM"
            );
        }
        let quant = if self.device.fast_math {
            let maximum = self
                .shapes
                .values()
                .map(|shape| shape.width)
                .max()
                .unwrap_or(1)
                .max(ffn * slots);
            let groups = maximum.div_ceil(32);
            Some(QuantScratch {
                packed: storage(groups * 8)?,
                scales: storage(groups)?,
            })
        } else {
            None
        };
        let rope = if self.rope_frequencies.is_some() {
            let elements = c
                .head_dim
                .checked_mul(32)
                .context("RoPE chunk table overflow")?;
            Some(RopeTables {
                device: storage(elements)?,
                upload: host(float_bytes(elements)?)?,
                values: vec![0.0; elements],
            })
        } else {
            None
        };
        let mut forward = Vec::new();
        let mut block_ends = Vec::with_capacity(c.block_count);
        let mut kv_operations = Vec::with_capacity(c.block_count);
        let mut project = Vec::new();
        let emb = self.shape("token_embd.weight")?;
        let groups = elements_groups(&commands, c.embedding_length)?;
        append(
            &mut commands,
            &mut forward,
            Push::new(9)
                .n(0, c.embedding_length)?
                .n(2, emb.ty as usize)?
                .n(3, emb.row_bytes)?,
            bindings(
                &dummy,
                self.weight("token_embd.weight")?,
                &dummy,
                &dummy,
                &residual,
                &dummy,
                &dummy,
                &status,
            ),
            groups,
            Dynamic::Embedding,
        )?;
        for layer in 0..c.block_count {
            let name = |s: &str| format!("blk.{layer}.{s}.weight");
            let norm_groups = commands.groups(1)?;
            append(
                &mut commands,
                &mut forward,
                Push::new(1)
                    .n(0, c.embedding_length)?
                    .n(1, 1)?
                    .f(0, c.rms_epsilon),
                bindings(
                    &dummy,
                    self.weight(&name("attn_norm"))?,
                    &residual,
                    &dummy,
                    &normalized,
                    &dummy,
                    &dummy,
                    &status,
                ),
                norm_groups,
                Dynamic::Fixed,
            )?;
            self.matrix(
                &mut commands,
                &mut forward,
                &name("attn_q"),
                &normalized,
                &query,
                &selection,
                &status,
                &dummy,
                false,
                false,
                quant.as_ref(),
            )?;
            self.matrix(
                &mut commands,
                &mut forward,
                &name("attn_k"),
                &normalized,
                &key,
                &selection,
                &status,
                &dummy,
                false,
                false,
                quant.as_ref(),
            )?;
            self.matrix(
                &mut commands,
                &mut forward,
                &name("attn_v"),
                &normalized,
                &value,
                &selection,
                &status,
                &dummy,
                false,
                false,
                quant.as_ref(),
            )?;
            let heads_to_rotate = [
                (&query, c.head_count, "attn_q_norm"),
                (&key, c.head_count_kv, "attn_k_norm"),
            ];
            // Q and K are independent until attention. Group their normalizations
            // together, then their rotations, when using the separate kernels.
            for (buffer, heads, norm_name) in heads_to_rotate {
                let groups = commands.groups(heads)?;
                let push = Push::new(if fused { HEAD_NORM_ROPE } else { 1 })
                    .n(0, c.head_dim)?
                    .n(1, heads)?
                    .f(0, c.rms_epsilon)
                    .f(1, c.rope_base);
                append(
                    &mut commands,
                    &mut forward,
                    push,
                    bindings(
                        &dummy,
                        self.weight(&name(norm_name))?,
                        buffer,
                        &dummy,
                        buffer,
                        &dummy,
                        &dummy,
                        &status,
                    ),
                    groups,
                    if fused { Dynamic::Rope } else { Dynamic::Fixed },
                )?;
            }
            if !fused {
                for (buffer, heads, _) in heads_to_rotate {
                    let groups = elements_groups(&commands, heads * (c.head_dim / 2))?;
                    append(
                        &mut commands,
                        &mut forward,
                        Push::new(2)
                            .n(0, c.head_dim)?
                            .n(1, heads)?
                            .f(0, c.rope_base)
                            .f(1, c.rope_attention_factor())
                            .flags(if rope.is_some() { 256 } else { 0 }),
                        bindings(
                            &dummy,
                            &dummy,
                            buffer,
                            rope.as_ref().map(|tables| &tables.device).unwrap_or(&dummy),
                            buffer,
                            &dummy,
                            &dummy,
                            &status,
                        ),
                        groups,
                        Dynamic::Rope,
                    )?;
                }
            }
            let groups = elements_groups(&commands, kv_width)?;
            let kv_begin = forward.len();
            append(
                &mut commands,
                &mut forward,
                Push::new(3)
                    .n(0, kv_width)?
                    .flags(if compact { 64 } else { 0 }),
                bindings(
                    &dummy,
                    &dummy,
                    &key,
                    &value,
                    &keys[layer],
                    &values[layer],
                    &dummy,
                    &status,
                ),
                groups,
                Dynamic::Store,
            )?;
            if compact {
                append(
                    &mut commands,
                    &mut forward,
                    Push::new(17)
                        .n(0, 1)?
                        .n(1, c.head_count)?
                        .n(2, c.head_count_kv)?
                        .n(3, c.head_dim)?
                        .n(4, max_chunks)?
                        .n(5, kv_width)?,
                    bindings(
                        &dummy,
                        &dummy,
                        &query,
                        &keys[layer],
                        &scores,
                        &values[layer],
                        &dummy,
                        &status,
                    ),
                    [1, c.head_count, 1],
                    Dynamic::CompactScores,
                )?;
                let groups = commands.groups(c.head_count)?;
                append(
                    &mut commands,
                    &mut forward,
                    Push::new(18)
                        .n(0, 1)?
                        .n(1, c.head_count)?
                        .n(3, c.head_dim)?
                        .n(4, max_chunks)?,
                    bindings(
                        &dummy, &dummy, &scores, &dummy, &attention, &dummy, &dummy, &status,
                    ),
                    groups,
                    Dynamic::CompactAttention,
                )?;
            } else {
                append(
                    &mut commands,
                    &mut forward,
                    Push::new(4)
                        .n(0, 1)?
                        .n(1, c.head_count)?
                        .n(2, c.head_count_kv)?
                        .n(3, c.head_dim)?
                        .n(4, c.context_length)?,
                    bindings(
                        &dummy,
                        &dummy,
                        &query,
                        &keys[layer],
                        &scores,
                        &dummy,
                        &dummy,
                        &status,
                    ),
                    [1, c.head_count, 1],
                    Dynamic::Scores,
                )?;
                let groups = commands.groups(c.head_count)?;
                append(
                    &mut commands,
                    &mut forward,
                    Push::new(5)
                        .n(0, 1)?
                        .n(1, c.head_count)?
                        .n(2, c.head_count_kv)?
                        .n(3, c.head_dim)?
                        .n(4, c.context_length)?,
                    bindings(
                        &dummy,
                        &dummy,
                        &scores,
                        &values[layer],
                        &attention,
                        &dummy,
                        &dummy,
                        &status,
                    ),
                    groups,
                    Dynamic::Attention,
                )?;
            }
            kv_operations.push(kv_begin..forward.len());
            self.matrix(
                &mut commands,
                &mut forward,
                &name("attn_output"),
                &attention,
                &projected,
                &selection,
                &status,
                &dummy,
                false,
                false,
                quant.as_ref(),
            )?;
            let groups = elements_groups(&commands, c.embedding_length)?;
            append(
                &mut commands,
                &mut forward,
                Push::new(7).n(0, c.embedding_length)?,
                bindings(
                    &dummy, &dummy, &residual, &projected, &residual, &dummy, &dummy, &status,
                ),
                groups,
                Dynamic::Fixed,
            )?;
            let groups = commands.groups(1)?;
            append(
                &mut commands,
                &mut forward,
                Push::new(1)
                    .n(0, c.embedding_length)?
                    .n(1, 1)?
                    .f(0, c.rms_epsilon),
                bindings(
                    &dummy,
                    self.weight(&name("ffn_norm"))?,
                    &residual,
                    &dummy,
                    &normalized,
                    &dummy,
                    &dummy,
                    &status,
                ),
                groups,
                Dynamic::Fixed,
            )?;
            if c.expert_count > 0 {
                self.matrix(
                    &mut commands,
                    &mut forward,
                    &name("ffn_gate_inp"),
                    &normalized,
                    &router,
                    &selection,
                    &status,
                    &dummy,
                    false,
                    false,
                    quant.as_ref(),
                )?;
                append(
                    &mut commands,
                    &mut forward,
                    Push::new(8)
                        .n(0, c.expert_count)?
                        .n(1, c.experts_per_token)?
                        .f(0, c.expert_weights_scale)
                        .flags(u32::from(c.normalize_expert_weights)),
                    bindings(
                        &dummy,
                        &dummy,
                        &router,
                        &dummy,
                        &probabilities,
                        &dummy,
                        &selection,
                        &status,
                    ),
                    [1, 1, 1],
                    Dynamic::Fixed,
                )?;
                if layer >= self.banks.layers() {
                    forward.last_mut().unwrap().dynamic = Dynamic::Experts;
                }
            }
            if c.expert_count == 0 || layer < self.banks.layers() {
                let banked = c.expert_count > 0;
                self.matrix(
                    &mut commands,
                    &mut forward,
                    &name(if banked { "ffn_gate_exps" } else { "ffn_gate" }),
                    &normalized,
                    &gate,
                    &selection,
                    &status,
                    &dummy,
                    banked,
                    false,
                    quant.as_ref(),
                )?;
                self.matrix(
                    &mut commands,
                    &mut forward,
                    &name(if banked { "ffn_up_exps" } else { "ffn_up" }),
                    &normalized,
                    &up,
                    &selection,
                    &status,
                    &dummy,
                    banked,
                    false,
                    quant.as_ref(),
                )?;
                let groups = elements_groups(&commands, ffn * slots)?;
                append(
                    &mut commands,
                    &mut forward,
                    Push::new(6).n(0, ffn * slots)?,
                    bindings(&dummy, &dummy, &gate, &up, &gate, &dummy, &dummy, &status),
                    groups,
                    Dynamic::Fixed,
                )?;
                self.matrix(
                    &mut commands,
                    &mut forward,
                    &name(if banked { "ffn_down_exps" } else { "ffn_down" }),
                    &gate,
                    if banked { &expert_output } else { &projected },
                    &selection,
                    &status,
                    &dummy,
                    banked,
                    banked,
                    quant.as_ref(),
                )?;
                if banked {
                    let groups = elements_groups(&commands, c.embedding_length)?;
                    append(&mut commands, &mut forward,
                        Push::new(10).n(0, c.embedding_length)?.n(1, slots)?,
                        bindings(&dummy, &dummy, &expert_output, &dummy, &projected, &dummy, &selection, &status),
                        groups, Dynamic::Fixed)?;
                }
            }
            let groups = elements_groups(&commands, c.embedding_length)?;
            append(
                &mut commands,
                &mut forward,
                Push::new(7).n(0, c.embedding_length)?,
                bindings(
                    &dummy, &dummy, &residual, &projected, &residual, &dummy, &dummy, &status,
                ),
                groups,
                Dynamic::Fixed,
            )?;
            block_ends.push(forward.len());
        }
        let groups = commands.groups(1)?;
        append(
            &mut commands,
            &mut project,
            Push::new(1)
                .n(0, c.embedding_length)?
                .n(1, 1)?
                .f(0, c.rms_epsilon),
            bindings(
                &dummy,
                self.weight("output_norm.weight")?,
                &residual,
                &dummy,
                &hidden,
                &dummy,
                &dummy,
                &status,
            ),
            groups,
            Dynamic::Fixed,
        )?;
        self.matrix(
            &mut commands,
            &mut project,
            &self.output,
            &hidden,
            &logits,
            &selection,
            &status,
            &dummy,
            false,
            false,
            quant.as_ref(),
        )?;
        let sparse = if self.cache.is_some() && self.banks.layers() < c.block_count {
            let packed_size = |suffix: &str| -> Result<usize> {
                let mut bytes = 0;
                for layer in self.banks.layers()..c.block_count {
                    let shape = self.shape(&format!("blk.{layer}.{suffix}.weight"))?;
                    bytes = bytes.max(
                        shape
                            .row_bytes
                            .checked_mul(shape.rows)
                            .and_then(|n| n.checked_mul(slots))
                            .context("packed expert scratch overflow")?,
                    );
                }
                Ok(bytes.div_ceil(4))
            };
            let packed_weights = if self.use_direct_experts() {
                None
            } else {
                Some([
                    storage(packed_size("ffn_gate_exps")?)?,
                    storage(packed_size("ffn_up_exps")?)?,
                    storage(packed_size("ffn_down_exps")?)?,
                ])
            };
            let routes: Vec<f32> = (0..slots).flat_map(|slot| [slot as f32, 1.0]).collect();
            self.cache
                .as_ref()
                .unwrap()
                .make_room(routes.len() * 4 + 128 * 1024)?;
            let packed_selection = self.device.upload(bytes_of_f32(&routes))?;
            Some(SparseSequence {
                packed_commands: Commands::new(
                    Arc::clone(&self.device),
                    c.block_count
                        .checked_mul(if self.device.fast_math { 7 } else { 5 })
                        .and_then(|n| n.checked_add(1))
                        .context("persistent expert descriptor overflow")?,
                )?,
                packed_graphs: (0..c.block_count).map(|_| None).collect(),
                dynamic_descriptors_used: false,
                route_poll: vec![RoutePoll::default(); c.block_count - self.banks.layers()],
                quant: quant.clone(),
                packed_weights,
                packed_selection,
                packed_leases: Vec::with_capacity(slots * 3),
                commands: Commands::new(
                    Arc::clone(&self.device),
                    slots
                        .checked_mul(if self.device.fast_math { 6 } else { 4 })
                        .and_then(|n| n.checked_add(1))
                        .context("expert descriptor overflow")?,
                )?,
                routes: forward
                    .iter()
                    .enumerate()
                    .filter_map(|(index, op)| {
                        matches!(op.dynamic, Dynamic::Experts).then_some(index)
                    })
                    .collect(),
                dummy,
                input: normalized,
                gate,
                up,
                output: expert_output,
                projected,
                selection,
                upload: host(float_bytes(slots * c.embedding_length)?)?,
                routing_readback: host(float_bytes(slots * 2 + c.embedding_length + 1)?)?,
                weight_staging: host(
                    (self.device.budget / 32).clamp(4096, 64 * 1024 * 1024) as usize
                )?,
                pending_upload: None,
                route_packet: vec![0.0; slots * 2 + 1],
                recent_cpu_fallback: vec![false; c.block_count],
                cpu_input: vec![0.0; c.embedding_length],
                cpu_gate: vec![0.0; ffn],
                cpu_up: vec![0.0; ffn],
                cpu_output: vec![0.0; slots * c.embedding_length],
                selected: Vec::with_capacity(slots),
            })
        } else {
            None
        };
        if compact || ram {
            let evictable = self
                .cache
                .as_ref()
                .map(|cache| cache.stats())
                .and_then(|stats| stats["cached_packed_weight_bytes"].as_u64())
                .unwrap_or(0);
            let initialized_payload = (kv_bytes as u64)
                .checked_mul((c.block_count * 2) as u64)
                .context("initial KV byte overflow")?;
            if ram {
                let gpu_fixed = self.device.reserved().saturating_sub(evictable);
                ensure!(
                    gpu_fixed <= self.device.budget,
                    "fixed GPU state exceeds GPU allocation budget"
                );
                self.full_context_minimum_peak
                    .fetch_max(gpu_fixed, Ordering::Relaxed);
                let ram_fixed = self
                    .device
                    .host_reserved()
                    .saturating_sub(initialized_payload);
                let peak =
                    self.kv_plan
                        .check_location(ram_fixed, self.device.host_budget(), "RAM")?;
                self.full_context_ram_peak
                    .fetch_max(peak, Ordering::Relaxed);
            } else {
                let fixed = self
                    .device
                    .reserved()
                    .saturating_sub(evictable)
                    .saturating_sub(initialized_payload);
                let peak = self.kv_plan.check(fixed, self.device.budget)?;
                self.full_context_minimum_peak
                    .fetch_max(peak, Ordering::Relaxed);
            }
        }
        let gpu_kv_growth = if ram { None } else {
            self.cache.as_ref().map(|cache| {
                cache.reserve_kv_growth(self.kv_plan.next_growth_bytes(kv_capacity, c.context_length))
            }).transpose()?
        };
        Ok(GpuSequence {
            commands,
            owner: Arc::clone(&self.owner),
            position: 0,
            poisoned: false,
            forward,
            block_ends,
            residual,
            sparse,
            kv_capacity,
            gpu_kv_growth,
            kv_operations,
            rope,
            project,
            logits,
            hidden,
            status,
            readback,
            verification_readback: None,
            keys,
            values,
            kv_width,
            vocabulary: c.vocab_size,
            embedding: c.embedding_length,
        })
    }
    pub fn step(&self, sequence: &mut GpuSequence, token: u32) -> Result<Step> {
        let mut step = Step::default();
        self.step_into(sequence, token, &mut step)?;
        Ok(step)
    }
    pub fn step_into(&self, sequence: &mut GpuSequence, token: u32, out: &mut Step) -> Result<()> {
        self.prefill_into(sequence, &[token], out)
    }
    pub(crate) fn shared_device(&self) -> Arc<Device> {
        Arc::clone(&self.device)
    }
    pub(crate) fn speculative_verification_mode(&self) -> Result<&'static str> {
        Ok(if self.cache.is_some() {
            "serial_target_reference"
        } else {
            "vulkan_recorded_token_block"
        })
    }

    /// Only the initialized causal KV prefix is visible to future tokens.
    /// Rejected suffix rows can remain allocated and will be overwritten.
    pub(crate) fn rewind_speculative(
        &self,
        sequence: &mut GpuSequence,
        position: usize,
    ) -> Result<()> {
        ensure!(Arc::ptr_eq(&self.owner, &sequence.owner), "GPU sequence belongs to a different model");
        ensure!(!sequence.poisoned, "GPU sequence failed during submission and must be recreated");
        ensure!(position <= sequence.position, "speculative rollback cannot advance the sequence");
        sequence.position = position;
        Ok(())
    }

    /// Every returned row is the target output after the corresponding token.
    /// Dense graphs record all rows into one submission. Routed MoE retains its
    /// exact existing serial execution, including every selected expert.
    pub(crate) fn verify_tokens(
        &self,
        sequence: &mut GpuSequence,
        tokens: &[u32],
        outputs: &mut Vec<Step>,
    ) -> Result<()> {
        let bytes = crate::speculative::check_block_size(
            tokens.len(), self.vocab_size(), self.config.embedding_length,
        )?;
        ensure!(Arc::ptr_eq(&self.owner, &sequence.owner), "GPU sequence belongs to a different model");
        ensure!(!sequence.poisoned, "GPU sequence failed during submission and must be recreated");
        let end = sequence.position.checked_add(tokens.len()).context("GPU context position overflow")?;
        ensure!(end <= self.context(), "GPU context capacity exceeded");
        ensure!(tokens.iter().all(|t| (*t as usize) < self.vocab_size()), "GPU input token is outside vocabulary");
        let start = sequence.position;
        if self.cache.is_none()
            && sequence.verification_readback.as_ref().is_none_or(|buffer| buffer.size < bytes as u64)
        {
            sequence.verification_readback = Some(self.device.host(bytes)?);
        }
        outputs.resize_with(tokens.len(), Step::default);
        let result = if self.cache.is_some() {
            tokens.iter().zip(outputs.iter_mut()).try_for_each(|(&token, output)| {
                self.step_into(sequence, token, output)
            })
        } else {
            self.ensure_capacity(sequence, end)
                .and_then(|()| self.execute_verification_block(sequence, tokens, outputs))
        };
        match result {
            Ok(()) => {
                sequence.position = end;
                Ok(())
            }
            Err(error) => {
                sequence.position = start;
                sequence.poisoned = true;
                outputs.clear();
                Err(error)
            }
        }
    }

    fn execute_verification_block(
        &self, s: &mut GpuSequence, tokens: &[u32], outputs: &mut [Step],
    ) -> Result<()> {
        let (host, row_bytes) = self.execute_recorded_block(s, tokens, &[], true)?;
        for (offset, output) in outputs.iter_mut().enumerate() {
            Self::read_verification_row(s, &host, offset * row_bytes, output)?;
        }
        Ok(())
    }

    fn prepare_target_tap_block(
        &self, s: &mut GpuSequence, tokens: &[u32], layers: &[usize], project_output: bool,
    ) -> Result<usize> {
        let bytes = target_tap_block_bytes(&self.config, tokens.len(), layers, project_output)?;
        ensure!(self.cache.is_none(), "DSpark target taps require a dense resident target");
        ensure!(Arc::ptr_eq(&self.owner, &s.owner), "GPU sequence belongs to a different model");
        ensure!(!s.poisoned, "GPU sequence failed during submission and must be recreated");
        let end = s.position.checked_add(tokens.len()).context("GPU context position overflow")?;
        ensure!(end <= self.context(), "GPU context capacity exceeded");
        ensure!(tokens.iter().all(|t| (*t as usize) < self.vocab_size()), "GPU input token is outside vocabulary");
        if s.verification_readback.as_ref().is_none_or(|buffer| buffer.size < bytes as u64) {
            s.verification_readback = Some(self.device.host(bytes)?);
        }
        Ok(end)
    }

    /// Prompt ingestion can capture residual taps without projecting the full
    /// vocabulary. On that path the caller's existing Step is left unchanged.
    pub(crate) fn step_with_taps(
        &self, s: &mut GpuSequence, token: u32, layers: &[usize], project_output: bool,
        output: &mut Step, taps: &mut Vec<f32>,
    ) -> Result<()> {
        let end = self.prepare_target_tap_block(s, &[token], layers, project_output)?;
        let start = s.position;
        let result = (|| -> Result<()> {
            self.ensure_capacity(s, end)?;
            let (host, _) = self.execute_recorded_block(s, &[token], layers, project_output)?;
            let tap_offset = if project_output {
                Self::read_verification_row(s, &host, 0, output)?;
                float_bytes(s.vocabulary + s.embedding)?
            } else {
                0
            };
            taps.resize(layers.len() * s.embedding, 0.0);
            host.read(tap_offset, bytes_of_f32_mut(taps))?;
            math::finite(taps, "target residual taps")
        })();
        match result {
            Ok(()) => { s.position = end; Ok(()) }
            Err(error) => {
                s.position = start;
                s.poisoned = true;
                taps.clear();
                Err(error)
            }
        }
    }

    /// Every row returns logits, final normalized hidden state and selected
    /// post-block residual taps in one bounded command submission.
    pub(crate) fn verify_tokens_with_taps(
        &self, s: &mut GpuSequence, tokens: &[u32], layers: &[usize],
        outputs: &mut Vec<TappedStep>,
    ) -> Result<()> {
        let end = self.prepare_target_tap_block(s, tokens, layers, true)?;
        let start = s.position;
        outputs.resize_with(tokens.len(), TappedStep::default);
        let result = (|| -> Result<()> {
            self.ensure_capacity(s, end)?;
            let (host, row_bytes) = self.execute_recorded_block(s, tokens, layers, true)?;
            let tap_offset = float_bytes(s.vocabulary + s.embedding)?;
            for (offset, row) in outputs.iter_mut().enumerate() {
                Self::read_verification_row(s, &host, offset * row_bytes, &mut row.output)?;
                row.taps.resize(layers.len() * s.embedding, 0.0);
                host.read(offset * row_bytes + tap_offset, bytes_of_f32_mut(&mut row.taps))?;
                math::finite(&row.taps, "target residual taps")?;
            }
            Ok(())
        })();
        match result {
            Ok(()) => { s.position = end; Ok(()) }
            Err(error) => {
                s.position = start;
                s.poisoned = true;
                outputs.clear();
                Err(error)
            }
        }
    }

    fn read_verification_row(
        s: &GpuSequence, host: &Buffer, byte_offset: usize, output: &mut Step,
    ) -> Result<()> {
        output.logits.resize(s.vocabulary, 0.0);
        output.hidden.resize(s.embedding, 0.0);
        host.read(byte_offset, bytes_of_f32_mut(&mut output.logits))?;
        host.read(byte_offset + float_bytes(s.vocabulary)?, bytes_of_f32_mut(&mut output.hidden))?;
        ensure!(output.logits.iter().chain(&output.hidden).all(|x| x.is_finite()),
            "independent Vulkan output is non-finite");
        Ok(())
    }

    /// Transfer reads of residual/logit scratch must finish before a later
    /// decoder block or token overwrites it. No host wait or queue submit.
    fn transfer_read_to_compute(commands: &Commands) {
        unsafe {
            commands.device.raw.cmd_pipeline_barrier(
                commands.raw,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                    .dst_access_mask(vk::AccessFlags::SHADER_WRITE)],
                &[], &[],
            );
        }
    }

    fn execute_recorded_block(
        &self, s: &mut GpuSequence, tokens: &[u32], layers: &[usize], project_output: bool,
    ) -> Result<(Arc<Buffer>, usize)> {
        let host = Arc::clone(s.verification_readback.as_ref().context("missing verification readback")?);
        let logits_bytes = if project_output { float_bytes(s.vocabulary)? } else { 0 };
        let hidden_bytes = if project_output { float_bytes(s.embedding)? } else { 0 };
        let tap_bytes = float_bytes(s.embedding)?;
        let row_bytes = logits_bytes.checked_add(hidden_bytes)
            .and_then(|n| n.checked_add(tap_bytes.checked_mul(layers.len())?))
            .context("verification row size overflow")?;
        let status_offset = row_bytes.checked_mul(tokens.len()).context("verification block size overflow")?;
        ensure!(status_offset.checked_add(4).is_some_and(|bytes| bytes as u64 <= host.size),
            "verification readback is smaller than the requested block");
        self.prepare_rope_tables(s, tokens.len())?;
        s.commands.begin()?;
        unsafe {
            self.device.raw.cmd_fill_buffer(s.commands.raw, s.status.raw, 0, 4, 0);
        }
        self.record_rope_upload(&s.commands, s, tokens.len());
        s.commands.transfer_to_compute();
        for (offset, &token) in tokens.iter().enumerate() {
            let position = s.position + offset;
            let mut next_tap = 0;
            for (index, op) in s.forward.iter().enumerate() {
                let mut push = op.operation.push.clone();
                let mut groups = op.operation.groups;
                match op.dynamic {
                    Dynamic::Fixed | Dynamic::Experts => {}
                    Dynamic::Embedding => push.0[2] = token,
                    Dynamic::Rope => {
                        push.0[3] = position as u32;
                        if push.0[15] & 256 != 0 {
                            push.0[10] = (offset * self.config.head_dim) as u32;
                        }
                    }
                    Dynamic::Store => push.0[2] = position as u32,
                    Dynamic::Scores => {
                        push.0[1] = (position + 1) as u32;
                        groups[0] = (position + 1) as u32;
                    }
                    Dynamic::Attention => push.0[1] = (position + 1) as u32,
                    Dynamic::CompactScores => {
                        push.0[1] = (position + 1) as u32;
                        groups[0] = (position + 1).div_ceil(1024) as u32;
                    }
                    Dynamic::CompactAttention => push.0[1] = (position + 1).div_ceil(1024) as u32,
                }
                s.commands.record(&op.operation, &push, groups);
                if layers.get(next_tap).is_some_and(|&layer| s.block_ends[layer] == index + 1) {
                    s.commands.compute_to_transfer();
                    unsafe {
                        self.device.raw.cmd_copy_buffer(
                            s.commands.raw, s.residual.raw, host.raw,
                            &[vk::BufferCopy {
                                src_offset: 0,
                                dst_offset: (offset * row_bytes + logits_bytes + hidden_bytes + next_tap * tap_bytes) as u64,
                                size: tap_bytes as u64,
                            }],
                        );
                    }
                    Self::transfer_read_to_compute(&s.commands);
                    next_tap += 1;
                }
            }
            debug_assert_eq!(next_tap, layers.len());
            if project_output {
                for op in &s.project {
                    s.commands.record(&op.operation, &op.operation.push, op.operation.groups);
                }
                s.commands.compute_to_transfer();
                unsafe {
                    self.device.raw.cmd_copy_buffer(
                        s.commands.raw, s.logits.raw, host.raw,
                        &[vk::BufferCopy {
                            src_offset: 0, dst_offset: (offset * row_bytes) as u64,
                            size: logits_bytes as u64,
                        }],
                    );
                    self.device.raw.cmd_copy_buffer(
                        s.commands.raw, s.hidden.raw, host.raw,
                        &[vk::BufferCopy {
                            src_offset: 0, dst_offset: (offset * row_bytes + logits_bytes) as u64,
                            size: hidden_bytes as u64,
                        }],
                    );
                }
                if offset + 1 < tokens.len() {
                    Self::transfer_read_to_compute(&s.commands);
                }
            }
        }
        s.commands.compute_to_transfer();
        unsafe {
            self.device.raw.cmd_copy_buffer(
                s.commands.raw, s.status.raw, host.raw,
                &[vk::BufferCopy { src_offset: 0, dst_offset: status_offset as u64, size: 4 }],
            );
        }
        s.commands.transfer_to_host();
        s.commands.submit()?;
        let mut status = [0u8; 4];
        host.read(status_offset, &mut status)?;
        ensure!(u32::from_ne_bytes(status) == 0,
            "independent Vulkan computation produced a non-finite intermediate");
        self.device.readbacks.fetch_add((status_offset + 4) as u64, Ordering::Relaxed);
        Ok((host, row_bytes))
    }
    pub fn prefill(&self, sequence: &mut GpuSequence, tokens: &[u32]) -> Result<Step> {
        let mut step = Step::default();
        self.prefill_into(sequence, tokens, &mut step)?;
        Ok(step)
    }
    pub fn prefill_into(
        &self,
        sequence: &mut GpuSequence,
        tokens: &[u32],
        out: &mut Step,
    ) -> Result<()> {
        self.prefill_chunk_into(sequence, tokens, 0, out)
    }

    pub(super) fn prefill_chunk_into(
        &self,
        sequence: &mut GpuSequence,
        tokens: &[u32],
        reserve_until: usize,
        out: &mut Step,
    ) -> Result<()> {
        ensure!(reserve_until <= self.context(), "GPU context capacity exceeded");
        ensure!(
            Arc::ptr_eq(&self.owner, &sequence.owner),
            "GPU sequence belongs to a different model"
        );
        ensure!(
            !sequence.poisoned,
            "GPU sequence failed during submission and must be recreated"
        );
        ensure!(!tokens.is_empty(), "prefill requires at least one token");
        ensure!(
            sequence
                .position
                .checked_add(tokens.len())
                .is_some_and(|end| end <= self.context()),
            "GPU context capacity exceeded"
        );
        ensure!(
            tokens.iter().all(|t| (*t as usize) < self.vocab_size()),
            "GPU input token is outside vocabulary"
        );
        // Bound each recorded command buffer while keeping intermediate token
        // activations and KV resident. A failed chunk poisons this sequence;
        // it cannot be mistaken for an unchanged reusable request state.
        let start = sequence.position;
        // Reserve for the known prompt before its first dispatch. A fresh
        // prompt then crosses capacity boundaries without copying KV history.
        if let Err(error) = self.ensure_capacity(sequence, reserve_until.max(start + tokens.len())) {
            sequence.poisoned = true;
            return Err(error);
        }
        if sequence.sparse.is_some() {
            let result = self.execute_sparse(sequence, tokens, out);
            if let Err(error) = result {
                sequence.position = start;
                sequence.poisoned = true;
                return Err(error);
            }
        } else {
            let bank_profile = (self.banks.layers() > 0 && self.sparse_profile.enabled)
                .then(|| self.sparse_profile.phase(tokens.len() == 1));
            for (chunk_index, chunk) in tokens.chunks(32).enumerate() {
                let last = (chunk_index + 1) * 32 >= tokens.len();
                let result = self.execute_chunk(sequence, chunk, last, out, bank_profile);
                if let Err(error) = result {
                    sequence.position = start;
                    sequence.poisoned = true;
                    return Err(error);
                }
                sequence.position += chunk.len();
            }
        }
        if self.banks.layers() > 0 {
            let layers = self.banks.layers() as u64 * tokens.len() as u64;
            self.bank_layer_steps.fetch_add(layers, Ordering::Relaxed);
            self.gpu_experts.fetch_add(layers * self.config.experts_per_token as u64, Ordering::Relaxed);
            if self.sparse_profile.enabled {
                self.sparse_profile.phase(tokens.len() == 1).layers.fetch_add(layers, Ordering::Relaxed);
            }
        }
        Ok(())
    }
    fn ensure_capacity(&self, s: &mut GpuSequence, required: usize) -> Result<()> {
        if required <= s.kv_capacity {
            return Ok(());
        }
        let capacity = self
            .kv_plan
            .capacity_for(s.kv_capacity, required, self.context());
        let bytes = self
            .kv_plan
            .row_bytes
            .checked_mul(capacity)
            .context("KV growth overflow")?;
        let prefix = self
            .kv_plan
            .row_bytes
            .checked_mul(s.position)
            .context("KV prefix overflow")?;
        let reserve = bytes
            .checked_add(64 * 1024)
            .context("KV allocation overflow")?;
        let gpu_kv = self.device.kv_placement.is_gpu();
        let allocate = || {
            if self.device.kv_placement == KvPlacement::Ram {
                self.device.host_storage(bytes)
            } else {
                self.device.storage(bytes)
            }
        };
        let mut first = 0;
        let total = s.keys.len() * 2;
        while first < total {
            let count = if prefix == 0 {
                1
            } else {
                KvMemoryPlan::migration_buffers(s.kv_capacity, capacity, total - first)
                    .min(self.device.available_allocation_slots().max(1))
            };
            let mut replacements = Vec::with_capacity(count);
            for _ in 0..count {
                if let Some(cache) = &self.cache
                    && (gpu_kv || self.device.available_allocation_slots() == 0)
                {
                    // RAM KV uses a separate byte budget but shares the
                    // adapter's VkDeviceMemory allocation count with weights.
                    cache.make_room(if gpu_kv { reserve } else { 0 })?;
                }
                replacements.push(allocate()?);
            }
            if prefix > 0 {
                s.commands.begin()?;
                s.commands.compute_to_transfer();
                let region = [vk::BufferCopy::default().size(prefix as u64)];
                for (index, new) in (first..).zip(&replacements) {
                    let old = if index % 2 == 0 {
                        &s.keys[index / 2]
                    } else {
                        &s.values[index / 2]
                    };
                    unsafe {
                        self.device
                            .raw
                            .cmd_copy_buffer(s.commands.raw, old.raw, new.raw, &region);
                    }
                }
                s.commands.transfer_to_compute();
                s.commands.submit()?;
                self.kv_migration_submissions
                    .fetch_add(1, Ordering::Relaxed);
                self.kv_migration_bytes
                    .fetch_add(prefix as u64 * count as u64, Ordering::Relaxed);
            }
            for (index, new) in (first..).zip(replacements) {
                let layer = index / 2;
                let old = if index % 2 == 0 {
                    &mut s.keys[layer]
                } else {
                    &mut s.values[layer]
                };
                for op in &mut s.forward[s.kv_operations[layer].clone()] {
                    let mut changed = false;
                    for binding in &mut op.operation.buffers {
                        if Arc::ptr_eq(binding, old) {
                            *binding = Arc::clone(&new);
                            changed = true;
                        }
                    }
                    if changed {
                        s.commands
                            .update_set(op.operation.set, &op.operation.buffers);
                    }
                }
                *old = new;
            }
            first += count;
        }
        s.kv_capacity = capacity;
        if let Some(lease) = &mut s.gpu_kv_growth {
            lease.update(self.kv_plan.next_growth_bytes(capacity, self.context()))?;
        }
        self.kv_growths.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn prepare_rope_tables(&self, s: &mut GpuSequence, rows: usize) -> Result<()> {
        let Some(tables) = &mut s.rope else {
            return Ok(());
        };
        ensure!(rows > 0 && rows <= 32, "RoPE upload exceeds chunk capacity");
        let frequencies = self
            .rope_frequencies
            .as_ref()
            .context("missing CPU RoPE frequencies")?;
        let width = self.config.head_dim;
        let half = width / 2;
        for (offset, row) in tables.values[..rows * width].chunks_mut(width).enumerate() {
            let (cosine, sine) = row.split_at_mut(half);
            math::rope_angles_scaled(
                s.position + offset,
                frequencies,
                self.config.rope_attention_factor(),
                cosine,
                sine,
            )?;
        }
        tables
            .upload
            .write(0, bytes_of_f32(&tables.values[..rows * width]))
    }

    /// Records the small table transfer before the existing transfer-to-compute
    /// barrier. It does not submit or add a synchronization point.
    fn record_rope_upload(&self, commands: &Commands, s: &GpuSequence, rows: usize) {
        if let Some(tables) = &s.rope {
            let bytes = rows * self.config.head_dim * 4;
            unsafe {
                self.device.raw.cmd_copy_buffer(
                    commands.raw,
                    tables.upload.raw,
                    tables.device.raw,
                    &[vk::BufferCopy {
                        src_offset: 0,
                        dst_offset: 0,
                        size: bytes as u64,
                    }],
                );
            }
            self.device
                .uploads
                .fetch_add(bytes as u64, Ordering::Relaxed);
        }
    }

    fn record_range(commands: &Commands, graph: &[GraphOp], token: u32, position: usize) {
        Self::record_range_with_rope(commands, graph, token, position, 0);
    }

    fn record_range_with_rope(
        commands: &Commands, graph: &[GraphOp], token: u32, position: usize, rope_offset: usize,
    ) {
        for (index, op) in graph.iter().enumerate() {
            let mut push = op.operation.push.clone();
            let mut groups = op.operation.groups;
            match op.dynamic {
                Dynamic::Fixed | Dynamic::Experts => {}
                Dynamic::Embedding => push.0[2] = token,
                Dynamic::Rope => {
                    push.0[3] = position as u32;
                    push.0[10] = rope_offset as u32;
                }
                Dynamic::Store => push.0[2] = position as u32,
                Dynamic::Scores => {
                    push.0[1] = (position + 1) as u32;
                    groups[0] = (position + 1) as u32;
                }
                Dynamic::Attention => push.0[1] = (position + 1) as u32,
                Dynamic::CompactScores => {
                    push.0[1] = (position + 1) as u32;
                    groups[0] = (position + 1).div_ceil(1024) as u32;
                }
                Dynamic::CompactAttention => push.0[1] = (position + 1).div_ceil(1024) as u32,
            }
            // A slice may end in the middle of a group (for example a
            // diagnostic readback). Always close the group at that boundary.
            let barrier_after = !graph.get(index + 1).is_some_and(|next| next.continues_barrier_group);
            commands.record_dispatch(&op.operation, &push, groups, barrier_after);
        }
    }

    fn copy_routing(
        &self,
        commands: &Commands,
        s: &GpuSequence,
        sparse: &SparseSequence,
        layer: usize,
    ) {
        commands.compute_to_transfer();
        let packet_bytes = sparse.route_packet.len() * 4;
        let routes = packet_bytes - 4;
        let copy = |src: &Buffer, offset: usize, bytes: usize| unsafe {
            self.device.raw.cmd_copy_buffer(
                commands.raw,
                src.raw,
                sparse.routing_readback.raw,
                &[vk::BufferCopy::default()
                    .dst_offset(offset as u64)
                    .size(bytes as u64)],
            );
        };
        copy(&sparse.selection, 0, routes);
        copy(&s.status, routes, 4);
        if sparse.recent_cpu_fallback[layer] {
            // Under sustained memory pressure overlap the CPU expert's input
            // transfer with the routing readback that is already required.
            let bytes = sparse.cpu_input.len() * 4;
            copy(&sparse.input, packet_bytes, bytes);
            self.device
                .readbacks
                .fetch_add(bytes as u64, Ordering::Relaxed);
        }
        commands.transfer_to_host();
    }

    fn read_routing(&self, sparse: &mut SparseSequence) -> Result<()> {
        sparse
            .routing_readback
            .read(0, bytes_of_f32_mut(&mut sparse.route_packet))?;
        let (status, routes) = sparse
            .route_packet
            .split_last()
            .context("missing GPU routing status")?;
        ensure!(
            status.to_bits() == 0,
            "ordinary GPU routing produced a non-finite intermediate"
        );
        sparse.selected.clear();
        for pair in routes.chunks_exact(2) {
            let id = pair[0];
            ensure!(
                id.is_finite()
                    && id >= 0.0
                    && id.fract() == 0.0
                    && id < self.config.expert_count as f32
                    && pair[1].is_finite()
                    && pair[1] >= 0.0,
                "invalid ordinary GPU expert routing"
            );
            let id = id as usize;
            ensure!(
                !sparse.selected.contains(&id),
                "ordinary GPU router selected an expert twice"
            );
            sparse.selected.push(id);
        }
        self.device
            .readbacks
            .fetch_add((sparse.route_packet.len() * 4) as u64, Ordering::Relaxed);
        Ok(())
    }

    fn read_expert_input(
        &self,
        commands: &mut Commands,
        sparse: &mut SparseSequence,
        staged: bool,
    ) -> Result<()> {
        let offset = sparse.route_packet.len() * 4;
        if !staged {
            // Routing and the previous forward submission have completed.
            // The expert upload may already be recording on sparse.commands;
            // use the sequence's independent command buffer for this transfer.
            let bytes = sparse.cpu_input.len() * 4;
            commands.begin()?;
            commands.compute_to_transfer();
            unsafe {
                self.device.raw.cmd_copy_buffer(
                    commands.raw,
                    sparse.input.raw,
                    sparse.routing_readback.raw,
                    &[vk::BufferCopy::default()
                        .dst_offset(offset as u64)
                        .size(bytes as u64)],
                );
            }
            commands.transfer_to_host();
            commands.submit()?;
            self.device
                .readbacks
                .fetch_add(bytes as u64, Ordering::Relaxed);
        }
        sparse
            .routing_readback
            .read(offset, bytes_of_f32_mut(&mut sparse.cpu_input))?;
        ensure!(
            sparse.cpu_input.iter().all(|x| x.is_finite()),
            "ordinary GPU expert input is non-finite"
        );
        Ok(())
    }

    fn expert_matrix(
        &self,
        sparse: &mut SparseSequence,
        graph: &mut Vec<GraphOp>,
        view: Tensor<'_>,
        weight: Arc<Buffer>,
        input: Arc<Buffer>,
        output: Arc<Buffer>,
        status: &Arc<Buffer>,
        input_offset: usize,
        output_offset: usize,
    ) -> Result<()> {
        let mut push = Push::new(0)
            .n(0, view.width())?
            .n(1, view.rows())?
            .n(2, view.quant_type().id() as usize)?
            .n(3, view.quant_type().row_bytes(view.width())?)?
            .n(4, 1)?;
        push.0[11] = u32::try_from(input_offset)?;
        push.0[12] = u32::try_from(output_offset)?;
        let quant = sparse.quant.as_ref().filter(|_| {
            matches!(view.quant_type().id(), 12 | 14)
                && view.width() % 256 == 0
                && input_offset % 32 == 0
        });
        if let Some(quant) = quant {
            self.quantize(
                &mut sparse.commands,
                graph,
                quant,
                &input,
                status,
                input_offset,
                view.width(),
            )?;
            push.0[15] |= 32;
        }
        let groups = sparse.commands.groups(view.rows())?;
        append(
            &mut sparse.commands,
            graph,
            push,
            bindings(
                &sparse.dummy,
                &weight,
                &input,
                quant.map(|q| &q.packed).unwrap_or(&sparse.dummy),
                &output,
                quant.map(|q| &q.scales).unwrap_or(&sparse.dummy),
                &sparse.dummy,
                status,
            ),
            groups,
            Dynamic::Fixed,
        )
    }

    fn experts(
        &self,
        s: &mut GpuSequence,
        sparse: &mut SparseSequence,
        layer: usize,
        admit: bool,
    ) -> Result<Arc<[GraphOp]>> {
        let cache = self.cache.as_ref().unwrap();
        let profile = self.sparse_profile.phase(admit);
        let started = self.sparse_profile.start();
        let stacks = &self.expert_stacks[layer];
        let slots = self.config.experts_per_token;
        let n = self.config.embedding_length;
        let ff = self.config.expert_feed_forward_length;
        let keys = sparse.selected.iter().flat_map(|&expert| {
            stacks.iter().map(move |stack| stack.key.expert_range(expert, stack.matrix_bytes))
        });
        // The previous fence released its buffers. Reuse their vector and
        // keep the current selections alive until this submission completes.
        let mut weights = std::mem::take(&mut sparse.packed_leases);
        cache.lease_weights(keys, admit, &mut weights)?;
        let mut leases = Vec::new();
        let mut missing = Vec::new();
        for (index, weight) in weights.iter().enumerate() {
            if weight.is_none() {
                let expert = sparse.selected[index / 3];
                let name = &stacks[index % 3].name;
                leases.push(if admit {
                    self.source.expert_cached(name, expert)?
                } else {
                    self.source.expert_cached_for_prefill(name, expert)?
                });
                missing.push(index);
            }
        }
        let views: Vec<_> = leases.iter().map(|lease| lease.tensor()).collect();
        SparseProfile::finish(started, &profile.lookup_ns);
        let started = self.sparse_profile.start();
        if sparse.dynamic_descriptors_used {
            sparse.commands.reset_descriptors()?;
            sparse.dynamic_descriptors_used = false;
        }
        sparse.commands.begin()?;
        if !missing.is_empty() {
            let prepared = cache.prepare_batch_recorded(
                &views,
                admit,
                &sparse.commands,
                &sparse.weight_staging,
            )?;
            for (&index, buffer) in missing.iter().zip(&prepared.weights) {
                weights[index] = buffer.clone();
            }
            sparse.pending_upload = Some(prepared);
        }
        SparseProfile::finish(started, &profile.prepare_ns);
        let started = self.sparse_profile.start();
        let needs_cpu = weights.iter().any(Option::is_none);
        let staged_input = std::mem::replace(&mut sparse.recent_cpu_fallback[layer], needs_cpu);
        if needs_cpu {
            self.read_expert_input(&mut s.commands, sparse, staged_input)?;
        }
        if !needs_cpu && stacks.iter().all(|stack| stack.matrix_bytes % 4 == 0) {
            let result = self.packed_experts(s, sparse, layer, stacks, &weights);
            sparse.packed_leases = weights;
            SparseProfile::finish(started, &profile.graph_ns);
            return result;
        }
        sparse.dynamic_descriptors_used = true;
        let mut graph = Vec::with_capacity(slots * 4 + 1);
        let mut cpu_slots = Vec::new();
        let staged = |index| missing.binary_search(&index).ok().map(|i| views[i]);
        for slot in 0..slots {
            let expert = sparse.selected[slot];
            let triplet = (
                weights[slot * 3].take(),
                weights[slot * 3 + 1].take(),
                weights[slot * 3 + 2].take(),
            );
            if let (Some(g), Some(u), Some(d)) = triplet {
                let gv = self.source.tensor(&stacks[0].name)?.expert(expert)?;
                let uv = self.source.tensor(&stacks[1].name)?.expert(expert)?;
                let dv = self.source.tensor(&stacks[2].name)?.expert(expert)?;
                self.expert_matrix(
                    sparse,
                    &mut graph,
                    gv,
                    g,
                    Arc::clone(&sparse.input),
                    Arc::clone(&sparse.gate),
                    &s.status,
                    0,
                    slot * ff,
                )?;
                self.expert_matrix(
                    sparse,
                    &mut graph,
                    uv,
                    u,
                    Arc::clone(&sparse.input),
                    Arc::clone(&sparse.up),
                    &s.status,
                    0,
                    slot * ff,
                )?;
                let mut push = Push::new(6).n(0, ff)?;
                push.0[10] = u32::try_from(slot * ff)?;
                push.0[11] = u32::try_from(slot * ff)?;
                push.0[12] = u32::try_from(slot * ff)?;
                let groups = elements_groups(&sparse.commands, ff)?;
                append(
                    &mut sparse.commands,
                    &mut graph,
                    push,
                    bindings(
                        &sparse.dummy,
                        &sparse.dummy,
                        &sparse.gate,
                        &sparse.up,
                        &sparse.gate,
                        &sparse.dummy,
                        &sparse.dummy,
                        &s.status,
                    ),
                    groups,
                    Dynamic::Fixed,
                )?;
                self.expert_matrix(
                    sparse,
                    &mut graph,
                    dv,
                    d,
                    Arc::clone(&sparse.gate),
                    Arc::clone(&sparse.output),
                    &s.status,
                    slot * ff,
                    slot * n,
                )?;
                self.gpu_experts.fetch_add(1, Ordering::Relaxed);
            } else {
                let cpu_started = self.sparse_profile.start();
                // Every routed expert is evaluated even when the device cap
                // cannot admit a complete packed triplet.
                for (matrix, output) in [
                    (0, &mut sparse.cpu_gate),
                    (1, &mut sparse.cpu_up),
                ] {
                    let name = &stacks[matrix].name;
                    if let Some(view) = staged(slot * 3 + matrix) {
                        view.matvec_into(&sparse.cpu_input, output)?;
                    } else {
                        let lease = if admit {
                            self.source.expert_cached(name, expert)?
                        } else {
                            self.source.expert_cached_for_prefill(name, expert)?
                        };
                        lease.tensor().matvec_into(&sparse.cpu_input, output)?;
                    }
                }
                math::swiglu(&mut sparse.cpu_gate, &sparse.cpu_up)?;
                let output = &mut sparse.cpu_output[slot * n..(slot + 1) * n];
                if let Some(view) = staged(slot * 3 + 2) {
                    view.matvec_into(&sparse.cpu_gate, output)?;
                } else {
                    let lease = if admit {
                        self.source.expert_cached(&stacks[2].name, expert)?
                    } else {
                        self.source.expert_cached_for_prefill(&stacks[2].name, expert)?
                    };
                    lease.tensor().matvec_into(&sparse.cpu_gate, output)?;
                }
                self.cpu_experts.fetch_add(1, Ordering::Relaxed);
                if self.sparse_profile.enabled {
                    profile.cpu_experts.fetch_add(1, Ordering::Relaxed);
                }
                SparseProfile::finish(cpu_started, &profile.cpu_expert_ns);
                cpu_slots.push(slot);
            }
        }
        let groups = elements_groups(&sparse.commands, n)?;
        append(
            &mut sparse.commands,
            &mut graph,
            Push::new(10).n(0, n)?.n(1, slots)?,
            bindings(
                &sparse.dummy,
                &sparse.dummy,
                &sparse.output,
                &sparse.dummy,
                &sparse.projected,
                &sparse.dummy,
                &sparse.selection,
                &s.status,
            ),
            groups,
            Dynamic::Fixed,
        )?;
        if !cpu_slots.is_empty() {
            sparse.upload.write(0, bytes_of_f32(&sparse.cpu_output))?;
            for slot in cpu_slots {
                unsafe {
                    self.device.raw.cmd_copy_buffer(
                        sparse.commands.raw,
                        sparse.upload.raw,
                        sparse.output.raw,
                        &[vk::BufferCopy {
                            src_offset: (slot * n * 4) as u64,
                            dst_offset: (slot * n * 4) as u64,
                            size: (n * 4) as u64,
                        }],
                    );
                }
                self.device
                    .uploads
                    .fetch_add((n * 4) as u64, Ordering::Relaxed);
            }
            sparse.commands.transfer_to_compute();
        }
        sparse.packed_leases = weights;
        SparseProfile::finish(started, &profile.graph_ns);
        Ok(graph.into())
    }

    fn use_direct_experts(&self) -> bool {
        let direct = self.device.direct_experts && self.config.experts_per_token <= 8;
        // Ignored hardware tests can force the packed-address control for
        // comparisons using the same descriptor-array pipeline.
        #[cfg(test)]
        let direct = direct
            && self.device.diagnostic_pipeline_mode != super::context::DiagnosticPipelineMode::AllArrayPacked
            && std::env::var("NEXTORA_DIRECT_PACKED_CONTROL").as_deref() != Ok("1");
        direct
    }

    fn packed_experts(
        &self,
        s: &GpuSequence,
        sparse: &mut SparseSequence,
        layer: usize,
        stacks: &[ExpertStack; 3],
        weights: &[Option<Arc<Buffer>>],
    ) -> Result<Arc<[GraphOp]>> {
        let slots = self.config.experts_per_token;
        let ff = self.config.expert_feed_forward_length;
        let n = self.config.embedding_length;
        let direct = sparse.packed_weights.is_none();
        if let Some(packed_weights) = &sparse.packed_weights {
            // New cache entries were copied earlier in this command buffer. Make
            // those writes available as transfer sources for the contiguous packs.
            unsafe {
                self.device.raw.cmd_pipeline_barrier(
                    sparse.commands.raw,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ)],
                    &[],
                    &[],
                );
                for (matrix, stack) in stacks.iter().enumerate() {
                    let bytes = stack.matrix_bytes;
                    for slot in 0..slots {
                        self.device.raw.cmd_copy_buffer(
                            sparse.commands.raw,
                            weights[slot * 3 + matrix].as_ref().unwrap().raw,
                            packed_weights[matrix].raw,
                            &[vk::BufferCopy {
                                src_offset: 0,
                                dst_offset: (slot * bytes) as u64,
                                size: bytes as u64,
                            }],
                        );
                    }
                    self.packed_bytes
                        .fetch_add((bytes * slots) as u64, Ordering::Relaxed);
                }
            }
            sparse.commands.transfer_to_compute();
        } else {
            let bytes: usize = stacks.iter().map(|stack| stack.matrix_bytes * slots).sum();
            self.direct_layers.fetch_add(1, Ordering::Relaxed);
            self.direct_source_bytes
                .fetch_add(bytes as u64, Ordering::Relaxed);
        }
        self.gpu_experts.fetch_add(slots as u64, Ordering::Relaxed);
        self.packed_layers.fetch_add(1, Ordering::Relaxed);
        if self.reuse_packed_graphs {
            if let Some(graph) = &sparse.packed_graphs[layer] {
                self.packed_graph_reuses.fetch_add(1, Ordering::Relaxed);
                if direct {
                    Self::update_expert_arrays(&sparse.commands, graph, weights, slots)?;
                }
                return Ok(Arc::clone(graph));
            }
        } else {
            sparse.dynamic_descriptors_used = true;
        }
        let commands = if self.reuse_packed_graphs {
            &mut sparse.packed_commands
        } else {
            &mut sparse.commands
        };
        let mut graph = Vec::with_capacity(if self.device.fast_math { 7 } else { 5 });
        for matrix in 0..2 {
            let shape = &stacks[matrix].shape;
            let mut groups = commands.groups(shape.rows)?;
            groups[2] = slots;
            let quant = sparse
                .quant
                .as_ref()
                .filter(|_| matches!(shape.ty, 12 | 14) && shape.width % 256 == 0);
            if let Some(quant) = quant {
                self.quantize(
                    commands,
                    &mut graph,
                    quant,
                    &sparse.input,
                    &s.status,
                    0,
                    shape.width,
                )?;
            }
            append(
                commands,
                &mut graph,
                Push::new(0)
                    .n(0, shape.width)?
                    .n(1, shape.rows)?
                    .n(2, shape.ty as usize)?
                    .n(3, shape.row_bytes)?
                    .n(4, slots)?
                    .flags(1 | if quant.is_some() { 32 } else { 0 } | if direct { 512 } else { 0 }),
                bindings(
                    &sparse.dummy,
                    sparse.packed_weights.as_ref().map_or(&sparse.dummy, |w| &w[matrix]),
                    &sparse.input,
                    quant.map(|q| &q.packed).unwrap_or(&sparse.dummy),
                    if matrix == 0 {
                        &sparse.gate
                    } else {
                        &sparse.up
                    },
                    quant.map(|q| &q.scales).unwrap_or(&sparse.dummy),
                    &sparse.packed_selection,
                    &s.status,
                ),
                groups,
                Dynamic::Fixed,
            )?;
        }
        let groups = elements_groups(commands, ff * slots)?;
        append(
            commands,
            &mut graph,
            Push::new(6).n(0, ff * slots)?,
            bindings(
                &sparse.dummy,
                &sparse.dummy,
                &sparse.gate,
                &sparse.up,
                &sparse.gate,
                &sparse.dummy,
                &sparse.dummy,
                &s.status,
            ),
            groups,
            Dynamic::Fixed,
        )?;
        let shape = &stacks[2].shape;
        let quant = sparse
            .quant
            .as_ref()
            .filter(|_| matches!(shape.ty, 12 | 14) && shape.width % 256 == 0);
        if let Some(quant) = quant {
            self.quantize(
                commands,
                &mut graph,
                quant,
                &sparse.gate,
                &s.status,
                0,
                ff * slots,
            )?;
        }

        let mut groups = commands.groups(shape.rows)?;
        groups[2] = slots;
        append(
            commands,
            &mut graph,
            Push::new(0)
                .n(0, shape.width)?
                .n(1, shape.rows)?
                .n(2, shape.ty as usize)?
                .n(3, shape.row_bytes)?
                .n(4, slots)?
                .flags(3 | if quant.is_some() { 32 } else { 0 } | if direct { 512 } else { 0 }),
            bindings(
                &sparse.dummy,
                sparse.packed_weights.as_ref().map_or(&sparse.dummy, |w| &w[2]),
                &sparse.gate,
                quant.map(|q| &q.packed).unwrap_or(&sparse.dummy),
                &sparse.output,
                quant.map(|q| &q.scales).unwrap_or(&sparse.dummy),
                &sparse.packed_selection,
                &s.status,
            ),
            groups,
            Dynamic::Fixed,
        )?;
        let groups = elements_groups(commands, n)?;
        append(
            commands,
            &mut graph,
            Push::new(10).n(0, n)?.n(1, slots)?,
            bindings(
                &sparse.dummy,
                &sparse.dummy,
                &sparse.output,
                &sparse.dummy,
                &sparse.projected,
                &sparse.dummy,
                &sparse.selection,
                &s.status,
            ),
            groups,
            Dynamic::Fixed,
        )?;
        self.packed_graph_builds.fetch_add(1, Ordering::Relaxed);
        let graph: Arc<[GraphOp]> = graph.into();
        if direct {
            Self::update_expert_arrays(&sparse.commands, &graph, weights, slots)?;
        }
        if self.reuse_packed_graphs {
            sparse.packed_graphs[layer] = Some(Arc::clone(&graph));
        }
        Ok(graph)
    }

    fn update_expert_arrays(
        commands: &Commands,
        graph: &[GraphOp],
        weights: &[Option<Arc<Buffer>>],
        slots: usize,
    ) -> Result<()> {
        let mut matrices = graph
            .iter()
            .filter(|op| op.operation.push.0[0] == 0)
            .map(|op| op.operation.set);
        let sets = [
            matrices.next().context("missing direct gate projection")?,
            matrices.next().context("missing direct up projection")?,
            matrices.next().context("missing direct down projection")?,
        ];
        ensure!(
            matrices.next().is_none(),
            "unexpected extra direct expert projection"
        );
        commands.update_weight_arrays(sets, slots, |matrix, slot| {
            weights[slot * 3 + matrix]
                .as_deref()
                .expect("all direct weights were admitted")
        })
    }

    fn copy_output(&self, commands: &Commands, s: &GpuSequence, last: bool) {
        commands.compute_to_transfer();
        let logits = s.vocabulary * 4;
        let hidden = s.embedding * 4;
        unsafe {
            if last {
                self.device.raw.cmd_copy_buffer(
                    commands.raw,
                    s.logits.raw,
                    s.readback.raw,
                    &[vk::BufferCopy {
                        src_offset: 0,
                        dst_offset: 0,
                        size: logits as u64,
                    }],
                );
                self.device.raw.cmd_copy_buffer(
                    commands.raw,
                    s.hidden.raw,
                    s.readback.raw,
                    &[vk::BufferCopy {
                        src_offset: 0,
                        dst_offset: logits as u64,
                        size: hidden as u64,
                    }],
                );
            }
            self.device.raw.cmd_copy_buffer(
                commands.raw,
                s.status.raw,
                s.readback.raw,
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: (logits + hidden) as u64,
                    size: 4,
                }],
            );
        }
        commands.transfer_to_host();
    }

    fn submit_sparse_layer(
        &self, commands: &mut Commands, decode: bool, position: usize, route: Option<&mut RoutePoll>,
    ) -> Result<()> {
        let Some(route) = route.filter(|_| decode && !self.routing_poll_budget.is_zero()) else {
            return commands.submit();
        };
        let adaptive = position >= 2048;
        if adaptive && !self.long_routing_poll {
            return commands.submit();
        }
        if adaptive && !route.should_sample() {
            self.long_poll_skips.fetch_add(1, Ordering::Relaxed);
            return commands.submit();
        }
        let (signaled, elapsed) = commands.submit_routing(self.routing_poll_budget)?;
        if adaptive {
            route.observe(signaled);
            let counter = if signaled { &self.long_poll_hits } else { &self.long_poll_misses };
            counter.fetch_add(1, Ordering::Relaxed);
        }
        let counter = if signaled { &self.routing_poll_hits } else { &self.routing_poll_misses };
        counter.fetch_add(1, Ordering::Relaxed);
        self.routing_poll_ns.fetch_add(elapsed.as_nanos() as u64, Ordering::Relaxed);
        Ok(())
    }

    fn execute_sparse(&self, s: &mut GpuSequence, tokens: &[u32], out: &mut Step) -> Result<()> {
        let mut sparse = s
            .sparse
            .take()
            .context("ordinary sparse sequence missing")?;
        let profile = self.sparse_profile.phase(tokens.len() == 1);
        let result = (|| -> Result<()> {
            for (index, &token) in tokens.iter().enumerate() {
                let token_started = self.sparse_profile.start();
                let mut stage_started = self.sparse_profile.start();
                self.prepare_rope_tables(s, 1)?;
                let final_token = index + 1 == tokens.len();
                let first = *sparse
                    .routes
                    .first()
                    .context("ordinary sparse routing stage missing")?;
                s.commands.begin()?;
                unsafe {
                    self.device
                        .raw
                        .cmd_fill_buffer(s.commands.raw, s.status.raw, 0, 4, 0)
                };
                self.record_rope_upload(&s.commands, s, 1);
                s.commands.transfer_to_compute();
                Self::record_range(&s.commands, &s.forward[..=first], token, s.position);
                self.copy_routing(&s.commands, s, &sparse, self.banks.layers());
                SparseProfile::finish(stage_started, &profile.record_ns);
                stage_started = self.sparse_profile.start();
                let decode = tokens.len() == 1;
                self.submit_sparse_layer(&mut s.commands, decode, s.position, sparse.route_poll.first_mut())?;
                SparseProfile::finish(stage_started, &profile.submit_ns);
                stage_started = self.sparse_profile.start();
                self.read_routing(&mut sparse)?;
                SparseProfile::finish(stage_started, &profile.routing_ns);
                for layer in 0..sparse.routes.len() {
                    let graph = self.experts(s, &mut sparse, self.banks.layers() + layer, tokens.len() == 1)?;
                    stage_started = self.sparse_profile.start();
                    Self::record_range(&sparse.commands, &graph, token, s.position);
                    let end = sparse
                        .routes
                        .get(layer + 1)
                        .map(|n| n + 1)
                        .unwrap_or(s.forward.len());
                    let begin = sparse.routes[layer] + 1;
                    Self::record_range(&sparse.commands, &s.forward[begin..end], token, s.position);
                    if layer + 1 < sparse.routes.len() {
                        self.copy_routing(&sparse.commands, s, &sparse, self.banks.layers() + layer + 1);
                    } else {
                        if final_token {
                            Self::record_range(&sparse.commands, &s.project, token, s.position);
                        }
                        self.copy_output(&sparse.commands, s, final_token);
                    }
                    SparseProfile::finish(stage_started, &profile.record_ns);
                    stage_started = self.sparse_profile.start();
                    // The last layer performs the vocabulary projection and
                    // returns logits to the host, so use its regular wait.
                    self.submit_sparse_layer(&mut sparse.commands, decode, s.position, sparse.route_poll.get_mut(layer + 1))?;
                    SparseProfile::finish(stage_started, &profile.submit_ns);
                    stage_started = self.sparse_profile.start();
                    drop(graph);
                    sparse.packed_leases.clear();
                    if let Some(prepared) = sparse.pending_upload.take() {
                        self.cache.as_ref().unwrap().commit_prepared(prepared)?;
                    }
                    SparseProfile::finish(stage_started, &profile.commit_ns);
                    stage_started = self.sparse_profile.start();
                    if layer + 1 < sparse.routes.len() {
                        self.read_routing(&mut sparse)?;
                    }
                    SparseProfile::finish(stage_started, &profile.routing_ns);
                    if self.sparse_profile.enabled {
                        profile.layers.fetch_add(1, Ordering::Relaxed);
                    }
                }
                let mut status = [0u8; 4];
                s.readback
                    .read((s.vocabulary + s.embedding) * 4, &mut status)?;
                ensure!(
                    u32::from_ne_bytes(status) == 0,
                    "ordinary GPU forward produced a non-finite intermediate"
                );
                if final_token {
                    out.logits.resize(s.vocabulary, 0.0);
                    out.hidden.resize(s.embedding, 0.0);
                    s.readback.read(0, bytes_of_f32_mut(&mut out.logits))?;
                    s.readback
                        .read(s.vocabulary * 4, bytes_of_f32_mut(&mut out.hidden))?;
                    ensure!(
                        out.logits.iter().chain(&out.hidden).all(|x| x.is_finite()),
                        "ordinary GPU output is non-finite"
                    );
                    self.device.readbacks.fetch_add(
                        ((s.vocabulary + s.embedding) * 4 + 4) as u64,
                        Ordering::Relaxed,
                    );
                } else {
                    self.device.readbacks.fetch_add(4, Ordering::Relaxed);
                }
                s.position += 1;
                SparseProfile::finish(token_started, &profile.total_ns);
                if self.sparse_profile.enabled {
                    profile.tokens.fetch_add(1, Ordering::Relaxed);
                }
            }
            Ok(())
        })();
        s.sparse = Some(sparse);
        result
    }
    fn execute_chunk(
        &self,
        s: &mut GpuSequence,
        tokens: &[u32],
        last: bool,
        out: &mut Step,
        bank_profile: Option<&SparsePhaseProfile>,
    ) -> Result<()> {
        let started = bank_profile.map(|_| std::time::Instant::now());
        self.prepare_rope_tables(s, tokens.len())?;
        s.commands.begin()?;
        unsafe {
            self.device
                .raw
                .cmd_fill_buffer(s.commands.raw, s.status.raw, 0, 4, 0)
        };
        self.record_rope_upload(&s.commands, s, tokens.len());
        s.commands.transfer_to_compute();
        for (offset, &token) in tokens.iter().enumerate() {
            Self::record_range_with_rope(
                &s.commands, &s.forward, token, s.position + offset, offset * self.config.head_dim,
            );
        }
        if last {
            Self::record_range(&s.commands, &s.project, 0, 0);
        }
        let logits_bytes = float_bytes(s.vocabulary)?;
        let hidden_bytes = float_bytes(s.embedding)?;
        self.copy_output(&s.commands, s, last);
        if let Some(profile) = bank_profile {
            SparseProfile::finish(started, &profile.record_ns);
        }
        let submit_started = bank_profile.map(|_| std::time::Instant::now());
        s.commands.submit()?;
        if let Some(profile) = bank_profile {
            SparseProfile::finish(submit_started, &profile.submit_ns);
        }
        let mut status = [0u8; 4];
        s.readback.read(logits_bytes + hidden_bytes, &mut status)?;
        ensure!(
            u32::from_ne_bytes(status) == 0,
            "independent Vulkan computation produced a non-finite intermediate"
        );
        self.device.readbacks.fetch_add(
            if last {
                (logits_bytes + hidden_bytes + 4) as u64
            } else {
                4
            },
            Ordering::Relaxed,
        );
        if last {
            out.logits.resize(s.vocabulary, 0.0);
            out.hidden.resize(s.embedding, 0.0);
            s.readback.read(0, bytes_of_f32_mut(&mut out.logits))?;
            s.readback
                .read(logits_bytes, bytes_of_f32_mut(&mut out.hidden))?;
            ensure!(
                out.logits.iter().chain(&out.hidden).all(|x| x.is_finite()),
                "independent Vulkan output is non-finite"
            );
        }
        if let Some(profile) = bank_profile {
            SparseProfile::finish(started, &profile.total_ns);
            profile.tokens.fetch_add(tokens.len() as u64, Ordering::Relaxed);
        }
        Ok(())
    }
}

#[cfg(test)]
mod memory_tests {
    use super::*;

    #[test]
    fn prompt_headroom_counts_only_incremental_kv_plus_one_old_row_buffer() {
        let plan = KvMemoryPlan {
            row_bytes: 64, bytes_per_token: 1024, full_payload: 600 * 1024,
            attention_scratch: 4096, growth_overlap: 512 * 64,
        };
        assert_eq!(plan.next_growth_bytes(256, 600), 256 * 1024 + 256 * 64);
        assert_eq!(plan.next_growth_bytes(512, 600), 88 * 1024 + 512 * 64);
        assert_eq!(plan.next_growth_bytes(600, 600), 0);
    }

    #[test]
    fn descriptor_plan_tracks_fusion_banks_and_quantisation() {
        // Unfused ordinary layers record 15 common operations and 4 dense FFN ops.
        assert_eq!(graph_descriptor_bound(3, 0, false, false, false).unwrap(), 3 * 19 + 3);
        // A routed block has 2 additional routing ops, plus 5 per banked layer.
        assert_eq!(graph_descriptor_bound(3, 1, true, false, false).unwrap(), 3 * 17 + 5 + 3);
        for (moe, banks) in [(false, 0), (true, 0), (true, 5), (true, 10)] {
            for fast in [false, true] {
                let baseline = graph_descriptor_bound(10, banks, moe, fast, false).unwrap();
                let fused = graph_descriptor_bound(10, banks, moe, fast, true).unwrap();
                assert_eq!(baseline - fused, 20);
            }
        }
        assert_eq!(graph_descriptor_bound(1, 1, true, true, false).unwrap(), 30 + 4);
        assert!(graph_descriptor_bound(usize::MAX, 0, true, false, false).is_err());
        assert!(graph_descriptor_bound(1, 2, true, false, false).is_err());
    }
    use crate::quant::QuantType;

    #[test]
    fn long_route_poll_retries_backs_off_and_recovers() {
        let mut route = RoutePoll::default();
        let mut neighboring_layer = RoutePoll::default();
        for skipped in [0, 1, 3, 7, 15, 31, 31] {
            assert!(route.should_sample());
            route.observe(false);
            for _ in 0..skipped {
                assert!(!route.should_sample());
                assert!(neighboring_layer.should_sample());
                neighboring_layer.observe(true);
            }
        }
        assert!(route.should_sample());
        route.observe(true);
        assert!(route.should_sample());
        route.observe(false);
        assert!(route.should_sample(), "first miss is retried after recovery");
    }

    fn tensor(dims: Vec<u64>, byte_len: usize) -> TensorInfo {
        TensorInfo {
            name: "memory-plan-test".into(),
            dims,
            ty: QuantType::F16,
            offset: 0,
            byte_len,
            file_offset: 0,
            shard_index: 0,
        }
    }

    #[test]
    fn payload_preflight_accounts_for_f32_vector_expansion() {
        let tensors = [tensor(vec![1024], 2048), tensor(vec![1024, 4], 8192)];
        assert_eq!(resident_weight_bytes(&tensors).unwrap(), 4096 + 8192);
        let overflowing = [tensor(vec![u64::MAX], 0)];
        assert!(resident_weight_bytes(&overflowing).is_err());
    }

    #[test]
    fn oversized_resident_checkpoint_explains_explicit_hybrid_recovery() {
        // The 30B Q4 checkpoint that failed after uploading almost the full GPU
        // budget must instead be rejected before any tensor is uploaded.
        let error = check_resident_weight_budget(18_556_686_304, 11_967_188_172)
            .unwrap_err()
            .to_string();
        assert!(error.contains("17.28 GiB"));
        assert!(error.contains("11.15 GiB"));
        assert!(error.contains("--backend hybrid"));
        assert!(error.contains("request state need additional memory"));
        assert!(check_resident_weight_budget(1024, 2048).is_ok());
    }
    fn sparse_fixture(context: u32) -> Arc<Gguf> {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-qwen3moe.gguf");
        let mut source = Gguf::open(path).unwrap();
        source.meta.insert(
            "qwen3moe.context_length".into(),
            crate::gguf::Value::U32(context),
        );
        Arc::new(source)
    }
    fn compare(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (&a, &b) in actual.iter().zip(expected) {
            assert!(
                a.is_finite() && (a - b).abs() <= 0.002 + 0.0003 * b.abs(),
                "GPU {a} CPU {b}"
            );
        }
    }

    #[test]
    #[ignore = "requires explicit Vulkan execution"]
    fn software_vulkan_ordinary_sparse_grows_kv_and_preserves_prefix() {
        assert_eq!(std::env::var("NEXTORA_VULKAN_TEST").as_deref(), Ok("1"));
        let source = sparse_fixture(40960);
        let cpu = Model::load(Arc::clone(&source), 40960).unwrap();
        let gpu = GpuModel::load(
            source,
            40960,
            DeviceOptions {
                allow_software: true,
                memory_budget_bytes: 8 * 1024 * 1024,
                ..Default::default()
            },
            &|_, _, _, _, _| {},
        )
        .unwrap();
        let mut cs = cpu.new_sequence();
        let mut gs = gpu.new_sequence().unwrap();
        assert_eq!(gs.kv_capacity, 256);
        let tokens: Vec<u32> = (0..257).map(|i| [2, 19, 77, 5][i % 4]).collect();
        // Match the server, where disconnect checks split a known prompt.
        let mut actual = Step::default();
        let expected = cpu.prefill(&mut cs, &tokens[..2]).unwrap();
        gpu.prefill_chunk_into(&mut gs, &tokens[..2], tokens.len(), &mut actual).unwrap();
        assert_eq!(gs.kv_capacity, 512);
        assert_eq!(gs.position, 2);
        compare(&actual.logits, &expected.logits);
        let expected = cpu.prefill(&mut cs, &tokens[2..]).unwrap();
        gpu.prefill_chunk_into(&mut gs, &tokens[2..], tokens.len(), &mut actual).unwrap();
        assert_eq!(gpu.kv_growths.load(Ordering::Relaxed), 1);
        assert_eq!(gpu.kv_migration_bytes.load(Ordering::Relaxed), 0);
        compare(&actual.logits, &expected.logits);
        compare(&actual.hidden, &expected.hidden);
        for layer in 0..cpu.config().block_count {
            let (k, v) = gs.read_kv(layer).unwrap();
            let (ck, cv) = cs.kv(layer).unwrap();
            compare(&k, ck);
            compare(&v, cv);
        }
        let expected = cpu.step(&mut cs, 8).unwrap();
        let actual = gpu.step(&mut gs, 8).unwrap();
        compare(&actual.logits, &expected.logits);
        let mut other = gpu.new_sequence().unwrap();
        assert_eq!(other.kv_capacity, 256);
        gpu.step(&mut other, 11).unwrap();
        let expected = cpu.step(&mut cs, 12).unwrap();
        let actual = gpu.step(&mut gs, 12).unwrap();
        compare(&actual.logits, &expected.logits);
        assert_eq!(gpu.memory_stats()["selected_experts_omitted"], 0);
    }

    #[test]
    #[ignore = "requires explicit Vulkan execution"]
    fn software_vulkan_ordinary_sparse_cache_pressure_retains_every_expert() {
        assert_eq!(std::env::var("NEXTORA_VULKAN_TEST").as_deref(), Ok("1"));
        let source = sparse_fixture(32);
        let cpu = Model::load(Arc::clone(&source), 32).unwrap();
        let gpu = GpuModel::load(
            source,
            32,
            DeviceOptions {
                allow_software: true,
                memory_budget_bytes: 4 * 1024 * 1024,
                ..Default::default()
            },
            &|_, _, _, _, _| {},
        )
        .unwrap();
        let mut cs = cpu.new_sequence();
        let mut gs = gpu.new_sequence().unwrap();
        let c = cpu.step(&mut cs, 2).unwrap();
        let start_readback = gpu.device.readbacks.load(Ordering::Relaxed);
        let g = gpu.step(&mut gs, 2).unwrap();
        compare(&g.logits, &c.logits);
        let output_bytes = 4 * (g.logits.len() + g.hidden.len() + 1);
        let routing_bytes = gpu.config.block_count * (8 * gpu.config.experts_per_token + 4);
        assert_eq!(gpu.device.readbacks.load(Ordering::Relaxed) - start_readback,
            (output_bytes + routing_bytes) as u64);
        let cached = gpu.cache.as_ref().unwrap().stats()["cached_packed_weight_bytes"]
            .as_u64()
            .unwrap();
        assert!(cached > 0);
        let room = gpu.device.budget - gpu.device.reserved() + cached - 4096;
        gpu.cache
            .as_ref()
            .unwrap()
            .make_room(room as usize)
            .unwrap();
        let pressure = gpu.device.storage(room as usize).unwrap();
        assert!(
            gpu.cache.as_ref().unwrap().stats()["cache_evictions"]
                .as_u64()
                .unwrap()
                > 0
        );
        let before = gpu.cpu_experts.load(Ordering::Relaxed);
        let start_submissions = gpu.device.submissions.load(Ordering::Relaxed);
        for token in [19, 77, 5] {
            let c = cpu.step(&mut cs, token).unwrap();
            let g = gpu.step(&mut gs, token).unwrap();
            compare(&g.logits, &c.logits);
            compare(&g.hidden, &c.hidden);
        }
        assert_eq!(
            gpu.cpu_experts.load(Ordering::Relaxed) - before,
            (3 * gpu.config.block_count * gpu.config.experts_per_token) as u64
        );
        // Only the first pressure token needs a separate activation read
        // per layer. Later fallbacks share the ordinary routing submission.
        assert_eq!(gpu.device.submissions.load(Ordering::Relaxed) - start_submissions,
            (3 * (gpu.config.block_count + 1) + gpu.config.block_count) as u64);
        assert!(gpu.device.reserved() <= gpu.device.budget);
        assert_eq!(gpu.memory_stats()["selected_experts_omitted"], 0);
        drop(pressure);
        let c = cpu.step(&mut cs, 6).unwrap();
        let g = gpu.step(&mut gs, 6).unwrap();
        compare(&g.logits, &c.logits);
    }
    #[test]
    #[ignore = "requires explicit Vulkan integer-dot execution"]
    fn software_vulkan_ordinary_q8_graph_quantization_and_offsets() {
        assert_eq!(std::env::var("NEXTORA_VULKAN_TEST").as_deref(), Ok("1"));
        let source = sparse_fixture(512);
        let mut gpu = GpuModel::load(
            source,
            512,
            DeviceOptions {
                allow_software: true,
                fast_math: true,
                memory_budget_bytes: 32 * 1024 * 1024,
                ..Default::default()
            },
            &|_, _, _, _, _| {},
        )
        .unwrap();
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "nextora-q8-graph-{}-{stamp}.gguf",
            std::process::id()
        ));
        let mut raw = Vec::new();
        raw.extend_from_slice(b"GGUF");
        raw.extend_from_slice(&3u32.to_le_bytes());
        raw.extend_from_slice(&1u64.to_le_bytes());
        raw.extend_from_slice(&0u64.to_le_bytes());
        raw.extend_from_slice(&5u64.to_le_bytes());
        raw.extend_from_slice(b"probe");
        raw.extend_from_slice(&2u32.to_le_bytes());
        raw.extend_from_slice(&256u64.to_le_bytes());
        raw.extend_from_slice(&5u64.to_le_bytes());
        raw.extend_from_slice(&12u32.to_le_bytes());
        raw.extend_from_slice(&0u64.to_le_bytes());
        raw.resize(raw.len().next_multiple_of(32), 0);
        for row in 0..5 {
            let mut block = vec![1u8; 144];
            block[..2].copy_from_slice(&half::f16::from_f32(0.03125).to_bits().to_le_bytes());
            block[2..4].copy_from_slice(&0u16.to_le_bytes());
            for (i, q) in block[16..].iter_mut().enumerate() {
                *q = (i * 17 + row * 29) as u8;
            }
            raw.extend_from_slice(&block);
        }
        std::fs::write(&path, raw).unwrap();
        let model = Gguf::open(&path).unwrap();
        let view = model.tensor("probe").unwrap();
        let input: Vec<f32> = (0..512).map(|i| 0.1 + (i % 31) as f32 / 31.0).collect();
        let input_gpu = gpu.device.upload(bytes_of_f32(&input)).unwrap();
        let output = gpu.device.storage(10 * 4).unwrap();
        let readback = gpu.device.host(10 * 4).unwrap();
        let status = gpu.device.storage(4).unwrap();
        let packed = gpu.device.upload(view.bytes()).unwrap();
        gpu.weights.insert("probe".into(), Arc::clone(&packed));
        gpu.shapes.insert(
            "probe".into(),
            Shape {
                width: 256,
                rows: 5,
                experts: 1,
                ty: 12,
                row_bytes: 144,
            },
        );
        let quant = QuantScratch {
            packed: gpu.device.storage(512).unwrap(),
            scales: gpu.device.storage(16 * 4).unwrap(),
        };
        let mut commands = Commands::new(Arc::clone(&gpu.device), 2).unwrap();
        let mut graph = Vec::new();
        gpu.matrix(
            &mut commands,
            &mut graph,
            "probe",
            &input_gpu,
            &output,
            &status,
            &status,
            &status,
            false,
            false,
            Some(&quant),
        )
        .unwrap();
        assert_eq!(graph.len(), 2);
        assert_eq!(graph[0].operation.push.0[0], 16);
        assert_ne!(graph[1].operation.push.0[15] & 32, 0);
        commands.begin().unwrap();
        unsafe {
            gpu.device
                .raw
                .cmd_fill_buffer(commands.raw, status.raw, 0, 4, 0)
        };
        commands.transfer_to_compute();
        GpuModel::record_range(&commands, &graph, 0, 0);
        commands.compute_to_transfer();
        unsafe {
            gpu.device.raw.cmd_copy_buffer(
                commands.raw,
                output.raw,
                readback.raw,
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: 20,
                }],
            );
        }
        commands.transfer_to_host();
        commands.submit().unwrap();
        let mut actual = vec![0.0; 5];
        readback.read(0, bytes_of_f32_mut(&mut actual)).unwrap();
        let expected = view.matvec(&input[..256]).unwrap();
        for (&a, &e) in actual.iter().zip(&expected) {
            assert!(
                (a - e).abs() <= 0.01 * e.abs() + 0.03,
                "Q8graph {a} F32 {e}"
            );
        }
        // Exercise the nonzero offsets used by single-expert GPU fallbacks.
        let mut sequence = gpu.new_sequence().unwrap();
        let mut sparse = sequence.sparse.take().unwrap();
        sparse.quant = Some(quant);
        let mut graph = Vec::new();
        gpu.expert_matrix(
            &mut sparse,
            &mut graph,
            view,
            packed,
            Arc::clone(&input_gpu),
            Arc::clone(&output),
            &status,
            256,
            5,
        )
        .unwrap();
        assert_eq!(graph[0].operation.push.0[10], 256);
        assert_eq!(graph[0].operation.push.0[11], 64);
        assert_eq!(graph[0].operation.push.0[13], 8);
        sparse.commands.begin().unwrap();
        unsafe {
            gpu.device
                .raw
                .cmd_fill_buffer(sparse.commands.raw, status.raw, 0, 4, 0)
        };
        sparse.commands.transfer_to_compute();
        GpuModel::record_range(&sparse.commands, &graph, 0, 0);
        sparse.commands.compute_to_transfer();
        unsafe {
            gpu.device.raw.cmd_copy_buffer(
                sparse.commands.raw,
                output.raw,
                readback.raw,
                &[vk::BufferCopy {
                    src_offset: 20,
                    dst_offset: 20,
                    size: 20,
                }],
            );
        }
        sparse.commands.transfer_to_host();
        sparse.commands.submit().unwrap();
        readback.read(20, bytes_of_f32_mut(&mut actual)).unwrap();
        let expected = view.matvec(&input[256..]).unwrap();
        for (&a, &e) in actual.iter().zip(&expected) {
            assert!(
                (a - e).abs() <= 0.01 * e.abs() + 0.03,
                "Q8offset {a} F32 {e}"
            );
        }
        drop(model);
        let _ = std::fs::remove_file(path);
    }
    fn wide_q8_fixture() -> (std::path::PathBuf, Arc<Gguf>) {
        wide_q8_fixture_layers(1)
    }
    fn wide_q8_fixture_layers(layers: u32) -> (std::path::PathBuf, Arc<Gguf>) {
        use crate::gguf::Value as V;
        fn string(s: &str, out: &mut Vec<u8>) {
            out.extend_from_slice(&(s.len() as u64).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        }
        fn value(v: &V) -> (u32, Vec<u8>) {
            match v {
                V::U32(n) => (4, n.to_le_bytes().to_vec()),
                V::F32(n) => (6, n.to_le_bytes().to_vec()),
                V::String(s) => {
                    let mut out = Vec::new();
                    string(s, &mut out);
                    (8, out)
                }
                V::Array(items) => {
                    let encoded: Vec<_> = items.iter().map(value).collect();
                    let ty = encoded.first().map(|v| v.0).unwrap_or(8);
                    let mut out = ty.to_le_bytes().to_vec();
                    out.extend_from_slice(&(items.len() as u64).to_le_bytes());
                    for (kind, bytes) in encoded {
                        assert_eq!(kind, ty);
                        out.extend(bytes);
                    }
                    (9, out)
                }
                _ => panic!("unsupported synthetic fixture metadata"),
            }
        }
        let mut meta = sparse_fixture(512).meta.clone();
        for (suffix, n) in [
            ("block_count", layers),
            ("embedding_length", 256),
            ("feed_forward_length", 256),
            ("attention.head_count", 4),
            ("attention.head_count_kv", 4),
            ("attention.key_length", 64),
            ("rope.dimension_count", 64),
            ("expert_feed_forward_length", 256),
        ] {
            meta.insert(format!("qwen3moe.{suffix}"), V::U32(n));
        }
        let vocab = meta["tokenizer.ggml.tokens"].as_array().unwrap().len();
        let mut tensors: Vec<(String, Vec<usize>, u32, Vec<u8>)> = Vec::new();
        fn tensor(
            tensors: &mut Vec<(String, Vec<usize>, u32, Vec<u8>)>,
            name: &str,
            dims: &[usize],
            ty: u32,
            salt: usize,
        ) {
            let elements: usize = dims.iter().product();
            let mut data = Vec::new();
            if ty == 0 {
                for i in 0..elements {
                    let f = if dims.len() == 1 {
                        1.0
                    } else {
                        0.5 + ((i * 3 + salt * 7) % 13) as f32 * 0.025
                    };
                    data.extend_from_slice(&f.to_le_bytes());
                }
            } else {
                for row in 0..elements / 256 {
                    let mut block = vec![1u8; if ty == 12 { 144 } else { 210 }];
                    if ty == 12 {
                        block[..2].copy_from_slice(
                            &half::f16::from_f32(0.015625).to_bits().to_le_bytes(),
                        );
                        block[2..4].fill(0);
                        for (i, q) in block[16..].iter_mut().enumerate() {
                            *q = (i * 17 + row * 29 + salt) as u8;
                        }
                    } else {
                        for (i, q) in block[..128].iter_mut().enumerate() {
                            *q = (i * 19 + row * 13 + salt) as u8;
                        }
                        block[128..192].fill(0x55);
                        block[192..208].fill(1);
                        block[208..].copy_from_slice(
                            &half::f16::from_f32(0.015625).to_bits().to_le_bytes(),
                        );
                    }
                    data.extend(block);
                }
            }
            tensors.push((name.into(), dims.to_vec(), ty, data));
        }
        tensor(&mut tensors, "token_embd.weight", &[256, vocab], 0, 0);
        tensor(&mut tensors, "output.weight", &[256, vocab], 12, 3);
        tensor(&mut tensors, "output_norm.weight", &[256], 0, 0);
        for name in ["attn_norm", "ffn_norm"] {
            tensor(&mut tensors, &format!("blk.0.{name}.weight"), &[256], 0, 0);
        }
        for name in ["attn_q_norm", "attn_k_norm"] {
            tensor(&mut tensors, &format!("blk.0.{name}.weight"), &[64], 0, 0);
        }
        for (i, name) in ["attn_q", "attn_k", "attn_v", "attn_output"]
            .iter()
            .enumerate()
        {
            tensor(
                &mut tensors,
                &format!("blk.0.{name}.weight"),
                &[256, 256],
                12,
                i,
            );
        }
        tensor(&mut tensors, "blk.0.ffn_gate_inp.weight", &[256, 4], 0, 3);
        tensor(
            &mut tensors,
            "blk.0.ffn_gate_exps.weight",
            &[256, 256, 4],
            12,
            5,
        );
        tensor(
            &mut tensors,
            "blk.0.ffn_up_exps.weight",
            &[256, 256, 4],
            12,
            9,
        );
        tensor(
            &mut tensors,
            "blk.0.ffn_down_exps.weight",
            &[256, 256, 4],
            14,
            11,
        );
        let first_layer: Vec<_> = tensors.iter().filter(|t| t.0.starts_with("blk.0.")).cloned().collect();
        for layer in 1..layers {
            for (name, dims, ty, data) in &first_layer {
                let mut weights = data.clone();
                if dims.len() == 3 {
                    let expert_bytes = weights.len() / dims[2];
                    weights.rotate_left((layer as usize % dims[2]) * expert_bytes);
                }
                tensors.push((name.replacen("blk.0.", &format!("blk.{layer}."), 1),
                    dims.clone(), *ty, weights));
            }
        }
        let mut raw = b"GGUF".to_vec();
        raw.extend_from_slice(&3u32.to_le_bytes());
        raw.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        raw.extend_from_slice(&(meta.len() as u64).to_le_bytes());
        for (key, v) in meta {
            string(&key, &mut raw);
            let (ty, bytes) = value(&v);
            raw.extend_from_slice(&ty.to_le_bytes());
            raw.extend(bytes);
        }
        let mut payload = Vec::new();
        for (name, dims, ty, data) in tensors {
            string(&name, &mut raw);
            raw.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for dim in dims {
                raw.extend_from_slice(&(dim as u64).to_le_bytes());
            }
            raw.extend_from_slice(&ty.to_le_bytes());
            raw.extend_from_slice(&(payload.len() as u64).to_le_bytes());
            payload.extend(data);
            payload.resize(payload.len().next_multiple_of(32), 0);
        }
        raw.resize(raw.len().next_multiple_of(32), 0);
        raw.extend(payload);
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "nextora-q8-model-{}-{stamp}.gguf",
            std::process::id()
        ));
        std::fs::write(&path, raw).unwrap();
        let source = Arc::new(Gguf::open(&path).unwrap());
        (path, source)
    }

    #[derive(Debug)]
    struct Q8Reference;
    impl crate::model::MatvecExecutor for Q8Reference {
        fn name(&self) -> &'static str {
            "q8-activation-reference"
        }
        fn matvec(&self, tensor: &Tensor<'_>, input: &[f32], output: &mut [f32]) -> Result<()> {
            if !matches!(tensor.quant_type().id(), 12 | 14) {
                return tensor.matvec_into(input, output);
            }
            let mut quantized = input.to_vec();
            for group in quantized.chunks_mut(32) {
                let peak = group.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
                let scale = peak / 127.0;
                for x in group {
                    *x = if scale > 0.0 {
                        (*x / scale).round_ties_even().clamp(-127.0, 127.0) * scale
                    } else {
                        0.0
                    };
                }
            }
            tensor.matvec_into(&quantized, output)
        }
    }

    #[test]
    #[ignore = "requires explicit Vulkan execution"]
    fn software_vulkan_batched_kv_growth_preserves_every_layer() {
        assert_eq!(std::env::var("NEXTORA_VULKAN_TEST").as_deref(), Ok("1"));
        let (path, source) = wide_q8_fixture_layers(4);
        let model = GpuModel::load_impl(
            source,
            512,
            DeviceOptions {
                allow_software: true,
                memory_budget_bytes: 32 * 1024 * 1024,
                ..Default::default()
            },
            &|_, _, _, _, _| {},
            ExpertBanks::default(),
            None,
        )
        .unwrap();
        let mut baseline = model.new_sequence().unwrap();
        let mut grown = model.new_sequence().unwrap();
        for seq in [&mut baseline, &mut grown] {
            model.prefill(seq, &[2, 19]).unwrap();
        }
        model.ensure_capacity(&mut grown, 300).unwrap();
        assert_eq!(grown.kv_capacity, 512);
        assert_eq!(model.kv_migration_submissions.load(Ordering::Relaxed), 4);
        assert_eq!(
            model.kv_migration_bytes.load(Ordering::Relaxed),
            model.kv_plan.bytes_per_token * 2
        );
        let expected = model.step(&mut baseline, 77).unwrap();
        let actual = model.step(&mut grown, 77).unwrap();
        assert_eq!(actual.logits, expected.logits);
        assert_eq!(actual.hidden, expected.hidden);
        for layer in 0..4 {
            assert_eq!(
                grown.read_kv(layer).unwrap(),
                baseline.read_kv(layer).unwrap()
            );
        }
        drop((grown, baseline, model));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    #[ignore = "requires explicit Vulkan integer-dot execution"]
    fn software_vulkan_device_routed_expert_banks_match_sparse() {
        assert_eq!(std::env::var("NEXTORA_VULKAN_TEST").as_deref(), Ok("1"));
        let (path, source) = wide_q8_fixture_layers(2);
        let options = DeviceOptions {
            allow_software: true,
            fast_math: true,
            direct_experts: Some(true),
            memory_budget_bytes: 32 * 1024 * 1024,
            ..Default::default()
        };
        let load = |gpu, ram| GpuModel::load_impl(Arc::clone(&source), 512,
            options.clone(), &|_, _, _, _, _| {}, ExpertBanks { gpu, ram, ..Default::default() }, None).unwrap();
        let baseline = load(0, 0);
        let mut reference = baseline.new_sequence().unwrap();
        let prefix = [2, 19, 77];
        let expected_prefix = baseline.prefill(&mut reference, &prefix).unwrap();
        let expected_step = baseline.step(&mut reference, 31).unwrap();
        let ref_kv: Vec<_> = (0..2).map(|layer| reference.read_kv(layer).unwrap()).collect();
        for (gpu_layers, ram_layers) in [(1, 0), (1, 1), (0, 2)] {
            let model = load(gpu_layers, ram_layers);
            assert_eq!((model.banks.gpu, model.banks.ram), (gpu_layers, ram_layers));
            let mut sequence = model.new_sequence().unwrap();
            let prefill = model.prefill(&mut sequence, &prefix).unwrap();
            assert_eq!(prefill.logits, expected_prefix.logits);
            let before = model.device.submissions.load(Ordering::Relaxed);
            let step = model.step(&mut sequence, 31).unwrap();
            let submits = model.device.submissions.load(Ordering::Relaxed) - before;
            assert_eq!(submits, (3 - gpu_layers - ram_layers) as u64);
            assert_eq!(step.logits, expected_step.logits);
            assert_eq!(step.hidden, expected_step.hidden);
            for (layer, expected) in ref_kv.iter().enumerate() {
                assert_eq!(&sequence.read_kv(layer).unwrap(), expected);
            }
            assert_eq!(model.bank_layer_steps.load(Ordering::Relaxed), (gpu_layers + ram_layers) as u64 * 4);
        }
        drop(reference);
        drop(baseline);
        drop(source);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    #[ignore = "requires explicit Vulkan integer-dot execution"]
    fn software_vulkan_ordinary_q8_full_packed_moe_graph() {
        assert_eq!(std::env::var("NEXTORA_VULKAN_TEST").as_deref(), Ok("1"));
        let (path, source) = wide_q8_fixture();
        let cpu =
            Model::load_with_executor(Arc::clone(&source), 512, Arc::new(Q8Reference)).unwrap();
        let gpu = GpuModel::load(
            source,
            512,
            DeviceOptions {
                allow_software: true,
                fast_math: true,
                memory_budget_bytes: 32 * 1024 * 1024,
                ..Default::default()
            },
            &|_, _, _, _, _| {},
        )
        .unwrap();
        assert!(gpu.shapes.values().any(|s| s.ty == 12));
        assert!(gpu.shapes.values().any(|s| s.ty == 14));
        let mut cs = cpu.new_sequence();
        let mut gs = gpu.new_sequence().unwrap();
        assert!(gs.forward.iter().any(|op| op.operation.push.0[0] == 16));
        assert!(
            gs.forward
                .iter()
                .any(|op| op.operation.push.0[0] == 0 && op.operation.push.0[15] & 32 != 0)
        );
        for token in [2, 19, 77] {
            let expected = cpu.step(&mut cs, token).unwrap();
            let actual = gpu.step(&mut gs, token).unwrap();
            compare(&actual.logits, &expected.logits);
            compare(&actual.hidden, &expected.hidden);
            let (k, v) = gs.read_kv(0).unwrap();
            let (ck, cv) = cs.kv(0).unwrap();
            compare(&k, ck);
            compare(&v, cv);
        }
        assert_eq!(gpu.packed_layers.load(Ordering::Relaxed), 3);
        let grouped = gpu.memory_stats()["grouped_dispatches"].as_u64().unwrap();
        if gpu.device.group_compute_barriers {
            assert!(grouped >= 9, "QKV and independent expert projections should share barriers");
        } else {
            assert_eq!(grouped, 0);
        }
        if !gpu.routing_poll_budget.is_zero() {
            let polls = gpu.routing_poll_hits.load(Ordering::Relaxed)
                + gpu.routing_poll_misses.load(Ordering::Relaxed);
            assert_eq!(polls, 3, "one routing fence per single-layer decode token");
            assert!(gpu.routing_poll_ns.load(Ordering::Relaxed) > 0);
        }
        if gpu.device.direct_experts {
            assert_eq!(gpu.direct_layers.load(Ordering::Relaxed), 3);
            assert!(gpu.direct_source_bytes.load(Ordering::Relaxed) > 0);
            assert_eq!(gpu.packed_bytes.load(Ordering::Relaxed), 0);
            assert!(gs.sparse.as_ref().unwrap().packed_leases.is_empty());
        }
        if gpu.reuse_packed_graphs {
            assert_eq!(gpu.packed_graph_builds.load(Ordering::Relaxed), 1);
            assert_eq!(gpu.packed_graph_reuses.load(Ordering::Relaxed), 2);
            assert!(!gs.sparse.as_ref().unwrap().dynamic_descriptors_used);
        }
        if gpu.sparse_profile.enabled {
            assert_eq!(gpu.memory_stats()["sparse_profile"]["decode"]["tokens"], 3);
            assert!(
                gpu.memory_stats()["sparse_profile"]["decode"]["submit_and_fence_ms"]
                    .as_f64()
                    .unwrap()
                    > 0.0
            );
        }
        assert_eq!(gpu.memory_stats()["selected_experts_omitted"], 0);
        drop(gs);
        drop(gpu);
        drop(cpu);
        let _ = std::fs::remove_file(path);
    }
    #[test]
    fn long_kv_growth_bounds_speculation_and_migration_peak() {
        let bytes_per_token = 48 * 2 * 4 * 128 * 4;
        let mut capacity = 256;
        let context = 40960;
        while capacity < 16385 {
            capacity = crate::memory::next_kv_capacity(capacity, bytes_per_token, context);
        }
        assert_eq!(capacity, 20224);
        assert!(u64::from(32768 - capacity as u32) * bytes_per_token > 2 * 1024 * 1024 * 1024);

        for (old, new) in [(256, 512), (256, 4096), (16128, 20224), (40800, 40960)] {
            let total = 96;
            let mut done = 0;
            let mut batches = 0;
            while done < total {
                let count = KvMemoryPlan::migration_buffers(old, new, total - done);
                assert!((1..=total - done).contains(&count));
                // Old buffers stay live until the batch fence completes.
                assert!((done + count) * new + (total - done) * old <= total * new + old);
                done += count;
                batches += 1;
            }
            if new >= 2 * old {
                assert!(batches <= 8);
            }
        }
    }

    #[test]
    fn compact_512k_memory_plan_includes_scales_and_growth_overlap() {
        let model = Model::load(sparse_fixture(524288), 524288).unwrap();
        let mut config = model.config().clone();
        config.block_count = 48;
        config.head_count = 32;
        config.head_count_kv = 4;
        config.head_dim = 128;
        let row = super::super::context::KvPrecision::Q4_64
            .row_bytes(512)
            .unwrap();
        assert_eq!(row, 272);
        let plan = KvMemoryPlan::new(&config, row, true).unwrap();
        assert_eq!(plan.full_payload, 13_690_208_256);
        assert_eq!(plan.growth_overlap, 130_490_368);
        assert_eq!(plan.attention_scratch, 8_519_680);
        let fixed = 1024 * 1024 * 1024;
        let exact = plan.minimum_peak(fixed).unwrap();
        assert!(
            plan.check(fixed, exact - 1)
                .unwrap_err()
                .to_string()
                .contains("all KV history")
        );
        assert_eq!(plan.check(fixed, exact).unwrap(), exact);
    }

    #[test]
    fn compact_snapshot_decodes_signed_codes_and_independent_scales() {
        let mut raw = vec![0u8; 68 * 2];
        for (row, scales) in [(0, [0.5f32, 0.25f32]), (1, [1.0, 2.0])] {
            for (group, scale) in scales.into_iter().enumerate() {
                raw[row * 68 + group * 2..row * 68 + group * 2 + 2]
                    .copy_from_slice(&half::f16::from_f32(scale).to_bits().to_le_bytes());
            }
            for word in 0..16 {
                raw[row * 68 + 4 + word * 4..row * 68 + 8 + word * 4]
                    .copy_from_slice(&0x79f0_79f0u32.to_le_bytes());
            }
        }
        let decoded = decode_q4_64_prefix(&raw, 2, 128).unwrap();
        assert_eq!(&decoded[..4], &[0.0, -0.5, -3.5, 3.5]);
        assert_eq!(&decoded[64..68], &[0.0, -0.25, -1.75, 1.75]);
        assert_eq!(&decoded[128..132], &[0.0, -1.0, -7.0, 7.0]);
        assert_eq!(&decoded[192..196], &[0.0, -2.0, -14.0, 14.0]);
        assert!(decode_q4_64_prefix(&raw[..68], 2, 128).is_err());
    }

    fn raw_gpu_prefix(sequence: &mut GpuSequence, buffer: Arc<Buffer>, bytes: usize) -> Vec<u8> {
        let device = Arc::clone(&sequence.commands.device);
        let host = device.host(bytes).unwrap();
        sequence.commands.begin().unwrap();
        sequence.commands.compute_to_transfer();
        unsafe {
            device.raw.cmd_copy_buffer(
                sequence.commands.raw,
                buffer.raw,
                host.raw,
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: bytes as u64,
                }],
            );
        }
        sequence.commands.transfer_to_host();
        sequence.commands.submit().unwrap();
        let mut raw = vec![0; bytes];
        host.read(0, &mut raw).unwrap();
        raw
    }

    #[test]
    #[ignore = "requires explicit Vulkan compact-cache execution"]
    fn software_vulkan_ordinary_compact_kv_growth_preserves_packed_prefix() {
        assert_eq!(std::env::var("NEXTORA_VULKAN_TEST").as_deref(), Ok("1"));
        let gpu = GpuModel::load(
            sparse_fixture(512),
            512,
            DeviceOptions {
                allow_software: true,
                kv_precision: super::super::context::KvPrecision::Q4_64,
                memory_budget_bytes: 16 * 1024 * 1024,
                ..Default::default()
            },
            &|_, _, _, _, _| {},
        )
        .unwrap();
        let mut sequence = gpu.new_sequence().unwrap();
        let tokens: Vec<_> = (0..256).map(|i| [2, 19, 77, 5][i % 4]).collect();
        gpu.prefill(&mut sequence, &tokens).unwrap();
        assert_eq!(sequence.kv_capacity, 256);
        let bytes = gpu.kv_plan.row_bytes * 256;
        let mut prefixes = Vec::new();
        for layer in 0..gpu.config.block_count {
            let key = Arc::clone(&sequence.keys[layer]);
            let value = Arc::clone(&sequence.values[layer]);
            prefixes.push((
                raw_gpu_prefix(&mut sequence, key, bytes),
                raw_gpu_prefix(&mut sequence, value, bytes),
            ));
        }
        gpu.step(&mut sequence, 8).unwrap();
        assert_eq!(sequence.kv_capacity, 512);
        assert_eq!(sequence.position, 257);
        assert_eq!(gpu.kv_migration_bytes.load(Ordering::Relaxed),
            (bytes * 2 * gpu.config.block_count) as u64);
        for (layer, (key_prefix, value_prefix)) in prefixes.into_iter().enumerate() {
            let key = Arc::clone(&sequence.keys[layer]);
            let value = Arc::clone(&sequence.values[layer]);
            assert_eq!(raw_gpu_prefix(&mut sequence, key, bytes), key_prefix);
            assert_eq!(raw_gpu_prefix(&mut sequence, value, bytes), value_prefix);
            let (keys, values) = sequence.read_kv(layer).unwrap();
            assert_eq!(keys.len(), sequence.position * sequence.kv_width);
            assert!(keys.iter().chain(&values).all(|v| v.is_finite()));
        }
        sequence.reset().unwrap();
        let reset = gpu.step(&mut sequence, 11).unwrap();
        let mut fresh = gpu.new_sequence().unwrap();
        let expected = gpu.step(&mut fresh, 11).unwrap();
        compare(&reset.logits, &expected.logits);
        compare(&reset.hidden, &expected.hidden);
        assert_eq!(gpu.memory_stats()["selected_experts_omitted"], 0);
    }

    #[test]
    #[ignore = "requires explicit Vulkan compact-cache execution"]
    fn software_vulkan_ordinary_compact_allocates_and_attends_full_512k_history() {
        assert_eq!(std::env::var("NEXTORA_VULKAN_TEST").as_deref(), Ok("1"));
        const CONTEXT: usize = 524288;
        let gpu = GpuModel::load(
            sparse_fixture(CONTEXT as u32),
            CONTEXT,
            DeviceOptions {
                allow_software: true,
                kv_precision: super::super::context::KvPrecision::Q4_64,
                memory_budget_bytes: 384 * 1024 * 1024,
                ..Default::default()
            },
            &|_, _, _, _, _| {},
        )
        .unwrap();
        let mut sequence = gpu.new_sequence().unwrap();
        assert_eq!(sequence.kv_capacity, 256);
        gpu.ensure_capacity(&mut sequence, CONTEXT).unwrap();
        assert_eq!(sequence.kv_capacity, CONTEXT);
        assert_eq!(
            sequence.keys[0].size as usize,
            gpu.kv_plan.row_bytes * CONTEXT
        );
        let first = sequence
            .forward
            .iter()
            .position(|op| op.operation.push.0[0] == 17)
            .unwrap();
        let query = Arc::clone(&sequence.forward[first].operation.buffers[1]);
        let attention = Arc::clone(&sequence.forward[first + 1].operation.buffers[3]);
        let keys = Arc::clone(&sequence.keys[0]);
        let values = Arc::clone(&sequence.values[0]);
        let bytes = values.size as usize;
        // Uniform zero keys make every history position equiprobable. The first
        // half contains value1 and the second half value0; attending only recent
        // positions would return0, whereas the full-history answer is0.5.
        let mut raw = vec![0u8; bytes];
        for token in 0..CONTEXT {
            for block in 0..sequence.kv_width.div_ceil(128) {
                let start = token * gpu.kv_plan.row_bytes + block * 68;
                raw[start..start + 4].copy_from_slice(&0x3800_3800u32.to_le_bytes());
                let code = if token < CONTEXT / 2 {
                    0x2222_2222u32
                } else {
                    0
                };
                for word in 0..16 {
                    raw[start + 4 + word * 4..start + 8 + word * 4]
                        .copy_from_slice(&code.to_le_bytes());
                }
            }
        }
        let host = gpu.device.host(bytes).unwrap();
        host.write(0, &raw).unwrap();
        drop(raw);
        sequence.commands.begin().unwrap();
        unsafe {
            gpu.device
                .raw
                .cmd_fill_buffer(sequence.commands.raw, keys.raw, 0, keys.size, 0);
            gpu.device.raw.cmd_fill_buffer(
                sequence.commands.raw,
                query.raw,
                0,
                query.size,
                1.0f32.to_bits(),
            );
            gpu.device
                .raw
                .cmd_fill_buffer(sequence.commands.raw, sequence.status.raw, 0, 4, 0);
            gpu.device.raw.cmd_copy_buffer(
                sequence.commands.raw,
                host.raw,
                values.raw,
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: bytes as u64,
                }],
            );
        }
        sequence.commands.transfer_to_compute();
        GpuModel::record_range(
            &sequence.commands,
            &sequence.forward[first..first + 2],
            0,
            CONTEXT - 1,
        );
        sequence.commands.compute_to_transfer();
        unsafe {
            gpu.device.raw.cmd_copy_buffer(
                sequence.commands.raw,
                attention.raw,
                sequence.readback.raw,
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: attention.size,
                }],
            );
        }
        sequence.commands.transfer_to_host();
        sequence.commands.submit().unwrap();
        let mut result = vec![0.0f32; gpu.config.head_count * gpu.config.head_dim];
        sequence
            .readback
            .read(0, bytes_of_f32_mut(&mut result))
            .unwrap();
        assert!(
            result
                .iter()
                .all(|v| v.is_finite() && (v - 0.5).abs() < 0.0001),
            "{result:?}"
        );
        assert_eq!(gpu.memory_stats()["configured_context_tokens"], CONTEXT);
        assert!(gpu.full_context_minimum_peak.load(Ordering::Relaxed) <= gpu.device.budget);
    }

    #[test]
    #[ignore = "requires explicit Vulkan compact-cache allocation"]
    fn software_vulkan_ordinary_compact_rejects_insufficient_full_context_budget() {
        assert_eq!(std::env::var("NEXTORA_VULKAN_TEST").as_deref(), Ok("1"));
        let error = GpuModel::load(
            sparse_fixture(524288),
            524288,
            DeviceOptions {
                allow_software: true,
                kv_precision: super::super::context::KvPrecision::Q4_64,
                memory_budget_bytes: 8 * 1024 * 1024,
                ..Default::default()
            },
            &|_, _, _, _, _| {},
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("full context requires"), "{error}");
    }

    #[test]
    #[ignore = "requires explicit Vulkan compact-cache allocation"]
    fn software_vulkan_ordinary_compact_load_validates_actual_fixed_state_budget() {
        assert_eq!(std::env::var("NEXTORA_VULKAN_TEST").as_deref(), Ok("1"));
        let source = sparse_fixture(524288);
        let checked = Model::load(Arc::clone(&source), 524288).unwrap();
        let config = checked.config();
        let row = super::super::context::KvPrecision::Q4_64
            .row_bytes(config.head_count_kv * config.head_dim)
            .unwrap();
        let plan = KvMemoryPlan::new(config, row, true).unwrap();
        let dense = resident_weight_bytes(
            source
                .tensors
                .iter()
                .filter(|(name, _)| !routed_expert(name))
                .map(|(_, info)| info),
        )
        .unwrap();
        let lower_bound = plan.minimum_peak(dense + plan.attention_scratch).unwrap();
        // This clears the early payload-only check, but cannot hold the real
        // persistent GPU activations and packed-expert working buffers.
        let budget = lower_bound + 1;
        assert!(plan.check(dense + plan.attention_scratch, budget).is_ok());
        let error = GpuModel::load(
            source,
            524288,
            DeviceOptions {
                allow_software: true,
                kv_precision: super::super::context::KvPrecision::Q4_64,
                memory_budget_bytes: usize::try_from(budget).unwrap(),
                ..Default::default()
            },
            &|_, _, _, _, _| {},
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("memory validation failed"), "{error}");
        assert!(error.contains("full context requires"), "{error}");
        assert!(error.contains("fixed state"), "{error}");
    }

    fn yarn_graph_fixture(moe: bool, context: u32, original: u32) -> Arc<Gguf> {
        let name = if moe {
            "tiny-qwen3moe.gguf"
        } else {
            "tiny-qwen3.gguf"
        };
        let architecture = if moe { "qwen3moe" } else { "qwen3" };
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures")
            .join(name);
        let mut source = Gguf::open(path).unwrap();
        source.meta.insert(
            format!("{architecture}.context_length"),
            crate::gguf::Value::U32(context),
        );
        source.meta.insert(
            format!("{architecture}.rope.scaling.type"),
            crate::gguf::Value::String("yarn".into()),
        );
        source.meta.insert(
            format!("{architecture}.rope.scaling.factor"),
            crate::gguf::Value::F32(context as f32 / original as f32),
        );
        source.meta.insert(
            format!("{architecture}.rope.scaling.original_context_length"),
            crate::gguf::Value::U32(original),
        );
        Arc::new(source)
    }

    #[test]
    #[ignore = "requires explicit Vulkan CPU-table RoPE execution"]
    fn software_vulkan_ordinary_host_rope_tables_match_cpu_across_prefill_and_growth() {
        assert_eq!(std::env::var("NEXTORA_VULKAN_TEST").as_deref(), Ok("1"));
        for moe in [false, true] {
            let source = yarn_graph_fixture(moe, 512, 128);
            let cpu = Model::load(Arc::clone(&source), 512).unwrap();
            let gpu = GpuModel::load(
                source,
                512,
                DeviceOptions {
                    allow_software: true,
                    memory_budget_bytes: 32 * 1024 * 1024,
                    ..Default::default()
                },
                &|_, _, _, _, _| {},
            )
            .unwrap();
            let mut cs = cpu.new_sequence();
            let mut gs = gpu.new_sequence().unwrap();
            let table = Arc::clone(&gs.rope.as_ref().unwrap().device);
            for op in gs
                .forward
                .iter()
                .filter(|op| matches!(op.dynamic, Dynamic::Rope))
            {
                assert_ne!(op.operation.push.0[15] & 256, 0);
                assert!(Arc::ptr_eq(&op.operation.buffers[2], &table));
            }
            let tokens: Vec<_> = (0..256).map(|i| [2, 19, 77, 5][i % 4]).collect();
            let expected = cpu.prefill(&mut cs, &tokens).unwrap();
            let actual = gpu.prefill(&mut gs, &tokens).unwrap();
            compare(&actual.logits, &expected.logits);
            compare(&actual.hidden, &expected.hidden);
            let expected = cpu.step(&mut cs, 8).unwrap();
            let actual = gpu.step(&mut gs, 8).unwrap();
            compare(&actual.logits, &expected.logits);
            compare(&actual.hidden, &expected.hidden);
            assert_eq!(gs.position, 257);
            for layer in 0..gpu.config.block_count {
                let (keys, values) = gs.read_kv(layer).unwrap();
                let (expected_keys, expected_values) = cs.kv(layer).unwrap();
                compare(&keys, expected_keys);
                compare(&values, expected_values);
            }
            let half = gpu.config.head_dim / 2;
            let mut cosine = vec![0.0; half];
            let mut sine = vec![0.0; half];
            math::rope_angles_scaled(
                256,
                gpu.rope_frequencies.as_ref().unwrap(),
                gpu.config.rope_attention_factor(),
                &mut cosine,
                &mut sine,
            )
            .unwrap();
            let uploaded = raw_gpu_prefix(&mut gs, Arc::clone(&table), gpu.config.head_dim * 4);
            let expected_bytes = bytes_of_f32(&[cosine, sine].concat()).to_vec();
            assert_eq!(uploaded, expected_bytes);
        }
    }

    #[test]
    #[ignore = "requires explicit Vulkan CPU-table RoPE execution"]
    fn software_vulkan_ordinary_host_rope_tables_rotate_at_524287() {
        assert_eq!(std::env::var("NEXTORA_VULKAN_TEST").as_deref(), Ok("1"));
        let gpu = GpuModel::load(
            yarn_graph_fixture(true, 524288, 32768),
            524288,
            DeviceOptions {
                allow_software: true,
                kv_precision: super::super::context::KvPrecision::Q4_64,
                memory_budget_bytes: 384 * 1024 * 1024,
                ..Default::default()
            },
            &|_, _, _, _, _| {},
        )
        .unwrap();
        let mut gs = gpu.new_sequence().unwrap();
        gs.position = 524287;
        gpu.prepare_rope_tables(&mut gs, 1).unwrap();
        let index = gs
            .forward
            .iter()
            .position(|op| matches!(op.dynamic, Dynamic::Rope))
            .unwrap();
        let input_buffer = Arc::clone(&gs.forward[index].operation.buffers[1]);
        let input: Vec<_> = (0..gpu.config.head_count * gpu.config.head_dim)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.03125)
            .collect();
        let mut expected = input.clone();
        let row = &gs.rope.as_ref().unwrap().values[..gpu.config.head_dim];
        let (cosine, sine) = row.split_at(gpu.config.head_dim / 2);
        math::rope_heads(&mut expected, gpu.config.head_dim, cosine, sine).unwrap();
        let upload = gpu.device.host(input.len() * 4).unwrap();
        upload.write(0, bytes_of_f32(&input)).unwrap();
        gs.commands.begin().unwrap();
        unsafe {
            gpu.device
                .raw
                .cmd_fill_buffer(gs.commands.raw, gs.status.raw, 0, 4, 0);
            gpu.device.raw.cmd_copy_buffer(
                gs.commands.raw,
                upload.raw,
                input_buffer.raw,
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: (input.len() * 4) as u64,
                }],
            );
        }
        gpu.record_rope_upload(&gs.commands, &gs, 1);
        gs.commands.transfer_to_compute();
        GpuModel::record_range(&gs.commands, &gs.forward[index..index + 1], 0, gs.position);
        gs.commands.compute_to_transfer();
        unsafe {
            gpu.device.raw.cmd_copy_buffer(
                gs.commands.raw,
                input_buffer.raw,
                gs.readback.raw,
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: (input.len() * 4) as u64,
                }],
            );
        }
        gs.commands.transfer_to_host();
        gs.commands.submit().unwrap();
        let mut actual = vec![0.0; input.len()];
        gs.readback.read(0, bytes_of_f32_mut(&mut actual)).unwrap();
        for (a, b) in actual.iter().zip(expected) {
            assert!(a.is_finite() && (a - b).abs() < 1e-6, "GPU{a} CPU{b}");
        }
    }

    #[test]
    #[ignore = "requires explicit Vulkan RAM KV execution"]
    fn software_vulkan_ordinary_ram_kv_preserves_history_and_gpu_parity() {
        assert_eq!(std::env::var("NEXTORA_VULKAN_TEST").as_deref(), Ok("1"));
        let source = sparse_fixture(512);
        let base = DeviceOptions {
            allow_software: true,
            kv_precision: super::super::context::KvPrecision::Q4_64,
            memory_budget_bytes: 16 * 1024 * 1024,
            host_memory_budget_bytes: 32 * 1024 * 1024,
            ..Default::default()
        };
        let gpu =
            GpuModel::load(Arc::clone(&source), 512, base.clone(), &|_, _, _, _, _| {}).unwrap();
        let ram = GpuModel::load(
            source,
            512,
            DeviceOptions {
                kv_placement: KvPlacement::Ram,
                ..base
            },
            &|_, _, _, _, _| {},
        )
        .unwrap();
        let mut gs = gpu.new_sequence().unwrap();
        let mut rs = ram.new_sequence().unwrap();
        assert!(
            rs.keys
                .iter()
                .chain(&rs.values)
                .all(|buffer| buffer.is_system_ram())
        );
        assert!(
            gs.keys
                .iter()
                .chain(&gs.values)
                .all(|buffer| !buffer.is_system_ram())
        );
        let tokens: Vec<_> = (0..256).map(|i| [2, 19, 77, 5][i % 4]).collect();
        let expected = gpu.prefill(&mut gs, &tokens).unwrap();
        let actual = ram.prefill(&mut rs, &tokens).unwrap();
        compare(&actual.logits, &expected.logits);
        compare(&actual.hidden, &expected.hidden);
        let bytes = ram.kv_plan.row_bytes * 256;
        let first = Arc::clone(&rs.keys[0]);
        let prefix = raw_gpu_prefix(&mut rs, first, bytes);
        let gpu_before = ram.device.reserved();
        let host_before = ram.device.host_reserved();
        ram.ensure_capacity(&mut rs, 512).unwrap();
        assert_eq!(ram.device.reserved(), gpu_before);
        assert!(ram.device.host_reserved() > host_before);
        let first = Arc::clone(&rs.keys[0]);
        assert_eq!(raw_gpu_prefix(&mut rs, first, bytes), prefix);
        let expected = gpu.step(&mut gs, 8).unwrap();
        let actual = ram.step(&mut rs, 8).unwrap();
        compare(&actual.logits, &expected.logits);
        compare(&actual.hidden, &expected.hidden);
        for layer in 0..gpu.config.block_count {
            let (gk, gv) = gs.read_kv(layer).unwrap();
            let (rk, rv) = rs.read_kv(layer).unwrap();
            compare(&rk, &gk);
            compare(&rv, &gv);
        }
        assert_eq!(ram.memory_stats()["kv_placement"], "ram");
        assert!(
            ram.full_context_ram_peak.load(Ordering::Relaxed)
                > ram.full_context_minimum_peak.load(Ordering::Relaxed)
        );
    }

    #[test]
    #[ignore = "requires explicit Vulkan full RAM context allocation"]
    fn software_vulkan_ordinary_ram_kv_full_capacity_probe_uses_independent_ram_budget() {
        assert_eq!(std::env::var("NEXTORA_VULKAN_TEST").as_deref(), Ok("1"));
        let gpu = GpuModel::load(
            sparse_fixture(524288),
            524288,
            DeviceOptions {
                allow_software: true,
                kv_precision: super::super::context::KvPrecision::Q4_64,
                kv_placement: KvPlacement::Ram,
                memory_budget_bytes: 8 * 1024 * 1024,
                host_memory_budget_bytes: 384 * 1024 * 1024,
                ..Default::default()
            },
            &|_, _, _, _, _| {},
        )
        .unwrap();
        let report = gpu.probe_capacity().unwrap();
        assert_eq!(report["capacity_proof"], "full_kv_allocated_and_touched");
        assert_eq!(report["context_tokens"], 524288);
        assert_eq!(report["kv_buffers_on_system_ram"], true);
        assert_eq!(report["history_tokens_processed"], 0);
        assert!(
            report["memory"]["host_live_allocation_bytes"]
                .as_u64()
                .unwrap()
                > gpu.device.budget
        );
        assert!(gpu.device.reserved() <= gpu.device.budget);
        assert!(gpu.device.host_reserved() < gpu.kv_plan.full_payload);
    }
}

#[cfg(test)]
#[path = "direct_trajectory_tests.rs"]
mod direct_trajectory_tests;

#[cfg(test)]
#[path = "direct_layer_trace_tests.rs"]
mod direct_layer_trace_tests;
