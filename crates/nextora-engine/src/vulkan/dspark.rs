//! Resident vanilla Qwen3 DSpark draft execution on native Vulkan primitives.
//!
//! Every draft block attends to the committed target prefix and all B noise
//! rows. The backbone is one recorded submission; Markov/confidence heads are
//! device computations with explicit host token selection between rows.
#[cfg(test)]
#[path = "dspark_gpu_tests.rs"]
mod tests;
use super::context::{
    Buffer, Commands, Device, Operation, Push, bytes_of_f32, bytes_of_f32_mut, float_bytes,
};
use crate::{
    dspark::{Config, Proposal},
    gguf::Gguf,
    math,
};
use anyhow::{Context, Result, ensure};
use ash::vk;
use serde::Serialize;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

struct Weight {
    buffer: Arc<Buffer>,
    width: usize,
    rows: usize,
    ty: u32,
    row_bytes: usize,
}
#[derive(Clone, Copy)]
enum Dynamic {
    Fixed,
    Anchor,
    Previous,
    Store(usize),
    Scores,
    Attention,
}
struct GraphOp {
    operation: Operation,
    dynamic: Dynamic,
}
struct Row {
    residual: Arc<Buffer>,
    query: Arc<Buffer>,
    hidden: Arc<Buffer>,
    base: Arc<Buffer>,
    head: Vec<GraphOp>,
}
#[derive(Clone, Debug, Serialize)]
struct MemoryPlan {
    weight_payload_bytes: u64,
    kv_payload_bytes: u64,
    state_payload_bytes: u64,
    transfer_payload_bytes: u64,
    minimum_device_payload_bytes: u64,
    descriptor_sets: usize,
    allocation_alignment_included: bool,
}
fn memory_plan(config: &Config, source: &Gguf, context: usize) -> Result<MemoryPlan> {
    ensure!(
        context > 0 && context <= config.max_position_embeddings,
        "GPU draft context exceeds configured positions"
    );
    let c = config;
    let h = c.hidden_size as u128;
    let q = c.query_width() as u128;
    let kv = c.kv_width() as u128;
    let b = c.block_size as u128;
    let v = c.vocab_size as u128;
    let weight = source
        .tensors
        .values()
        .try_fold(0u128, |sum, tensor| -> Result<u128> {
            let bytes = if tensor.dims.len() == 1 {
                tensor.dims[0] as u128 * 4
            } else {
                tensor.byte_len as u128
            };
            Ok(sum
                .checked_add(bytes)
                .context("GPU draft weight size overflow")?)
        })?;
    let cells = context as u128 + b;
    let cache = cells * kv * 2 * c.num_hidden_layers as u128 * 4;
    // Per-row residual/query/final hidden/base logits; shared forward/head scratch.
    let scratch = (b * (2 * h + q + v)
        + 7 * h
        + 2 * kv
        + q
        + 2 * c.intermediate_size as u128
        + 2 * c.markov_rank as u128
        + 2 * v
        + c.tap_width() as u128
        + b * c.head_dim as u128
        + cells * c.num_attention_heads as u128
        + 3)
        * 4;
    let transfer = (c.tap_width() as u128 + b * c.head_dim as u128 + v + h + 2) * 4;
    let descriptors = (24usize
        .checked_mul(c.num_hidden_layers)
        .and_then(|n| n.checked_add(12))
        .and_then(|n| n.checked_mul(c.block_size))
        .and_then(|n| n.checked_add(6 * c.num_hidden_layers + 8)))
    .context("GPU draft descriptor count overflow")?;
    ensure!(
        descriptors <= 100_000,
        "GPU draft graph exceeds the descriptor bound"
    );
    Ok(MemoryPlan {
        weight_payload_bytes: u64::try_from(weight)?,
        kv_payload_bytes: u64::try_from(cache)?,
        state_payload_bytes: u64::try_from(cache + scratch)?,
        transfer_payload_bytes: u64::try_from(transfer)?,
        minimum_device_payload_bytes: u64::try_from(weight + cache + scratch)?,
        descriptor_sets: descriptors,
        allocation_alignment_included: false,
    })
}
pub(crate) struct GpuDraft {
    device: Arc<Device>,
    source: Arc<Gguf>,
    config: Config,
    context: usize,
    weights: BTreeMap<String, Weight>,
    rope: Vec<f32>,
    owner: Arc<()>,
    plan: MemoryPlan,
    backbone_submissions: AtomicU64,
    head_submissions: AtomicU64,
    context_submissions: AtomicU64,
}
pub(crate) struct GpuState {
    // Command resources are destroyed before their descriptor/buffer leases.
    commands: Commands,
    owner: Arc<()>,
    position: usize,
    context: usize,
    poisoned: bool,
    context_graph: Vec<GraphOp>,
    block_graph: Vec<GraphOp>,
    rows: Vec<Row>,
    keys: Vec<Arc<Buffer>>,
    values: Vec<Arc<Buffer>>,
    status: Arc<Buffer>,
    context_input: Arc<Buffer>,
    upload: Arc<Buffer>,
    rope_buffer: Arc<Buffer>,
    rope_upload: Arc<Buffer>,
    rope_values: Vec<f32>,
    readback: Arc<Buffer>,
    logits: Arc<Buffer>,
    confidence: Arc<Buffer>,
    vocabulary: usize,
    hidden: usize,
}
impl GpuState {
    pub(crate) fn capacity_bytes(&self) -> usize {
        self.keys
            .iter()
            .chain(&self.values)
            .map(|b| b.size as usize)
            .sum()
    }
    fn status_offset(&self) -> usize {
        (self.vocabulary + self.hidden + 1) * 4
    }
}
impl GpuDraft {
    pub(crate) fn load(
        source: Arc<Gguf>,
        config: Config,
        context: usize,
        device: Arc<Device>,
        rope: Vec<f32>,
    ) -> Result<Self> {
        config.validate()?;
        ensure!(
            rope.len() == config.head_dim / 2,
            "GPU draft RoPE frequency count differs from head geometry"
        );
        math::finite(&rope, "GPU draft RoPE frequencies")?;
        let plan = memory_plan(&config, &source, context)?;
        ensure!(
            plan.minimum_device_payload_bytes <= device.budget.saturating_sub(device.reserved()),
            "resident DSpark weights and full-context state need at least {} additional GPU bytes; shared budget has {} available (alignment and transfers can require more)",
            plan.minimum_device_payload_bytes,
            device.budget.saturating_sub(device.reserved())
        );
        let capacity = context
            .checked_add(config.block_size)
            .context("GPU draft context overflow")?;
        ensure!(
            capacity <= device.properties.limits.max_compute_work_group_count[0] as usize,
            "GPU draft attention context exceeds this adapter's token dispatch limit"
        );
        let maximum = device.properties.limits.max_storage_buffer_range as u64;
        for tensor in source.tensors.values() {
            let bytes = if tensor.dims.len() == 1 {
                tensor.dims[0]
                    .checked_mul(4)
                    .context("draft vector size overflow")?
            } else {
                tensor.byte_len as u64
            };
            ensure!(
                bytes <= maximum,
                "DSpark tensor {} requires {bytes} bytes in one storage buffer; adapter limit is {maximum}",
                tensor.name
            );
        }
        ensure!(
            (capacity as u128 * config.kv_width() as u128 * 4) <= maximum as u128
                && (capacity as u128 * config.num_attention_heads as u128 * 4) <= maximum as u128,
            "DSpark context cache or attention scratch exceeds the adapter buffer limit"
        );
        let mut weights = BTreeMap::new();
        for (name, info) in &source.tensors {
            let tensor = source.tensor(name)?;
            let vector = info.dims.len() == 1;
            let buffer = if vector {
                let values = tensor.row(0)?;
                math::finite(&values, name)?;
                device.upload(bytes_of_f32(&values))?
            } else {
                device.upload(tensor.bytes())?
            };
            weights.insert(
                name.clone(),
                Weight {
                    buffer,
                    width: tensor.width(),
                    rows: tensor.rows(),
                    ty: if vector { 0 } else { info.ty.id() },
                    row_bytes: if vector {
                        tensor.width() * 4
                    } else {
                        info.ty.row_bytes(tensor.width())?
                    },
                },
            );
        }
        Ok(Self {
            device,
            source,
            config,
            context,
            weights,
            rope,
            owner: Arc::new(()),
            plan,
            backbone_submissions: AtomicU64::new(0),
            head_submissions: AtomicU64::new(0),
            context_submissions: AtomicU64::new(0),
        })
    }
    pub(crate) fn report(&self) -> Value {
        json!({"backend":"native_resident_vulkan","backbone":"full fixed-block bidirectional attention",
            "head_execution":"GPU Markov/confidence; host token selector","cpu_projection_fallbacks":0,
            "context_cache":"resident_f32","weight_storage":"source F32/F16/BF16; norm vectors expanded to F32",
            "memory_plan":self.plan,"backbone_submissions":self.backbone_submissions.load(Ordering::Relaxed),
            "head_submissions":self.head_submissions.load(Ordering::Relaxed),
            "context_append_submissions":self.context_submissions.load(Ordering::Relaxed),
            "shared_device":self.device.stats(),"adapter":self.device.info(),"hardware_performance_verified":false})
    }
    fn weight(&self, name: &str) -> Result<&Weight> {
        self.weights
            .get(name)
            .with_context(|| format!("missing GPU DSpark weight {name}"))
    }
    pub(crate) fn new_state(&self, context: usize) -> Result<GpuState> {
        ensure!(
            context > 0 && context <= self.context,
            "GPU draft state exceeds admitted context"
        );
        let plan = memory_plan(&self.config, &self.source, context)?;
        ensure!(
            plan.state_payload_bytes <= self.device.budget.saturating_sub(self.device.reserved()),
            "GPU draft state exceeds remaining shared allocation budget"
        );
        let c = &self.config;
        let capacity = context + c.block_size;
        let storage = |n: usize| self.device.storage(float_bytes(n)?);
        let mut commands = Commands::new(self.device.clone(), plan.descriptor_sets)?;
        let status = storage(1)?;
        let dummy = storage(1)?;
        let normalized = storage(c.hidden_size)?;
        let key = storage(c.kv_width())?;
        let value = storage(c.kv_width())?;
        let attention = storage(c.query_width())?;
        let projected = storage(c.hidden_size)?;
        let gate = storage(c.intermediate_size)?;
        let up = storage(c.intermediate_size)?;
        let markov = storage(c.markov_rank)?;
        let bias = storage(c.vocab_size)?;
        let logits = storage(c.vocab_size)?;
        let features = storage(
            c.hidden_size
                + if c.confidence_head_with_markov == Some(true) {
                    c.markov_rank
                } else {
                    0
                },
        )?;
        let confidence = storage(1)?;
        let context_input = storage(c.tap_width())?;
        let context_projected = storage(c.hidden_size)?;
        let context_normalized = storage(c.hidden_size)?;
        let scores = storage(capacity * c.num_attention_heads)?;
        let rope_buffer = storage(c.block_size * c.head_dim)?;
        let rope_upload = self.device.host(float_bytes(c.block_size * c.head_dim)?)?;
        let upload = self.device.host(float_bytes(c.tap_width())?)?;
        let readback = self
            .device
            .host(float_bytes(c.vocab_size + c.hidden_size + 2)?)?;
        let mut keys = Vec::new();
        let mut values = Vec::new();
        for _ in 0..c.num_hidden_layers {
            keys.push(storage(capacity * c.kv_width())?);
            values.push(storage(capacity * c.kv_width())?);
        }
        let mut rows = Vec::new();
        for _ in 0..c.block_size {
            rows.push(Row {
                residual: storage(c.hidden_size)?,
                query: storage(c.query_width())?,
                hidden: storage(c.hidden_size)?,
                base: storage(c.vocab_size)?,
                head: Vec::new(),
            });
        }
        let mut build = Builder {
            model: self,
            commands: &mut commands,
            dummy: &dummy,
            status: &status,
        };
        let mut context_graph = Vec::new();
        let mut block_graph = Vec::new();
        build.matrix(
            &mut context_graph,
            "fc.weight",
            &context_input,
            &context_projected,
        )?;
        build.norm(
            &mut context_graph,
            "hidden_norm.weight",
            &context_projected,
            &context_normalized,
            c.hidden_size,
            1,
        )?;
        for layer in 0..c.num_hidden_layers {
            let name = |suffix: &str| format!("layers.{layer}.{suffix}");
            build.matrix(
                &mut context_graph,
                &name("self_attn.k_proj.weight"),
                &context_normalized,
                &key,
            )?;
            build.matrix(
                &mut context_graph,
                &name("self_attn.v_proj.weight"),
                &context_normalized,
                &value,
            )?;
            build.norm(
                &mut context_graph,
                &name("self_attn.k_norm.weight"),
                &key,
                &key,
                c.head_dim,
                c.num_key_value_heads,
            )?;
            build.rope(
                &mut context_graph,
                &key,
                &rope_buffer,
                c.num_key_value_heads,
                0,
            )?;
            build.store(
                &mut context_graph,
                &key,
                &value,
                &keys[layer],
                &values[layer],
                0,
            )?;
        }
        for (row, buffers) in rows.iter().enumerate() {
            build.embedding(
                &mut block_graph,
                "embed_tokens.weight",
                &buffers.residual,
                if row == 0 { 0 } else { c.mask_token_id },
                if row == 0 {
                    Dynamic::Anchor
                } else {
                    Dynamic::Fixed
                },
            )?;
        }
        for layer in 0..c.num_hidden_layers {
            let name = |suffix: &str| format!("layers.{layer}.{suffix}");
            for (row, buffers) in rows.iter().enumerate() {
                build.norm(
                    &mut block_graph,
                    &name("input_layernorm.weight"),
                    &buffers.residual,
                    &normalized,
                    c.hidden_size,
                    1,
                )?;
                build.matrix(
                    &mut block_graph,
                    &name("self_attn.q_proj.weight"),
                    &normalized,
                    &buffers.query,
                )?;
                build.matrix(
                    &mut block_graph,
                    &name("self_attn.k_proj.weight"),
                    &normalized,
                    &key,
                )?;
                build.matrix(
                    &mut block_graph,
                    &name("self_attn.v_proj.weight"),
                    &normalized,
                    &value,
                )?;
                build.norm(
                    &mut block_graph,
                    &name("self_attn.q_norm.weight"),
                    &buffers.query,
                    &buffers.query,
                    c.head_dim,
                    c.num_attention_heads,
                )?;
                build.norm(
                    &mut block_graph,
                    &name("self_attn.k_norm.weight"),
                    &key,
                    &key,
                    c.head_dim,
                    c.num_key_value_heads,
                )?;
                build.rope(
                    &mut block_graph,
                    &buffers.query,
                    &rope_buffer,
                    c.num_attention_heads,
                    row,
                )?;
                build.rope(
                    &mut block_graph,
                    &key,
                    &rope_buffer,
                    c.num_key_value_heads,
                    row,
                )?;
                build.store(
                    &mut block_graph,
                    &key,
                    &value,
                    &keys[layer],
                    &values[layer],
                    row,
                )?;
            }
            // No row attends until every noise K/V for this layer is present.
            for buffers in &rows {
                build.attention(
                    &mut block_graph,
                    &buffers.query,
                    &keys[layer],
                    &values[layer],
                    &scores,
                    &attention,
                    capacity,
                )?;
                build.matrix(
                    &mut block_graph,
                    &name("self_attn.o_proj.weight"),
                    &attention,
                    &projected,
                )?;
                build.add(
                    &mut block_graph,
                    &buffers.residual,
                    &projected,
                    &buffers.residual,
                    c.hidden_size,
                )?;
                build.norm(
                    &mut block_graph,
                    &name("post_attention_layernorm.weight"),
                    &buffers.residual,
                    &normalized,
                    c.hidden_size,
                    1,
                )?;
                build.matrix(
                    &mut block_graph,
                    &name("mlp.gate_proj.weight"),
                    &normalized,
                    &gate,
                )?;
                build.matrix(
                    &mut block_graph,
                    &name("mlp.up_proj.weight"),
                    &normalized,
                    &up,
                )?;
                build.swiglu(&mut block_graph, &gate, &up, c.intermediate_size)?;
                build.matrix(
                    &mut block_graph,
                    &name("mlp.down_proj.weight"),
                    &gate,
                    &projected,
                )?;
                build.add(
                    &mut block_graph,
                    &buffers.residual,
                    &projected,
                    &buffers.residual,
                    c.hidden_size,
                )?;
            }
        }
        for buffers in &mut rows {
            build.norm(
                &mut block_graph,
                "norm.weight",
                &buffers.residual,
                &buffers.hidden,
                c.hidden_size,
                1,
            )?;
            build.matrix(
                &mut block_graph,
                "lm_head.weight",
                &buffers.hidden,
                &buffers.base,
            )?;
            build.embedding(
                &mut buffers.head,
                "markov_head.markov_w1.weight",
                &markov,
                0,
                Dynamic::Previous,
            )?;
            build.matrix(
                &mut buffers.head,
                "markov_head.markov_w2.weight",
                &markov,
                &bias,
            )?;
            build.add(
                &mut buffers.head,
                &buffers.base,
                &bias,
                &logits,
                c.vocab_size,
            )?;
            if c.enable_confidence_head {
                build.copy(
                    &mut buffers.head,
                    &buffers.hidden,
                    &features,
                    c.hidden_size,
                    0,
                )?;
                if c.confidence_head_with_markov == Some(true) {
                    build.copy(
                        &mut buffers.head,
                        &markov,
                        &features,
                        c.markov_rank,
                        c.hidden_size,
                    )?;
                }
                build.matrix(
                    &mut buffers.head,
                    "confidence_head.proj.weight",
                    &features,
                    &confidence,
                )?;
                build.add(
                    &mut buffers.head,
                    &confidence,
                    &self.weight("confidence_head.proj.bias")?.buffer,
                    &confidence,
                    1,
                )?;
            }
        }
        Ok(GpuState {
            commands,
            owner: self.owner.clone(),
            position: 0,
            context,
            poisoned: false,
            context_graph,
            block_graph,
            rows,
            keys,
            values,
            status,
            context_input,
            upload,
            rope_buffer,
            rope_upload,
            rope_values: vec![0.0; c.block_size * c.head_dim],
            readback,
            logits,
            confidence,
            vocabulary: c.vocab_size,
            hidden: c.hidden_size,
        })
    }
    fn check_state(&self, state: &GpuState) -> Result<()> {
        ensure!(
            Arc::ptr_eq(&self.owner, &state.owner),
            "GPU draft state belongs to another model"
        );
        ensure!(
            !state.poisoned,
            "GPU draft execution failed; recreate its state"
        );
        Ok(())
    }
    #[cfg(test)]
    pub(crate) fn rewind(&self, state: &mut GpuState, position: usize) -> Result<()> {
        self.check_state(state)?;
        ensure!(
            position <= state.position,
            "GPU draft rollback cannot advance the prefix"
        );
        state.position = position;
        Ok(())
    }
    fn prepare_rope(&self, state: &mut GpuState, rows: usize) -> Result<()> {
        let half = self.config.head_dim / 2;
        for row in 0..rows {
            let angles = &mut state.rope_values
                [row * self.config.head_dim..(row + 1) * self.config.head_dim];
            let (cos, sin) = angles.split_at_mut(half);
            math::rope_angles(state.position + row, &self.rope, cos, sin)?;
        }
        state.rope_upload.write(
            0,
            bytes_of_f32(&state.rope_values[..rows * self.config.head_dim]),
        )?;
        Ok(())
    }
    fn begin(&self, state: &mut GpuState, rope_rows: usize, copy_context: bool) -> Result<()> {
        self.prepare_rope(state, rope_rows)?;
        state.commands.begin()?;
        unsafe {
            self.device
                .raw
                .cmd_fill_buffer(state.commands.raw, state.status.raw, 0, 4, 0);
            self.device.raw.cmd_copy_buffer(
                state.commands.raw,
                state.rope_upload.raw,
                state.rope_buffer.raw,
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: (rope_rows * self.config.head_dim * 4) as u64,
                }],
            );
            if copy_context {
                self.device.raw.cmd_copy_buffer(
                    state.commands.raw,
                    state.upload.raw,
                    state.context_input.raw,
                    &[vk::BufferCopy {
                        src_offset: 0,
                        dst_offset: 0,
                        size: (self.config.tap_width() * 4) as u64,
                    }],
                );
            }
        }
        state.commands.transfer_to_compute();
        Ok(())
    }
    fn record(
        &self,
        commands: &Commands,
        graph: &[GraphOp],
        position: usize,
        anchor: u32,
        previous: u32,
    ) {
        for op in graph {
            let mut push = op.operation.push.clone();
            let mut groups = op.operation.groups;
            match op.dynamic {
                Dynamic::Fixed => {}
                Dynamic::Anchor => push.0[2] = anchor,
                Dynamic::Previous => push.0[2] = previous,
                Dynamic::Store(row) => push.0[2] = (position + row) as u32,
                Dynamic::Scores => {
                    push.0[1] = (position + self.config.block_size) as u32;
                    groups[0] = (position + self.config.block_size) as u32;
                }
                Dynamic::Attention => push.0[1] = (position + self.config.block_size) as u32,
            }
            commands.record(&op.operation, &push, groups);
        }
    }
    fn status_copy(&self, state: &GpuState) {
        unsafe {
            self.device.raw.cmd_copy_buffer(
                state.commands.raw,
                state.status.raw,
                state.readback.raw,
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: state.status_offset() as u64,
                    size: 4,
                }],
            );
        }
    }
    fn read_status(&self, state: &GpuState) -> Result<()> {
        let mut status = [0; 4];
        state.readback.read(state.status_offset(), &mut status)?;
        self.device.readbacks.fetch_add(4, Ordering::Relaxed);
        ensure!(
            u32::from_ne_bytes(status) == 0,
            "GPU DSpark produced a non-finite intermediate"
        );
        Ok(())
    }
    pub(crate) fn append_target(&self, state: &mut GpuState, taps: &[f32]) -> Result<()> {
        self.check_state(state)?;
        ensure!(
            state.position < state.context && taps.len() == self.config.tap_width(),
            "GPU draft target feature or context exceeds geometry"
        );
        math::finite(taps, "GPU target feature")?;
        state.upload.write(0, bytes_of_f32(taps))?;
        let result = (|| {
            self.begin(state, 1, true)?;
            self.record(&state.commands, &state.context_graph, state.position, 0, 0);
            state.commands.compute_to_transfer();
            self.status_copy(state);
            state.commands.transfer_to_host();
            state.commands.submit()?;
            self.context_submissions.fetch_add(1, Ordering::Relaxed);
            self.read_status(state)
        })();
        match result {
            Ok(()) => {
                state.position += 1;
                Ok(())
            }
            Err(error) => {
                state.poisoned = true;
                Err(error)
            }
        }
    }
    pub(crate) fn propose(
        &self,
        state: &mut GpuState,
        anchor: u32,
        limit: usize,
        threshold: f32,
        capture: bool,
        select: &mut dyn FnMut(&[f32]) -> Result<u32>,
    ) -> Result<Proposal> {
        self.check_state(state)?;
        let c = &self.config;
        ensure!(
            (anchor as usize) < c.vocab_size && (1..=c.block_size).contains(&limit),
            "GPU draft anchor or count is invalid"
        );
        ensure!(
            threshold.is_finite()
                && (0.0..=1.0).contains(&threshold)
                && (threshold == 0.0 || c.enable_confidence_head),
            "GPU draft confidence threshold is invalid"
        );
        ensure!(
            state
                .position
                .checked_add(c.block_size)
                .is_some_and(|n| n <= c.max_position_embeddings),
            "full GPU draft block exceeds position limit"
        );
        let result = (|| -> Result<Proposal> {
            self.begin(state, c.block_size, false)?;
            self.record(
                &state.commands,
                &state.block_graph,
                state.position,
                anchor,
                0,
            );
            state.commands.compute_to_transfer();
            self.status_copy(state);
            state.commands.transfer_to_host();
            state.commands.submit()?;
            self.backbone_submissions.fetch_add(1, Ordering::Relaxed);
            self.read_status(state)?;
            let mut proposal = Proposal {
                tokens: Vec::new(),
                confidence_logits: Vec::new(),
                hidden: Vec::new(),
                logits: Vec::new(),
            };
            let mut previous = anchor;
            let mut permitted = limit;
            for row in 0..c.block_size {
                state.commands.begin()?;
                unsafe {
                    self.device
                        .raw
                        .cmd_fill_buffer(state.commands.raw, state.status.raw, 0, 4, 0);
                }
                state.commands.transfer_to_compute();
                self.record(
                    &state.commands,
                    &state.rows[row].head,
                    state.position,
                    anchor,
                    previous,
                );
                state.commands.compute_to_transfer();
                unsafe {
                    self.device.raw.cmd_copy_buffer(
                        state.commands.raw,
                        state.logits.raw,
                        state.readback.raw,
                        &[vk::BufferCopy {
                            src_offset: 0,
                            dst_offset: 0,
                            size: (c.vocab_size * 4) as u64,
                        }],
                    );
                    if capture {
                        self.device.raw.cmd_copy_buffer(
                            state.commands.raw,
                            state.rows[row].hidden.raw,
                            state.readback.raw,
                            &[vk::BufferCopy {
                                src_offset: 0,
                                dst_offset: (c.vocab_size * 4) as u64,
                                size: (c.hidden_size * 4) as u64,
                            }],
                        );
                    }
                    if c.enable_confidence_head {
                        self.device.raw.cmd_copy_buffer(
                            state.commands.raw,
                            state.confidence.raw,
                            state.readback.raw,
                            &[vk::BufferCopy {
                                src_offset: 0,
                                dst_offset: ((c.vocab_size + c.hidden_size) * 4) as u64,
                                size: 4,
                            }],
                        );
                    }
                }
                self.status_copy(state);
                state.commands.transfer_to_host();
                state.commands.submit()?;
                self.head_submissions.fetch_add(1, Ordering::Relaxed);
                self.read_status(state)?;
                let mut logits = vec![0.0; c.vocab_size];
                state.readback.read(0, bytes_of_f32_mut(&mut logits))?;
                math::finite(&logits, "GPU DSpark logits")?;
                self.device
                    .readbacks
                    .fetch_add((c.vocab_size * 4) as u64, Ordering::Relaxed);
                if c.enable_confidence_head {
                    let mut confidence = [0.0];
                    state.readback.read(
                        (c.vocab_size + c.hidden_size) * 4,
                        bytes_of_f32_mut(&mut confidence),
                    )?;
                    math::finite(&confidence, "GPU DSpark confidence")?;
                    proposal.confidence_logits.push(confidence[0]);
                    self.device.readbacks.fetch_add(4, Ordering::Relaxed);
                    if 1.0 / (1.0 + (-confidence[0]).exp()) < threshold {
                        permitted = permitted.min(row);
                    }
                }
                previous = select(&logits)?;
                ensure!(
                    (previous as usize) < c.vocab_size,
                    "GPU draft selector returned a token outside vocabulary"
                );
                proposal.tokens.push(previous);
                if capture {
                    let mut hidden = vec![0.0; c.hidden_size];
                    state
                        .readback
                        .read(c.vocab_size * 4, bytes_of_f32_mut(&mut hidden))?;
                    math::finite(&hidden, "GPU DSpark hidden")?;
                    self.device
                        .readbacks
                        .fetch_add((c.hidden_size * 4) as u64, Ordering::Relaxed);
                    proposal.hidden.push(hidden);
                    proposal.logits.push(logits);
                }
            }
            proposal.tokens.truncate(permitted);
            Ok(proposal)
        })();
        // Noise K/V lives only after position. No committed row is overwritten.
        // Failed device execution is never retried through the CPU reference.
        if result.is_err() {
            state.poisoned = true;
        }
        result
    }
}
struct Builder<'a> {
    model: &'a GpuDraft,
    commands: &'a mut Commands,
    dummy: &'a Arc<Buffer>,
    status: &'a Arc<Buffer>,
}
impl Builder<'_> {
    fn emit(
        &mut self,
        graph: &mut Vec<GraphOp>,
        push: Push,
        weight: &Arc<Buffer>,
        a: &Arc<Buffer>,
        b: &Arc<Buffer>,
        output: &Arc<Buffer>,
        state: &Arc<Buffer>,
        groups: [usize; 3],
        dynamic: Dynamic,
    ) -> Result<()> {
        let buffers = [
            weight.clone(),
            a.clone(),
            b.clone(),
            output.clone(),
            state.clone(),
            self.dummy.clone(),
            self.status.clone(),
        ];
        graph.push(GraphOp {
            operation: self.commands.operation(push, buffers, groups)?,
            dynamic,
        });
        Ok(())
    }
    fn matrix(
        &mut self,
        graph: &mut Vec<GraphOp>,
        name: &str,
        input: &Arc<Buffer>,
        output: &Arc<Buffer>,
    ) -> Result<()> {
        let w = self.model.weight(name)?;
        let groups = self.commands.groups(w.rows)?;
        self.emit(
            graph,
            Push::new(0)
                .n(0, w.width)?
                .n(1, w.rows)?
                .n(2, w.ty as usize)?
                .n(3, w.row_bytes)?
                .n(4, 1)?,
            &w.buffer,
            input,
            self.dummy,
            output,
            self.dummy,
            groups,
            Dynamic::Fixed,
        )
    }
    fn norm(
        &mut self,
        graph: &mut Vec<GraphOp>,
        name: &str,
        input: &Arc<Buffer>,
        output: &Arc<Buffer>,
        width: usize,
        heads: usize,
    ) -> Result<()> {
        let groups = self.commands.groups(heads)?;
        self.emit(
            graph,
            Push::new(1)
                .n(0, width)?
                .n(1, heads)?
                .f(0, self.model.config.rms_norm_eps),
            &self.model.weight(name)?.buffer,
            input,
            self.dummy,
            output,
            self.dummy,
            groups,
            Dynamic::Fixed,
        )
    }
    fn rope(
        &mut self,
        graph: &mut Vec<GraphOp>,
        input: &Arc<Buffer>,
        angles: &Arc<Buffer>,
        heads: usize,
        row: usize,
    ) -> Result<()> {
        let dim = self.model.config.head_dim;
        let groups = self.commands.groups((heads * (dim / 2)).div_ceil(128))?;
        let mut push = Push::new(2).n(0, dim)?.n(1, heads)?.flags(256);
        push.0[10] = u32::try_from(row * dim)?;
        self.emit(
            graph,
            push,
            self.dummy,
            input,
            angles,
            input,
            self.dummy,
            groups,
            Dynamic::Fixed,
        )
    }
    fn store(
        &mut self,
        graph: &mut Vec<GraphOp>,
        key: &Arc<Buffer>,
        value: &Arc<Buffer>,
        keys: &Arc<Buffer>,
        values: &Arc<Buffer>,
        row: usize,
    ) -> Result<()> {
        let width = self.model.config.kv_width();
        let groups = self.commands.groups(width.div_ceil(128))?;
        self.emit(
            graph,
            Push::new(3).n(0, width)?,
            self.dummy,
            key,
            value,
            keys,
            values,
            groups,
            Dynamic::Store(row),
        )
    }
    fn embedding(
        &mut self,
        graph: &mut Vec<GraphOp>,
        name: &str,
        output: &Arc<Buffer>,
        token: u32,
        dynamic: Dynamic,
    ) -> Result<()> {
        let w = self.model.weight(name)?;
        let groups = self.commands.groups(w.width.div_ceil(128))?;
        self.emit(
            graph,
            Push::new(9)
                .n(0, w.width)?
                .n(1, token as usize)?
                .n(2, w.ty as usize)?
                .n(3, w.row_bytes)?,
            &w.buffer,
            self.dummy,
            self.dummy,
            output,
            self.dummy,
            groups,
            dynamic,
        )
    }
    fn attention(
        &mut self,
        graph: &mut Vec<GraphOp>,
        query: &Arc<Buffer>,
        keys: &Arc<Buffer>,
        values: &Arc<Buffer>,
        scores: &Arc<Buffer>,
        output: &Arc<Buffer>,
        capacity: usize,
    ) -> Result<()> {
        let c = &self.model.config;
        let push = Push::new(4)
            .n(0, 1)?
            .n(1, c.num_attention_heads)?
            .n(2, c.num_key_value_heads)?
            .n(3, c.head_dim)?
            .n(4, capacity)?;
        self.emit(
            graph,
            push,
            self.dummy,
            query,
            keys,
            scores,
            self.dummy,
            [1, c.num_attention_heads, 1],
            Dynamic::Scores,
        )?;
        let groups = self.commands.groups(c.num_attention_heads)?;
        self.emit(
            graph,
            Push::new(5)
                .n(0, 1)?
                .n(1, c.num_attention_heads)?
                .n(2, c.num_key_value_heads)?
                .n(3, c.head_dim)?
                .n(4, capacity)?,
            self.dummy,
            scores,
            values,
            output,
            self.dummy,
            groups,
            Dynamic::Attention,
        )
    }
    fn add(
        &mut self,
        graph: &mut Vec<GraphOp>,
        a: &Arc<Buffer>,
        b: &Arc<Buffer>,
        out: &Arc<Buffer>,
        width: usize,
    ) -> Result<()> {
        let groups = self.commands.groups(width.div_ceil(128))?;
        self.emit(
            graph,
            Push::new(7).n(0, width)?,
            self.dummy,
            a,
            b,
            out,
            self.dummy,
            groups,
            Dynamic::Fixed,
        )
    }
    fn swiglu(
        &mut self,
        graph: &mut Vec<GraphOp>,
        gate: &Arc<Buffer>,
        up: &Arc<Buffer>,
        width: usize,
    ) -> Result<()> {
        let groups = self.commands.groups(width.div_ceil(128))?;
        self.emit(
            graph,
            Push::new(6).n(0, width)?,
            self.dummy,
            gate,
            up,
            gate,
            self.dummy,
            groups,
            Dynamic::Fixed,
        )
    }
    fn copy(
        &mut self,
        graph: &mut Vec<GraphOp>,
        input: &Arc<Buffer>,
        output: &Arc<Buffer>,
        width: usize,
        destination: usize,
    ) -> Result<()> {
        let groups = self.commands.groups(width.div_ceil(128))?;
        let mut push = Push::new(12).n(0, width)?;
        push.0[12] = u32::try_from(destination)?;
        self.emit(
            graph,
            push,
            self.dummy,
            input,
            self.dummy,
            output,
            self.dummy,
            groups,
            Dynamic::Fixed,
        )
    }
}
