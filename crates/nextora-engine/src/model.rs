//! Independent Qwen model execution and an explicit matrix-executor boundary.
//!
//! This module uses the published model equations, not another inference engine:
//! https://github.com/huggingface/transformers/tree/main/src/transformers/models/qwen3
//! https://github.com/huggingface/transformers/tree/main/src/transformers/models/qwen3_moe
//! GGUF names/layout follow https://github.com/ggml-org/ggml/blob/master/docs/gguf.md.
//! No code from those implementations or RustingStrata is copied into this module.
//!
//! Immutable weights remain mapped in their original storage format. Only small
//! normalization vectors are expanded at load. Each request owns its KV state and
//! reusable scratch buffers. Qwen3.8 text execution is implemented in qwen38.rs.
//! An explicit executor may accelerate matrix projections; sequence/nonlinear
//! operations here remain on the host. Ordinary attention models expose bounded
//! verification and KV rollback for experimental greedy speculative decoding.

use crate::gguf::{Gguf, Tensor, Value};
use crate::math;
use crate::qwen38::{Qwen38, Qwen38State};
use crate::qwen35::{Qwen35, Qwen35State};
use crate::olmicro::{Olmicro, OlmicroState};
use crate::inkling::{Inkling, InklingState};
use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;
use std::collections::BTreeSet;
use std::sync::Arc;

#[cfg(test)]
#[path = "target_tap_tests.rs"]
pub(crate) mod target_tap_tests;

/// Matrix projection boundary used by the CPU and explicit hybrid Vulkan paths.
/// Implementations may retain immutable tensors using Tensor::cache_key().
pub trait MatvecExecutor: Send + Sync + std::fmt::Debug {
    fn matvec(&self, tensor: &Tensor<'_>, input: &[f32], output: &mut [f32]) -> Result<()>;
    fn name(&self) -> &'static str;

    /// The input is already signed/permuted, but not rotated. Default CPU
    /// implementation; GPU executors may perform the FWHT before projection.
    fn matvec_prism(&self, tensor: &Tensor<'_>, input: &[f32], block: usize, output: &mut [f32]) -> Result<()> {
        ensure!(block.is_power_of_two() && input.len() % block == 0, "invalid Prism activation geometry");
        let mut rotated = input.to_vec();
        crate::prism::hadamard(&mut rotated, block);
        math::finite(&rotated, "Prism activation")?;
        self.matvec(tensor, &rotated, output)
    }

    /// Execute every routed expert and merge in selection order. An accelerator
    /// can batch these dependent projections without changing model semantics.
    fn routed_moe(
        &self,
        experts: &[RoutedExpert<'_>],
        input: &[f32],
        scratch: &mut MoeScratch<'_>,
        _admit: bool,
    ) -> Result<()> {
        scratch.output.fill(0.0);
        for expert in experts {
            self.matvec(&expert.gate, input, scratch.gate)?;
            self.matvec(&expert.up, input, scratch.up)?;
            math::swiglu(scratch.gate, scratch.up)?;
            self.matvec(&expert.down, scratch.gate, scratch.expert_output)?;
            for (sum, value) in scratch.output.iter_mut().zip(scratch.expert_output.iter()) {
                *sum += expert.weight * value;
            }
        }
        math::finite(scratch.output, "routed expert mixture")
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RoutedExpert<'a> {
    pub gate: Tensor<'a>,
    pub up: Tensor<'a>,
    pub down: Tensor<'a>,
    pub weight: f32,
}

pub struct MoeScratch<'a> {
    pub gate: &'a mut [f32],
    pub up: &'a mut [f32],
    pub expert_output: &'a mut [f32],
    pub output: &'a mut [f32],
}

#[derive(Debug, Default)]
pub struct CpuMatvec;
impl MatvecExecutor for CpuMatvec {
    fn matvec(&self, tensor: &Tensor<'_>, input: &[f32], output: &mut [f32]) -> Result<()> {
        tensor.matvec_into(input, output)
    }
    fn name(&self) -> &'static str {
        "cpu"
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Config {
    pub architecture: String,
    pub block_count: usize,
    pub embedding_length: usize,
    pub head_count: usize,
    pub head_count_kv: usize,
    pub head_dim: usize,
    pub rope_dimension_count: usize,
    pub rope_base: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rope_scaling: Option<crate::rope::YarnScaling>,
    pub rms_epsilon: f32,
    pub vocab_size: usize,
    pub context_length: usize,
    pub training_context_length: usize,
    pub feed_forward_length: usize,
    pub expert_count: usize,
    pub experts_per_token: usize,
    pub expert_feed_forward_length: usize,
    pub normalize_expert_weights: bool,
    pub expert_weights_scale: f32,
}

impl Config {
    pub fn rope_frequencies(&self) -> Result<Vec<f32>> {
        match &self.rope_scaling {
            Some(scaling) => scaling.inverse_frequencies(self.rope_dimension_count, self.rope_base),
            None => math::rope_inverse_frequencies(self.rope_dimension_count, self.rope_base),
        }
    }

    pub fn rope_attention_factor(&self) -> f32 {
        self.rope_scaling.as_ref().map_or(1.0, |scaling| scaling.attention_factor)
    }
}

#[derive(Debug)]
enum FeedForward {
    Dense {
        gate: String,
        up: String,
        down: String,
    },
    Moe {
        router: String,
        gate: String,
        up: String,
        down: String,
        selection_bias: Option<Vec<f32>>,
        shared: Option<SharedExpert>,
    },
}

#[derive(Debug)]
struct SharedExpert {
    gate: String,
    up: String,
    down: String,
    width: usize,
}

#[derive(Debug)]
struct Layer {
    attention_norm: Vec<f32>,
    query_norm: Vec<f32>,
    key_norm: Vec<f32>,
    feed_forward_norm: Vec<f32>,
    query: String,
    key: String,
    value: String,
    attention_output: String,
    attention_gate: Option<String>,
    feed_forward: FeedForward,
}

/// The model is immutable after load and can be shared between CPU requests.
/// CPU concurrency is ordinary host computation, not simultaneous GPU decoding.
#[derive(Debug)]
pub struct Model {
    source: Arc<Gguf>,
    executor: Arc<dyn MatvecExecutor>,
    qwen38: Option<Qwen38>,
    qwen35: Option<Qwen35>,
    olmicro: Option<Olmicro>,
    inkling: Option<Inkling>,
    config: Config,
    layers: Vec<Layer>,
    output_norm: Vec<f32>,
    output_tensor: String,
    rope_inverse: Vec<f32>,
    owner: Arc<()>,
}

#[derive(Debug, Default)]
struct Kv {
    packed: Option<crate::host_kv::Cache>,
    keys: Vec<f32>,
    values: Vec<f32>,
}

#[derive(Debug)]
struct Scratch {
    residual: Vec<f32>,
    normalized: Vec<f32>,
    query: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    attention: Vec<f32>,
    attention_gate: Vec<f32>,
    projected: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    expert_output: Vec<f32>,
    router: Vec<f32>,
    selected: Vec<(usize, f32)>,
    router_probabilities: Vec<f32>,
    attention_scores: Vec<f32>,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
}

impl Scratch {
    fn new(c: &Config) -> Self {
        let ffn = if c.expert_count == 0 {
            c.feed_forward_length
        } else {
            c.expert_feed_forward_length
        };
        Self {
            residual: vec![0.0; c.embedding_length],
            normalized: vec![0.0; c.embedding_length],
            query: vec![0.0; c.head_count * c.head_dim],
            key: vec![0.0; c.head_count_kv * c.head_dim],
            value: vec![0.0; c.head_count_kv * c.head_dim],
            attention: vec![0.0; c.head_count * c.head_dim],
            attention_gate: if c.architecture == "minicpm5_moe" { vec![0.0; c.head_count * c.head_dim] } else { Vec::new() },
            projected: vec![0.0; c.embedding_length],
            gate: vec![0.0; ffn],
            up: vec![0.0; ffn],
            expert_output: vec![0.0; c.embedding_length],
            router: vec![0.0; c.expert_count],
            selected: Vec::with_capacity(c.expert_count),
            router_probabilities: Vec::with_capacity(c.expert_count),
            attention_scores: Vec::new(),
            rope_cos: vec![0.0; c.rope_dimension_count / 2],
            rope_sin: vec![0.0; c.rope_dimension_count / 2],
        }
    }
}

/// Independent dense or packed KV cache plus scratch for one request. No KV or scratch is
/// shared with another sequence. Reset retains allocations for the next request.
#[derive(Debug)]
pub struct Sequence {
    owner: Arc<()>,
    position: usize,
    kv_width: usize,
    layers: Vec<Kv>,
    scratch: Scratch,
    qwen38: Option<Qwen38State>,
    qwen35: Option<Qwen35State>,
    olmicro: Option<OlmicroState>,
    inkling: Option<InklingState>,
}

impl Sequence {
    pub fn position(&self) -> usize {
        self.position
    }

    pub fn reset(&mut self) {
        self.rewind(0);
        if let Some(state) = &mut self.qwen35 { state.reset(); }
        if let Some(state) = &mut self.olmicro { state.reset(); }
        if let Some(state) = &mut self.inkling { state.reset(); }
        if let Some(state) = &mut self.qwen38 {
            state.reset();
        }
    }

    pub(crate) fn qwen35_state(&self) -> Option<&Qwen35State> {
        self.qwen35.as_ref()
    }

    pub(crate) fn restore_recurrent(&mut self, saved: &crate::qwen35::Checkpoint) -> Result<()> {
        let state = self.qwen35.as_mut().context("no recurrent Qwen35 sequence")?;
        state.restore_from(saved)?;
        self.position = state.position();
        Ok(())
    }

    /// The initialized cache prefix: token-major, then KV head, then coordinate.
    pub fn kv(&self, layer: usize) -> Option<(&[f32], &[f32])> {
        if self.inkling.is_some() { return None; } // Ring buffers have no contiguous full prefix.
        if let Some(state) = &self.qwen35 { return state.kv(layer); }
        if let Some(state) = &self.olmicro { return state.kv(layer); }
        if let Some(state) = &self.qwen38 {
            return state.kv(layer);
        }
        self.layers
            .get(layer)
            .filter(|kv| kv.packed.is_none())
            .map(|kv| (kv.keys.as_slice(), kv.values.as_slice()))
    }

    /// Recurrent convolution and matrix state, when this layer is DeltaNet.
    pub fn recurrent(&self, layer: usize) -> Option<(&[f32], &[f32])> {
        if let Some(state) = &self.qwen35 { return state.recurrent(layer); }
        if let Some(state) = &self.olmicro { return state.recurrent(layer); }
        self.qwen38.as_ref()?.recurrent(layer)
    }

    pub fn indexer_keys(&self, layer: usize) -> Option<&[f32]> {
        self.qwen38.as_ref()?.indexer_keys(layer)
    }
    pub fn ple_history(&self) -> Option<(&[f32], [i64; 2])> {
        self.qwen38.as_ref().map(Qwen38State::ple_history)
    }

    fn rewind(&mut self, position: usize) {
        for kv in &mut self.layers {
            if let Some(cache) = &mut kv.packed { cache.truncate(position); }
            kv.keys.truncate(position * self.kv_width);
            kv.values.truncate(position * self.kv_width);
        }
        self.position = position;
    }
}

#[derive(Clone, Debug, Default)]
pub struct Step {
    /// Full-vocabulary logits after the current token.
    pub logits: Vec<f32>,
    /// Final RMS-normalized residual used as the input to the language-model head.
    pub hidden: Vec<f32>,
}

/// A target output and its requested post-block residuals. Taps are concatenated
/// in the caller's strictly increasing layer order, before final RMS normalization.
#[derive(Clone, Debug, Default)]
pub(crate) struct TappedStep {
    pub output: Step,
    pub taps: Vec<f32>,
}

pub(crate) fn target_tap_width(config: &Config, layers: &[usize]) -> Result<usize> {
    ensure!(config.architecture == "qwen3", "DSpark target taps require dense ordinary Qwen3");
    ensure!(
        !layers.is_empty() && layers.len() <= 16
            && layers.iter().all(|&i| i < config.block_count)
            && layers.windows(2).all(|ids| ids[0] < ids[1]),
        "target tap layers must be strictly increasing valid block indices (maximum 16)"
    );
    layers.len().checked_mul(config.embedding_length).context("target tap width overflow")
}

pub(crate) fn target_tap_block_bytes(
    config: &Config, tokens: usize, layers: &[usize], project_output: bool,
) -> Result<usize> {
    let taps = target_tap_width(config, layers)?;
    let embedding = taps.checked_add(if project_output { config.embedding_length } else { 0 })
        .context("target tap output width overflow")?;
    crate::speculative::check_block_size(
        tokens, if project_output { config.vocab_size } else { 0 }, embedding,
    )
}

fn integer(g: &Gguf, key: &str) -> Result<usize> {
    let n = g
        .meta
        .get(key)
        .and_then(Value::as_u64)
        .with_context(|| format!("{key}: expected a nonnegative integer"))?;
    usize::try_from(n).with_context(|| format!("{key}: value exceeds addressable range"))
}

fn optional_integer(g: &Gguf, key: &str, default: usize) -> Result<usize> {
    if g.meta.contains_key(key) {
        integer(g, key)
    } else {
        Ok(default)
    }
}

fn optional_float(g: &Gguf, key: &str, default: f32) -> Result<f32> {
    match g.meta.get(key) {
        Some(v) => v
            .as_f32()
            .filter(|x| x.is_finite())
            .with_context(|| format!("{key}: expected a finite number")),
        None => Ok(default),
    }
}

fn required_positive_float(g: &Gguf, key: &str) -> Result<f32> {
    g.meta
        .get(key)
        .with_context(|| format!("{key}: required model metadata is missing"))?
        .as_f32()
        .filter(|x| x.is_finite() && *x > 0.0)
        .with_context(|| format!("{key}: expected a finite positive number"))
}

fn optional_bool(g: &Gguf, key: &str, default: bool) -> Result<bool> {
    match g.meta.get(key) {
        None => Ok(default),
        Some(v) => v
            .as_bool()
            .or_else(|| match v.as_u64() {
                Some(0) => Some(false),
                Some(1) => Some(true),
                _ => None,
            })
            .with_context(|| format!("{key}: expected a boolean or integer 0/1")),
    }
}

fn checked_width(a: usize, b: usize, name: &str) -> Result<usize> {
    a.checked_mul(b)
        .filter(|n| *n <= 1_048_576)
        .with_context(|| format!("{name}: geometry exceeds the CPU reference limit"))
}

// Header-only catalogues use the validated GGUF descriptors. Mapped models
// still request the tensor view here to recheck its byte range and type.
pub(crate) fn tensor_dimensions<'a>(g: &'a Gguf, name: &str) -> Result<&'a [u64]> {
    if g.headers_only() {
        Ok(&g
            .tensors
            .get(name)
            .with_context(|| format!("missing tensor {name}"))?
            .dims)
    } else {
        Ok(g.tensor(name)?.dimensions())
    }
}

/// Run the catalogue and tokenizer checks on all shard headers. Weight values
/// and device memory are checked when the downloaded checkpoint is opened.
pub(crate) fn validate_hub_header(source: Arc<Gguf>) -> Result<(String, usize)> {
    ensure!(
        source.headers_only(),
        "Hub verification expects header descriptors"
    );
    let model = Model::prepare(Arc::clone(&source), 1, Arc::new(CpuMatvec))?;
    let tokenizer = crate::tokenizer::Tokenizer::from_gguf(&source)?;
    ensure!(
        tokenizer.vocab_size() == model.config.vocab_size,
        "tokenizer/model vocabulary differs"
    );
    crate::protocol::ChatTemplate::new(&source)?;
    Ok((
        model.config.architecture,
        model.config.training_context_length,
    ))
}

fn check_shape(
    g: &Gguf,
    used: &mut BTreeSet<String>,
    name: String,
    dims: &[usize],
) -> Result<String> {
    let actual = tensor_dimensions(g, &name)?;
    ensure!(
        actual.len() == dims.len() && actual.iter().zip(dims).all(|(a, b)| *a == *b as u64),
        "{name}: dimensions {:?}, expected {:?}",
        actual,
        dims
    );
    used.insert(name.clone());
    Ok(name)
}

fn norm_vector(g: &Gguf, used: &mut BTreeSet<String>, name: String, n: usize) -> Result<Vec<f32>> {
    check_shape(g, used, name.clone(), &[n])?;
    if g.headers_only() {
        return Ok(Vec::new());
    }
    let vector = g.tensor(&name)?.row(0)?;
    math::finite(&vector, &name)?;
    Ok(vector)
}

fn reject_unsupported_features(g: &Gguf, arch: &str) -> Result<()> {
    // Architecture acceptance does not imply arbitrary combinations of features.
    // Reject variants explicitly, before any state is allocated or token decoded.
    let minicpm = arch == "minicpm5_moe";
    for suffix in [
        "nextn_predict_layers",
        "leading_dense_block_count",
        "expert_shared_count",
        "expert_group_count",
        "expert_group_used_count",
        "expert_shared_feed_forward_length",
        "shared_expert_feed_forward_length",
        "attention.sliding_window",
        "attention.sliding_window_pattern",
        "attention.q_lora_rank",
        "attention.kv_lora_rank",
        "attention.indexer.head_count",
        "attention.indexer.top_k",
        "hyperconnection.count",
        "hyperconnection.rank",
        "hyper_connection_count",
        "embedding_length_per_layer",
        "ssm.inner_size",
        "ssm.state_size",
        "ssm.conv_kernel",
        "full_attention_interval",
    ] {
        if minicpm && matches!(suffix, "leading_dense_block_count" | "expert_shared_count") { continue; }
        let key = format!("{arch}.{suffix}");
        // The generic upstream converter writes one group even for ordinary
        // ungrouped MiniCPM5 routing. Values above one require a different router.
        if minicpm && matches!(suffix, "expert_group_count" | "expert_group_used_count") {
            ensure!(optional_integer(g, &key, 0)? <= 1, "grouped MiniCPM5 routing is unsupported: {key}");
            continue;
        }
        ensure!(
            optional_integer(g, &key, 0)? == 0,
            "independent Forge CPU engine does not support {key}; use the explicit reference engine for this variant"
        );
    }
    for suffix in [
        "rope.dimension_sections",
        "rope.mrope_section",
        "attention.layer_types",
    ] {
        let key = format!("{arch}.{suffix}");
        ensure!(
            !g.meta.contains_key(&key),
            "independent Forge CPU engine does not support {key}"
        );
    }
    for suffix in [
        "attention.logit_softcapping",
        "final_logit_softcapping",
        "router.logit_softcapping",
    ] {
        ensure!(
            optional_float(g, &format!("{arch}.{suffix}"), 0.0)? == 0.0,
            "independent Forge CPU engine does not support {suffix}"
        );
    }
    for suffix in ["embedding_scale", "residual_scale", "attention.scale"] {
        ensure!(
            optional_float(g, &format!("{arch}.{suffix}"), 1.0)? == 1.0,
            "independent Forge CPU engine does not support custom {suffix}"
        );
    }
    let logit_scale = optional_float(g, &format!("{arch}.logit_scale"), 1.0)?;
    ensure!(logit_scale == 0.0 || logit_scale == 1.0, "custom language-model logit scale is unsupported");
    let router_function = optional_integer(g, &format!("{arch}.expert_gating_func"), 0)?;
    ensure!(
        if minicpm { matches!(router_function, 0 | 2) } else { router_function <= 1 },
        "unsupported expert routing function for {arch}"
    );
    ensure!(
        optional_bool(g, &format!("{arch}.attention.causal"), true)?,
        "independent Forge CPU engine supports causal attention only"
    );
    ensure!(
        !optional_bool(g, &format!("{arch}.attention.use_sliding_window"), false)?,
        "independent Forge CPU engine does not support sliding-window attention"
    );
    ensure!(
        !g.meta.contains_key("adapter.type"),
        "load a base model, not an adapter, in the independent Forge CPU engine"
    );
    if let Some(kind) = g.meta.get("general.type") {
        ensure!(
            kind.as_str() == Some("model"),
            "independent Forge CPU engine only loads ordinary model GGUF files"
        );
    }
    Ok(())
}

impl Model {
    pub(crate) fn is_decision_model(&self) -> bool {
        self.qwen35.as_ref().is_some_and(|m| !m.architecture().causal_attention)
    }

    pub(crate) fn decision_logits(&self, tokens: &[u32], cancelled: impl Fn() -> bool) -> Result<Vec<f32>> {
        self.qwen35.as_ref().context("native decision scoring requires a Qwen35 decision checkpoint")?
            .decision_logits(tokens, cancelled)
    }

    pub fn load(source: Arc<Gguf>, context: usize) -> Result<Self> {
        Self::load_with_executor(source, context, Arc::new(CpuMatvec))
    }

    pub fn load_with_executor(
        source: Arc<Gguf>,
        context: usize,
        executor: Arc<dyn MatvecExecutor>,
    ) -> Result<Self> {
        ensure!(
            !source.headers_only(),
            "model execution requires downloaded tensor data"
        );
        Self::prepare(source, context, executor)
    }

    fn prepare(
        source: Arc<Gguf>,
        context: usize,
        executor: Arc<dyn MatvecExecutor>,
    ) -> Result<Self> {
        let architecture = source
            .meta
            .get("general.architecture")
            .and_then(Value::as_str)
            .context("general.architecture must be a string")?
            .to_owned();
        if architecture == "inkling2_loop" {
            let inkling = Inkling::prepare(Arc::clone(&source), context, Arc::clone(&executor))?;
            return Ok(Self { config:inkling.common_config().clone(), inkling:Some(inkling), qwen35:None, qwen38:None, olmicro:None, source, executor, layers:Vec::new(), output_norm:Vec::new(), output_tensor:String::new(), rope_inverse:Vec::new(), owner:Arc::new(()) });
        }
        if architecture == "qwen35" {
            let qwen35 = Qwen35::prepare(Arc::clone(&source), context, Arc::clone(&executor))?;
            return Ok(Self { config:qwen35.common_config().clone(), qwen35:Some(qwen35), qwen38:None, olmicro:None, inkling:None, source, executor, layers:Vec::new(), output_norm:Vec::new(), output_tensor:String::new(), rope_inverse:Vec::new(), owner:Arc::new(()) });
        }
        if architecture == "olmicro" {
            let olmicro = Olmicro::prepare(Arc::clone(&source), context, Arc::clone(&executor))?;
            return Ok(Self { config:olmicro.common_config().clone(), qwen35:None, qwen38:None, olmicro:Some(olmicro), inkling:None, source, executor, layers:Vec::new(), output_norm:Vec::new(), output_tensor:String::new(), rope_inverse:Vec::new(), owner:Arc::new(()) });
        }
        if architecture == "qwen4exp" {
            let qwen38 = Qwen38::prepare(Arc::clone(&source), context, Arc::clone(&executor))?;
            return Ok(Self {
                config: qwen38.common_config().clone(),
                qwen38: Some(qwen38),
                qwen35: None,
                olmicro: None,
                inkling: None,
                source,
                executor,
                layers: Vec::new(),
                output_norm: Vec::new(),
                output_tensor: String::new(),
                rope_inverse: Vec::new(),
                owner: Arc::new(()),
            });
        }
        let minicpm = architecture == "minicpm5_moe";
        ensure!(!minicpm || cfg!(feature = "experimental-minicpm5"), "MiniCPM5 requires an experimental-minicpm5 build; real-model validation is pending");
        ensure!(
            minicpm || matches!(architecture.as_str(), "qwen3" | "qwen3moe"),
            "independent Forge model does not support architecture {architecture:?}; supported: qwen3, qwen3moe, qwen35, qwen4exp, olmicro"
        );
        reject_unsupported_features(&source, &architecture)?;
        let key = |suffix: &str| format!("{architecture}.{suffix}");
        let block_count = integer(&source, &key("block_count"))?;
        let embedding_length = integer(&source, &key("embedding_length"))?;
        let head_count = integer(&source, &key("attention.head_count"))?;
        let head_count_kv = integer(&source, &key("attention.head_count_kv"))?;
        ensure!(
            (1..=512).contains(&block_count),
            "CPU reference supports 1..=512 layers"
        );
        ensure!(
            (1..=65536).contains(&embedding_length),
            "embedding width is outside the CPU reference limit"
        );
        ensure!(
            head_count > 0 && head_count_kv > 0 && head_count % head_count_kv == 0,
            "attention head count must be a positive multiple of KV head count"
        );
        let head_dim = if source.meta.contains_key(&key("attention.key_length")) {
            integer(&source, &key("attention.key_length"))?
        } else {
            ensure!(
                embedding_length % head_count == 0,
                "embedding width is not divisible by heads and key_length is missing"
            );
            embedding_length / head_count
        };
        ensure!(
            head_dim > 0 && head_dim <= 65536,
            "invalid attention head dimension"
        );
        ensure!(
            optional_integer(&source, &key("attention.value_length"), head_dim)? == head_dim,
            "independent Forge CPU engine requires equal key and value head dimensions"
        );
        let query_width = checked_width(head_count, head_dim, "query projection")?;
        let kv_width = checked_width(head_count_kv, head_dim, "KV projection")?;
        let rope_dimension_count =
            optional_integer(&source, &key("rope.dimension_count"), head_dim)?;
        ensure!(
            rope_dimension_count == head_dim && rope_dimension_count % 2 == 0,
            "independent Qwen3 CPU inference requires a full even head rotary dimension; partial RoPE is unsupported"
        );
        // GGUF does not define missing-key defaults for these model parameters.
        let rope_base = required_positive_float(&source, &key("rope.freq_base"))?;
        let rms_epsilon =
            required_positive_float(&source, &key("attention.layer_norm_rms_epsilon"))?;
        let training_context_length = integer(&source, &key("context_length"))?;
        let rope_scaling = crate::rope::from_gguf_metadata(&source.meta, &architecture, training_context_length)?;
        if rope_scaling.is_some() {
            ensure!(rope_base > 1.0, "YaRN RoPE base must be greater than one");
        }
        ensure!(
            context > 0 && context <= training_context_length && context <= 1_048_576,
            "requested context {context} must be positive, within declared model context {training_context_length}, and at most 1048576; undeclared RoPE extrapolation is unsupported"
        );
        let embeddings = tensor_dimensions(&source, "token_embd.weight")?;
        ensure!(
            embeddings.len() == 2 && embeddings[0] == embedding_length as u64,
            "token_embd.weight must have [embedding_length, vocabulary] dimensions"
        );
        let vocab_size = usize::try_from(embeddings[1]).context("vocabulary size overflow")?;
        ensure!(
            (1..=2_000_000).contains(&vocab_size),
            "vocabulary outside CPU reference limit"
        );
        if let Some(tokens) = source.meta.get("tokenizer.ggml.tokens") {
            ensure!(
                tokens.as_array().is_some_and(|v| v.len() == vocab_size),
                "tokenizer vocabulary and embedding rows disagree"
            );
        }
        let is_moe = architecture == "qwen3moe" || minicpm;
        let expert_count = optional_integer(&source, &key("expert_count"), 0)?;
        let experts_per_token = optional_integer(&source, &key("expert_used_count"), 0)?;
        let expert_feed_forward_length =
            optional_integer(&source, &key("expert_feed_forward_length"), 0)?;
        let feed_forward_length = optional_integer(&source, &key("feed_forward_length"), 0)?;
        let leading_dense = if minicpm { integer(&source, &key("leading_dense_block_count"))? } else { 0 };
        let shared_count = if minicpm { integer(&source, &key("expert_shared_count"))? } else { 0 };
        ensure!(!minicpm || leading_dense < block_count, "MiniCPM5 requires at least one routed layer");
        ensure!(leading_dense == 0 || (1..=1_048_576).contains(&feed_forward_length), "invalid leading dense FFN width");
        let shared_width = checked_width(shared_count, expert_feed_forward_length, "shared expert")?;
        ensure!(!minicpm || optional_float(&source, &key("expert_weights_norm_eps"), 0.0)? == 0.0, "custom expert normalization epsilon unsupported");
        if is_moe {
            ensure!(
                (1..=65536).contains(&expert_count)
                    && experts_per_token > 0
                    && experts_per_token <= expert_count,
                "MoE requires a positive expert count and 1..=expert_count selected experts"
            );
            ensure!(
                (1..=1_048_576).contains(&expert_feed_forward_length),
                "invalid expert feed-forward width"
            );
        } else {
            ensure!(
                expert_count == 0 && experts_per_token == 0 && expert_feed_forward_length == 0,
                "qwen3 dense model contains MoE metadata; use the correct architecture"
            );
            ensure!(
                (1..=1_048_576).contains(&feed_forward_length),
                "invalid dense feed-forward width"
            );
        }
        if minicpm {
            for suffix in ["expert_weights_norm", "expert_weights_scale"] {
                ensure!(source.meta.contains_key(&key(suffix)), "MiniCPM5 requires {}", key(suffix));
            }
        }
        let normalize_expert_weights = optional_bool(&source, &key("expert_weights_norm"), true)?;
        let stored_scale = optional_float(&source, &key("expert_weights_scale"), 0.0)?;
        ensure!(
            stored_scale >= 0.0,
            "expert weight scale cannot be negative"
        );
        // GGUF's zero default means no additional scaling, not zero contribution.
        let expert_weights_scale = if stored_scale == 0.0 {
            1.0
        } else {
            stored_scale
        };
        let config = Config {
            architecture,
            block_count,
            embedding_length,
            head_count,
            head_count_kv,
            head_dim,
            rope_dimension_count,
            rope_base,
            rope_scaling,
            rms_epsilon,
            vocab_size,
            context_length: context,
            training_context_length,
            feed_forward_length,
            expert_count,
            experts_per_token,
            expert_feed_forward_length,
            normalize_expert_weights,
            expert_weights_scale,
        };
        let rope_inverse = if source.headers_only() {
            Vec::new()
        } else {
            config.rope_frequencies()?
        };
        let mut used = BTreeSet::new();
        check_shape(
            &source,
            &mut used,
            "token_embd.weight".into(),
            &[embedding_length, vocab_size],
        )?;
        let output_norm = norm_vector(
            &source,
            &mut used,
            "output_norm.weight".into(),
            embedding_length,
        )?;
        let output_tensor = if source.tensors.contains_key("output.weight") {
            check_shape(
                &source,
                &mut used,
                "output.weight".into(),
                &[embedding_length, vocab_size],
            )?
        } else {
            "token_embd.weight".into()
        };
        let mut layers = Vec::with_capacity(block_count);
        for layer in 0..block_count {
            let name = |suffix: &str| format!("blk.{layer}.{suffix}.weight");
            let attention_norm =
                norm_vector(&source, &mut used, name("attn_norm"), embedding_length)?;
            let (query_norm, key_norm) = if minicpm { (Vec::new(), Vec::new()) } else {
                (norm_vector(&source, &mut used, name("attn_q_norm"), head_dim)?,
                 norm_vector(&source, &mut used, name("attn_k_norm"), head_dim)?)
            };
            let attention_gate = if minicpm {
                Some(check_shape(&source, &mut used, name("attn_gate"), &[embedding_length, query_width])?)
            } else { None };
            let feed_forward_norm =
                norm_vector(&source, &mut used, name("ffn_norm"), embedding_length)?;
            let query = check_shape(
                &source,
                &mut used,
                name("attn_q"),
                &[embedding_length, query_width],
            )?;
            let key = check_shape(
                &source,
                &mut used,
                name("attn_k"),
                &[embedding_length, kv_width],
            )?;
            let value = check_shape(
                &source,
                &mut used,
                name("attn_v"),
                &[embedding_length, kv_width],
            )?;
            let attention_output = check_shape(
                &source,
                &mut used,
                name("attn_output"),
                &[query_width, embedding_length],
            )?;
            let feed_forward = if is_moe && layer >= leading_dense {
                let selection_bias = if minicpm {
                    Some(norm_vector(&source, &mut used, format!("blk.{layer}.exp_probs_b.bias"), expert_count)?)
                } else { None };
                let shared = if shared_width > 0 { Some(SharedExpert {
                    gate: check_shape(&source, &mut used, name("ffn_gate_shexp"), &[embedding_length, shared_width])?,
                    up: check_shape(&source, &mut used, name("ffn_up_shexp"), &[embedding_length, shared_width])?,
                    down: check_shape(&source, &mut used, name("ffn_down_shexp"), &[shared_width, embedding_length])?,
                    width: shared_width,
                }) } else { None };
                FeedForward::Moe {
                    selection_bias,
                    shared,
                    router: check_shape(
                        &source,
                        &mut used,
                        name("ffn_gate_inp"),
                        &[embedding_length, expert_count],
                    )?,
                    gate: check_shape(
                        &source,
                        &mut used,
                        name("ffn_gate_exps"),
                        &[embedding_length, expert_feed_forward_length, expert_count],
                    )?,
                    up: check_shape(
                        &source,
                        &mut used,
                        name("ffn_up_exps"),
                        &[embedding_length, expert_feed_forward_length, expert_count],
                    )?,
                    down: check_shape(
                        &source,
                        &mut used,
                        name("ffn_down_exps"),
                        &[expert_feed_forward_length, embedding_length, expert_count],
                    )?,
                }
            } else {
                FeedForward::Dense {
                    gate: check_shape(
                        &source,
                        &mut used,
                        name("ffn_gate"),
                        &[embedding_length, feed_forward_length],
                    )?,
                    up: check_shape(
                        &source,
                        &mut used,
                        name("ffn_up"),
                        &[embedding_length, feed_forward_length],
                    )?,
                    down: check_shape(
                        &source,
                        &mut used,
                        name("ffn_down"),
                        &[feed_forward_length, embedding_length],
                    )?,
                }
            };
            layers.push(Layer {
                attention_norm,
                query_norm,
                key_norm,
                feed_forward_norm,
                query,
                key,
                value,
                attention_output,
                attention_gate,
                feed_forward,
            });
        }
        if let Some(name) = source.tensors.keys().find(|name| !used.contains(*name)) {
            bail!(
                "independent Forge CPU engine does not support extra tensor {name:?}; bias, adapters, shared experts and extended architectures cannot be silently ignored"
            );
        }
        Ok(Self {
            source,
            executor,
            qwen38: None,
            qwen35: None,
            olmicro: None,
            inkling: None,
            config,
            layers,
            output_norm,
            output_tensor,
            rope_inverse,
            owner: Arc::new(()),
        })
    }

    pub fn config(&self) -> &Config {
        &self.config
    }
    pub(crate) fn qwen35_model(&self) -> Option<&Qwen35> {
        self.qwen35.as_ref()
    }
    pub fn executor_name(&self) -> &'static str {
        self.executor.name()
    }
    pub fn inkling_config(&self) -> Option<&crate::inkling::Architecture> {
        self.inkling.as_ref().map(Inkling::architecture)
    }
    pub fn qwen38_config(&self) -> Option<&crate::qwen38::Architecture> {
        self.qwen38.as_ref().map(Qwen38::architecture)
    }
    pub fn olmicro_config(&self) -> Option<&crate::olmicro::Architecture> {
        self.olmicro.as_ref().map(Olmicro::architecture)
    }
    pub fn context(&self) -> usize {
        self.config.context_length
    }
    pub fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    pub fn new_sequence(&self) -> Sequence {
        self.sequence_with_format(crate::host_kv::Format::F32)
    }

    pub(crate) fn sequence_with_format(&self, format: crate::host_kv::Format) -> Sequence {
        Sequence {
            owner: Arc::clone(&self.owner),
            position: 0,
            kv_width: self.config.head_count_kv * self.config.head_dim,
            layers: (0..self.config.block_count)
                .map(|_| Kv {
                    packed: (format != crate::host_kv::Format::F32)
                        .then(|| crate::host_kv::Cache::new(format)),
                    ..Kv::default()
                })
                .collect(),
            scratch: Scratch::new(&self.config),
            qwen38: self.qwen38.as_ref().map(Qwen38::new_state),
            qwen35: self.qwen35.as_ref().map(Qwen35::new_state),
            olmicro: self.olmicro.as_ref().map(Olmicro::new_state),
            inkling: self.inkling.as_ref().map(Inkling::new_state),
        }
    }

    fn validate_tokens(&self, sequence: &Sequence, tokens: &[u32]) -> Result<()> {
        ensure!(
            Arc::ptr_eq(&self.owner, &sequence.owner),
            "sequence belongs to a different loaded model"
        );
        ensure!(!tokens.is_empty(), "prefill requires at least one token");
        ensure!(
            sequence
                .position
                .checked_add(tokens.len())
                .is_some_and(|end| end <= self.context()),
            "context full: {} existing + {} incoming tokens exceed {}",
            sequence.position,
            tokens.len(),
            self.context()
        );
        ensure!(
            tokens
                .iter()
                .all(|token| (*token as usize) < self.vocab_size()),
            "token ID is outside vocabulary of {} entries",
            self.vocab_size()
        );
        Ok(())
    }

    /// Decode one token and allocate the returned vectors. Use step_into to retain
    /// output buffers in a long-lived generation loop.
    pub fn step(&self, sequence: &mut Sequence, token: u32) -> Result<Step> {
        let mut out = Step::default();
        self.step_into(sequence, token, &mut out)?;
        Ok(out)
    }

    /// Decode one token into reusable caller-owned buffers. Any declared error
    /// restores the initialized KV prefix and position to their pre-call values.
    pub fn step_into(&self, sequence: &mut Sequence, token: u32, out: &mut Step) -> Result<()> {
        self.validate_tokens(sequence, &[token])?;
        if let Some(model) = &self.olmicro {
            let state = sequence.olmicro.as_mut().context("missing Olmicro state")?;
            model.step(state, token, true, out)?; sequence.position = state.position(); return Ok(());
        }
        if let Some(model) = &self.inkling {
            let state = sequence.inkling.as_mut().context("missing Inkling state")?;
            model.step(state, token, true, true, out)?; sequence.position = state.position(); return Ok(());
        }
        if let Some(model) = &self.qwen35 {
            let state = sequence.qwen35.as_mut().context("missing Qwen3.5 state")?;
            model.step(state, token, true, out)?; sequence.position = state.position(); return Ok(());
        }
        if let Some(model) = &self.qwen38 {
            let state = sequence.qwen38.as_mut().context("missing Qwen3.8 state")?;
            model.step(state, token, true, true, out)?;
            sequence.position = state.position();
            return Ok(());
        }
        let start = sequence.position;
        let result = self
            .forward_token(sequence, token, true)
            .and_then(|()| self.project(sequence, out));
        if result.is_err() {
            sequence.rewind(start);
        }
        result
    }

    /// Truncate ordinary initialized KV state to an already executed prefix.
    pub(crate) fn rewind_speculative(&self, sequence: &mut Sequence, position: usize) -> Result<()> {
        ensure!(Arc::ptr_eq(&self.owner, &sequence.owner), "sequence belongs to a different loaded model");
        ensure!(matches!(self.config.architecture.as_str(), "qwen3" | "qwen3moe"), "speculative KV rollback supports ordinary Qwen3 and Qwen3 MoE");
        ensure!(position <= sequence.position, "speculative rollback cannot advance the sequence");
        sequence.rewind(position); Ok(())
    }

    /// Serial reference: each row is the output after its corresponding token.
    pub(crate) fn verify_tokens(&self, sequence: &mut Sequence, tokens: &[u32], outputs: &mut Vec<Step>) -> Result<()> {
        ensure!(matches!(self.config.architecture.as_str(), "qwen3" | "qwen3moe"), "speculative verification supports ordinary Qwen3 and Qwen3 MoE");
        crate::speculative::check_block_size(tokens.len(), self.vocab_size(), self.config.embedding_length)?;
        self.validate_tokens(sequence, tokens)?;
        let start = sequence.position; outputs.resize_with(tokens.len(), Step::default);
        for (&token, output) in tokens.iter().zip(outputs.iter_mut()) {
            if let Err(error) = self.step_into(sequence, token, output) {
                sequence.rewind(start); outputs.clear(); return Err(error);
            }
        }
        Ok(())
    }

    /// Return post-block residuals before final normalization. Intermediate
    /// DSpark tap i matches upstream hidden_states[i+1]; the DSpark loader
    /// separately rejects final-block taps, whose upstream tuple is normalized.
    /// Prompt ingestion can omit the output head.
    pub(crate) fn step_with_taps(&self, sequence: &mut Sequence, token: u32, layers: &[usize],
        project_output: bool, admit_experts: bool, out: &mut Step, taps: &mut Vec<f32>) -> Result<()> {
        target_tap_block_bytes(&self.config, 1, layers, project_output)?;
        self.validate_tokens(sequence, &[token])?;
        let width = target_tap_width(&self.config, layers)?;
        taps.clear(); taps.try_reserve_exact(width).context("allocate target tap row")?;
        let start = sequence.position;
        let result = self.forward_token_with_taps(sequence, token, admit_experts, layers, taps)
            .and_then(|()| if project_output { self.project(sequence, out) } else { Ok(()) });
        if result.is_err() { sequence.rewind(start); taps.clear(); } result
    }

    /// Serial target reference for the same bounded row layout as the GPU block.
    pub(crate) fn verify_tokens_with_taps(
        &self, sequence: &mut Sequence, tokens: &[u32], layers: &[usize],
        outputs: &mut Vec<TappedStep>,
    ) -> Result<()> {
        target_tap_block_bytes(&self.config, tokens.len(), layers, true)?;
        self.validate_tokens(sequence, tokens)?;
        let start = sequence.position;
        outputs.resize_with(tokens.len(), TappedStep::default);
        for (&token, row) in tokens.iter().zip(outputs.iter_mut()) {
            if let Err(error) = self.step_with_taps(
                sequence, token, layers, true, true, &mut row.output, &mut row.taps,
            ) {
                sequence.rewind(start);
                outputs.clear();
                return Err(error);
            }
        }
        Ok(())
    }

    /// Process a prompt without projecting every intermediate token to the full
    /// vocabulary. All token IDs and the complete context budget are checked first.
    pub fn prefill(&self, sequence: &mut Sequence, tokens: &[u32]) -> Result<Step> {
        let mut out = Step::default();
        self.prefill_into(sequence, tokens, &mut out)?;
        Ok(out)
    }

    pub fn prefill_into(
        &self,
        sequence: &mut Sequence,
        tokens: &[u32],
        out: &mut Step,
    ) -> Result<()> {
        self.validate_tokens(sequence, tokens)?;
        if let Some(model) = &self.olmicro {
            let state = sequence.olmicro.as_mut().context("missing Olmicro state")?;
            model.prefill(state, tokens, out)?; sequence.position = state.position(); return Ok(());
        }
        if let Some(model) = &self.inkling {
            let state = sequence.inkling.as_mut().context("missing Inkling state")?;
            model.prefill(state, tokens, out)?; sequence.position = state.position(); return Ok(());
        }
        if let Some(model) = &self.qwen35 {
            let state = sequence.qwen35.as_mut().context("missing Qwen3.5 state")?;
            model.prefill(state, tokens, out)?; sequence.position = state.position(); return Ok(());
        }
        if let Some(model) = &self.qwen38 {
            let state = sequence.qwen38.as_mut().context("missing Qwen3.8 state")?;
            let checkpoint = state.checkpoint();
            for (index, &token) in tokens.iter().enumerate() {
                if let Err(error) = model.step(state, token, index + 1 == tokens.len(), false, out)
                {
                    state.restore(checkpoint);
                    return Err(error);
                }
            }
            sequence.position = state.position();
            return Ok(());
        }
        let start = sequence.position;
        let result = (|| {
            for &token in tokens {
                self.forward_token(sequence, token, false)?;
            }
            self.project(sequence, out)
        })();
        if result.is_err() {
            sequence.rewind(start);
        }
        result
    }

    fn project(&self, sequence: &Sequence, out: &mut Step) -> Result<()> {
        out.hidden.resize(self.config.embedding_length, 0.0);
        out.logits.resize(self.vocab_size(), 0.0);
        math::rms_norm(
            &sequence.scratch.residual,
            &self.output_norm,
            self.config.rms_epsilon,
            &mut out.hidden,
        )?;
        self.executor.matvec(
            &self.source.tensor(&self.output_tensor)?,
            &out.hidden,
            &mut out.logits,
        )?;
        math::finite(&out.logits, "language-model logits")
    }

    fn forward_token(
        &self,
        sequence: &mut Sequence,
        token: u32,
        admit_experts: bool,
    ) -> Result<()> {
        self.forward_token_with_taps(sequence, token, admit_experts, &[], &mut Vec::new())
    }
    fn forward_token_with_taps(&self, sequence: &mut Sequence, token: u32, admit_experts: bool,
        tap_layers: &[usize], taps: &mut Vec<f32>) -> Result<()> {
        let c = &self.config;
        // Reserve only the next initialized row; an oversized requested context
        // does not eagerly allocate every possible request's entire KV capacity.
        for kv in &mut sequence.layers {
            if kv.packed.is_some() { continue; }
            kv.keys
                .try_reserve(sequence.kv_width)
                .context("reserve key cache row")?;
            kv.values
                .try_reserve(sequence.kv_width)
                .context("reserve value cache row")?;
        }
        let s = &mut sequence.scratch;
        self.source
            .tensor("token_embd.weight")?
            .read_row(token as usize, &mut s.residual)?;
        math::rope_angles_scaled(
            sequence.position,
            &self.rope_inverse,
            c.rope_attention_factor(),
            &mut s.rope_cos,
            &mut s.rope_sin,
        )?;
        for (index, (layer, kv)) in self.layers.iter().zip(sequence.layers.iter_mut()).enumerate() {
            math::rms_norm(
                &s.residual,
                &layer.attention_norm,
                c.rms_epsilon,
                &mut s.normalized,
            )?;
            self.executor.matvec(
                &self.source.tensor(&layer.query)?,
                &s.normalized,
                &mut s.query,
            )?;
            self.executor
                .matvec(&self.source.tensor(&layer.key)?, &s.normalized, &mut s.key)?;
            self.executor.matvec(
                &self.source.tensor(&layer.value)?,
                &s.normalized,
                &mut s.value,
            )?;
            if layer.attention_gate.is_none() {
                math::rms_norm_heads(&mut s.query, &layer.query_norm, c.rms_epsilon)?;
                math::rms_norm_heads(&mut s.key, &layer.key_norm, c.rms_epsilon)?;
            }
            math::rope_heads(&mut s.query, c.head_dim, &s.rope_cos, &s.rope_sin)?;
            math::rope_heads(&mut s.key, c.head_dim, &s.rope_cos, &s.rope_sin)?;
            if let Some(cache) = &mut kv.packed {
                cache.append(&s.key, &s.value)?;
                cache.attention(
                    &s.query, sequence.position + 1, c.head_count, c.head_count_kv,
                    c.head_dim, &mut s.attention_scores, &mut s.attention,
                )?;
            } else {
                kv.keys.extend_from_slice(&s.key);
                kv.values.extend_from_slice(&s.value);
                math::grouped_attention(
                    &s.query, &kv.keys, &kv.values, sequence.position + 1,
                    c.head_count, c.head_count_kv, c.head_dim,
                    &mut s.attention_scores, &mut s.attention,
                )?;
            }
            if let Some(gate) = &layer.attention_gate {
                self.executor.matvec(&self.source.tensor(gate)?, &s.normalized, &mut s.attention_gate)?;
                for (value, logit) in s.attention.iter_mut().zip(&s.attention_gate) {
                    *value *= crate::minicpm5::sigmoid(*logit);
                }
                math::finite(&s.attention, "gated attention")?;
            }
            self.executor.matvec(
                &self.source.tensor(&layer.attention_output)?,
                &s.attention,
                &mut s.projected,
            )?;
            math::residual_add(&mut s.residual, &s.projected)?;
            math::rms_norm(
                &s.residual,
                &layer.feed_forward_norm,
                c.rms_epsilon,
                &mut s.normalized,
            )?;
            match &layer.feed_forward {
                FeedForward::Dense { gate, up, down } => {
                    s.gate.resize(c.feed_forward_length, 0.0);
                    s.up.resize(c.feed_forward_length, 0.0);
                    self.executor
                        .matvec(&self.source.tensor(gate)?, &s.normalized, &mut s.gate)?;
                    self.executor
                        .matvec(&self.source.tensor(up)?, &s.normalized, &mut s.up)?;
                    math::swiglu(&mut s.gate, &s.up)?;
                    self.executor
                        .matvec(&self.source.tensor(down)?, &s.gate, &mut s.projected)?;
                }
                FeedForward::Moe {
                    router,
                    gate,
                    up,
                    down,
                    selection_bias,
                    shared,
                } => {
                    s.gate.resize(c.expert_feed_forward_length, 0.0);
                    s.up.resize(c.expert_feed_forward_length, 0.0);
                    self.executor.matvec(
                        &self.source.tensor(router)?,
                        &s.normalized,
                        &mut s.router,
                    )?;
                    if let Some(bias) = selection_bias {
                        crate::minicpm5::route(&s.router, bias, c.experts_per_token,
                            c.normalize_expert_weights, c.expert_weights_scale,
                            &mut s.selected, &mut s.router_probabilities)?;
                    } else {
                        math::route_experts(&s.router, c.experts_per_token,
                            c.normalize_expert_weights, c.expert_weights_scale,
                            &mut s.selected, &mut s.router_probabilities)?;
                    }

                    // Retain every host lease through the batched upload/submission.
                    let mut leases = Vec::with_capacity(s.selected.len());
                    for &(expert, weight) in &s.selected {
                        let lease = |name: &str| {
                            if admit_experts { self.source.expert_cached(name, expert) }
                            else { self.source.expert_cached_for_prefill(name, expert) }
                        };
                        leases.push((lease(gate)?, lease(up)?, lease(down)?, weight));
                    }
                    let experts: Vec<_> = leases.iter().map(|(gate, up, down, weight)| RoutedExpert {
                        gate: gate.tensor(), up: up.tensor(), down: down.tensor(), weight: *weight,
                    }).collect();
                    self.executor.routed_moe(&experts, &s.normalized, &mut MoeScratch {
                        gate: &mut s.gate,
                        up: &mut s.up,
                        expert_output: &mut s.expert_output,
                        output: &mut s.projected,
                    }, admit_experts)?;
                    if let Some(shared) = shared {
                        s.gate.resize(shared.width, 0.0);
                        s.up.resize(shared.width, 0.0);
                        self.executor.matvec(&self.source.tensor(&shared.gate)?, &s.normalized, &mut s.gate)?;
                        self.executor.matvec(&self.source.tensor(&shared.up)?, &s.normalized, &mut s.up)?;
                        math::swiglu(&mut s.gate, &s.up)?;
                        self.executor.matvec(&self.source.tensor(&shared.down)?, &s.gate, &mut s.expert_output)?;
                        math::residual_add(&mut s.projected, &s.expert_output)?;
                    }
                }
            }
            math::residual_add(&mut s.residual, &s.projected)?;
            if !tap_layers.is_empty() && tap_layers.binary_search(&index).is_ok() { taps.extend_from_slice(&s.residual); }
        }
        sequence.position += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn source(moe: bool) -> Gguf {
        let name = if moe {
            "tiny-qwen3moe.gguf"
        } else {
            "tiny-qwen3.gguf"
        };
        Gguf::open(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures")
                .join(name),
        )
        .unwrap()
    }

    fn remote_fixture(name: &str) -> Gguf {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures")
            .join(name);
        let data = std::fs::read(&path).unwrap();
        let end = Gguf::open(path).unwrap().data_offset;
        let header =
            crate::gguf::RemoteHeader::parse(name, &data[..end], data.len() as u64).unwrap();
        Gguf::from_remote_headers(vec![header]).unwrap()
    }

    fn yarn_metadata(g: &mut Gguf, architecture: &str, original: u32, maximum: u32) {
        for (suffix, value) in [
            ("context_length", Value::U32(maximum)),
            ("rope.scaling.type", Value::String("yarn".into())),
            ("rope.scaling.factor", Value::F32(4.0)),
            ("rope.scaling.original_context_length", Value::U32(original)),
        ] {
            g.meta.insert(format!("{architecture}.{suffix}"), value);
        }
    }

    #[test]
    #[ignore = "explicit cached public GGUF header validation; no model weights or GPU"]
    fn cached_real_coder_yarn_header_passes_native_hub_validation() {
        let manifest = std::env::var("NEXTORA_HEADER_MANIFEST").expect("NEXTORA_HEADER_MANIFEST must identify a cached bounded header");
        let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(manifest).unwrap()).unwrap();
        let bytes = std::fs::read(manifest["header_path"].as_str().unwrap()).unwrap();
        let header = crate::gguf::RemoteHeader::parse(manifest["filename"].as_str().unwrap(), &bytes, manifest["file_bytes"].as_u64().unwrap()).unwrap();
        let source = Arc::new(Gguf::from_remote_headers(vec![header]).unwrap());
        assert_eq!(validate_hub_header(Arc::clone(&source)).unwrap(), ("qwen3moe".into(), 1048576));
        let model = Model::prepare(source, 524288, Arc::new(CpuMatvec)).unwrap();
        assert_eq!(model.config.rope_dimension_count, 128);
        assert_eq!(model.config.rope_scaling.as_ref().unwrap().factor, 4.0);
        assert_eq!(model.config.rope_scaling.as_ref().unwrap().original_context_length, 262144);
        assert!(model.rope_inverse.is_empty());
        println!("{}", serde_json::to_string(&model.config).unwrap());
    }

    #[test]
    fn yarn_header_discovery_retains_declared_limit_without_reading_weights() {
        let mut header = remote_fixture("tiny-qwen3moe.gguf");
        yarn_metadata(&mut header, "qwen3moe", 262144, 1048576);
        let header = Arc::new(header);
        assert_eq!(validate_hub_header(Arc::clone(&header)).unwrap(), ("qwen3moe".into(), 1048576));
        let checked = Model::prepare(Arc::clone(&header), 524288, Arc::new(CpuMatvec)).unwrap();
        assert_eq!(checked.config.context_length, 524288);
        assert_eq!(checked.config.training_context_length, 1048576);
        let scaling = checked.config.rope_scaling.as_ref().unwrap();
        assert_eq!(scaling.original_context_length, 262144);
        assert_eq!(scaling.factor, 4.0);
        let report = serde_json::to_value(&checked.config).unwrap();
        assert_eq!(report["rope_scaling"]["original_context_length"], 262144);
        assert_eq!(report["rope_scaling"]["factor"], 4.0);
        assert!(checked.rope_inverse.is_empty());
        assert!(Model::prepare(header, 1048577, Arc::new(CpuMatvec)).unwrap_err().to_string().contains("declared model context"));
        let mut invalid = remote_fixture("tiny-qwen3moe.gguf");
        yarn_metadata(&mut invalid, "qwen3moe", 262144, 1048576);
        invalid.meta.insert("qwen3moe.rope.scaling.yarn_ext_factor".into(), Value::F32(1.0));
        assert!(validate_hub_header(Arc::new(invalid)).unwrap_err().to_string().contains("yarn_ext_factor"));
        // An ordinary checkpoint's declared limit still applies unchanged.
        let ordinary = Arc::new(remote_fixture("tiny-qwen3moe.gguf"));
        let maximum = integer(&ordinary, "qwen3moe.context_length").unwrap();
        assert!(Model::prepare(ordinary, maximum + 1, Arc::new(CpuMatvec)).is_err());
    }

    #[test]
    fn cpu_yarn_scales_keys_once_and_preserves_values_at_position_zero() {
        for moe in [false, true] {
            let ordinary = Model::load(Arc::new(source(moe)), 16).unwrap();
            assert!(ordinary.config.rope_scaling.is_none());
            assert_eq!(ordinary.config.rope_attention_factor(), 1.0);
            assert_eq!(ordinary.config.rope_frequencies().unwrap(), math::rope_inverse_frequencies(ordinary.config.rope_dimension_count, ordinary.config.rope_base).unwrap());
            let mut scaled = source(moe);
            yarn_metadata(&mut scaled, if moe { "qwen3moe" } else { "qwen3" }, 4, 16);
            let scaled = Model::load(Arc::new(scaled), 16).unwrap();
            let mut unscaled_state = ordinary.new_sequence();
            let mut scaled_state = scaled.new_sequence();
            ordinary.step(&mut unscaled_state, 3).unwrap();
            scaled.step(&mut scaled_state, 3).unwrap();
            let (unscaled_keys, unscaled_values) = unscaled_state.kv(0).unwrap();
            let (scaled_keys, scaled_values) = scaled_state.kv(0).unwrap();
            let magnitude = scaled.config.rope_attention_factor();
            assert!(unscaled_keys.iter().any(|value| value.abs() > 1e-3));
            for (unscaled, scaled) in unscaled_keys.iter().zip(scaled_keys) {
                assert!((scaled - unscaled * magnitude).abs() < 2e-6, "YaRN key magnitude applied incorrectly");
            }
            assert_eq!(unscaled_values, scaled_values);
        }
    }

    #[test]
    fn hub_headers_validate_supported_layouts_without_weights() {
        for (name, architecture) in [
            ("tiny-qwen3moe.gguf", "qwen3moe"),
            ("tiny-qwen38.gguf", "qwen4exp"),
            ("tiny-qwen35-mtp.gguf", "qwen35"),
        ] {
            let header = Arc::new(remote_fixture(name));
            let training = integer(&header, &format!("{architecture}.context_length")).unwrap();
            assert_eq!(
                validate_hub_header(Arc::clone(&header)).unwrap(),
                (architecture.to_owned(), training)
            );
            assert!(
                Model::load(header, 1)
                    .unwrap_err()
                    .to_string()
                    .contains("downloaded tensor data")
            );
        }
        assert_eq!(validate_hub_header(Arc::new(remote_fixture("tiny-qwen3.gguf"))).unwrap().0, "qwen3");
    }

    #[test]
    fn hub_headers_reject_tensor_geometry_and_tokenizer_mismatches() {
        let mut ordinary = remote_fixture("tiny-qwen3moe.gguf");
        ordinary
            .tensors
            .get_mut("blk.0.attn_q.weight")
            .unwrap()
            .dims[0] += 1;
        assert!(
            validate_hub_header(Arc::new(ordinary))
                .unwrap_err()
                .to_string()
                .contains("blk.0.attn_q.weight")
        );
        let mut extended = remote_fixture("tiny-qwen38.gguf");
        extended.tensors.remove("output_hc_up.weight");
        assert!(
            validate_hub_header(Arc::new(extended))
                .unwrap_err()
                .to_string()
                .contains("output_hc_up.weight")
        );
        let mut tokenizer = remote_fixture("tiny-qwen3moe.gguf");
        tokenizer.meta.insert(
            "tokenizer.ggml.pre".into(),
            Value::String("unsupported".into()),
        );
        assert!(
            validate_hub_header(Arc::new(tokenizer))
                .unwrap_err()
                .to_string()
                .contains("pre-tokenizer")
        );
    }

    fn loaded(moe: bool, context: usize) -> Model {
        Model::load(Arc::new(source(moe)), context).unwrap()
    }

    fn close(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() <= 1e-5, "{x} != {y}");
        }
    }

    #[test]
    fn packed_kv_handles_rewind_reset_and_prefill_on_both_qwen3_paths() {
        use crate::host_kv::Format;
        for moe in [false, true] {
            let model = loaded(moe, 16);
            for format in [Format::Q8, Format::Q4, Format::Q3] {
                let mut state = model.sequence_with_format(format);
                let prompt = [3, 8, 19, 77];
                let expected = model.prefill(&mut state, &prompt).unwrap();
                assert!(expected.logits.iter().all(|v| v.is_finite()));
                assert!(state.kv(0).is_none());
                assert!(state.layers.iter().all(|kv| kv.keys.capacity() == 0 && kv.values.capacity() == 0));
                state.rewind(2);
                assert_eq!(model.prefill(&mut state, &prompt[2..]).unwrap().logits, expected.logits);
                state.reset();
                let mut output = Step::default();
                for token in prompt { model.step_into(&mut state, token, &mut output).unwrap(); }
                assert_eq!(output.logits, expected.logits);
            }
        }
    }

    #[test]
    fn prefill_matches_repeated_decode_for_dense_and_moe() {
        for moe in [false, true] {
            let m = loaded(moe, 16);
            let mut sequential = m.new_sequence();
            let mut batched = m.new_sequence();
            let prompt = [3, 8, 19, 77];
            let mut last = Step::default();
            for token in prompt {
                m.step_into(&mut sequential, token, &mut last).unwrap();
            }
            let prefill = m.prefill(&mut batched, &prompt).unwrap();
            close(&prefill.logits, &last.logits);
            close(&prefill.hidden, &last.hidden);
            assert_eq!(sequential.kv(0), batched.kv(0));
            assert_eq!(batched.position(), prompt.len());
        }
    }

    #[test]
    fn interleaved_requests_are_isolated_and_reset_replays_exactly() {
        let m = loaded(true, 16);
        let mut a = m.new_sequence();
        let mut b = m.new_sequence();
        let mut reference = m.new_sequence();
        m.step(&mut a, 2).unwrap();
        m.step(&mut b, 99).unwrap();
        m.step(&mut b, 101).unwrap();
        let a_result = m.step(&mut a, 3).unwrap();
        let expected = m.prefill(&mut reference, &[2, 3]).unwrap();
        assert_eq!(a_result.logits, expected.logits);
        assert_eq!(a.kv(0), reference.kv(0));
        assert_ne!(a.kv(0), b.kv(0));
        a.reset();
        assert_eq!(a.position(), 0);
        assert!(a.kv(0).unwrap().0.is_empty());
        assert_eq!(m.prefill(&mut a, &[2, 3]).unwrap().logits, expected.logits);
    }

    #[test]
    fn invalid_token_context_and_wrong_owner_do_not_change_state() {
        let m = loaded(false, 3);
        let other = loaded(false, 3);
        let mut state = m.new_sequence();
        m.step(&mut state, 7).unwrap();
        let original_keys = state.kv(0).unwrap().0.to_vec();
        assert!(m.prefill(&mut state, &[1, 2, 3]).is_err());
        assert!(m.prefill(&mut state, &[1, m.vocab_size() as u32]).is_err());
        assert!(m.prefill(&mut state, &[]).is_err());
        assert!(other.step(&mut state, 8).is_err());
        assert_eq!(state.position(), 1);
        assert_eq!(state.kv(0).unwrap().0, original_keys);
        m.prefill(&mut state, &[8, 9]).unwrap();
        assert!(m.step(&mut state, 10).is_err());
        assert_eq!(state.position(), 3);
    }

    #[test]
    fn incomplete_qwen38_and_extended_features_are_rejected_explicitly() {
        let mut g = source(true);
        g.meta.insert(
            "general.architecture".into(),
            Value::String("qwen4exp".into()),
        );
        let error = Model::load(Arc::new(g), 16).unwrap_err().to_string();
        assert!(error.contains("qwen4exp") || error.contains("required"));
        let mut g = source(false);
        g.meta
            .insert("qwen3.attention.sliding_window".into(), Value::U32(16));
        assert!(
            Model::load(Arc::new(g), 16)
                .unwrap_err()
                .to_string()
                .contains("sliding_window")
        );
        let mut g = source(false);
        g.meta.insert(
            "qwen3.rope.scaling.type".into(),
            Value::String("yarn".into()),
        );
        assert!(
            Model::load(Arc::new(g), 16)
                .unwrap_err()
                .to_string()
                .contains("rope.scaling.factor")
        );
        let mut g = source(false);
        g.meta
            .insert("qwen3.rope.dimension_count".into(), Value::U32(16));
        assert!(
            Model::load(Arc::new(g), 16)
                .unwrap_err()
                .to_string()
                .contains("partial RoPE")
        );
        for moe in [false, true] {
            let arch = if moe { "qwen3moe" } else { "qwen3" };
            for suffix in ["rope.freq_base", "attention.layer_norm_rms_epsilon"] {
                let key = format!("{arch}.{suffix}");
                let mut g = source(moe);
                assert!(g.meta.remove(&key).is_some());
                let error = Model::load(Arc::new(g), 16).unwrap_err().to_string();
                assert!(error.contains(&key) && error.contains("required model metadata"));
                for invalid in [0.0, -1.0, f32::INFINITY, f32::NAN] {
                    let mut g = source(moe);
                    g.meta.insert(key.clone(), Value::F32(invalid));
                    let error = Model::load(Arc::new(g), 16).unwrap_err().to_string();
                    assert!(error.contains(&key) && error.contains("finite positive"));
                }
            }
            let key = format!("{arch}.rope.scale_linear");
            let mut g = source(moe);
            g.meta.insert(key.clone(), Value::F32(2.0));
            assert!(
                Model::load(Arc::new(g), 16)
                    .unwrap_err()
                    .to_string()
                    .contains("rope.scale_linear")
            );
            let mut g = source(moe);
            g.meta.insert(key, Value::F32(1.0));
            assert!(Model::load(Arc::new(g), 16).is_ok());
        }
    }

    #[test]
    fn unknown_tensors_and_invalid_router_geometry_are_not_ignored() {
        let mut g = source(false);
        let extra = g.tensors["output_norm.weight"].clone();
        g.tensors.insert("blk.0.attn_q.bias".into(), extra);
        assert!(
            Model::load(Arc::new(g), 16)
                .unwrap_err()
                .to_string()
                .contains("extra tensor")
        );
        let mut g = source(true);
        g.meta
            .insert("qwen3moe.expert_used_count".into(), Value::U32(5));
        assert!(Model::load(Arc::new(g), 16).is_err());
        assert!(Model::load(Arc::new(source(false)), 513).is_err());
    }

    #[test]
    fn projection_failure_rolls_back_appended_kv_for_step_and_prefill() {
        use std::io::Write;
        struct Temporary(PathBuf);
        impl Drop for Temporary {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let g = source(false);
        let mut bytes = std::fs::read(&g.path).unwrap();
        let start = g.tensors["output.weight"].file_offset;
        bytes[start..start + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let temporary = Temporary(std::env::temp_dir().join(format!(
            "forge-projection-error-{}-{stamp}.gguf",
            std::process::id()
        )));
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary.0)
            .unwrap();
        file.write_all(&bytes).unwrap();
        drop(file);
        let m = Model::load(Arc::new(Gguf::open(&temporary.0).unwrap()), 16).unwrap();
        let mut state = m.new_sequence();
        // The decoder is sound; only the final vocabulary projection is corrupt.
        m.forward_token(&mut state, 7, true).unwrap();
        let prefix = state.kv(0).unwrap().0.to_vec();
        assert!(m.step(&mut state, 8).is_err());
        assert_eq!(state.position(), 1);
        assert_eq!(state.kv(0).unwrap().0, prefix);
        assert!(m.prefill(&mut state, &[8, 9, 10]).is_err());
        assert_eq!(state.position(), 1);
        assert_eq!(state.kv(0).unwrap().0, prefix);
    }
}

#[cfg(test)]
mod minicpm5_tests {
    use super::*;
    use std::path::PathBuf;
    fn path() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-minicpm5.gguf")
    }
    fn source() -> Gguf { Gguf::open(path()).unwrap() }
    #[test]
    fn minicpm5_headers_tokenizer_and_feature_gate() {
        let g = source();
        let bytes = std::fs::read(path()).unwrap();
        let header = crate::gguf::RemoteHeader::parse("tiny-minicpm5.gguf",
            &bytes[..g.data_offset], bytes.len() as u64).unwrap();
        let remote = Arc::new(Gguf::from_remote_headers(vec![header]).unwrap());
        if cfg!(feature = "experimental-minicpm5") {
            assert_eq!(validate_hub_header(remote).unwrap(), ("minicpm5_moe".into(), 16));
            let tokenizer = crate::tokenizer::Tokenizer::from_gguf(&g).unwrap();
            assert_eq!(tokenizer.pre_tokenizer(), "minicpm5");
            assert!(tokenizer.is_eos(256) && tokenizer.is_eos(259));
            assert_eq!(tokenizer.decode(&tokenizer.encode("abc 1234</s>").unwrap()).unwrap(), "abc 1234</s>");
        } else {
            assert!(Model::load(Arc::new(g), 16).unwrap_err().to_string().contains("experimental-minicpm5"));
            assert!(validate_hub_header(remote).unwrap_err().to_string().contains("experimental-minicpm5"));
        }
    }
    #[cfg(feature = "experimental-minicpm5")]
    fn close(actual: &[f32], expected: &serde_json::Value) {
        let expected: Vec<f32> = serde_json::from_value(expected.clone()).unwrap();
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &e)) in actual.iter().zip(&expected).enumerate() {
            assert!(a.is_finite() && (a-e).abs() <= 3e-5 + e.abs()*2e-5, "element {i}: {a} != {e}");
        }
    }
    #[test]
    #[cfg(feature = "experimental-minicpm5")]
    fn minicpm5_full_model_matches_independent_dense_gated_routed_shared_equations() {
        let golden: serde_json::Value = serde_json::from_slice(&std::fs::read(path().with_extension("reference.json")).unwrap()).unwrap();
        let prompt: Vec<u32> = serde_json::from_value(golden["prompt"].clone()).unwrap();
        for (normalize, key) in [(true, "normalized"), (false, "unnormalized")] {
            let mut g = source();
            g.meta.insert("minicpm5_moe.expert_weights_norm".into(), Value::Bool(normalize));
            let model = Model::load(Arc::new(g), 16).unwrap();
            assert_eq!(model.config.head_count, 4);
            assert_eq!(model.config.head_count_kv, 2);
            assert_eq!(model.config.embedding_length, 8);
            assert!(model.layers.iter().all(|layer| layer.query_norm.is_empty() && layer.key_norm.is_empty()));
            let mut state = model.new_sequence();
            let mut last = Step::default();
            for (i, &token) in prompt.iter().enumerate() {
                model.step_into(&mut state, token, &mut last).unwrap();
                close(&last.hidden, &golden[key]["steps"][i]["hidden"]);
                close(&last.logits, &golden[key]["steps"][i]["logits"]);
            }
            for layer in 0..3 {
                let (keys, values) = state.kv(layer).unwrap();
                close(keys, &golden[key]["keys"][layer]);
                close(values, &golden[key]["values"][layer]);
            }
            let mut prefill = model.new_sequence();
            assert_eq!(model.prefill(&mut prefill, &prompt).unwrap().logits, last.logits);
            for layer in 0..3 { assert_eq!(state.kv(layer), prefill.kv(layer)); }
            state.reset();
            assert_eq!(state.position(), 0);
            assert_eq!(model.prefill(&mut state, &prompt).unwrap().logits, last.logits);
        }
        for value in golden["omission_max_logit_error"].as_object().unwrap().values() {
            assert!(value.as_f64().unwrap() > 1e-3);
        }
    }
    #[test]
    #[cfg(feature = "experimental-minicpm5")]
    fn minicpm5_unsupported_variants_and_missing_semantics_are_rejected() {
        for (suffix, value) in [
            ("expert_group_count", Value::U32(2)),
            ("expert_group_used_count", Value::U32(2)),
            ("expert_gating_func", Value::U32(1)),
            ("leading_dense_block_count", Value::U32(3)),
            ("expert_shared_count", Value::U32(3)),
            ("expert_weights_norm_eps", Value::F32(1e-3)),
            ("logit_scale", Value::F32(2.0)),
            ("attention.value_length", Value::U32(8)),
            ("attention.q_lora_rank", Value::U32(4)),
        ] {
            let mut g = source();
            g.meta.insert(format!("minicpm5_moe.{suffix}"), value);
            assert!(Model::load(Arc::new(g), 16).is_err(), "{suffix}");
        }
        for suffix in ["expert_weights_norm", "expert_weights_scale"] {
            let mut g = source();
            g.meta.remove(&format!("minicpm5_moe.{suffix}"));
            assert!(Model::load(Arc::new(g), 16).is_err());
        }
        for tensor in ["blk.0.attn_gate.weight", "blk.1.exp_probs_b.bias", "blk.1.ffn_down_shexp.weight"] {
            let mut g = source(); g.tensors.remove(tensor);
            assert!(Model::load(Arc::new(g), 16).is_err(), "{tensor}");
        }
    }
    #[test]
    #[cfg(feature = "experimental-minicpm5")]
    fn minicpm5_failed_shared_projection_rolls_back_all_cache_layers() {
        use std::sync::atomic::{AtomicBool, Ordering};
        #[derive(Debug)]
        struct Failing { key: crate::gguf::TensorKey, armed: Arc<AtomicBool> }
        impl MatvecExecutor for Failing {
            fn matvec(&self, tensor: &Tensor<'_>, input: &[f32], output: &mut [f32]) -> Result<()> {
                ensure!(!(self.armed.load(Ordering::Relaxed) && tensor.cache_key() == self.key), "injected shared projection failure");
                tensor.matvec_into(input, output)
            }
            fn name(&self) -> &'static str { "test" }
        }
        let g = Arc::new(source());
        let armed = Arc::new(AtomicBool::new(false));
        let executor = Arc::new(Failing { key: g.tensor("blk.1.ffn_down_shexp.weight").unwrap().cache_key(), armed: Arc::clone(&armed) });
        let model = Model::load_with_executor(g, 16, executor).unwrap();
        let mut state = model.new_sequence();
        model.step(&mut state, 65).unwrap();
        let saved: Vec<_> = (0..3).map(|i| { let (k,v)=state.kv(i).unwrap(); (k.to_vec(),v.to_vec()) }).collect();
        armed.store(true, Ordering::Relaxed);
        assert!(model.step(&mut state, 66).is_err());
        assert!(model.prefill(&mut state, &[66, 90]).is_err());
        assert_eq!(state.position(), 1);
        for (i,(k,v)) in saved.iter().enumerate() { assert_eq!(state.kv(i).unwrap(), (k.as_slice(),v.as_slice())); }
        armed.store(false, Ordering::Relaxed);
        let actual = model.step(&mut state, 66).unwrap();
        let mut fresh = model.new_sequence();
        assert_eq!(actual.logits, model.prefill(&mut fresh, &[65,66]).unwrap().logits);
    }
}
