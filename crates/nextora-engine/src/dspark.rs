//! Native reference implementation of the vanilla Qwen3 DSpark draft model.
//!
//! Equations follow the public DeepSpec model and evaluation contracts. This
//! independent implementation uses the engine's GGUF reader and scalar model
//! operations. Its target verification is serial exact greedy CPU/hybrid
//! execution. No pretrained parity or hardware speedup is implied.
use crate::{
    gguf::{Gguf, Value as GgufValue},
    math,
    model::Step,
    quant::QuantType,
    runtime::{self, Backend, BackendArgs, RuntimeModel},
};
use anyhow::{Context, Result, ensure};
use clap::Args;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, path::PathBuf, sync::Arc, time::Instant};

#[derive(Clone, Debug, Deserialize, Serialize)]
struct Config {
    architectures: Vec<String>,
    model_type: String,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_target_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    vocab_size: usize,
    block_size: usize,
    mask_token_id: u32,
    target_layer_ids: Vec<usize>,
    markov_rank: usize,
    markov_head_type: String,
    enable_confidence_head: bool,
    #[serde(default)]
    confidence_head_with_markov: Option<bool>,
    rms_norm_eps: f32,
    max_position_embeddings: usize,
    hidden_act: String,
    layer_types: Vec<String>,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    mlp_bias: bool,
    #[serde(default)]
    use_sliding_window: bool,
    #[serde(default)]
    tie_word_embeddings: bool,
    #[serde(default)]
    sliding_window: Option<usize>,
    #[serde(default)]
    attention_dropout: f32,
    #[serde(default)]
    rope_theta: Option<f32>,
    #[serde(default)]
    rope_parameters: Option<Value>,
    #[serde(default)]
    rope_scaling: Option<Value>,
}
impl Config {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.architectures == ["Qwen3DSparkModel"] && self.model_type == "qwen3",
            "expected Qwen3DSparkModel architecture"
        );
        ensure!(
            self.markov_head_type == "vanilla" && self.hidden_act == "silu",
            "only vanilla Markov and SiLU DSpark are implemented"
        );
        ensure!(
            !self.attention_bias
                && !self.mlp_bias
                && !self.use_sliding_window
                && !self.tie_word_embeddings
                && self.sliding_window.is_none_or(|n| n == 0)
                && self.attention_dropout == 0.0
                && self.rope_scaling.is_none(),
            "unsupported DSpark bias, dropout, sliding window, tied embedding or scaled RoPE"
        );
        for (name, value, limit) in [
            ("hidden_size", self.hidden_size, 65536),
            ("intermediate_size", self.intermediate_size, 1_048_576),
            ("num_hidden_layers", self.num_hidden_layers, 512),
            ("num_target_layers", self.num_target_layers, 512),
            ("num_attention_heads", self.num_attention_heads, 65536),
            ("num_key_value_heads", self.num_key_value_heads, 65536),
            ("head_dim", self.head_dim, 65536),
            ("vocab_size", self.vocab_size, 2_000_000),
            ("block_size", self.block_size, 32),
            ("markov_rank", self.markov_rank, 65536),
            (
                "max_position_embeddings",
                self.max_position_embeddings,
                1_048_576,
            ),
        ] {
            ensure!(
                (1..=limit).contains(&value),
                "{name} exceeds supported DSpark bounds"
            );
        }
        ensure!(
            self.num_attention_heads % self.num_key_value_heads == 0 && self.head_dim % 2 == 0,
            "invalid DSpark attention geometry"
        );
        ensure!(
            self.num_attention_heads
                .checked_mul(self.head_dim)
                .is_some_and(|n| n <= 1_048_576),
            "DSpark query width exceeds bound"
        );
        ensure!(
            self.layer_types.len() == self.num_hidden_layers
                && self.layer_types.iter().all(|s| s == "full_attention"),
            "DSpark requires full attention in every draft layer"
        );
        ensure!(
            (self.mask_token_id as usize) < self.vocab_size,
            "mask token is outside draft vocabulary"
        );
        // Upstream target_layer_ids are decoder-block IDs; target_forward selects
        // hidden_states[id + 1]. The final tuple entry is normalized, so this
        // narrow path rejects a final-block tap instead of changing its meaning.
        ensure!(
            !self.target_layer_ids.is_empty()
                && self.target_layer_ids.len() <= 16
                && self
                    .target_layer_ids
                    .iter()
                    .all(|&i| i < self.num_target_layers.saturating_sub(1))
                && self.target_layer_ids.windows(2).all(|p| p[0] < p[1]),
            "invalid, duplicate or final-layer DSpark target taps"
        );
        ensure!(
            self.rms_norm_eps.is_finite() && self.rms_norm_eps > 0.0,
            "invalid DSpark RMS epsilon"
        );
        ensure!(
            !self.enable_confidence_head || self.confidence_head_with_markov.is_some(),
            "enabled confidence head requires explicit confidence_head_with_markov"
        );
        self.rope_base()?;
        crate::speculative::check_block_size(self.block_size, self.vocab_size, self.hidden_size)?;
        Ok(())
    }
    fn rope_base(&self) -> Result<f32> {
        let theta = if let Some(parameters) = &self.rope_parameters {
            let object = parameters
                .as_object()
                .context("rope_parameters must be an object")?;
            ensure!(
                object
                    .keys()
                    .all(|s| matches!(s.as_str(), "rope_type" | "rope_theta"))
                    && object.get("rope_type").and_then(Value::as_str) == Some("default"),
                "only default DSpark RoPE is implemented"
            );
            object
                .get("rope_theta")
                .and_then(Value::as_f64)
                .context("default RoPE requires rope_theta")? as f32
        } else {
            self.rope_theta
                .context("default RoPE requires explicit rope_theta")?
        };
        ensure!(theta.is_finite() && theta > 0.0, "invalid DSpark RoPE base");
        Ok(theta)
    }
    fn kv_width(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }
    fn query_width(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }
    fn tap_width(&self) -> usize {
        self.target_layer_ids.len() * self.hidden_size
    }
}
#[derive(Clone, Debug, Serialize)]
struct MemoryPlan {
    mapped_weight_page_allowance_bytes: u64,
    context_cache_capacity_bytes: u64,
    scratch_and_vectors_reserve_bytes: u64,
    total_draft_reserve_bytes: u64,
    budget_bytes: u64,
    retains_full_target_features: bool,
}
fn planned_memory(
    c: &Config,
    mapped_bytes: usize,
    context: usize,
    budget: u64,
) -> Result<MemoryPlan> {
    ensure!(
        context > 0 && context <= c.max_position_embeddings,
        "draft context must be within configured positions"
    );
    let h = c.hidden_size as u128;
    let q = c.query_width() as u128;
    let kv = c.kv_width() as u128;
    let b = c.block_size as u128;
    let layers = c.num_hidden_layers as u128;
    let cells = context as u128 + b;
    let cache = cells * kv * 2 * layers * 4;
    let scratch = (b
        * (16 * h
            + 4 * q
            + 4 * kv
            + 4 * c.intermediate_size as u128
            + 4 * c.vocab_size as u128
            + 2 * c.markov_rank as u128)
        + cells * (c.num_attention_heads as u128 + 16)
        + (8 * h + 2 * kv + 2 * c.head_dim as u128) * layers
        + 2 * c.tap_width() as u128)
        * 4;
    let total = u64::try_from(mapped_bytes as u128 + cache + scratch)
        .context("draft memory reservation overflow")?;
    ensure!(
        total <= budget,
        "DSpark draft needs {total} reserved bytes but its budget is {budget}"
    );
    Ok(MemoryPlan {
        mapped_weight_page_allowance_bytes: mapped_bytes as u64,
        context_cache_capacity_bytes: u64::try_from(cache)?,
        scratch_and_vectors_reserve_bytes: u64::try_from(scratch)?,
        total_draft_reserve_bytes: total,
        budget_bytes: budget,
        retains_full_target_features: false,
    })
}
fn hash_value(hash: &mut Sha256, value: &GgufValue) {
    macro_rules! number {
        ($tag:expr,$x:expr) => {{
            hash.update(($tag as u32).to_le_bytes());
            hash.update($x.to_le_bytes());
        }};
    }
    match value {
        GgufValue::U8(x) => number!(0, x),
        GgufValue::I8(x) => number!(1, x),
        GgufValue::U16(x) => number!(2, x),
        GgufValue::I16(x) => number!(3, x),
        GgufValue::U32(x) => number!(4, x),
        GgufValue::I32(x) => number!(5, x),
        GgufValue::F32(x) => number!(6, x),
        GgufValue::Bool(x) => {
            hash.update(7u32.to_le_bytes());
            hash.update([u8::from(*x)]);
        }
        GgufValue::String(x) => {
            hash.update(8u32.to_le_bytes());
            hash.update((x.len() as u64).to_le_bytes());
            hash.update(x.as_bytes());
        }
        GgufValue::Array(items) => {
            hash.update(9u32.to_le_bytes());
            hash.update((items.len() as u64).to_le_bytes());
            for x in items {
                hash_value(hash, x);
            }
        }
        GgufValue::U64(x) => number!(10, x),
        GgufValue::I64(x) => number!(11, x),
        GgufValue::F64(x) => number!(12, x),
    }
}
fn tokenizer_fingerprint(source: &Gguf) -> String {
    let mut hash = Sha256::new();
    hash.update(b"nextora-dspark-tokenizer-v1\0");
    for (name, value) in source
        .meta
        .iter()
        .filter(|(key, _)| key.starts_with("tokenizer."))
    {
        hash.update((name.len() as u64).to_le_bytes());
        hash.update(name.as_bytes());
        hash_value(&mut hash, value);
    }
    format!("{:x}", hash.finalize())
}
struct Layer {
    prefix: String,
    input_norm: Vec<f32>,
    post_norm: Vec<f32>,
    query_norm: Vec<f32>,
    key_norm: Vec<f32>,
}
struct Draft {
    source: Arc<Gguf>,
    config: Config,
    layers: Vec<Layer>,
    hidden_norm: Vec<f32>,
    norm: Vec<f32>,
    confidence_bias: f32,
    rope: Vec<f32>,
    target_tokenizer: String,
    owner: Arc<()>,
}
struct State {
    owner: Arc<()>,
    position: usize,
    context: usize,
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}
impl State {
    fn capacity_bytes(&self) -> usize {
        self.keys
            .iter()
            .chain(&self.values)
            .map(|v| v.capacity() * 4)
            .sum()
    }
}
#[cfg_attr(not(test), allow(dead_code))]
struct Proposal {
    tokens: Vec<u32>,
    confidence_logits: Vec<f32>,
    hidden: Vec<Vec<f32>>,
    logits: Vec<Vec<f32>>,
}
impl Draft {
    fn from_gguf(source: Arc<Gguf>, context: usize, budget: u64) -> Result<Self> {
        ensure!(
            source
                .meta
                .get("general.architecture")
                .and_then(GgufValue::as_str)
                == Some("nextora_dspark"),
            "draft is not an experimental Nextora DSpark GGUF"
        );
        ensure!(
            source
                .meta
                .get("nextora_dspark.schema_version")
                .and_then(GgufValue::as_u64)
                == Some(1),
            "unsupported DSpark GGUF schema"
        );
        let config: Config = serde_json::from_str(
            source
                .meta
                .get("nextora_dspark.config_json")
                .and_then(GgufValue::as_str)
                .context("draft config JSON is missing")?,
        )?;
        config.validate()?;
        // Admission happens before decoding any norm vectors or reserving state.
        planned_memory(&config, source.mapped_bytes(), context, budget)?;
        let target_tokenizer = source
            .meta
            .get("nextora_dspark.target_tokenizer_sha256")
            .and_then(GgufValue::as_str)
            .context("draft target tokenizer binding is missing")?
            .to_owned();
        ensure!(
            target_tokenizer.len() == 64
                && target_tokenizer
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
            "invalid target tokenizer binding"
        );
        let h = config.hidden_size;
        let ff = config.intermediate_size;
        let rank = config.markov_rank;
        let mut expected: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (name, shape) in [
            ("embed_tokens.weight", vec![h, config.vocab_size]),
            ("lm_head.weight", vec![h, config.vocab_size]),
            ("fc.weight", vec![config.tap_width(), h]),
            ("hidden_norm.weight", vec![h]),
            ("norm.weight", vec![h]),
            (
                "markov_head.markov_w1.weight",
                vec![rank, config.vocab_size],
            ),
            (
                "markov_head.markov_w2.weight",
                vec![rank, config.vocab_size],
            ),
        ] {
            expected.insert(name.to_owned(), shape);
        }
        if config.enable_confidence_head {
            expected.insert(
                "confidence_head.proj.weight".into(),
                vec![
                    h + if config.confidence_head_with_markov == Some(true) {
                        rank
                    } else {
                        0
                    },
                    1,
                ],
            );
            expected.insert("confidence_head.proj.bias".into(), vec![1]);
        }
        for i in 0..config.num_hidden_layers {
            for (name, shape) in [
                ("input_layernorm.weight", vec![h]),
                ("post_attention_layernorm.weight", vec![h]),
                ("self_attn.q_norm.weight", vec![config.head_dim]),
                ("self_attn.k_norm.weight", vec![config.head_dim]),
                ("self_attn.q_proj.weight", vec![h, config.query_width()]),
                ("self_attn.k_proj.weight", vec![h, config.kv_width()]),
                ("self_attn.v_proj.weight", vec![h, config.kv_width()]),
                ("self_attn.o_proj.weight", vec![config.query_width(), h]),
                ("mlp.gate_proj.weight", vec![h, ff]),
                ("mlp.up_proj.weight", vec![h, ff]),
                ("mlp.down_proj.weight", vec![ff, h]),
            ] {
                expected.insert(format!("layers.{i}.{name}"), shape);
            }
        }
        ensure!(
            expected.len() == source.tensors.len(),
            "unexpected or missing DSpark tensors"
        );
        for (name, shape) in expected {
            let info = source
                .tensors
                .get(&name)
                .with_context(|| format!("missing draft tensor {name}"))?;
            ensure!(
                info.dims
                    .iter()
                    .copied()
                    .eq(shape.iter().map(|&n| n as u64)),
                "DSpark tensor {name} shape mismatch"
            );
            ensure!(
                matches!(info.ty, QuantType::F32 | QuantType::F16 | QuantType::BF16),
                "DSpark tensor {name} must preserve F32, F16 or BF16 weights"
            );
        }
        let vector = |name: &str| -> Result<Vec<f32>> {
            let row = source.tensor(name)?.row(0)?;
            math::finite(&row, name)?;
            Ok(row)
        };
        let hidden_norm = vector("hidden_norm.weight")?;
        let norm = vector("norm.weight")?;
        let confidence_bias = if config.enable_confidence_head {
            vector("confidence_head.proj.bias")?[0]
        } else {
            0.0
        };
        let mut layers = Vec::new();
        for i in 0..config.num_hidden_layers {
            let prefix = format!("layers.{i}");
            layers.push(Layer {
                input_norm: vector(&format!("{prefix}.input_layernorm.weight"))?,
                post_norm: vector(&format!("{prefix}.post_attention_layernorm.weight"))?,
                query_norm: vector(&format!("{prefix}.self_attn.q_norm.weight"))?,
                key_norm: vector(&format!("{prefix}.self_attn.k_norm.weight"))?,
                prefix,
            });
        }
        let rope = math::rope_inverse_frequencies(config.head_dim, config.rope_base()?)?;
        Ok(Self {
            source,
            config,
            layers,
            hidden_norm,
            norm,
            confidence_bias,
            rope,
            target_tokenizer,
            owner: Arc::new(()),
        })
    }
    fn memory_plan(&self, context: usize, budget: u64) -> Result<MemoryPlan> {
        planned_memory(&self.config, self.source.mapped_bytes(), context, budget)
    }
    fn new_state(&self, context: usize, budget: u64) -> Result<State> {
        self.memory_plan(context, budget)?;
        let capacity = context
            .checked_add(self.config.block_size)
            .and_then(|n| n.checked_mul(self.config.kv_width()))
            .context("draft cache capacity overflow")?;
        let mut keys = Vec::new();
        let mut values = Vec::new();
        for _ in &self.layers {
            let mut key = Vec::new();
            key.try_reserve_exact(capacity)
                .context("allocate draft key cache")?;
            let mut value = Vec::new();
            value
                .try_reserve_exact(capacity)
                .context("allocate draft value cache")?;
            keys.push(key);
            values.push(value);
        }
        Ok(State {
            owner: self.owner.clone(),
            position: 0,
            context,
            keys,
            values,
        })
    }
    fn validate_target(&self, target: &RuntimeModel, context: usize) -> Result<()> {
        ensure!(
            target.config().architecture == "qwen3"
                && matches!(target.backend(), Backend::Cpu | Backend::Hybrid),
            "learned DSpark requires a dense Qwen3 target on explicit CPU or hybrid"
        );
        ensure!(
            target.config().embedding_length == self.config.hidden_size
                && target.vocab_size() == self.config.vocab_size
                && target.config().block_count == self.config.num_target_layers,
            "DSpark target geometry differs from the bound draft"
        );
        ensure!(
            tokenizer_fingerprint(&target.source) == self.target_tokenizer,
            "DSpark target tokenizer metadata differs from the conversion binding"
        );
        ensure!(
            context <= self.config.max_position_embeddings,
            "requested context exceeds draft position limit"
        );
        Ok(())
    }
    fn linear(&self, name: &str, input: &[f32], output: &mut [f32]) -> Result<()> {
        self.source.tensor(name)?.matvec_into(input, output)?;
        math::finite(output, name)
    }
    fn angles(&self, position: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        let mut cos = vec![0.0; self.rope.len()];
        let mut sin = vec![0.0; self.rope.len()];
        math::rope_angles(position, &self.rope, &mut cos, &mut sin)?;
        Ok((cos, sin))
    }
    fn append_target(&self, state: &mut State, taps: &[f32]) -> Result<()> {
        ensure!(
            Arc::ptr_eq(&self.owner, &state.owner),
            "draft state belongs to a different model"
        );
        ensure!(
            state.position < state.context && taps.len() == self.config.tap_width(),
            "target feature row exceeds draft context or geometry"
        );
        let c = &self.config;
        let mut projected = vec![0.0; c.hidden_size];
        let mut normalized = vec![0.0; c.hidden_size];
        self.linear("fc.weight", taps, &mut projected)?;
        math::rms_norm(
            &projected,
            &self.hidden_norm,
            c.rms_norm_eps,
            &mut normalized,
        )?;
        let (cos, sin) = self.angles(state.position)?;
        // Stage every layer before modifying the initialized prefix.
        let mut staged = Vec::new();
        for layer in &self.layers {
            let mut key = vec![0.0; c.kv_width()];
            let mut value = vec![0.0; c.kv_width()];
            self.linear(
                &format!("{}.self_attn.k_proj.weight", layer.prefix),
                &normalized,
                &mut key,
            )?;
            self.linear(
                &format!("{}.self_attn.v_proj.weight", layer.prefix),
                &normalized,
                &mut value,
            )?;
            math::rms_norm_heads(&mut key, &layer.key_norm, c.rms_norm_eps)?;
            math::rope_heads(&mut key, c.head_dim, &cos, &sin)?;
            staged.push((key, value));
        }
        for ((keys, values), (key, value)) in
            state.keys.iter_mut().zip(&mut state.values).zip(staged)
        {
            keys.extend(key);
            values.extend(value);
        }
        state.position += 1;
        Ok(())
    }
    fn propose(
        &self,
        state: &mut State,
        anchor: u32,
        limit: usize,
        threshold: f32,
        capture: bool,
    ) -> Result<Proposal> {
        ensure!(
            Arc::ptr_eq(&self.owner, &state.owner),
            "draft state belongs to a different model"
        );
        let c = &self.config;
        ensure!(
            (anchor as usize) < c.vocab_size && (1..=c.block_size).contains(&limit),
            "draft anchor or requested count is invalid"
        );
        ensure!(
            threshold.is_finite()
                && (0.0..=1.0).contains(&threshold)
                && (threshold == 0.0 || c.enable_confidence_head),
            "confidence threshold requires a trained confidence head"
        );
        ensure!(
            state
                .position
                .checked_add(c.block_size)
                .is_some_and(|n| n <= c.max_position_embeddings),
            "full fixed draft block exceeds position limit"
        );
        let prefix = state.position * c.kv_width();
        let result = (|| -> Result<Proposal> {
            let mut hidden = Vec::new();
            for row in 0..c.block_size {
                let embedding = self
                    .source
                    .tensor("embed_tokens.weight")?
                    .row(if row == 0 { anchor } else { c.mask_token_id } as usize)?;
                math::finite(&embedding, "draft embedding")?;
                hidden.push(embedding);
            }
            for (index, layer) in self.layers.iter().enumerate() {
                let mut queries = Vec::new();
                for (row, residual) in hidden.iter().enumerate() {
                    let mut normalized = vec![0.0; c.hidden_size];
                    math::rms_norm(residual, &layer.input_norm, c.rms_norm_eps, &mut normalized)?;
                    let mut query = vec![0.0; c.query_width()];
                    let mut key = vec![0.0; c.kv_width()];
                    let mut value = vec![0.0; c.kv_width()];
                    self.linear(
                        &format!("{}.self_attn.q_proj.weight", layer.prefix),
                        &normalized,
                        &mut query,
                    )?;
                    self.linear(
                        &format!("{}.self_attn.k_proj.weight", layer.prefix),
                        &normalized,
                        &mut key,
                    )?;
                    self.linear(
                        &format!("{}.self_attn.v_proj.weight", layer.prefix),
                        &normalized,
                        &mut value,
                    )?;
                    math::rms_norm_heads(&mut query, &layer.query_norm, c.rms_norm_eps)?;
                    math::rms_norm_heads(&mut key, &layer.key_norm, c.rms_norm_eps)?;
                    let (cos, sin) = self.angles(state.position + row)?;
                    math::rope_heads(&mut query, c.head_dim, &cos, &sin)?;
                    math::rope_heads(&mut key, c.head_dim, &cos, &sin)?;
                    state.keys[index].extend(key);
                    state.values[index].extend(value);
                    queries.push(query);
                }
                // All noise K/V rows are visible to every draft query. Reusing
                // causal Model::step here would change the trained equations.
                for (residual, query) in hidden.iter_mut().zip(queries) {
                    let mut attention = vec![0.0; c.query_width()];
                    let mut scores = Vec::new();
                    math::attention(
                        &query,
                        &state.keys[index],
                        &state.values[index],
                        state.position + c.block_size,
                        c.num_attention_heads,
                        c.num_key_value_heads,
                        c.head_dim,
                        &mut scores,
                        &mut attention,
                    )?;
                    let mut projected = vec![0.0; c.hidden_size];
                    self.linear(
                        &format!("{}.self_attn.o_proj.weight", layer.prefix),
                        &attention,
                        &mut projected,
                    )?;
                    math::residual_add(residual, &projected)?;
                    let mut normalized = vec![0.0; c.hidden_size];
                    math::rms_norm(residual, &layer.post_norm, c.rms_norm_eps, &mut normalized)?;
                    let mut gate = vec![0.0; c.intermediate_size];
                    let mut up = vec![0.0; c.intermediate_size];
                    self.linear(
                        &format!("{}.mlp.gate_proj.weight", layer.prefix),
                        &normalized,
                        &mut gate,
                    )?;
                    self.linear(
                        &format!("{}.mlp.up_proj.weight", layer.prefix),
                        &normalized,
                        &mut up,
                    )?;
                    math::swiglu(&mut gate, &up)?;
                    self.linear(
                        &format!("{}.mlp.down_proj.weight", layer.prefix),
                        &gate,
                        &mut projected,
                    )?;
                    math::residual_add(residual, &projected)?;
                }
                state.keys[index].truncate(prefix);
                state.values[index].truncate(prefix);
            }
            let mut proposal = Proposal {
                tokens: Vec::new(),
                confidence_logits: Vec::new(),
                hidden: Vec::new(),
                logits: Vec::new(),
            };
            let mut previous = anchor;
            let mut permitted = limit;
            for (index, residual) in hidden.into_iter().enumerate() {
                let mut normalized = vec![0.0; c.hidden_size];
                math::rms_norm(&residual, &self.norm, c.rms_norm_eps, &mut normalized)?;
                let mut logits = vec![0.0; c.vocab_size];
                self.linear("lm_head.weight", &normalized, &mut logits)?;
                let markov = self
                    .source
                    .tensor("markov_head.markov_w1.weight")?
                    .row(previous as usize)?;
                let mut bias = vec![0.0; c.vocab_size];
                self.linear("markov_head.markov_w2.weight", &markov, &mut bias)?;
                math::residual_add(&mut logits, &bias)?;
                if c.enable_confidence_head {
                    let mut features = normalized.clone();
                    if c.confidence_head_with_markov == Some(true) {
                        features.extend_from_slice(&markov);
                    }
                    let mut confidence = [0.0];
                    self.linear("confidence_head.proj.weight", &features, &mut confidence)?;
                    confidence[0] += self.confidence_bias;
                    math::finite(&confidence, "confidence head")?;
                    proposal.confidence_logits.push(confidence[0]);
                    let probability = 1.0 / (1.0 + (-confidence[0]).exp());
                    if probability < threshold {
                        permitted = permitted.min(index);
                    }
                }
                previous = runtime::greedy(&logits)?;
                proposal.tokens.push(previous);
                if capture {
                    proposal.hidden.push(normalized);
                    proposal.logits.push(logits);
                }
            }
            proposal.tokens.truncate(permitted);
            Ok(proposal)
        })();
        for (keys, values) in state.keys.iter_mut().zip(&mut state.values) {
            keys.truncate(prefix);
            values.truncate(prefix);
        }
        result
    }
}

#[derive(Args)]
pub struct DsparkArgs {
    /// Bound ordinary dense Qwen3 target GGUF.
    #[arg(long)]
    pub model: PathBuf,
    /// Experimental DSpark GGUF produced by scripts/convert_dspark.py.
    #[arg(long)]
    pub draft: PathBuf,
    #[command(flatten)]
    pub backend: BackendArgs,
    #[arg(long, default_value_t = 4096)]
    pub ctx: usize,
    #[arg(long)]
    pub prompt: String,
    #[arg(long, default_value_t = 128)]
    pub max_tokens: usize,
    /// Separate total draft reserve: mapped weights, context cache and scratch.
    #[arg(long, default_value_t = 4096)]
    pub draft_ram_mib: usize,
    /// Keep only the leading proposals whose confidence meets this threshold.
    #[arg(long, default_value_t = 0.0)]
    pub confidence_threshold: f32,
    #[arg(long)]
    pub verify_baseline: bool,
}
#[derive(Default, Serialize)]
struct Statistics {
    target_steps: usize,
    draft_blocks: usize,
    proposed_tokens: usize,
    accepted_tokens: usize,
    rejection_events: usize,
    confidence_pruned_tokens: usize,
    position_limit_fallbacks: usize,
    draft_seconds: f64,
    cache_append_seconds: f64,
}
#[derive(Serialize)]
struct Generation {
    token_ids: Vec<u32>,
    finish_reason: &'static str,
    prefill_seconds: f64,
    decode_seconds: f64,
    statistics: Statistics,
    draft_cache_capacity_bytes: usize,
    draft_cache_initialized_tokens: usize,
}
fn generate(
    model: &RuntimeModel,
    draft: &Draft,
    prompt: &[u32],
    maximum: usize,
    budget: u64,
    threshold: f32,
) -> Result<Generation> {
    generate_with_proposal(
        model,
        draft,
        prompt,
        maximum,
        budget,
        threshold,
        |draft, state, anchor, limit, threshold| {
            draft.propose(state, anchor, limit, threshold, false)
        },
    )
}
fn generate_with_proposal(
    model: &RuntimeModel,
    draft: &Draft,
    prompt: &[u32],
    maximum: usize,
    budget: u64,
    threshold: f32,
    mut propose: impl FnMut(&Draft, &mut State, u32, usize, f32) -> Result<Proposal>,
) -> Result<Generation> {
    ensure!(
        !prompt.is_empty() && maximum > 0,
        "DSpark requires a nonempty prompt and positive output limit"
    );
    ensure!(
        prompt
            .len()
            .checked_add(maximum)
            .is_some_and(|n| n <= model.context()),
        "prompt plus output exceeds target context"
    );
    ensure!(
        threshold.is_finite()
            && (0.0..=1.0).contains(&threshold)
            && (threshold == 0.0 || draft.config.enable_confidence_head),
        "invalid DSpark confidence threshold or missing head"
    );
    draft.validate_target(model, model.context())?;
    let mut state = draft.new_state(model.context(), budget)?;
    let mut target = model.new_sequence()?;
    let mut output = Step::default();
    let mut taps = Vec::new();
    let mut statistics = Statistics::default();
    let prefill = Instant::now();
    for (index, &token) in prompt.iter().enumerate() {
        model.step_with_taps(
            &mut target,
            token,
            &draft.config.target_layer_ids,
            index + 1 == prompt.len(),
            false,
            &mut output,
            &mut taps,
        )?;
        let append = Instant::now();
        draft.append_target(&mut state, &taps)?;
        statistics.cache_append_seconds += append.elapsed().as_secs_f64();
    }
    let prefill_seconds = prefill.elapsed().as_secs_f64();
    let decode = Instant::now();
    let mut ids = Vec::new();
    let mut finish = "length";
    'generation: while ids.len() < maximum {
        let anchor = runtime::greedy(&output.logits)?;
        if model.tokenizer.is_eos(anchor) {
            finish = "stop";
            break;
        }
        ids.push(anchor);
        if ids.len() == maximum {
            break;
        }
        ensure!(
            state.position == target.position(),
            "draft and target initialized prefixes diverged"
        );
        let limit = (maximum - ids.len()).min(draft.config.block_size);
        let candidates = if state
            .position
            .checked_add(draft.config.block_size)
            .is_some_and(|n| n <= draft.config.max_position_embeddings)
        {
            let begin = Instant::now();
            let proposed = propose(draft, &mut state, anchor, limit, threshold)?;
            statistics.draft_seconds += begin.elapsed().as_secs_f64();
            ensure!(
                proposed.tokens.len() <= limit
                    && proposed
                        .tokens
                        .iter()
                        .all(|&t| (t as usize) < model.vocab_size()),
                "draft proposal exceeds requested count or vocabulary"
            );
            statistics.draft_blocks += 1;
            statistics.proposed_tokens += proposed.tokens.len();
            statistics.confidence_pruned_tokens += limit - proposed.tokens.len();
            proposed.tokens
        } else {
            statistics.position_limit_fallbacks += 1;
            Vec::new()
        };
        let mut advance = |token: u32, output: &mut Step| -> Result<()> {
            model.step_with_taps(
                &mut target,
                token,
                &draft.config.target_layer_ids,
                true,
                true,
                output,
                &mut taps,
            )?;
            let begin = Instant::now();
            draft.append_target(&mut state, &taps)?;
            statistics.cache_append_seconds += begin.elapsed().as_secs_f64();
            statistics.target_steps += 1;
            Ok(())
        };
        advance(anchor, &mut output)?;
        for candidate in candidates {
            let actual = runtime::greedy(&output.logits)?;
            if candidate != actual {
                statistics.rejection_events += 1;
                break;
            }
            statistics.accepted_tokens += 1;
            if model.tokenizer.is_eos(candidate) {
                finish = "stop";
                break 'generation;
            }
            ids.push(candidate);
            if ids.len() == maximum {
                break 'generation;
            }
            advance(candidate, &mut output)?;
        }
    }
    Ok(Generation {
        token_ids: ids,
        finish_reason: finish,
        prefill_seconds,
        decode_seconds: decode.elapsed().as_secs_f64(),
        statistics,
        draft_cache_capacity_bytes: state.capacity_bytes(),
        draft_cache_initialized_tokens: state.position,
    })
}
pub fn run(args: DsparkArgs) -> Result<Value> {
    ensure!(
        cfg!(feature = "experimental-dspark"),
        "dspark-generate requires --features experimental-dspark"
    );
    ensure!(
        matches!(args.backend.selected()?, Backend::Cpu | Backend::Hybrid),
        "learned DSpark requires explicit --backend cpu or hybrid; resident GPU target taps are not implemented"
    );
    ensure!(
        args.ctx > 0 && args.max_tokens > 0,
        "context and output limit must be positive"
    );
    ensure!(
        args.confidence_threshold.is_finite() && (0.0..=1.0).contains(&args.confidence_threshold),
        "confidence threshold must be finite in [0,1]"
    );
    let budget = u64::try_from(args.draft_ram_mib)?
        .checked_mul(1024 * 1024)
        .context("draft RAM budget overflow")?;
    let prompt_text = crate::speculative::read_prompt(&args.prompt)?;
    let begin = Instant::now();
    let model = RuntimeModel::load(&args.model, args.ctx, &args.backend)?;
    let host = model.host_memory_plan();
    let preserved = host
        .os_margin_bytes
        .checked_add(host.dense_page_allowance_bytes)
        .and_then(|n| n.checked_add(host.state_reserve_bytes))
        .and_then(|n| n.checked_add(host.expert_cache_capacity_bytes as u64))
        .context("target RAM reserve overflow")?;
    let available = crate::memory::available_memory()?;
    let available_draft = available
        .checked_sub(preserved)
        .context("available RAM cannot preserve the target and OS reserves")?;
    let draft = Draft::from_gguf(
        Arc::new(Gguf::open(&args.draft)?),
        args.ctx,
        budget.min(available_draft),
    )?;
    draft.validate_target(&model, args.ctx)?;
    let plan = draft.memory_plan(args.ctx, budget)?;
    ensure!(
        preserved
            .checked_add(plan.total_draft_reserve_bytes)
            .is_some_and(|n| n <= available),
        "draft reservation would consume target or OS reserves"
    );
    let load_seconds = begin.elapsed().as_secs_f64();
    let prompt = model.tokenizer.encode(&prompt_text)?;
    let result = generate(
        &model,
        &draft,
        &prompt,
        args.max_tokens,
        budget,
        args.confidence_threshold,
    )?;
    let runtime_report = model.report();
    let ordinary = if args.verify_baseline {
        Some(crate::speculative::baseline(
            &model,
            &prompt,
            args.max_tokens,
        )?)
    } else {
        None
    };
    let baseline_report=ordinary.as_ref().map(|baseline|json!({
        "greedy_tokens_equal":baseline.token_ids==result.token_ids && baseline.finish_reason==result.finish_reason,
        "token_ids":baseline.token_ids,"finish_reason":baseline.finish_reason,"prefill_seconds":baseline.prefill_seconds,
        "decode_seconds":baseline.decode_seconds,"measurement":"follow-up sequence; correctness check, not a controlled performance comparison"
    }));
    Ok(
        json!({"engine":crate::ENGINE_ID,"version":crate::ENGINE_VERSION,"experimental":true,
        "method":"dspark_qwen3_vanilla","draft_execution":"native_cpu_reference","target_backend":model.backend(),
        "target_verification":"serial_exact_greedy_no_rejected_token_execution","sampling":"greedy_only",
        "confidence_policy":"fixed_threshold_prefix","confidence_threshold":args.confidence_threshold,
        "config":draft.config,"model":args.model,"draft":args.draft,"bound_target_tokenizer_sha256":draft.target_tokenizer,
        "prompt_tokens":prompt.len(),"generated_tokens":result.token_ids.len(),"text":model.tokenizer.decode(&result.token_ids)?,
        "generation":result,"baseline":baseline_report,"draft_memory_plan":plan,"post_load_available_ram_bytes":available,
        "preserved_target_and_os_reserve_bytes":preserved,"load_seconds":load_seconds,"runtime":runtime_report,
        "pretrained_model_parity_verified":false,"hardware_performance_verified":false,
        "scope":"Native vanilla Qwen3 DSpark backbone/Markov/confidence reference. No resident learned draft graph, stochastic acceptance, calibrated load-aware policy or speed claim."}),
    )
}

#[cfg(test)]
#[path = "dspark_tests.rs"]
mod tests;
