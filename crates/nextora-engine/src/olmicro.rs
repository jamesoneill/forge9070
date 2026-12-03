//! Native, text-only Olmicro execution. This is a distinct NoPE/peri-norm
//! hybrid, not an alias for Qwen3.5. Equations and tensor names were checked
//! against Ai2's Apache-2.0 reference, revision
//! 04437a6ce781aa9fbd3063f74d372cf7e1999c06:
//! https://huggingface.co/allenai/olmicro-275m-base
//! The local converter preserves F32/F16/BF16 weights; normalization weights
//! are ordinary scales, and GDN heads retain their original grouped order.
use crate::{
    gguf::{Gguf, Value},
    math,
    model::{Config, MatvecExecutor, Step, tensor_dimensions},
};
use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;
use std::{collections::BTreeSet, sync::Arc};

#[derive(Debug, Clone, Serialize)]
pub struct Architecture {
    pub layer_types: Vec<String>,
    pub recurrent_key_heads: usize,
    pub recurrent_value_heads: usize,
    pub recurrent_key_width: usize,
    pub recurrent_value_width: usize,
    pub recurrent_convolution: usize,
    pub allow_negative_eigenvalues: bool,
    pub per_head_qk_norm: bool,
    pub attention_output_gate: bool,
    pub embedding_scale: f32,
    pub embedding_norm_epsilon: f32,
    pub recurrent_norm_epsilon: f32,
    pub positional_encoding: &'static str,
    pub instruction_tuned: bool,
}

#[derive(Debug)]
struct Attention {
    q: String,
    k: String,
    v: String,
    output: String,
    gate: Option<String>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}
#[derive(Debug)]
struct Delta {
    q: String,
    k: String,
    v: String,
    gate: String,
    beta: String,
    alpha: String,
    output: String,
    convolution: [Vec<f32>; 3],
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    norm: Vec<f32>,
}
#[derive(Debug)]
enum Mixer {
    Attention(Attention),
    Delta(Delta),
}
#[derive(Debug)]
struct Layer {
    input_norm: Vec<f32>,
    post_attention_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    post_ffn_norm: Vec<f32>,
    mixer: Mixer,
    gate: String,
    up: String,
    down: String,
}
#[derive(Debug)]
pub struct Olmicro {
    source: Arc<Gguf>,
    executor: Arc<dyn MatvecExecutor>,
    common: Config,
    architecture: Architecture,
    layers: Vec<Layer>,
    embedding_norm: Vec<f32>,
    output_norm: Vec<f32>,
    owner: Arc<()>,
}
#[derive(Debug, Clone)]
struct Recurrent {
    // Channel-major Q, K, V histories, each oldest-to-newest, excluding the
    // incoming token. Matrix is [value_head, key_coordinate, value_coordinate].
    convolution: Vec<f32>,
    matrix: Vec<f32>,
}
#[derive(Debug)]
enum LayerState {
    Attention {
        key: Vec<f32>,
        value: Vec<f32>,
    },
    Delta {
        current: Recurrent,
        pending: Recurrent,
    },
}
#[derive(Debug)]
struct Work {
    residual: Vec<f32>,
    input: Vec<f32>,
    update: Vec<f32>,
    normalized: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attention: Vec<f32>,
    attention_gate: Vec<f32>,
    scores: Vec<f32>,
    gq: Vec<f32>,
    gk: Vec<f32>,
    gv: Vec<f32>,
    z: Vec<f32>,
    alpha: Vec<f32>,
    beta: Vec<f32>,
    recurrent: Vec<f32>,
    head: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
}
#[derive(Debug)]
pub struct OlmicroState {
    owner: Arc<()>,
    position: usize,
    kv_width: usize,
    layers: Vec<LayerState>,
    work: Work,
}
#[derive(Debug)]
struct Checkpoint {
    position: usize,
    recurrent: Vec<Option<Recurrent>>,
}
impl OlmicroState {
    pub fn position(&self) -> usize {
        self.position
    }
    pub fn reset(&mut self) {
        self.position = 0;
        for layer in &mut self.layers {
            match layer {
                LayerState::Attention { key, value } => {
                    key.clear();
                    value.clear();
                }
                LayerState::Delta { current, pending } => {
                    for state in [current, pending] {
                        state.convolution.fill(0.0);
                        state.matrix.fill(0.0);
                    }
                }
            }
        }
    }
    pub fn kv(&self, layer: usize) -> Option<(&[f32], &[f32])> {
        match self.layers.get(layer)? {
            LayerState::Attention { key, value } => Some((key, value)),
            _ => None,
        }
    }
    pub fn recurrent(&self, layer: usize) -> Option<(&[f32], &[f32])> {
        match self.layers.get(layer)? {
            LayerState::Delta { current, .. } => Some((&current.convolution, &current.matrix)),
            _ => None,
        }
    }
    fn checkpoint(&self) -> Checkpoint {
        Checkpoint {
            position: self.position,
            recurrent: self
                .layers
                .iter()
                .map(|s| match s {
                    LayerState::Delta { current, .. } => Some(current.clone()),
                    _ => None,
                })
                .collect(),
        }
    }
    fn truncate_attention(&mut self) {
        for layer in &mut self.layers {
            if let LayerState::Attention { key, value } = layer {
                key.truncate(self.position * self.kv_width);
                value.truncate(self.position * self.kv_width);
            }
        }
    }
    fn restore(&mut self, saved: Checkpoint) {
        self.position = saved.position;
        for (state, saved) in self.layers.iter_mut().zip(saved.recurrent) {
            if let (LayerState::Delta { current, .. }, Some(saved)) = (state, saved) {
                *current = saved;
            }
        }
        self.truncate_attention();
    }
}
fn integer(g: &Gguf, suffix: &str) -> Result<usize> {
    let key = format!("olmicro.{suffix}");
    usize::try_from(
        g.meta
            .get(&key)
            .and_then(Value::as_u64)
            .with_context(|| format!("missing/invalid {key}"))?,
    )
    .context("Olmicro integer exceeds address space")
}
fn float(g: &Gguf, suffix: &str) -> Result<f32> {
    let key = format!("olmicro.{suffix}");
    g.meta
        .get(&key)
        .and_then(Value::as_f32)
        .filter(|v| v.is_finite() && *v > 0.0)
        .with_context(|| format!("{key}: expected a finite positive number"))
}
fn boolean(g: &Gguf, suffix: &str) -> Result<bool> {
    let key = format!("olmicro.{suffix}");
    g.meta
        .get(&key)
        .and_then(Value::as_bool)
        .with_context(|| format!("{key}: expected boolean"))
}
fn product(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .filter(|n| *n <= 32 * 1024 * 1024)
        .context("Olmicro excessive geometry")
}
fn shape(
    g: &Gguf,
    used: &mut BTreeSet<String>,
    name: String,
    expected: &[usize],
) -> Result<String> {
    let actual = tensor_dimensions(g, &name)?;
    ensure!(
        actual.len() == expected.len() && actual.iter().zip(expected).all(|(a, e)| *a == *e as u64),
        "{name}: shape {actual:?}, expected {expected:?}"
    );
    used.insert(name.clone());
    Ok(name)
}
fn values(g: &Gguf, used: &mut BTreeSet<String>, name: String, dims: &[usize]) -> Result<Vec<f32>> {
    shape(g, used, name.clone(), dims)?;
    if g.headers_only() {
        return Ok(Vec::new());
    }
    let tensor = g.tensor(&name)?;
    let mut result = vec![0.0; dims.iter().product()];
    for (i, row) in result.chunks_exact_mut(tensor.width()).enumerate() {
        tensor.read_row(i, row)?;
    }
    math::finite(&result, &name)?;
    Ok(result)
}
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}
fn softplus(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

impl Olmicro {
    pub fn prepare(
        source: Arc<Gguf>,
        context: usize,
        executor: Arc<dyn MatvecExecutor>,
    ) -> Result<Self> {
        let g = &source;
        ensure!(
            executor.name() == "cpu",
            "Olmicro currently supports native CPU execution only"
        );
        ensure!(
            g.meta.get("general.architecture").and_then(Value::as_str) == Some("olmicro"),
            "Olmicro architecture required"
        );
        ensure!(
            integer(g, "schema_version")? == 1,
            "unsupported Olmicro GGUF schema"
        );
        ensure!(
            !g.meta.contains_key("adapter.type"),
            "Olmicro adapters are not full checkpoints"
        );
        ensure!(
            g.meta.get("general.type").and_then(Value::as_str) == Some("model"),
            "Olmicro requires a model GGUF"
        );
        ensure!(
            g.meta
                .get("olmicro.positional_encoding")
                .and_then(Value::as_str)
                == Some("none"),
            "Olmicro requires NoPE"
        );
        ensure!(
            boolean(g, "attention.causal")?,
            "Olmicro requires causal attention"
        );
        ensure!(
            !boolean(g, "instruction_tuned")?,
            "this schema implements released Olmicro base models"
        );
        // Schema v1 has an explicit semantic contract. A future variant cannot
        // quietly smuggle in RoPE, MoE, scaling or another ignored operation.
        for key in g.meta.keys() {
            if let Some(suffix) = key.strip_prefix("olmicro.") {
                ensure!(
                    suffix.starts_with("source.")
                        || matches!(
                            suffix,
                            "schema_version"
                                | "positional_encoding"
                                | "instruction_tuned"
                                | "layer_types"
                                | "block_count"
                                | "embedding_length"
                                | "feed_forward_length"
                                | "context_length"
                                | "embedding_scale"
                                | "embedding_norm_epsilon"
                                | "attention.causal"
                                | "attention.head_count"
                                | "attention.head_count_kv"
                                | "attention.key_length"
                                | "attention.value_length"
                                | "attention.layer_norm_rms_epsilon"
                                | "attention.per_head_qk_norm"
                                | "attention.output_gate"
                                | "ssm.group_count"
                                | "ssm.time_step_rank"
                                | "ssm.state_size"
                                | "ssm.inner_size"
                                | "ssm.conv_kernel"
                                | "ssm.allow_negative_eigenvalues"
                                | "ssm.norm_epsilon"
                        ),
                    "unsupported Olmicro feature {key}"
                );
            }
        }
        let blocks = integer(g, "block_count")?;
        let n = integer(g, "embedding_length")?;
        let ff = integer(g, "feed_forward_length")?;
        let heads = integer(g, "attention.head_count")?;
        let kv = integer(g, "attention.head_count_kv")?;
        let hd = integer(g, "attention.key_length")?;
        let train = integer(g, "context_length")?;
        ensure!(
            (1..=512).contains(&blocks)
                && (1..=65536).contains(&n)
                && (1..=1048576).contains(&ff)
                && heads > 0
                && kv > 0
                && heads % kv == 0
                && (1..=1024).contains(&hd),
            "invalid Olmicro geometry"
        );
        ensure!(
            integer(g, "attention.value_length")? == hd,
            "Olmicro attention key/value dimensions differ"
        );
        ensure!(
            context > 0 && context <= train && train <= 1048576,
            "invalid Olmicro context {context}/{train}"
        );
        let layer_types = g
            .meta
            .get("olmicro.layer_types")
            .and_then(Value::as_array)
            .context("Olmicro layer_types required")?
            .iter()
            .map(|v| {
                v.as_str()
                    .map(str::to_owned)
                    .context("Olmicro layer type must be a string")
            })
            .collect::<Result<Vec<_>>>()?;
        ensure!(
            layer_types.len() == blocks
                && layer_types
                    .iter()
                    .all(|s| matches!(s.as_str(), "linear_attention" | "full_attention"))
                && layer_types.iter().any(|s| s == "linear_attention")
                && layer_types.iter().any(|s| s == "full_attention"),
            "Olmicro requires explicit mixed attention layer types"
        );
        let nk = integer(g, "ssm.group_count")?;
        let nv = integer(g, "ssm.time_step_rank")?;
        let dk = integer(g, "ssm.state_size")?;
        let inner = integer(g, "ssm.inner_size")?;
        let kernel = integer(g, "ssm.conv_kernel")?;
        ensure!(
            nk > 0
                && nv > 0
                && nv % nk == 0
                && inner > 0
                && inner % nv == 0
                && dk > 0
                && dk <= 1024
                && (2..=64).contains(&kernel),
            "invalid Olmicro GDN geometry"
        );
        let dv = inner / nv;
        let qk = product(nk, dk)?;
        product(inner, dk)?;
        product(qk * 2 + inner, kernel)?;
        let qw = product(heads, hd)?;
        let kw = product(kv, hd)?;
        let emb = tensor_dimensions(g, "token_embd.weight")?;
        ensure!(
            emb.len() == 2 && emb[0] == n as u64 && (1..=2000000).contains(&emb[1]),
            "invalid Olmicro embedding shape"
        );
        let vocab = usize::try_from(emb[1])?;
        ensure!(
            g.meta
                .get("tokenizer.ggml.tokens")
                .and_then(Value::as_array)
                .is_some_and(|a| a.len() == vocab),
            "Olmicro tokenizer/model vocabulary mismatch"
        );
        let architecture = Architecture {
            layer_types,
            recurrent_key_heads: nk,
            recurrent_value_heads: nv,
            recurrent_key_width: dk,
            recurrent_value_width: dv,
            recurrent_convolution: kernel,
            allow_negative_eigenvalues: boolean(g, "ssm.allow_negative_eigenvalues")?,
            per_head_qk_norm: boolean(g, "attention.per_head_qk_norm")?,
            attention_output_gate: boolean(g, "attention.output_gate")?,
            embedding_scale: float(g, "embedding_scale")?,
            embedding_norm_epsilon: float(g, "embedding_norm_epsilon")?,
            recurrent_norm_epsilon: float(g, "ssm.norm_epsilon")?,
            positional_encoding: "none",
            instruction_tuned: false,
        };
        let common = Config {
            architecture: "olmicro".into(),
            block_count: blocks,
            embedding_length: n,
            head_count: heads,
            head_count_kv: kv,
            head_dim: hd,
            rope_dimension_count: 0,
            rope_base: 1.0,
            rope_scaling: None,
            rms_epsilon: float(g, "attention.layer_norm_rms_epsilon")?,
            vocab_size: vocab,
            context_length: context,
            training_context_length: train,
            feed_forward_length: ff,
            expert_count: 0,
            experts_per_token: 0,
            expert_feed_forward_length: 0,
            normalize_expert_weights: false,
            expert_weights_scale: 1.0,
        };
        let mut used = BTreeSet::new();
        shape(g, &mut used, "token_embd.weight".into(), &[n, vocab])?;
        shape(g, &mut used, "output.weight".into(), &[n, vocab])?;
        let embedding_norm = values(g, &mut used, "token_embd_norm.weight".into(), &[n])?;
        let output_norm = values(g, &mut used, "output_norm.weight".into(), &[n])?;
        let mut layers = Vec::with_capacity(blocks);
        for (i, kind) in architecture.layer_types.iter().enumerate() {
            let name = |s: &str| format!("blk.{i}.{s}");
            let input_norm = values(g, &mut used, name("attn_norm.weight"), &[n])?;
            let post_attention_norm =
                values(g, &mut used, name("post_attention_norm.weight"), &[n])?;
            let ffn_norm = values(g, &mut used, name("ffn_norm.weight"), &[n])?;
            let post_ffn_norm = values(g, &mut used, name("post_ffn_norm.weight"), &[n])?;
            let gate = shape(g, &mut used, name("ffn_gate.weight"), &[n, ff])?;
            let up = shape(g, &mut used, name("ffn_up.weight"), &[n, ff])?;
            let down = shape(g, &mut used, name("ffn_down.weight"), &[ff, n])?;
            let mixer = if kind == "full_attention" {
                Mixer::Attention(Attention {
                    q: shape(g, &mut used, name("attn_q.weight"), &[n, qw])?,
                    k: shape(g, &mut used, name("attn_k.weight"), &[n, kw])?,
                    v: shape(g, &mut used, name("attn_v.weight"), &[n, kw])?,
                    output: shape(g, &mut used, name("attn_output.weight"), &[qw, n])?,
                    gate: if architecture.attention_output_gate {
                        Some(shape(g, &mut used, name("attn_gate.weight"), &[n, qw])?)
                    } else {
                        None
                    },
                    q_norm: values(
                        g,
                        &mut used,
                        name("attn_q_norm.weight"),
                        &[if architecture.per_head_qk_norm {
                            hd
                        } else {
                            qw
                        }],
                    )?,
                    k_norm: values(
                        g,
                        &mut used,
                        name("attn_k_norm.weight"),
                        &[if architecture.per_head_qk_norm {
                            hd
                        } else {
                            kw
                        }],
                    )?,
                })
            } else {
                Mixer::Delta(Delta {
                    q: shape(g, &mut used, name("ssm_q.weight"), &[n, qk])?,
                    k: shape(g, &mut used, name("ssm_k.weight"), &[n, qk])?,
                    v: shape(g, &mut used, name("ssm_v.weight"), &[n, inner])?,
                    gate: shape(g, &mut used, name("ssm_gate.weight"), &[n, inner])?,
                    alpha: shape(g, &mut used, name("ssm_alpha.weight"), &[n, nv])?,
                    beta: shape(g, &mut used, name("ssm_beta.weight"), &[n, nv])?,
                    output: shape(g, &mut used, name("ssm_out.weight"), &[inner, n])?,
                    convolution: [
                        values(g, &mut used, name("ssm_q_conv1d.weight"), &[kernel, qk])?,
                        values(g, &mut used, name("ssm_k_conv1d.weight"), &[kernel, qk])?,
                        values(g, &mut used, name("ssm_v_conv1d.weight"), &[kernel, inner])?,
                    ],
                    a_log: values(g, &mut used, name("ssm_a_log"), &[nv])?,
                    dt_bias: values(g, &mut used, name("ssm_dt.bias"), &[nv])?,
                    norm: values(g, &mut used, name("ssm_norm.weight"), &[dv])?,
                })
            };
            layers.push(Layer {
                input_norm,
                post_attention_norm,
                ffn_norm,
                post_ffn_norm,
                mixer,
                gate,
                up,
                down,
            });
        }
        for name in g.tensors.keys() {
            ensure!(used.contains(name), "unsupported Olmicro tensor {name}");
        }
        Ok(Self {
            source,
            executor,
            common,
            architecture,
            layers,
            embedding_norm,
            output_norm,
            owner: Arc::new(()),
        })
    }
    pub fn common_config(&self) -> &Config {
        &self.common
    }
    pub fn architecture(&self) -> &Architecture {
        &self.architecture
    }
    pub fn new_state(&self) -> OlmicroState {
        let c = &self.common;
        let a = &self.architecture;
        let n = c.embedding_length;
        let qk = a.recurrent_key_heads * a.recurrent_key_width;
        let inner = a.recurrent_value_heads * a.recurrent_value_width;
        let layers = self
            .layers
            .iter()
            .map(|l| match &l.mixer {
                Mixer::Attention(_) => LayerState::Attention {
                    key: Vec::new(),
                    value: Vec::new(),
                },
                Mixer::Delta(_) => {
                    let current = Recurrent {
                        convolution: vec![0.0; (qk * 2 + inner) * (a.recurrent_convolution - 1)],
                        matrix: vec![0.0; inner * a.recurrent_key_width],
                    };
                    LayerState::Delta {
                        pending: current.clone(),
                        current,
                    }
                }
            })
            .collect();
        OlmicroState {
            owner: Arc::clone(&self.owner),
            position: 0,
            kv_width: c.head_count_kv * c.head_dim,
            layers,
            work: Work {
                residual: vec![0.0; n],
                input: vec![0.0; n],
                update: vec![0.0; n],
                normalized: vec![0.0; n],
                q: vec![0.0; c.head_count * c.head_dim],
                k: vec![0.0; c.head_count_kv * c.head_dim],
                v: vec![0.0; c.head_count_kv * c.head_dim],
                attention: vec![0.0; c.head_count * c.head_dim],
                attention_gate: vec![0.0; c.head_count * c.head_dim],
                scores: Vec::new(),
                gq: vec![0.0; qk],
                gk: vec![0.0; qk],
                gv: vec![0.0; inner],
                z: vec![0.0; inner],
                alpha: vec![0.0; a.recurrent_value_heads],
                beta: vec![0.0; a.recurrent_value_heads],
                recurrent: vec![0.0; inner],
                head: vec![0.0; a.recurrent_value_width],
                gate: vec![0.0; c.feed_forward_length],
                up: vec![0.0; c.feed_forward_length],
            },
        }
    }
    fn mv(&self, name: &str, input: &[f32], out: &mut [f32]) -> Result<()> {
        self.executor.matvec(&self.source.tensor(name)?, input, out)
    }
    fn attention(
        &self,
        l: &Attention,
        w: &mut Work,
        keys: &mut Vec<f32>,
        values: &mut Vec<f32>,
        position: usize,
    ) -> Result<()> {
        let c = &self.common;
        self.mv(&l.q, &w.input, &mut w.q)?;
        self.mv(&l.k, &w.input, &mut w.k)?;
        self.mv(&l.v, &w.input, &mut w.v)?;
        // Both supported norms are direct RMS scales, not Qwen's +1 scales.
        math::rms_norm_heads(&mut w.q, &l.q_norm, c.rms_epsilon)?;
        math::rms_norm_heads(&mut w.k, &l.k_norm, c.rms_epsilon)?;
        keys.extend_from_slice(&w.k);
        values.extend_from_slice(&w.v);
        w.scores.resize(position + 1, 0.0);
        math::attention(
            &w.q,
            keys,
            values,
            position + 1,
            c.head_count,
            c.head_count_kv,
            c.head_dim,
            &mut w.scores,
            &mut w.attention,
        )?;
        if let Some(gate) = &l.gate {
            self.mv(gate, &w.input, &mut w.attention_gate)?;
            for (value, gate) in w.attention.iter_mut().zip(&w.attention_gate) {
                *value *= sigmoid(*gate);
            }
        }
        self.mv(&l.output, &w.attention, &mut w.update)
    }
    fn delta(
        &self,
        l: &Delta,
        w: &mut Work,
        current: &Recurrent,
        pending: &mut Recurrent,
    ) -> Result<()> {
        let a = &self.architecture;
        let dk = a.recurrent_key_width;
        let dv = a.recurrent_value_width;
        let nk = a.recurrent_key_heads;
        let nv = a.recurrent_value_heads;
        let history = a.recurrent_convolution - 1;
        self.mv(&l.q, &w.input, &mut w.gq)?;
        self.mv(&l.k, &w.input, &mut w.gk)?;
        self.mv(&l.v, &w.input, &mut w.gv)?;
        self.mv(&l.gate, &w.input, &mut w.z)?;
        self.mv(&l.alpha, &w.input, &mut w.alpha)?;
        self.mv(&l.beta, &w.input, &mut w.beta)?;
        let mut channel_offset = 0;
        for (projection, conv) in [&mut w.gq, &mut w.gk, &mut w.gv]
            .into_iter()
            .zip(&l.convolution)
        {
            for (channel, value) in projection.iter_mut().enumerate() {
                let start = (channel_offset + channel) * history;
                let before = &current.convolution[start..start + history];
                let after = &mut pending.convolution[start..start + history];
                after[..history - 1].copy_from_slice(&before[1..]);
                after[history - 1] = *value;
                let kernel = &conv[channel * (history + 1)..(channel + 1) * (history + 1)];
                let sum = before.iter().zip(kernel).map(|(x, k)| x * k).sum::<f32>()
                    + *value * kernel[history];
                *value = silu(sum);
            }
            channel_offset += projection.len();
        }
        for vector in [&mut w.gq, &mut w.gk] {
            for head in vector.chunks_exact_mut(dk) {
                let scale = (head.iter().map(|v| v * v).sum::<f32>() + 1e-6)
                    .sqrt()
                    .recip();
                for value in head {
                    *value *= scale;
                }
            }
        }
        let query_scale = (dk as f32).sqrt().recip();
        for h in 0..nv {
            // HF repeat_interleave, not the tiled order of converted Qwen GGUFs.
            let kh = h / (nv / nk);
            let q = &w.gq[kh * dk..(kh + 1) * dk];
            let k = &w.gk[kh * dk..(kh + 1) * dk];
            let beta = sigmoid(w.beta[h])
                * if a.allow_negative_eigenvalues {
                    2.0
                } else {
                    1.0
                };
            let decay = (-l.a_log[h].exp() * softplus(w.alpha[h] + l.dt_bias[h])).exp();
            for j in 0..dv {
                let mut prediction = 0.0;
                for i in 0..dk {
                    let ix = (h * dk + i) * dv + j;
                    pending.matrix[ix] = current.matrix[ix] * decay;
                    prediction += pending.matrix[ix] * k[i];
                }
                let error = (w.gv[h * dv + j] - prediction) * beta;
                let mut y = 0.0;
                for i in 0..dk {
                    let ix = (h * dk + i) * dv + j;
                    pending.matrix[ix] += k[i] * error;
                    y += pending.matrix[ix] * q[i] * query_scale;
                }
                w.head[j] = y;
            }
            let out = &mut w.recurrent[h * dv..(h + 1) * dv];
            math::rms_norm(&w.head, &l.norm, a.recurrent_norm_epsilon, out)?;
            for (j, value) in out.iter_mut().enumerate() {
                *value *= silu(w.z[h * dv + j]);
            }
        }
        math::finite(&pending.matrix, "Olmicro GDN state")?;
        self.mv(&l.output, &w.recurrent, &mut w.update)
    }
    pub fn step(
        &self,
        state: &mut OlmicroState,
        token: u32,
        project: bool,
        out: &mut Step,
    ) -> Result<()> {
        ensure!(
            !self.source.headers_only(),
            "Olmicro execution requires tensor data"
        );
        ensure!(
            Arc::ptr_eq(&self.owner, &state.owner),
            "Olmicro sequence belongs to another model"
        );
        ensure!(
            state.position < self.common.context_length
                && (token as usize) < self.common.vocab_size,
            "invalid Olmicro token/context"
        );
        for layer in &mut state.layers {
            if let LayerState::Attention { key, value } = layer {
                key.try_reserve(state.kv_width)?;
                value.try_reserve(state.kv_width)?;
            }
        }
        let result = (|| {
            let w = &mut state.work;
            let eps = self.common.rms_epsilon;
            self.source
                .tensor("token_embd.weight")?
                .read_row(token as usize, &mut w.input)?;
            for x in &mut w.input {
                *x *= self.architecture.embedding_scale;
            }
            math::rms_norm(
                &w.input,
                &self.embedding_norm,
                self.architecture.embedding_norm_epsilon,
                &mut w.residual,
            )?;
            for (layer, slot) in self.layers.iter().zip(&mut state.layers) {
                math::rms_norm(&w.residual, &layer.input_norm, eps, &mut w.input)?;
                match (&layer.mixer, slot) {
                    (Mixer::Attention(l), LayerState::Attention { key, value }) => {
                        self.attention(l, w, key, value, state.position)?
                    }
                    (Mixer::Delta(l), LayerState::Delta { current, pending }) => {
                        self.delta(l, w, current, pending)?
                    }
                    _ => bail!("Olmicro state/graph mismatch"),
                }
                math::rms_norm(
                    &w.update,
                    &layer.post_attention_norm,
                    eps,
                    &mut w.normalized,
                )?;
                math::residual_add(&mut w.residual, &w.normalized)?;
                math::rms_norm(&w.residual, &layer.ffn_norm, eps, &mut w.input)?;
                self.mv(&layer.gate, &w.input, &mut w.gate)?;
                self.mv(&layer.up, &w.input, &mut w.up)?;
                math::swiglu(&mut w.gate, &w.up)?;
                self.mv(&layer.down, &w.gate, &mut w.update)?;
                math::rms_norm(&w.update, &layer.post_ffn_norm, eps, &mut w.normalized)?;
                math::residual_add(&mut w.residual, &w.normalized)?;
            }
            if project {
                out.hidden.resize(self.common.embedding_length, 0.0);
                out.logits.resize(self.common.vocab_size, 0.0);
                math::rms_norm(&w.residual, &self.output_norm, eps, &mut out.hidden)?;
                self.mv("output.weight", &out.hidden, &mut out.logits)?;
                math::finite(&out.logits, "Olmicro logits")?;
            }
            Ok(())
        })();
        if result.is_ok() {
            for layer in &mut state.layers {
                if let LayerState::Delta { current, pending } = layer {
                    std::mem::swap(current, pending);
                }
            }
            state.position += 1;
        } else {
            state.truncate_attention();
        }
        result
    }
    pub fn prefill(&self, state: &mut OlmicroState, tokens: &[u32], out: &mut Step) -> Result<()> {
        ensure!(
            Arc::ptr_eq(&self.owner, &state.owner),
            "Olmicro sequence belongs to another model"
        );
        ensure!(
            !tokens.is_empty()
                && state
                    .position
                    .checked_add(tokens.len())
                    .is_some_and(|end| end <= self.common.context_length)
                && tokens
                    .iter()
                    .all(|t| (*t as usize) < self.common.vocab_size),
            "invalid Olmicro prompt/context"
        );
        let checkpoint = state.checkpoint();
        for (i, &token) in tokens.iter().enumerate() {
            if let Err(error) = self.step(state, token, i + 1 == tokens.len(), out) {
                state.restore(checkpoint);
                return Err(error);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{CpuMatvec, Model};
    use std::{
        path::PathBuf,
        sync::atomic::{AtomicBool, Ordering},
    };

    fn path(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures")
            .join(name)
    }
    fn source() -> Gguf {
        Gguf::open(path("tiny-olmicro.gguf")).unwrap()
    }
    fn array(value: &serde_json::Value) -> Vec<f32> {
        value
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as f32)
            .collect()
    }
    fn close(actual: &[f32], expected: &[f32], label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}");
        for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            assert!((a - e).abs() < 8e-5, "{label}[{i}]: {a} vs {e}");
        }
    }
    #[test]
    fn f32_f16_bf16_match_independent_full_sequence_golden() {
        for variant in ["tiny-olmicro", "tiny-olmicro-f16", "tiny-olmicro-bf16"] {
            let reference: serde_json::Value = serde_json::from_slice(
                &std::fs::read(path(&format!("{variant}.reference.json"))).unwrap(),
            )
            .unwrap();
            let model = Model::load(
                Arc::new(Gguf::open(path(&format!("{variant}.gguf"))).unwrap()),
                32,
            )
            .unwrap();
            assert_eq!(model.config().architecture, "olmicro");
            assert_eq!(model.config().rope_dimension_count, 0);
            let mut state = model.new_sequence();
            for row in reference["steps"].as_array().unwrap() {
                let out = model
                    .step(&mut state, row["token"].as_u64().unwrap() as u32)
                    .unwrap();
                close(&out.hidden, &array(&row["hidden"]), "hidden");
                close(&out.logits, &array(&row["logits"]), "logits");
                for layer in 0..5 {
                    let expected = &row["layers"][layer.to_string()];
                    if let Some((conv, matrix)) = state.recurrent(layer) {
                        close(conv, &array(&expected["convolution"]), "convolution");
                        close(matrix, &array(&expected["matrix"]), "matrix");
                    } else {
                        let (keys, values) = state.kv(layer).unwrap();
                        close(keys, &array(&expected["key"]), "keys");
                        close(values, &array(&expected["value"]), "values");
                    }
                }
            }
        }
    }
    #[test]
    fn continuation_chunks_reset_and_owner_are_correct() {
        let source = Arc::new(source());
        let m = Model::load(source.clone(), 16).unwrap();
        let mut whole = m.new_sequence();
        let mut chunks = m.new_sequence();
        let tokens = [3, 8, 19, 77, 12, 4, 151, 23];
        let expected = m.prefill(&mut whole, &tokens).unwrap();
        m.prefill(&mut chunks, &tokens[..3]).unwrap();
        m.prefill(&mut chunks, &tokens[3..5]).unwrap();
        let actual = m.prefill(&mut chunks, &tokens[5..]).unwrap();
        assert_eq!(actual.logits, expected.logits);
        for i in 0..5 {
            assert_eq!(whole.kv(i), chunks.kv(i));
            assert_eq!(whole.recurrent(i), chunks.recurrent(i));
        }
        let other = Model::load(source, 16).unwrap();
        assert!(other.step(&mut whole, 1).is_err());
        chunks.reset();
        assert_eq!(chunks.position(), 0);
        assert_eq!(
            m.prefill(&mut chunks, &tokens).unwrap().logits,
            expected.logits
        );
        let before = chunks.position();
        assert!(m.prefill(&mut chunks, &[1, 999]).is_err());
        assert_eq!(chunks.position(), before);
    }
    #[derive(Debug)]
    struct FailOutput(AtomicBool);
    impl MatvecExecutor for FailOutput {
        fn matvec(&self, t: &crate::gguf::Tensor<'_>, x: &[f32], y: &mut [f32]) -> Result<()> {
            ensure!(
                !(y.len() == 260 && self.0.load(Ordering::Relaxed)),
                "injected output failure"
            );
            t.matvec_into(x, y)
        }
        fn name(&self) -> &'static str {
            "cpu"
        }
    }
    #[test]
    fn errors_rollback_all_layers_for_step_and_chunked_prefill() {
        let executor = Arc::new(FailOutput(AtomicBool::new(false)));
        let model = Olmicro::prepare(Arc::new(source()), 16, executor.clone()).unwrap();
        let mut state = model.new_state();
        let mut out = Step::default();
        model.prefill(&mut state, &[3, 8], &mut out).unwrap();
        let recurrent: Vec<_> = (0..5)
            .map(|i| state.recurrent(i).map(|(c, m)| (c.to_vec(), m.to_vec())))
            .collect();
        let attention: Vec<_> = (0..5)
            .map(|i| state.kv(i).map(|(k, v)| (k.to_vec(), v.to_vec())))
            .collect();
        executor.0.store(true, Ordering::Relaxed);
        assert!(model.step(&mut state, 19, true, &mut out).is_err());
        assert!(model.prefill(&mut state, &[19, 77, 12], &mut out).is_err());
        assert_eq!(state.position(), 2);
        for i in 0..5 {
            if let Some((c, m)) = &recurrent[i] {
                assert_eq!(state.recurrent(i).unwrap(), (c.as_slice(), m.as_slice()));
            }
            if let Some((k, v)) = &attention[i] {
                assert_eq!(state.kv(i).unwrap(), (k.as_slice(), v.as_slice()));
            }
        }
        executor.0.store(false, Ordering::Relaxed);
        model.prefill(&mut state, &[19, 77], &mut out).unwrap();
        let mut fresh = model.new_state();
        let mut expected = Step::default();
        model
            .prefill(&mut fresh, &[3, 8, 19, 77], &mut expected)
            .unwrap();
        assert_eq!(out.logits, expected.logits);
    }
    #[test]
    fn headers_and_model_variants_fail_closed() {
        let g = source();
        let data = std::fs::read(&g.path).unwrap();
        let header = crate::gguf::RemoteHeader::parse(
            "tiny-olmicro.gguf",
            &data[..g.data_offset],
            data.len() as u64,
        )
        .unwrap();
        let header = Arc::new(Gguf::from_remote_headers(vec![header]).unwrap());
        let checked = Olmicro::prepare(header.clone(), 16, Arc::new(CpuMatvec)).unwrap();
        assert!(checked.layers[0].input_norm.is_empty());
        assert!(Model::load(header, 16).is_err());
        for (key, value) in [
            ("olmicro.schema_version", Value::U32(2)),
            ("olmicro.attention.causal", Value::Bool(false)),
            ("olmicro.ssm.group_count", Value::U32(3)),
            ("olmicro.ssm.inner_size", Value::U32(7)),
            ("olmicro.ssm.conv_kernel", Value::U32(0)),
            ("olmicro.attention.head_count_kv", Value::U32(3)),
            ("olmicro.rope.freq_base", Value::F32(10000.0)),
            ("olmicro.instruction_tuned", Value::Bool(true)),
        ] {
            let mut g = source();
            g.meta.insert(key.into(), value);
            assert!(Model::load(Arc::new(g), 16).is_err(), "{key}");
        }
        let mut g = source();
        g.tensors.remove("blk.0.post_attention_norm.weight");
        assert!(Model::load(Arc::new(g), 16).is_err());
        let mut g = source();
        g.tensors.insert(
            "extra.weight".into(),
            g.tensors["output_norm.weight"].clone(),
        );
        assert!(Model::load(Arc::new(g), 16).is_err());
    }
    #[test]
    fn base_model_raw_tokenizer_preserves_padding_and_rejects_chat() {
        let g = source();
        let tokenizer = crate::tokenizer::Tokenizer::from_gguf(&g).unwrap();
        assert_eq!(
            tokenizer.encode("Hello 12345").unwrap(),
            b"Hello 12345".iter().map(|x| *x as u32).collect::<Vec<_>>()
        );
        assert_eq!(tokenizer.decode(&[72, 258, 259, 105]).unwrap(), "Hi");
        let request = crate::protocol::ChatRequest::parse(
            &serde_json::json!({"model":"olmicro","messages":[{"role":"user","content":"Hello"}]}),
            32,
        )
        .unwrap();
        assert!(
            crate::protocol::ChatTemplate::new(&g)
                .unwrap()
                .render(&request)
                .unwrap_err()
                .to_string()
                .contains("base model")
        );
    }
}
