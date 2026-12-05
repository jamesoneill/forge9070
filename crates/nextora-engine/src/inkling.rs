//! Native text-only Inkling 2 Mini (`inkling2_loop`) reference execution.
//!
//! Equations: Transformers modeling_inkling2_loop.py. Tensor/metadata contract:
//! ggml-org/llama.cpp commit 1715275, src/models/inkling2{,-loop}.cpp and
//! conversion/inkling2.py. No external inference engine is invoked.
//! The fixed trained loop is executed exactly as declared; weights are shared
//! across passes while each logical visit owns independent KV/convolution state.
use crate::{
    gguf::{Gguf, Value},
    math,
    model::{Config, MatvecExecutor, Step, tensor_dimensions},
};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::{collections::BTreeSet, sync::Arc};

const ARCH: &str = "inkling2_loop";
const MIX_EPSILON: f32 = 1e-6;

#[derive(Clone, Debug, Serialize)]
pub struct LayerGeometry {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_width: usize,
    pub feed_forward: usize,
    pub selected_experts: usize,
    pub sliding: bool,
}
impl LayerGeometry {
    fn kv_width(&self) -> usize {
        self.kv_heads * self.head_width
    }
}
#[derive(Clone, Debug, Serialize)]
pub struct Architecture {
    pub stored_layers: usize,
    pub executed_layer_visits: usize,
    pub core_start: usize,
    pub core_end: usize,
    pub loop_passes: usize,
    pub gate_rank: usize,
    pub residual_block_size: usize,
    pub convolution_kernel: usize,
    pub sliding_window: usize,
    pub relative_width: usize,
    pub relative_extent: usize,
    pub qk_clip: f32,
    pub relative_clip: f32,
    pub log_scale_floor: usize,
    pub log_scale_alpha: f32,
    pub gate_softcap: f32,
    pub up_softcap: f32,
    pub final_softcap: f32,
    pub padded_vocabulary: usize,
    pub text_only: bool,
    pub layers: Vec<LayerGeometry>,
}
#[derive(Clone, Debug)]
pub(crate) struct Geometry {
    pub common: Config,
    pub architecture: Architecture,
}
fn integer(g: &Gguf, suffix: &str) -> Result<usize> {
    let key = format!("{ARCH}.{suffix}");
    usize::try_from(
        g.meta
            .get(&key)
            .and_then(Value::as_u64)
            .with_context(|| format!("{key}: required nonnegative integer"))?,
    )
    .context("Inkling metadata exceeds address space")
}
fn bounded(g: &Gguf, suffix: &str, minimum: usize, maximum: usize) -> Result<usize> {
    let value = integer(g, suffix)?;
    ensure!(
        (minimum..=maximum).contains(&value),
        "{ARCH}.{suffix}: expected {minimum}..={maximum}"
    );
    Ok(value)
}
fn float(g: &Gguf, suffix: &str, positive: bool) -> Result<f32> {
    let key = format!("{ARCH}.{suffix}");
    g.meta
        .get(&key)
        .and_then(Value::as_f32)
        .filter(|v| v.is_finite() && if positive { *v > 0.0 } else { *v >= 0.0 })
        .with_context(|| {
            format!(
                "{key}: required finite {}number",
                if positive {
                    "positive "
                } else {
                    "nonnegative "
                }
            )
        })
}
fn optional_integer(g: &Gguf, suffix: &str, fallback: usize) -> Result<usize> {
    if g.meta.contains_key(&format!("{ARCH}.{suffix}")) {
        integer(g, suffix)
    } else {
        Ok(fallback)
    }
}
fn optional_bool(g: &Gguf, suffix: &str, fallback: bool) -> Result<bool> {
    g.meta
        .get(&format!("{ARCH}.{suffix}"))
        .map_or(Ok(fallback), |v| {
            v.as_bool()
                .with_context(|| format!("{ARCH}.{suffix}: expected boolean"))
        })
}
fn per_layer(g: &Gguf, suffix: &str, layers: usize, maximum: usize) -> Result<Vec<usize>> {
    let key = format!("{ARCH}.{suffix}");
    let value = g.meta.get(&key).with_context(|| format!("missing {key}"))?;
    let values = if let Some(list) = value.as_array() {
        ensure!(list.len() == layers, "{key}: wrong per-layer array length");
        list.iter()
            .map(|v| {
                v.as_u64()
                    .context("expected unsigned layer geometry")
                    .and_then(|n| usize::try_from(n).context("layer geometry overflow"))
            })
            .collect::<Result<Vec<_>>>()?
    } else {
        vec![
            usize::try_from(
                value
                    .as_u64()
                    .with_context(|| format!("{key}: expected integer or array"))?
            )?;
            layers
        ]
    };
    ensure!(
        values.iter().all(|v| (1..=maximum).contains(v)),
        "{key}: invalid layer geometry"
    );
    Ok(values)
}
impl Geometry {
    pub(crate) fn parse(g: &Gguf, context: usize) -> Result<Self> {
        ensure!(
            g.meta.get("general.architecture").and_then(Value::as_str) == Some(ARCH),
            "expected inkling2_loop GGUF"
        );
        ensure!(
            g.meta
                .get("general.type")
                .map_or(true, |v| v.as_str() == Some("model")),
            "Inkling adapters are unsupported"
        );
        let count = bounded(g, "block_count", 1, 128)?;
        let n = bounded(g, "embedding_length", 1, 32768)?;
        let train = bounded(g, "context_length", 1, 1048576)?;
        ensure!(
            (1..=train).contains(&context),
            "Inkling context exceeds trained context"
        );
        let heads = per_layer(g, "attention.head_count", count, 1024)?;
        let kv = per_layer(g, "attention.head_count_kv", count, 1024)?;
        let ff = per_layer(g, "expert_feed_forward_length", count, 262144)?;
        let used = per_layer(g, "expert_used_count", count, 128)?;
        let experts = bounded(g, "expert_count", 1, 4096)?;
        let hd = bounded(g, "attention.key_length", 1, 2048)?;
        let vd = bounded(g, "attention.value_length", 1, 2048)?;
        let shd = optional_integer(g, "attention.key_length_swa", hd)?;
        let svd = optional_integer(g, "attention.value_length_swa", vd)?;
        ensure!(
            hd == vd && shd == svd && (1..=2048).contains(&shd),
            "Inkling requires equal key/value widths"
        );
        let pattern = g
            .meta
            .get(&format!("{ARCH}.attention.sliding_window_pattern"))
            .and_then(Value::as_array)
            .context("Inkling needs an explicit sliding-window layer pattern")?;
        ensure!(
            pattern.len() == count,
            "Inkling layer pattern length mismatch"
        );
        let sliding = pattern
            .iter()
            .map(|v| {
                v.as_bool()
                    .context("Inkling sliding pattern must contain booleans")
            })
            .collect::<Result<Vec<_>>>()?;
        let block = bounded(g, "attn_res.block_size", 1, count)?;
        let start = bounded(g, "loop.start", 1, count)?;
        let end = bounded(g, "loop.end", start + 1, count)?;
        let passes = bounded(g, "loop.count", 2, 16)?;
        let rank = bounded(g, "loop.gate_rank", 1, 32768)?;
        ensure!(
            start % block == 0 && end % block == 0,
            "Inkling loop boundaries must align with residual blocks"
        );
        ensure!(
            !optional_bool(g, "loop.varying", false)?,
            "variable-loop Inkling checkpoints are unsupported"
        );
        ensure!(
            optional_bool(g, "attention.causal", true)?,
            "Inkling requires causal text attention"
        );
        ensure!(
            optional_bool(g, "expert_weights_norm", true)?,
            "Inkling requires normalized selected sigmoid weights"
        );
        for suffix in [
            "rope.dimension_count",
            "expert_shared_count",
            "nextn_predict_layers",
        ] {
            ensure!(
                optional_integer(g, suffix, 0)? == 0,
                "unsupported Inkling {suffix}"
            );
        }
        for suffix in ["expert_group_count", "expert_group_used_count"] {
            ensure!(
                optional_integer(g, suffix, 1)? == 1,
                "Inkling grouped expert routing is unsupported"
            );
        }
        ensure!(
            optional_integer(g, "expert_gating_func", 2)? == 2,
            "Inkling requires sigmoid expert routing"
        );
        ensure!(
            !g.meta.contains_key(&format!("{ARCH}.rope.scaling.type")),
            "Inkling has no RoPE scaling"
        );
        let visits = count + (passes - 1) * (end - start);
        ensure!(visits <= 512, "Inkling logical cache slots exceed 512");
        let padded = bounded(g, "vocab_size", 1, 2000000)?;
        let vocab = bounded(g, "vocab_size_unpadded", 1, padded)?;
        if let Some(tokens) = g.meta.get("tokenizer.ggml.tokens") {
            ensure!(
                tokens.as_array().is_some_and(|v| v.len() == vocab),
                "Inkling tokenizer must match unpadded vocabulary"
            );
        }
        let geometry = (0..count)
            .map(|i| {
                ensure!(
                    heads[i] % kv[i] == 0 && used[i] <= experts,
                    "invalid Inkling GQA or expert selection"
                );
                let width = if sliding[i] { shd } else { hd };
                ensure!(
                    heads[i] * width <= 1048576,
                    "Inkling query width exceeds bound"
                );
                Ok(LayerGeometry {
                    heads: heads[i],
                    kv_heads: kv[i],
                    head_width: width,
                    feed_forward: ff[i],
                    selected_experts: used[i],
                    sliding: sliding[i],
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let final_softcap = if g
            .meta
            .contains_key(&format!("{ARCH}.final_logit_softcapping"))
        {
            float(g, "final_logit_softcapping", false)?
        } else {
            0.0
        };
        let scale = float(g, "expert_weights_scale", true)?;
        let eps = float(g, "attention.layer_norm_rms_epsilon", true)?;
        let common = Config {
            architecture: ARCH.into(),
            block_count: count,
            embedding_length: n,
            head_count: *heads.iter().max().unwrap(),
            head_count_kv: *kv.iter().max().unwrap(),
            head_dim: hd.max(shd),
            rope_dimension_count: 0,
            rope_base: 10000.0,
            rope_scaling: None,
            rms_epsilon: eps,
            vocab_size: vocab,
            context_length: context,
            training_context_length: train,
            feed_forward_length: 0,
            expert_count: experts,
            experts_per_token: *used.iter().max().unwrap(),
            expert_feed_forward_length: *ff.iter().max().unwrap(),
            normalize_expert_weights: true,
            expert_weights_scale: scale,
        };
        let architecture = Architecture {
            stored_layers: count,
            executed_layer_visits: visits,
            core_start: start,
            core_end: end,
            loop_passes: passes,
            gate_rank: rank,
            residual_block_size: block,
            convolution_kernel: bounded(g, "shortconv.l_cache", 2, 64)?,
            sliding_window: bounded(g, "attention.sliding_window", 1, 1048576)?,
            relative_width: bounded(g, "attention.relative_length", 1, 1024)?,
            relative_extent: bounded(g, "attention.relative_extent", 1, 1048576)?,
            qk_clip: float(g, "attention.qk_clip", true)?,
            relative_clip: float(g, "attention.relative_clip", true)?,
            log_scale_floor: bounded(g, "attention.log_scale_floor", 1, 1048576)?,
            log_scale_alpha: float(g, "attention.log_scale_alpha", false)?,
            gate_softcap: float(g, "activation.situ_beta", true)?,
            up_softcap: float(g, "activation.situ_linear_beta", true)?,
            final_softcap,
            padded_vocabulary: padded,
            text_only: true,
            layers: geometry,
        };
        Ok(Self {
            common,
            architecture,
        })
    }
    fn physical(&self, slot: usize) -> usize {
        let a = &self.architecture;
        if slot < a.stored_layers {
            slot
        } else {
            a.core_start + (slot - a.stored_layers) % (a.core_end - a.core_start)
        }
    }
    /// Includes one prefill rollback snapshot, exact ring/cache capacities and
    /// a conservative scratch allowance. Weights are not copied into this state.
    pub(crate) fn state_reserve_bytes(&self) -> Result<u64> {
        let a = &self.architecture;
        let n = self.common.embedding_length as u128;
        let mut bytes = 0u128;
        for slot in 0..a.executed_layer_visits {
            let l = &a.layers[self.physical(slot)];
            let width = l.kv_width() as u128;
            let capacity = if l.sliding {
                a.sliding_window.min(self.common.context_length)
            } else {
                self.common.context_length
            } as u128;
            // K/V current+snapshot, raw convolution current+pending+snapshot,
            // and pending K/V for a failure-atomic single-token commit.
            bytes += capacity * width * 2 * 4 * 2;
            bytes += (2 * width + 2 * n) * (a.convolution_kernel - 1) as u128 * 4 * 3;
            bytes += width * 2 * 4;
        }
        // Live residual block banks, attention/projection vectors, selected
        // experts, output projection and temporary depth-attention scratch.
        bytes += (n * (a.stored_layers as u128 * 8 + 64)
            + self.common.context_length as u128 * 2
            + self.common.head_count as u128 * self.common.head_dim as u128 * 16
            + self.common.expert_feed_forward_length as u128 * 8
            + a.padded_vocabulary as u128 * 2)
            * 4;
        bytes += 64 * 1024 * 1024;
        u64::try_from(bytes).context("Inkling sequence reserve overflow")
    }
}

#[derive(Debug)]
struct Controller {
    down: String,
    gain: String,
    forget: String,
}
#[derive(Debug)]
struct LoopLayer {
    queries: Vec<f32>,
    controllers: [Controller; 4],
}
#[derive(Debug)]
struct Layer {
    geometry: LayerGeometry,
    query: String,
    key: String,
    value: String,
    output: String,
    gate: String,
    sinks: String,
    relative: String,
    query_clip: Vec<f32>,
    relative_clip: Vec<f32>,
    relative_bias: Vec<f32>,
    input_norm: [Vec<f32>; 3],
    ffn_norm: Vec<f32>,
    attention_queries: Vec<f32>,
    ffn_query: Vec<f32>,
    convolution: [Vec<f32>; 4],
    dynamic: Option<[String; 2]>,
    router: String,
    correction_bias: Vec<f32>,
    expert_gate_up: String,
    expert_down: String,
    expert_scale: [Vec<f32>; 2],
    loop_layer: Option<LoopLayer>,
}
#[derive(Debug)]
pub struct Inkling {
    source: Arc<Gguf>,
    executor: Arc<dyn MatvecExecutor>,
    geometry: Geometry,
    layers: Vec<Layer>,
    embedding_norm: Vec<f32>,
    output_norm: Vec<f32>,
    output_query: Vec<f32>,
    owner: Arc<()>,
}
#[derive(Debug)]
struct Slot {
    keys: Vec<f32>,
    values: Vec<f32>,
    pending_key: Vec<f32>,
    pending_value: Vec<f32>,
    convolution: [Vec<f32>; 4],
    pending_convolution: [Vec<f32>; 4],
    kv_width: usize,
    capacity: usize,
}
#[derive(Debug)]
pub struct InklingState {
    owner: Arc<()>,
    position: usize,
    slots: Vec<Slot>,
    expert_evaluations: u64,
    last_routes: Vec<Vec<(usize, f32)>>,
    #[cfg(test)]
    last_visits: Vec<Vec<f32>>,
}
#[derive(Debug)]
struct SlotSnapshot {
    keys: Vec<f32>,
    values: Vec<f32>,
    convolution: [Vec<f32>; 4],
}
struct Snapshot {
    position: usize,
    slots: Vec<SlotSnapshot>,
    expert_evaluations: u64,
    last_routes: Vec<Vec<(usize, f32)>>,
    #[cfg(test)]
    last_visits: Vec<Vec<f32>>,
}
impl InklingState {
    pub fn position(&self) -> usize {
        self.position
    }
    pub fn expert_evaluations(&self) -> u64 {
        self.expert_evaluations
    }
    pub fn routes(&self) -> &[Vec<(usize, f32)>] {
        &self.last_routes
    }
    pub fn reset(&mut self) {
        self.position = 0;
        self.expert_evaluations = 0;
        self.last_routes.clear();
        #[cfg(test)]
        {
            self.last_visits.clear();
        }
        for slot in &mut self.slots {
            slot.keys.clear();
            slot.values.clear();
            for v in slot
                .convolution
                .iter_mut()
                .chain(slot.pending_convolution.iter_mut())
            {
                v.fill(0.0);
            }
        }
    }
    fn snapshot(&self) -> Snapshot {
        Snapshot {
            position: self.position,
            expert_evaluations: self.expert_evaluations,
            last_routes: self.last_routes.clone(),
            #[cfg(test)]
            last_visits: self.last_visits.clone(),
            slots: self
                .slots
                .iter()
                .map(|s| SlotSnapshot {
                    keys: s.keys.clone(),
                    values: s.values.clone(),
                    convolution: s.convolution.clone(),
                })
                .collect(),
        }
    }
    fn restore(&mut self, saved: Snapshot) {
        self.position = saved.position;
        self.expert_evaluations = saved.expert_evaluations;
        self.last_routes = saved.last_routes;
        #[cfg(test)]
        {
            self.last_visits = saved.last_visits;
        }
        for (slot, old) in self.slots.iter_mut().zip(saved.slots) {
            slot.keys = old.keys;
            slot.values = old.values;
            slot.convolution = old.convolution;
        }
    }
}
fn shape(g: &Gguf, used: &mut BTreeSet<String>, name: String, dims: &[usize]) -> Result<String> {
    let actual = tensor_dimensions(g, &name)?;
    ensure!(
        actual.len() == dims.len() && actual.iter().zip(dims).all(|(a, b)| *a == *b as u64),
        "{name}: shape {actual:?}, expected {dims:?}"
    );
    used.insert(name.clone());
    Ok(name)
}
fn data(g: &Gguf, used: &mut BTreeSet<String>, name: String, dims: &[usize]) -> Result<Vec<f32>> {
    shape(g, used, name.clone(), dims)?;
    let count = dims
        .iter()
        .try_fold(1usize, |n, d| n.checked_mul(*d))
        .context("Inkling small tensor overflow")?;
    ensure!(
        count <= 16 * 1024 * 1024,
        "Inkling normalization/table tensor exceeds bounded expansion"
    );
    if g.headers_only() {
        return Ok(Vec::new());
    }
    let t = g.tensor(&name)?;
    let mut values = vec![0.0; count];
    for (row, output) in values.chunks_exact_mut(t.width()).enumerate() {
        t.read_row(row, output)?;
    }
    math::finite(&values, &name)?;
    Ok(values)
}
impl Inkling {
    pub fn load(
        source: Arc<Gguf>,
        context: usize,
        executor: Arc<dyn MatvecExecutor>,
    ) -> Result<Self> {
        ensure!(
            !source.headers_only(),
            "Inkling execution requires downloaded tensor data"
        );
        Self::prepare(source, context, executor)
    }
    pub(crate) fn prepare(
        source: Arc<Gguf>,
        context: usize,
        executor: Arc<dyn MatvecExecutor>,
    ) -> Result<Self> {
        ensure!(
            cfg!(feature = "experimental-inkling2"),
            "Inkling requires --features experimental-inkling2; pretrained parity is pending"
        );
        let g = &source;
        let geometry = Geometry::parse(g, context)?;
        let a = &geometry.architecture;
        let c = &geometry.common;
        let n = c.embedding_length;
        let mut used = BTreeSet::new();
        shape(
            g,
            &mut used,
            "token_embd.weight".into(),
            &[n, a.padded_vocabulary],
        )?;
        shape(
            g,
            &mut used,
            "output.weight".into(),
            &[n, a.padded_vocabulary],
        )?;
        let embedding_norm = data(g, &mut used, "token_embd_norm.weight".into(), &[n])?;
        let output_norm = data(g, &mut used, "output_norm.weight".into(), &[n])?;
        let output_query = data(g, &mut used, "output_res_query.weight".into(), &[n])?;
        let mut layers = Vec::with_capacity(a.stored_layers);
        for (index, l) in a.layers.iter().enumerate() {
            let name = |suffix: &str| format!("blk.{index}.{suffix}");
            let qw = l.heads * l.head_width;
            let kw = l.kv_width();
            let query = shape(g, &mut used, name("attn_q.weight"), &[n, qw])?;
            let key = shape(g, &mut used, name("attn_k.weight"), &[n, kw])?;
            let value = shape(g, &mut used, name("attn_v.weight"), &[n, kw])?;
            let output = shape(g, &mut used, name("attn_output.weight"), &[qw, n])?;
            let gate = shape(g, &mut used, name("attn_gate.weight"), &[n, qw])?;
            let sinks = shape(g, &mut used, name("attn_sink_proj.weight"), &[n, l.heads])?;
            let relative = shape(
                g,
                &mut used,
                name("attn_rel.weight"),
                &[n, a.relative_width * l.heads],
            )?;
            let query_clip = data(
                g,
                &mut used,
                name("attn_q_clip.weight"),
                &[l.head_width, l.heads],
            )?;
            let relative_clip = data(
                g,
                &mut used,
                name("attn_rel_clip.weight"),
                &[a.relative_width, l.heads],
            )?;
            let extent = if l.sliding {
                a.sliding_window
            } else {
                a.relative_extent
            };
            let relative_bias = data(
                g,
                &mut used,
                name("attn_rel_bias.weight"),
                &[a.relative_width, extent],
            )?;
            let input_norm = if l.sliding {
                let norm = data(g, &mut used, name("attn_norm.weight"), &[n])?;
                [norm.clone(), norm.clone(), norm]
            } else {
                [
                    data(g, &mut used, name("attn_q_inp_norm.weight"), &[n])?,
                    data(g, &mut used, name("attn_k_inp_norm.weight"), &[n])?,
                    data(g, &mut used, name("attn_v_inp_norm.weight"), &[n])?,
                ]
            };
            let ffn_norm = data(g, &mut used, name("ffn_norm.weight"), &[n])?;
            let attention_queries = if index > 0 {
                // Mainline converters squeeze the one-query sliding vector;
                // accept its equivalent [n,1] form too, never extra queries.
                let dimensions = if l.sliding
                    && tensor_dimensions(g, &name("attn_res_query.weight"))?.len() == 1
                {
                    vec![n]
                } else {
                    vec![n, if l.sliding { 1 } else { 3 }]
                };
                data(g, &mut used, name("attn_res_query.weight"), &dimensions)?
            } else {
                Vec::new()
            };
            let ffn_query = data(g, &mut used, name("ffn_res_query.weight"), &[n])?;
            let convolution = [
                data(
                    g,
                    &mut used,
                    name("attn_k_conv.weight"),
                    &[a.convolution_kernel, kw],
                )?,
                data(
                    g,
                    &mut used,
                    name("attn_v_conv.weight"),
                    &[a.convolution_kernel, kw],
                )?,
                data(
                    g,
                    &mut used,
                    name("attn_post_conv.weight"),
                    &[a.convolution_kernel, n],
                )?,
                data(
                    g,
                    &mut used,
                    name("ffn_post_conv.weight"),
                    &[a.convolution_kernel, n],
                )?,
            ];
            let dynamic = if l.sliding {
                None
            } else {
                Some([
                    shape(
                        g,
                        &mut used,
                        name("attn_k_conv_proj.weight"),
                        &[n, l.kv_heads * a.convolution_kernel],
                    )?,
                    shape(
                        g,
                        &mut used,
                        name("attn_v_conv_proj.weight"),
                        &[n, l.kv_heads * a.convolution_kernel],
                    )?,
                ])
            };
            let router = shape(
                g,
                &mut used,
                name("ffn_gate_inp.weight"),
                &[n, c.expert_count],
            )?;
            let correction_bias = if g.tensors.contains_key(&name("exp_probs_b.bias")) {
                data(g, &mut used, name("exp_probs_b.bias"), &[c.expert_count])?
            } else {
                vec![0.0; c.expert_count]
            };
            let expert_gate_up = shape(
                g,
                &mut used,
                name("ffn_gate_up_exps.weight"),
                &[n, 2 * l.feed_forward, c.expert_count],
            )?;
            let expert_down = shape(
                g,
                &mut used,
                name("ffn_down_exps.weight"),
                &[l.feed_forward, n, c.expert_count],
            )?;
            let mut scales = Vec::with_capacity(2);
            for suffix in ["ffn_gate_up_exps.scale", "ffn_down_exps.scale"] {
                let scale = if g.tensors.contains_key(&name(suffix)) {
                    data(g, &mut used, name(suffix), &[c.expert_count])?
                } else {
                    vec![1.0; c.expert_count]
                };
                ensure!(
                    scale.iter().all(|v| *v >= 0.0),
                    "Inkling expert outer scales must be nonnegative"
                );
                scales.push(scale);
            }
            let expert_scale = scales.try_into().unwrap();
            let loop_layer = if (a.core_start..a.core_end).contains(&index) {
                let queries = data(g, &mut used, name("loop_msg_query.weight"), &[n, 4])?;
                let mut controls = Vec::with_capacity(4);
                for kind in ["q", "k", "v", "ffn"] {
                    controls.push(Controller {
                        down: shape(
                            g,
                            &mut used,
                            name(&format!("loop_{kind}_ctrl_down.weight")),
                            &[2 * n, a.gate_rank],
                        )?,
                        gain: shape(
                            g,
                            &mut used,
                            name(&format!("loop_{kind}_ctrl_gain.weight")),
                            &[a.gate_rank, n],
                        )?,
                        forget: shape(
                            g,
                            &mut used,
                            name(&format!("loop_{kind}_ctrl_forget.weight")),
                            &[a.gate_rank, n],
                        )?,
                    });
                }
                Some(LoopLayer {
                    queries,
                    controllers: controls.try_into().unwrap(),
                })
            } else {
                None
            };
            layers.push(Layer {
                geometry: l.clone(),
                query,
                key,
                value,
                output,
                gate,
                sinks,
                relative,
                query_clip,
                relative_clip,
                relative_bias,
                input_norm,
                ffn_norm,
                attention_queries,
                ffn_query,
                convolution,
                dynamic,
                router,
                correction_bias,
                expert_gate_up,
                expert_down,
                expert_scale,
                loop_layer,
            });
        }
        for name in g.tensors.keys() {
            ensure!(
                used.contains(name),
                "unsupported Inkling extra tensor {name}; vision, draft, adapters and packed NVFP4 scales need separate support"
            );
        }
        Ok(Self {
            source,
            executor,
            geometry,
            layers,
            embedding_norm,
            output_norm,
            output_query,
            owner: Arc::new(()),
        })
    }
    pub fn common_config(&self) -> &Config {
        &self.geometry.common
    }
    pub fn architecture(&self) -> &Architecture {
        &self.geometry.architecture
    }
    pub fn new_state(&self) -> InklingState {
        let a = self.architecture();
        let n = self.common_config().embedding_length;
        let slots = (0..a.executed_layer_visits)
            .map(|slot| {
                let l = &a.layers[self.geometry.physical(slot)];
                let kw = l.kv_width();
                let convolution =
                    [kw, kw, n, n].map(|width| vec![0.0; (a.convolution_kernel - 1) * width]);
                Slot {
                    keys: Vec::new(),
                    values: Vec::new(),
                    pending_key: vec![0.0; kw],
                    pending_value: vec![0.0; kw],
                    pending_convolution: convolution.clone(),
                    convolution,
                    kv_width: kw,
                    capacity: if l.sliding {
                        a.sliding_window.min(self.common_config().context_length)
                    } else {
                        self.common_config().context_length
                    },
                }
            })
            .collect();
        InklingState {
            owner: Arc::clone(&self.owner),
            position: 0,
            slots,
            expert_evaluations: 0,
            last_routes: Vec::new(),
            #[cfg(test)]
            last_visits: Vec::new(),
        }
    }
    fn project(&self, name: &str, input: &[f32]) -> Result<Vec<f32>> {
        let tensor = self.source.tensor(name)?;
        let mut out = vec![0.0; tensor.rows()];
        self.executor.matvec(&tensor, input, &mut out)?;
        math::finite(&out, name)?;
        Ok(out)
    }
    fn mix(
        &self,
        queries: &[f32],
        count: usize,
        blocks: &[Vec<f32>],
        current: &[f32],
    ) -> Result<Vec<Vec<f32>>> {
        let n = self.common_config().embedding_length;
        ensure!(
            queries.len() == count * n,
            "Inkling depth-attention query shape mismatch"
        );
        let states = blocks
            .iter()
            .map(|row| row.as_slice())
            .chain(std::iter::once(current))
            .map(|row| rms(row, None, MIX_EPSILON))
            .collect::<Result<Vec<_>>>()?;
        let mut result = Vec::with_capacity(count);
        for query in queries.chunks_exact(n) {
            let mut scores = states
                .iter()
                .map(|row| dot(query, row) / (n as f32).sqrt())
                .collect::<Vec<_>>();
            math::finite(&scores, "Inkling depth-attention scores")?;
            let largest = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for score in &mut scores {
                *score = (*score - largest).exp();
            }
            let denominator: f32 = scores.iter().sum();
            let mut out = vec![0.0; n];
            for (row, weight) in states.iter().zip(scores) {
                for (o, v) in out.iter_mut().zip(row) {
                    *o += weight / denominator * v;
                }
            }
            math::finite(&out, "Inkling depth-attention output")?;
            result.push(out);
        }
        Ok(result)
    }
    fn control(
        &self,
        controller: &Controller,
        current: &[f32],
        message: &[f32],
    ) -> Result<Vec<f32>> {
        let eps = self.common_config().rms_epsilon;
        let mut input = rms(current, None, eps)?;
        input.extend(rms(message, None, eps)?);
        let hidden = self.project(&controller.down, &input)?;
        let gain = self.project(&controller.gain, &hidden)?;
        let forget = self.project(&controller.forget, &hidden)?;
        let out = current
            .iter()
            .zip(message)
            .zip(gain)
            .zip(forget)
            .map(|(((h, m), g), f)| (1.0 - f.tanh()) * h + g.tanh() * m)
            .collect::<Vec<_>>();
        math::finite(&out, "Inkling cross-pass control")?;
        Ok(out)
    }
    fn convolve(
        &self,
        slot: &mut Slot,
        index: usize,
        input: &[f32],
        weights: &[f32],
        dynamic: Option<(&[f32], usize)>,
    ) -> Result<Vec<f32>> {
        let kernel = self.architecture().convolution_kernel;
        let width = input.len();
        ensure!(
            weights.len() == kernel * width
                && slot.convolution[index].len() == (kernel - 1) * width,
            "Inkling convolution geometry mismatch"
        );
        let old = &slot.convolution[index];
        let pending = &mut slot.pending_convolution[index];
        pending[..(kernel - 2) * width].copy_from_slice(&old[width..]);
        pending[(kernel - 2) * width..].copy_from_slice(input);
        let mut out = vec![0.0; width];
        let scale = (((if dynamic.is_some() { 2 } else { 1 }) * kernel + 1) as f32)
            .sqrt()
            .recip();
        for channel in 0..width {
            let mut sum = input[channel];
            for tap in 0..kernel {
                let value = if tap + 1 == kernel {
                    input[channel]
                } else {
                    old[tap * width + channel]
                };
                sum += value * weights[channel * kernel + tap];
                if let Some((dynamic, heads)) = dynamic {
                    let head = channel / (width / heads);
                    // GGUF static taps are oldest->current; projected dynamic
                    // taps retain the original current->oldest ordering.
                    sum += value * dynamic[head * kernel + kernel - 1 - tap];
                }
            }
            out[channel] = sum * scale;
        }
        math::finite(&out, "Inkling convolution output")?;
        Ok(out)
    }
    fn attention(
        &self,
        layer: &Layer,
        slot: &mut Slot,
        inputs: &[Vec<f32>; 3],
        position: usize,
    ) -> Result<Vec<f32>> {
        let a = self.architecture();
        let c = self.common_config();
        let g = &layer.geometry;
        let hd = g.head_width;
        let kw = g.kv_width();
        let mut query = self.project(&layer.query, &inputs[0])?;
        let key_raw = self.project(&layer.key, &inputs[1])?;
        let value_raw = self.project(&layer.value, &inputs[2])?;
        let dynamic = layer
            .dynamic
            .as_ref()
            .map(|names| -> Result<[Vec<f32>; 2]> {
                Ok([
                    self.project(&names[0], &inputs[1])?,
                    self.project(&names[1], &inputs[2])?,
                ])
            })
            .transpose()?;
        let mut key = self.convolve(
            slot,
            0,
            &key_raw,
            &layer.convolution[0],
            dynamic.as_ref().map(|d| (d[0].as_slice(), g.kv_heads)),
        )?;
        let mut value = self.convolve(
            slot,
            1,
            &value_raw,
            &layer.convolution[1],
            dynamic.as_ref().map(|d| (d[1].as_slice(), g.kv_heads)),
        )?;
        let mut relative = self.project(&layer.relative, &inputs[0])?;
        clip_heads(&mut query, hd, Some(&layer.query_clip), a.qk_clip)?;
        clip_heads(&mut key, hd, None, a.qk_clip)?;
        clip_heads(
            &mut relative,
            a.relative_width,
            Some(&layer.relative_clip),
            a.relative_clip,
        )?;
        for row in value.chunks_exact_mut(hd) {
            row.copy_from_slice(&rms(row, None, c.rms_epsilon)?);
        }
        if !g.sliding {
            let tau = 1.0
                + a.log_scale_alpha
                    * (((position + 1) as f32 / a.log_scale_floor as f32).max(1.0)).ln();
            for v in query.iter_mut().chain(&mut relative) {
                *v *= tau;
            }
        }
        let sinks = self.project(&layer.sinks, &inputs[0])?;
        let first = if g.sliding {
            (position + 1).saturating_sub(a.sliding_window)
        } else {
            0
        };
        let extent = if g.sliding {
            a.sliding_window
        } else {
            a.relative_extent
        };
        let mut attended = vec![0.0; g.heads * hd];
        let mut scores = vec![0.0; position + 1 - first];
        for h in 0..g.heads {
            let kh = h / (g.heads / g.kv_heads);
            for (j, past) in (first..=position).enumerate() {
                let k = if past == position {
                    &key[kh * hd..(kh + 1) * hd]
                } else {
                    let offset = (past % slot.capacity) * kw + kh * hd;
                    &slot.keys[offset..offset + hd]
                };
                let lag = position - past;
                let bias = if lag < extent {
                    dot(
                        &relative[h * a.relative_width..(h + 1) * a.relative_width],
                        &layer.relative_bias[lag * a.relative_width..(lag + 1) * a.relative_width],
                    )
                } else {
                    0.0
                };
                scores[j] = dot(&query[h * hd..(h + 1) * hd], k) / (hd as f32).sqrt() + bias;
            }
            math::finite(&scores, "Inkling attention scores")?;
            let largest = scores.iter().copied().fold(sinks[h], f32::max);
            let mut denominator = (sinks[h] - largest).exp();
            for score in &mut scores {
                *score = (*score - largest).exp();
                denominator += *score;
            }
            for (j, past) in (first..=position).enumerate() {
                let v = if past == position {
                    &value[kh * hd..(kh + 1) * hd]
                } else {
                    let offset = (past % slot.capacity) * kw + kh * hd;
                    &slot.values[offset..offset + hd]
                };
                for d in 0..hd {
                    attended[h * hd + d] += scores[j] / denominator * v[d];
                }
            }
        }
        slot.pending_key.copy_from_slice(&key);
        slot.pending_value.copy_from_slice(&value);
        let gate = self.project(&layer.gate, &inputs[0])?;
        for (value, gate) in attended.iter_mut().zip(gate) {
            *value *= sigmoid(gate);
        }
        let projected = self.project(&layer.output, &attended)?;
        self.convolve(slot, 2, &projected, &layer.convolution[2], None)
    }
    fn moe(
        &self,
        layer: &Layer,
        input: &[f32],
        admit: bool,
    ) -> Result<(Vec<f32>, Vec<(usize, f32)>)> {
        let c = self.common_config();
        let a = self.architecture();
        let ff = layer.geometry.feed_forward;
        let probabilities = self
            .project(&layer.router, input)?
            .into_iter()
            .map(sigmoid)
            .collect::<Vec<_>>();
        let mut ranked = (0..probabilities.len()).collect::<Vec<_>>();
        ranked.sort_by(|&x, &y| {
            (probabilities[y] + layer.correction_bias[y])
                .total_cmp(&(probabilities[x] + layer.correction_bias[x]))
                .then(x.cmp(&y))
        });
        ranked.truncate(layer.geometry.selected_experts);
        let denominator = ranked.iter().map(|&i| probabilities[i]).sum::<f32>() + 1e-20;
        let mut selected = ranked
            .into_iter()
            .map(|i| (i, probabilities[i] / denominator * c.expert_weights_scale))
            .collect::<Vec<_>>();
        // Transformers accumulates its expert-mask traversal in expert-ID order.
        // Bias affects selection only; original sigmoid scores set mixture weights.
        selected.sort_by_key(|(id, _)| *id);
        let mut result = vec![0.0; c.embedding_length];
        let mut fused = vec![0.0; 2 * ff];
        let mut activated = vec![0.0; ff];
        let mut down = vec![0.0; c.embedding_length];
        for &(expert, weight) in &selected {
            let gate_up = if admit {
                self.source.expert_cached(&layer.expert_gate_up, expert)?
            } else {
                self.source
                    .expert_cached_for_prefill(&layer.expert_gate_up, expert)?
            };
            self.executor.matvec(&gate_up.tensor(), input, &mut fused)?;
            for value in &mut fused {
                *value *= layer.expert_scale[0][expert];
            }
            math::finite(&fused, "Inkling expert gate/up")?;
            for j in 0..ff {
                let gate = fused[j];
                let up = fused[ff + j];
                // The sigmoid sees the RAW gate; only its linear factor and up
                // factor are softcapped. Replacing this with capped SiLU is wrong.
                activated[j] = a.gate_softcap
                    * (gate / a.gate_softcap).tanh()
                    * sigmoid(gate)
                    * a.up_softcap
                    * (up / a.up_softcap).tanh();
            }
            let projection = if admit {
                self.source.expert_cached(&layer.expert_down, expert)?
            } else {
                self.source
                    .expert_cached_for_prefill(&layer.expert_down, expert)?
            };
            self.executor
                .matvec(&projection.tensor(), &activated, &mut down)?;
            for value in &mut down {
                *value *= layer.expert_scale[1][expert];
            }
            math::finite(&down, "Inkling expert down")?;
            for (sum, v) in result.iter_mut().zip(&down) {
                *sum += weight * v;
            }
        }
        math::finite(&result, "Inkling complete selected-expert mixture")?;
        Ok((result, selected))
    }
    fn layer(
        &self,
        physical: usize,
        slot: &mut Slot,
        hidden: Vec<f32>,
        blocks: &mut Vec<Vec<f32>>,
        messages: Option<&[Vec<f32>]>,
        position: usize,
        admit: bool,
    ) -> Result<(Vec<f32>, Vec<(usize, f32)>)> {
        let layer = &self.layers[physical];
        let c = self.common_config();
        let mut inputs: [Vec<f32>; 3] = if layer.attention_queries.is_empty() {
            [hidden.clone(), hidden.clone(), hidden.clone()]
        } else {
            let mixed = self.mix(
                &layer.attention_queries,
                if layer.geometry.sliding { 1 } else { 3 },
                blocks,
                &hidden,
            )?;
            if layer.geometry.sliding {
                [mixed[0].clone(), mixed[0].clone(), mixed[0].clone()]
            } else {
                mixed.try_into().unwrap()
            }
        };
        if let Some(messages) = messages {
            let controller = layer
                .loop_layer
                .as_ref()
                .context("missing Inkling core controllers")?;
            for i in 0..3 {
                inputs[i] = self.control(&controller.controllers[i], &inputs[i], &messages[i])?;
            }
        }
        for (input, norm) in inputs.iter_mut().zip(&layer.input_norm) {
            *input = rms(input, Some(norm), c.rms_epsilon)?;
        }
        let mut partial = self.attention(layer, slot, &inputs, position)?;
        if physical % self.architecture().residual_block_size == 0 {
            blocks.push(hidden);
        } else {
            add(&mut partial, &hidden)?;
        }
        let mut ffn_input = self.mix(&layer.ffn_query, 1, blocks, &partial)?.remove(0);
        if let Some(messages) = messages {
            ffn_input = self.control(
                &layer.loop_layer.as_ref().unwrap().controllers[3],
                &ffn_input,
                &messages[3],
            )?;
        }
        let ffn_input = rms(&ffn_input, Some(&layer.ffn_norm), c.rms_epsilon)?;
        let (expert_output, selected) = self.moe(layer, &ffn_input, admit)?;
        let update = self.convolve(slot, 3, &expert_output, &layer.convolution[3], None)?;
        add(&mut partial, &update)?;
        Ok((partial, selected))
    }
    pub fn step(
        &self,
        state: &mut InklingState,
        token: u32,
        project: bool,
        admit_experts: bool,
        out: &mut Step,
    ) -> Result<()> {
        let c = self.common_config();
        let a = self.architecture();
        ensure!(
            Arc::ptr_eq(&self.owner, &state.owner),
            "Inkling state belongs to another model"
        );
        ensure!(
            !self.source.headers_only(),
            "Inkling execution requires downloaded tensors"
        );
        ensure!(
            state.position < c.context_length && (token as usize) < c.vocab_size,
            "invalid Inkling token/context"
        );
        // Reserve only new initialized rows, without exponential capacity growth.
        // No committed KV or convolution data is changed until every visit and
        // the output projection succeed.
        for slot in &mut state.slots {
            if state.position < slot.capacity {
                slot.keys.try_reserve_exact(slot.kv_width)?;
                slot.values.try_reserve_exact(slot.kv_width)?;
            }
        }
        let mut embed = vec![0.0; c.embedding_length];
        self.source
            .tensor("token_embd.weight")?
            .read_row(token as usize, &mut embed)?;
        let mut hidden = rms(&embed, Some(&self.embedding_norm), c.rms_epsilon)?;
        let mut blocks = Vec::new();
        let mut routes = Vec::with_capacity(a.executed_layer_visits);
        #[cfg(test)]
        let mut traces = Vec::with_capacity(a.executed_layer_visits);
        for physical in 0..a.core_start {
            let (next, route) = self.layer(
                physical,
                &mut state.slots[physical],
                hidden,
                &mut blocks,
                None,
                state.position,
                admit_experts,
            )?;
            hidden = next;
            routes.push(route);
            #[cfg(test)]
            {
                traces.push(hidden.clone());
            }
        }
        let prelude = hidden.clone();
        let prelude_blocks = blocks.clone();
        for pass in 0..a.loop_passes {
            let bank = if pass == 0 {
                Vec::new()
            } else {
                blocks[prelude_blocks.len() + 1..].to_vec()
            };
            let bank_output = hidden.clone();
            if pass > 0 {
                hidden = prelude.clone();
                blocks = prelude_blocks.clone();
            }
            for physical in a.core_start..a.core_end {
                let slot = if pass == 0 {
                    physical
                } else {
                    a.stored_layers + (pass - 1) * (a.core_end - a.core_start) + physical
                        - a.core_start
                };
                let messages = if pass == 0 {
                    None
                } else {
                    Some(self.mix(
                        &self.layers[physical].loop_layer.as_ref().unwrap().queries,
                        4,
                        &bank,
                        &bank_output,
                    )?)
                };
                let (next, route) = self.layer(
                    physical,
                    &mut state.slots[slot],
                    hidden,
                    &mut blocks,
                    messages.as_deref(),
                    state.position,
                    admit_experts,
                )?;
                hidden = next;
                routes.push(route);
                #[cfg(test)]
                {
                    traces.push(hidden.clone());
                }
            }
        }
        for physical in a.core_end..a.stored_layers {
            let (next, route) = self.layer(
                physical,
                &mut state.slots[physical],
                hidden,
                &mut blocks,
                None,
                state.position,
                admit_experts,
            )?;
            hidden = next;
            routes.push(route);
            #[cfg(test)]
            {
                traces.push(hidden.clone());
            }
        }
        let final_hidden = self.mix(&self.output_query, 1, &blocks, &hidden)?.remove(0);
        let final_hidden = rms(&final_hidden, Some(&self.output_norm), c.rms_epsilon)?;
        if project {
            out.hidden = final_hidden;
            out.logits = self.project("output.weight", &out.hidden)?;
            if a.final_softcap > 0.0 {
                for v in &mut out.logits {
                    *v = a.final_softcap * (*v / a.final_softcap).tanh();
                }
            }
            out.logits.truncate(c.vocab_size);
            math::finite(&out.logits, "Inkling logits")?;
        }
        for slot in &mut state.slots {
            if state.position < slot.capacity {
                slot.keys.extend_from_slice(&slot.pending_key);
                slot.values.extend_from_slice(&slot.pending_value);
            } else {
                let offset = (state.position % slot.capacity) * slot.kv_width;
                slot.keys[offset..offset + slot.kv_width].copy_from_slice(&slot.pending_key);
                slot.values[offset..offset + slot.kv_width].copy_from_slice(&slot.pending_value);
            }
            std::mem::swap(&mut slot.convolution, &mut slot.pending_convolution);
        }
        state.position += 1;
        state.expert_evaluations += routes.iter().map(|r| r.len() as u64).sum::<u64>();
        state.last_routes = routes;
        #[cfg(test)]
        {
            state.last_visits = traces;
        }
        Ok(())
    }
    pub fn prefill(&self, state: &mut InklingState, tokens: &[u32], out: &mut Step) -> Result<()> {
        ensure!(
            Arc::ptr_eq(&self.owner, &state.owner),
            "Inkling state belongs to another model"
        );
        ensure!(
            !tokens.is_empty()
                && tokens
                    .iter()
                    .all(|t| (*t as usize) < self.common_config().vocab_size)
                && state
                    .position
                    .checked_add(tokens.len())
                    .is_some_and(|n| n <= self.common_config().context_length),
            "invalid Inkling prompt/context"
        );
        let checkpoint = state.snapshot();
        for (index, &token) in tokens.iter().enumerate() {
            if let Err(error) = self.step(state, token, index + 1 == tokens.len(), false, out) {
                state.restore(checkpoint);
                return Err(error);
            }
        }
        Ok(())
    }
}
fn sigmoid(value: f32) -> f32 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let v = value.exp();
        v / (1.0 + v)
    }
}
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
fn rms(input: &[f32], weights: Option<&[f32]>, epsilon: f32) -> Result<Vec<f32>> {
    ensure!(
        !input.is_empty() && weights.map_or(true, |w| w.len() == input.len()),
        "Inkling RMS shape mismatch"
    );
    let inverse = (dot(input, input) / input.len() as f32 + epsilon)
        .sqrt()
        .recip();
    let out = input
        .iter()
        .enumerate()
        .map(|(i, v)| *v * inverse * weights.map_or(1.0, |w| w[i]))
        .collect::<Vec<_>>();
    math::finite(&out, "Inkling RMS output")?;
    Ok(out)
}
fn clip_heads(
    values: &mut [f32],
    width: usize,
    scales: Option<&[f32]>,
    threshold: f32,
) -> Result<()> {
    ensure!(
        width > 0 && values.len() % width == 0 && scales.map_or(true, |s| s.len() == values.len()),
        "Inkling clip shape mismatch"
    );
    if let Some(scales) = scales {
        for (v, s) in values.iter_mut().zip(scales) {
            *v *= s;
        }
    }
    for row in values.chunks_exact_mut(width) {
        let factor = (threshold / (dot(row, row).sqrt() + 1e-6)).min(1.0);
        for v in row {
            *v *= factor;
        }
    }
    math::finite(values, "Inkling clipped heads")
}
fn add(to: &mut [f32], from: &[f32]) -> Result<()> {
    ensure!(to.len() == from.len(), "Inkling residual shape mismatch");
    for (a, b) in to.iter_mut().zip(from) {
        *a += b;
    }
    math::finite(to, "Inkling residual")
}

#[cfg(test)]
#[path = "inkling_tests.rs"]
mod tests;
