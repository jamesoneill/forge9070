//! Full-question Qwen3.5 decision execution. Full attention is bidirectional;
//! DeltaNet remains causal. There is no reusable prompt cache or incremental
//! decision state: every question starts with empty recurrent state.
//!
//! Protocol: https://huggingface.co/blog/t-tech/t-decision-1
//! Implemented independently using the native Qwen35 projection boundary.
use super::*;

fn zeroed(length: usize) -> Result<Vec<f32>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(length)
        .context("allocate bounded decision workspace")?;
    values.resize(length, 0.0);
    Ok(values)
}

/// Extra transient storage beyond the ordinary native recurrent/scratch plan.
/// Attention keys/values are held for only the current full-attention layer.
pub(crate) fn workspace_bytes(c: &Config, tokens: usize) -> Result<u64> {
    let width = c
        .embedding_length
        .checked_add(
            c.head_count_kv
                .checked_mul(c.head_dim)
                .and_then(|n| n.checked_mul(2))
                .context("decision KV geometry overflow")?,
        )
        .and_then(|n| n.checked_add(1))
        .context("decision geometry overflow")?;
    u64::try_from(
        tokens
            .checked_mul(width)
            .and_then(|n| n.checked_mul(4))
            .context("decision workspace overflow")?,
    )
    .context("decision workspace exceeds u64")
}

impl Qwen35 {
    pub(crate) fn decision_logits(
        &self,
        tokens: &[u32],
        cancelled: impl Fn() -> bool,
    ) -> Result<Vec<f32>> {
        let causal = self.source.meta.get("qwen35.attention.causal");
        ensure!(
            causal.is_some_and(|v| v.as_bool() == Some(false) || v.as_u64() == Some(0)),
            "decision scoring requires explicitly noncausal qwen35 attention metadata"
        );
        self.question_logits(tokens, true, cancelled)
    }

    fn question_logits(
        &self,
        tokens: &[u32],
        bidirectional: bool,
        cancelled: impl Fn() -> bool,
    ) -> Result<Vec<f32>> {
        let c = &self.common;
        ensure!(
            !tokens.is_empty() && tokens.len() <= c.context_length,
            "decision prompt must fit the configured context without truncation"
        );
        ensure!(
            tokens.iter().all(|t| (*t as usize) < c.vocab_size),
            "decision token outside vocabulary"
        );
        workspace_bytes(c, tokens.len())?;
        ensure!(
            !cancelled(),
            "decision request cancelled or deadline exceeded"
        );
        let n = c.embedding_length;
        let kv = c.head_count_kv * c.head_dim;
        let mut rows = zeroed(
            tokens
                .len()
                .checked_mul(n)
                .context("decision rows overflow")?,
        )?;
        for (&token, row) in tokens.iter().zip(rows.chunks_exact_mut(n)) {
            self.source
                .tensor("token_embd.weight")?
                .read_row(token as usize, row)?;
        }
        let mut state = self.new_state();
        let w = &mut state.work;
        for (layer, slot) in self.layers.iter().zip(&mut state.layers) {
            ensure!(
                !cancelled(),
                "decision request cancelled or deadline exceeded"
            );
            let mut keys = Vec::new();
            let mut values = Vec::new();
            if let Mixer::Attention(l) = &layer.mixer {
                keys = zeroed(
                    tokens
                        .len()
                        .checked_mul(kv)
                        .context("decision keys overflow")?,
                )?;
                values = zeroed(keys.len())?;
                // All K/V rows are computed from this layer's input, before any
                // residual row is overwritten. Earlier queries can see suffixes.
                for (position, row) in rows.chunks_exact(n).enumerate() {
                    ensure!(
                        !cancelled(),
                        "decision request cancelled or deadline exceeded"
                    );
                    math::rms_norm(row, &layer.input_norm, c.rms_epsilon, &mut w.input)?;
                    self.mv(&l.key, &w.input, &mut w.key)?;
                    self.mv(&l.value, &w.input, &mut w.value)?;
                    math::rms_norm_heads(&mut w.key, &l.key_norm, c.rms_epsilon)?;
                    math::rope_angles_scaled(
                        position,
                        &self.frequencies,
                        c.rope_attention_factor(),
                        &mut w.cos,
                        &mut w.sin,
                    )?;
                    math::rope_heads(&mut w.key, c.head_dim, &w.cos, &w.sin)?;
                    keys[position * kv..(position + 1) * kv].copy_from_slice(&w.key);
                    values[position * kv..(position + 1) * kv].copy_from_slice(&w.value);
                }
            }
            for (position, row) in rows.chunks_exact_mut(n).enumerate() {
                ensure!(
                    !cancelled(),
                    "decision request cancelled or deadline exceeded"
                );
                math::rms_norm(row, &layer.input_norm, c.rms_epsilon, &mut w.input)?;
                match (&layer.mixer, &mut *slot) {
                    (Mixer::Delta(l), LayerState::Delta { current, pending }) => {
                        self.delta(l, w, current, pending)?;
                        std::mem::swap(current, pending);
                    }
                    (Mixer::Attention(l), LayerState::Attention { .. }) => {
                        self.mv(&l.query, &w.input, &mut w.qg)?;
                        for h in 0..c.head_count {
                            let hd = c.head_dim;
                            w.query[h * hd..(h + 1) * hd]
                                .copy_from_slice(&w.qg[2 * h * hd..2 * h * hd + hd]);
                        }
                        math::rms_norm_heads(&mut w.query, &l.query_norm, c.rms_epsilon)?;
                        math::rope_angles_scaled(
                            position,
                            &self.frequencies,
                            c.rope_attention_factor(),
                            &mut w.cos,
                            &mut w.sin,
                        )?;
                        math::rope_heads(&mut w.query, c.head_dim, &w.cos, &w.sin)?;
                        let attend = if bidirectional {
                            tokens.len()
                        } else {
                            position + 1
                        };
                        w.scores.resize(attend, 0.0);
                        math::attention(
                            &w.query,
                            &keys[..attend * kv],
                            &values[..attend * kv],
                            attend,
                            c.head_count,
                            c.head_count_kv,
                            c.head_dim,
                            &mut w.scores,
                            &mut w.attention,
                        )?;
                        for h in 0..c.head_count {
                            for j in 0..c.head_dim {
                                w.attention[h * c.head_dim + j] *=
                                    sigmoid(w.qg[2 * h * c.head_dim + c.head_dim + j]);
                            }
                        }
                        self.mv(&l.output, &w.attention, &mut w.update)?;
                    }
                    _ => bail!("decision layer state mismatch"),
                }
                math::residual_add(row, &w.update)?;
                math::rms_norm(row, &layer.ffn_norm, c.rms_epsilon, &mut w.input)?;
                self.mv(&layer.gate, &w.input, &mut w.gate)?;
                self.mv(&layer.up, &w.input, &mut w.up)?;
                math::swiglu(&mut w.gate, &w.up)?;
                self.mv(&layer.down, &w.gate, &mut w.update)?;
                math::residual_add(row, &w.update)?;
            }
        }
        ensure!(
            !cancelled(),
            "decision request cancelled or deadline exceeded"
        );
        math::rms_norm(
            &rows[rows.len() - n..],
            &self.output_norm,
            c.rms_epsilon,
            &mut w.input,
        )?;
        let mut logits = zeroed(c.vocab_size)?;
        self.mv(&self.output, &w.input, &mut logits)?;
        math::finite(&logits, "decision logits")?;
        Ok(logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::CpuMatvec;

    fn fixture(name: &str) -> Arc<Gguf> {
        Arc::new(
            Gguf::open(
                std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../../tests/fixtures")
                    .join(name),
            )
            .unwrap(),
        )
    }

    #[test]
    fn decision_full_question_matches_independent_reference_and_changes_causal_result() {
        let model = Qwen35::load(fixture("tiny-tdecision.gguf"), 512, Arc::new(CpuMatvec)).unwrap();
        let reference: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/tiny-tdecision.reference.json"
        ))
        .unwrap();
        let tokens: Vec<u32> = reference["prompt"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect();
        let result = model.decision_logits(&tokens, || false).unwrap();
        for (actual, expected) in result.iter().zip(reference["logits"].as_array().unwrap()) {
            assert!((*actual - expected.as_f64().unwrap() as f32).abs() < 5e-5);
        }
        let causal = model.question_logits(&tokens, false, || false).unwrap();
        assert!(
            result.iter().zip(causal).any(|(a, b)| (a - b).abs() > 1e-5),
            "fixture must detect substituting causal prefill for bidirectional evaluation"
        );
        assert_eq!(result, model.decision_logits(&tokens, || false).unwrap());
        assert!(model.decision_logits(&tokens, || true).is_err());
        assert!(model.decision_logits(&[], || false).is_err());
        assert!(model.decision_logits(&vec![3; 513], || false).is_err());
        let mut state = model.new_state();
        assert!(
            model
                .step(&mut state, 3, true, &mut Step::default())
                .is_err()
        );
    }

    #[test]
    fn causal_layerwise_check_matches_incremental_native_reference() {
        let model = Qwen35::load(fixture("tiny-qwen35.gguf"), 16, Arc::new(CpuMatvec)).unwrap();
        let tokens = [3, 8, 19, 77];
        let actual = model.question_logits(&tokens, false, || false).unwrap();
        let mut out = Step::default();
        model
            .prefill(&mut model.new_state(), &tokens, &mut out)
            .unwrap();
        assert_eq!(actual, out.logits);
        assert!(model.decision_logits(&tokens, || false).is_err());
    }

    #[test]
    fn recurrent_pattern_is_validated_instead_of_silently_reinterpreted() {
        let mut source = Gguf::open(std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-tdecision.gguf")).unwrap();
        source.meta.insert("qwen35.attention.recurrent_layers".into(),
            Value::Array(vec![Value::Bool(false); 8]));
        assert!(Qwen35::load(Arc::new(source), 32, Arc::new(CpuMatvec)).is_err());
    }
}
