//! Independent DSpark numerical and state/protocol regression tests.
use super::*;
use crate::vulkan::{KvPlacement, KvPrecision};

const BUDGET: u64 = 64 * 1024 * 1024;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures")
        .join(name)
}
fn load_draft(name: &str) -> Draft {
    Draft::from_gguf(Arc::new(Gguf::open(fixture(name)).unwrap()), 32, BUDGET).unwrap()
}
fn draft() -> Draft {
    load_draft("tiny-dspark.gguf")
}
fn reference() -> Value {
    serde_json::from_slice(&std::fs::read(fixture("tiny-dspark.reference.json")).unwrap()).unwrap()
}
fn target(context: usize) -> RuntimeModel {
    RuntimeModel::load(
        &fixture("tiny-dspark-target.gguf"),
        context,
        &BackendArgs {
            cpu: false,
            backend: Some(Backend::Cpu),
            device: None,
            allow_software_vulkan: false,
            fast_math: false,
            direct_experts: None,
            gpu_expert_bank_layers: None,
            kv_precision: KvPrecision::F32,
            kv_placement: KvPlacement::Gpu,
            kv_ram_mib: None,
            vram_mib: 0,
            expert_ram_mib: Some(0),
            ram_margin_mib: 0,
            expert_warmup: false,
            state_slots: 1,
        },
    )
    .unwrap()
}
fn vector(value: &Value) -> Vec<f32> {
    serde_json::from_value(value.clone()).unwrap()
}
fn rows(value: &Value) -> Vec<Vec<f32>> {
    serde_json::from_value(value.clone()).unwrap()
}
fn compare(actual: &[f32], expected: &Value) {
    let expected = vector(expected);
    assert_eq!(actual.len(), expected.len());
    for (index, (&a, &e)) in actual.iter().zip(&expected).enumerate() {
        assert!(
            a.is_finite() && (a - e).abs() <= 4e-5 + 2e-5 * e.abs(),
            "element {index}: native {a}, float64 reference {e}"
        );
    }
}
fn assert_reference(draft: &Draft, state: &mut State, expected: &Value) {
    assert_eq!(
        state.position,
        expected["context_rows"].as_u64().unwrap() as usize
    );
    for index in 0..draft.layers.len() {
        let keys: Vec<f32> = rows(&expected["context_keys"][index])
            .into_iter()
            .flatten()
            .collect();
        let values: Vec<f32> = rows(&expected["context_values"][index])
            .into_iter()
            .flatten()
            .collect();
        compare(&state.keys[index], &json!(keys));
        compare(&state.values[index], &json!(values));
    }
    let before = state.keys.clone();
    let values_before = state.values.clone();
    let proposal = draft
        .propose(
            state,
            expected["anchor"].as_u64().unwrap() as u32,
            expected["count"].as_u64().unwrap() as usize,
            0.0,
            true,
        )
        .unwrap();
    assert_eq!(
        proposal.tokens,
        serde_json::from_value::<Vec<u32>>(expected["requested_tokens"].clone()).unwrap()
    );
    for index in 0..draft.config.block_size {
        compare(&proposal.hidden[index], &expected["hidden"][index]);
        compare(&proposal.logits[index], &expected["logits"][index]);
    }
    compare(&proposal.confidence_logits, &expected["confidence_logits"]);
    assert_eq!(state.keys, before);
    assert_eq!(state.values, values_before);
}

#[test]
fn native_backbone_markov_confidence_and_incremental_cache_match_independent_equations() {
    let draft = draft();
    let golden = reference();
    let mut state = draft.new_state(32, BUDGET).unwrap();
    for (feature_key, expected_key) in [
        ("initial_features", "initial"),
        ("appended_features", "appended"),
    ] {
        for row in rows(&golden[feature_key]) {
            draft.append_target(&mut state, &row).unwrap();
        }
        assert_reference(&draft, &mut state, &golden[expected_key]);
    }
}

#[test]
fn bf16_backbone_markov_confidence_and_kv_match_independent_decoded_weight_reference() {
    let draft = load_draft("tiny-dspark-bf16.gguf");
    assert!(
        draft
            .source
            .tensors
            .values()
            .all(|tensor| tensor.ty == QuantType::BF16)
    );
    let golden = reference();
    let mut state = draft.new_state(32, BUDGET).unwrap();
    for row in rows(&golden["initial_features"]) {
        draft.append_target(&mut state, &row).unwrap();
    }
    assert_reference(&draft, &mut state, &golden["bf16"]["initial"]);
}

#[test]
fn confidence_stops_at_first_low_position_and_preserves_full_trained_block() {
    let draft = draft();
    let golden = reference();
    let mut state = draft.new_state(32, BUDGET).unwrap();
    for row in rows(&golden["initial_features"]) {
        draft.append_target(&mut state, &row).unwrap();
    }
    for choice in golden["confidence_prefixes"].as_array().unwrap() {
        let proposal = draft
            .propose(
                &mut state,
                65,
                4,
                choice["threshold"].as_f64().unwrap() as f32,
                false,
            )
            .unwrap();
        assert_eq!(
            proposal.tokens.len(),
            choice["length"].as_u64().unwrap() as usize
        );
    }
    let full = draft.propose(&mut state, 65, 4, 0.0, true).unwrap();
    let limited = draft.propose(&mut state, 65, 1, 0.0, true).unwrap();
    assert_eq!(limited.tokens, full.tokens[..1]);
    assert_eq!(limited.hidden, full.hidden);
    assert_eq!(limited.logits, full.logits);
}

#[test]
fn target_post_block_taps_match_independent_reference_without_changing_logits() {
    let target = target(32);
    let golden = reference();
    let mut state = target.new_sequence().unwrap();
    let mut ordinary = target.new_sequence().unwrap();
    let mut output = Step::default();
    let mut taps = Vec::new();
    for expected in golden["target_reference"]["steps"].as_array().unwrap() {
        let token = expected["token"].as_u64().unwrap() as u32;
        target
            .step_with_taps(&mut state, token, &[0], true, true, &mut output, &mut taps)
            .unwrap();
        compare(&taps, &expected["taps"]);
        compare(&output.logits, &expected["logits"]);
        compare(&output.hidden, &expected["hidden"]);
        let mut serial = Step::default();
        target.step_into(&mut ordinary, token, &mut serial).unwrap();
        assert_eq!(output.logits, serial.logits);
        assert_eq!(output.hidden, serial.hidden);
    }
    assert_ne!(
        taps, output.hidden,
        "post-block taps must not become final normalized state"
    );
    let position = state.position();
    assert!(
        target
            .step_with_taps(&mut state, 65, &[2], true, true, &mut output, &mut taps)
            .is_err()
    );
    assert!(
        target
            .step_with_taps(&mut state, 65, &[0, 0], true, true, &mut output, &mut taps)
            .is_err()
    );
    assert_eq!(state.position(), position);
}

#[test]
fn target_identity_geometry_memory_and_explicit_confidence_contract_are_checked() {
    let mut draft = draft();
    let target = target(32);
    let golden = reference();
    assert_eq!(
        tokenizer_fingerprint(&target.source),
        golden["target_tokenizer_sha256"]
    );
    draft.validate_target(&target, 32).unwrap();
    assert!(draft.memory_plan(32, 0).is_err());
    assert!(draft.memory_plan(65, u64::MAX).is_err());
    assert!(draft.memory_plan(0, u64::MAX).is_err());
    let plan = draft.memory_plan(32, BUDGET).unwrap();
    let state = draft.new_state(32, BUDGET).unwrap();
    assert_eq!(
        state.capacity_bytes() as u64,
        plan.context_cache_capacity_bytes
    );
    assert!(
        Draft::from_gguf(
            Arc::new(Gguf::open(fixture("tiny-dspark.gguf")).unwrap()),
            32,
            0
        )
        .is_err()
    );
    draft.target_tokenizer = "0".repeat(64);
    assert!(draft.validate_target(&target, 32).is_err());
    for mutation in [
        "final_tap",
        "missing_confidence_contract",
        "grouped_backbone",
    ] {
        let mut source = Gguf::open(fixture("tiny-dspark.gguf")).unwrap();
        let mut config = golden["config"].clone();
        match mutation {
            "final_tap" => config["target_layer_ids"] = json!([1]),
            "missing_confidence_contract" => {
                config
                    .as_object_mut()
                    .unwrap()
                    .remove("confidence_head_with_markov");
            }
            _ => config["layer_types"] = json!(["sliding_attention", "full_attention"]),
        }
        source.meta.insert(
            "nextora_dspark.config_json".into(),
            crate::gguf::Value::String(config.to_string()),
        );
        assert!(
            Draft::from_gguf(Arc::new(source), 32, BUDGET).is_err(),
            "{mutation}"
        );
    }
}

#[test]
fn invalid_or_failed_proposals_leave_committed_context_unchanged() {
    let mut draft = draft();
    let golden = reference();
    let other = self::draft();
    let mut state = draft.new_state(32, BUDGET).unwrap();
    for row in rows(&golden["initial_features"]) {
        draft.append_target(&mut state, &row).unwrap();
    }
    let keys = state.keys.clone();
    let values = state.values.clone();
    assert!(draft.append_target(&mut state, &[f32::NAN; 32]).is_err());
    assert!(other.append_target(&mut state, &[0.0; 32]).is_err());
    assert!(other.propose(&mut state, 65, 4, 0.0, false).is_err());
    assert!(draft.propose(&mut state, u32::MAX, 4, 0.0, false).is_err());
    assert!(draft.propose(&mut state, 65, 5, 0.0, false).is_err());
    draft.layers[1].input_norm[0] = f32::NAN;
    assert!(draft.propose(&mut state, 65, 4, 0.0, false).is_err());
    assert_eq!(state.position, 3);
    assert_eq!(state.keys, keys);
    assert_eq!(state.values, values);
}

#[test]
fn learned_drafter_generation_matches_ordinary_greedy_and_confidence_fallback() {
    let target = target(32);
    let draft = draft();
    let prompt = [65, 66, 90, 65];
    for maximum in [1usize, 2, 5, 11] {
        let mut state = target.new_sequence().unwrap();
        let mut expected = Vec::new();
        let mut output = target.prefill(&mut state, &prompt).unwrap();
        for index in 0..maximum {
            let token = crate::runtime::greedy(&output.logits).unwrap();
            if target.tokenizer.is_eos(token) {
                break;
            }
            expected.push(token);
            if index + 1 < maximum {
                target.step_into(&mut state, token, &mut output).unwrap();
            }
        }
        for threshold in [0.0, 0.25, 1.0] {
            let actual = generate(&target, &draft, &prompt, maximum, BUDGET, threshold).unwrap();
            assert_eq!(actual.token_ids, expected);
            assert_eq!(actual.statistics.target_steps, maximum - 1);
            if threshold == 1.0 {
                assert_eq!(actual.statistics.proposed_tokens, 0);
            }
        }
    }
}

#[test]
fn accepted_prefixes_rejected_suffixes_and_short_output_budgets_preserve_target_sequence() {
    let target = target(32);
    let draft = draft();
    let prompt = [65, 66, 90, 65];
    for maximum in [2usize, 3, 5, 11] {
        for mode in ["all", "partial", "empty"] {
            let actual = generate_with_proposal(
                &target,
                &draft,
                &prompt,
                maximum,
                BUDGET,
                0.0,
                |_, _, _, limit, _| {
                    let mut tokens = if mode == "empty" {
                        Vec::new()
                    } else {
                        vec![65; limit]
                    };
                    if mode == "partial" && tokens.len() > 1 {
                        tokens[1] = 66;
                    }
                    Ok(Proposal {
                        tokens,
                        confidence_logits: Vec::new(),
                        hidden: Vec::new(),
                        logits: Vec::new(),
                    })
                },
            )
            .unwrap();
            assert_eq!(
                actual.token_ids,
                vec![65; maximum],
                "maximum {maximum}, mode {mode}"
            );
            assert_eq!(actual.finish_reason, "length");
            assert_eq!(actual.statistics.target_steps, maximum - 1);
            assert_eq!(
                actual.draft_cache_initialized_tokens,
                prompt.len() + maximum - 1
            );
            if mode == "all" {
                assert_eq!(actual.statistics.rejection_events, 0);
            }
            if mode == "partial" && maximum > 2 {
                assert!(actual.statistics.rejection_events > 0);
            }
            if mode != "empty" {
                assert!(actual.statistics.accepted_tokens > 0);
            }
        }
    }
}

#[test]
fn position_limit_uses_ordinary_target_without_a_partial_bidirectional_draft() {
    let target = target(64);
    let draft = draft();
    let prompt = vec![65; 61];
    let actual = generate(&target, &draft, &prompt, 3, BUDGET, 0.0).unwrap();
    assert_eq!(actual.token_ids, vec![65; 3]);
    assert_eq!(actual.statistics.draft_blocks, 0);
    assert_eq!(actual.statistics.position_limit_fallbacks, 2);
    assert_eq!(actual.statistics.target_steps, 2);
}
