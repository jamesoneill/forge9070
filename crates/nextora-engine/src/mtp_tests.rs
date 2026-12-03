use super::*;
use crate::{gguf::Gguf, model::CpuMatvec};
use std::sync::Arc;

fn loaded(context: usize) -> Qwen35 {
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-qwen35-mtp.gguf");
    Qwen35::load(
        Arc::new(Gguf::open(path).unwrap()),
        context,
        Arc::new(CpuMatvec),
    )
    .unwrap()
}
const BUDGET: usize = 1024 * 1024;
fn assert_state_equal(a: &Qwen35State, b: &Qwen35State) {
    assert_eq!(a.position(), b.position());
    for layer in 0..4 {
        assert_eq!(a.recurrent(layer), b.recurrent(layer));
        assert_eq!(a.kv(layer), b.kv(layer));
    }
}
fn prefilled(model: &Qwen35) -> (Qwen35State, Step) {
    let mut state = model.new_state();
    let mut out = Step::default();
    model
        .prefill(&mut state, &[3, 8, 19, 77], &mut out)
        .unwrap();
    (state, out)
}

#[test]
fn native_mtp_matches_ordinary_greedy_for_multiple_rounds_and_window_boundaries() {
    let model = loaded(64);
    for prompt in [vec![3], vec![3, 8, 19, 77], vec![19, 19, 19], vec![99, 101]] {
        for maximum in [1, 2, 7, 17, 37] {
            let ordinary = baseline(&model, &prompt, maximum, |_| false).unwrap();
            for draft in [1, 3, 8, 32] {
                let actual = generate(&model, &prompt, maximum, draft, BUDGET, |_| false).unwrap();
                assert_eq!(
                    actual.token_ids, ordinary.token_ids,
                    "prompt={prompt:?} limit={maximum} draft={draft}"
                );
                assert_eq!(actual.finish_reason, ordinary.finish_reason);
                assert_eq!(actual.final_target_position, prompt.len() + maximum);
                assert_eq!(actual.final_draft_position, actual.final_target_position);
                if maximum > 1 {
                    assert!(actual.counters.draft_proposal_steps > 0);
                }
            }
        }
    }
}

#[test]
fn every_rejection_boundary_restores_all_recurrent_and_attention_state() {
    let model = loaded(64);
    let ordinary = baseline(&model, &[3, 8, 19, 77], 33, |_| false)
        .unwrap()
        .token_ids;
    for reject_at in [1, 2, 3, 8, 16, 31, 32, 33] {
        let (mut actual, output) = prefilled(&model);
        let (mut expected, mut expected_out) = prefilled(&model);
        let mut candidates = ordinary.clone();
        if reject_at < candidates.len() {
            candidates[reject_at] = (candidates[reject_at] + 1) % 261;
        }
        let verified = verify_block(&model, &mut actual, &output, &candidates, &|_| false).unwrap();
        assert_eq!(verified.accepted, reject_at);
        assert_eq!(verified.rejected, reject_at < candidates.len());
        assert_eq!(
            verified.replay_steps,
            if reject_at < candidates.len() {
                reject_at
            } else {
                0
            }
        );
        for &token in &ordinary[..reject_at] {
            model
                .step(&mut expected, token, true, &mut expected_out)
                .unwrap();
        }
        assert_state_equal(&actual, &expected);
        assert_eq!(verified.rows.last().unwrap().logits, expected_out.logits);
        // Continue after restoration to detect stale pending recurrent state.
        let mut actual_out = verified.rows.last().unwrap().clone();
        for _ in 0..5 {
            let token = runtime::greedy(&expected_out.logits).unwrap();
            model
                .step(&mut actual, token, true, &mut actual_out)
                .unwrap();
            model
                .step(&mut expected, token, true, &mut expected_out)
                .unwrap();
            assert_eq!(actual_out.logits, expected_out.logits);
        }
        assert_state_equal(&actual, &expected);
    }
}

#[test]
fn target_failure_mid_block_restores_the_original_prefix() {
    let model = loaded(32);
    let (mut state, output) = prefilled(&model);
    let (expected, _) = prefilled(&model);
    let seed = runtime::greedy(&output.logits).unwrap();
    assert!(verify_block(&model, &mut state, &output, &[seed, 5, 9999], &|_| false).is_err());
    assert_state_equal(&state, &expected);
    assert!(verify_block(&model, &mut state, &output, &[], &|_| false).is_err());
    assert!(verify_block(&model, &mut state, &output, &vec![seed; 34], &|_| false).is_err());
    assert_state_equal(&state, &expected);
}

#[test]
fn eos_and_context_budget_follow_ordinary_generation() {
    let model = loaded(16);
    let prompt = [3, 8, 19, 77];
    let sequence = baseline(&model, &prompt, 12, |_| false).unwrap().token_ids;
    for terminal in sequence.iter().copied() {
        let actual = generate(&model, &prompt, 12, 3, BUDGET, |t| t == terminal).unwrap();
        let expected = baseline(&model, &prompt, 12, |t| t == terminal).unwrap();
        assert_eq!(actual.token_ids, expected.token_ids);
        assert_eq!(actual.finish_reason, "stop");
        assert_eq!(actual.final_target_position, actual.final_draft_position);
    }
    assert!(generate(&model, &prompt, 13, 3, BUDGET, |_| false).is_err());
    assert!(generate(&model, &[], 1, 3, BUDGET, |_| false).is_err());
    assert!(generate(&model, &prompt, 0, 3, BUDGET, |_| false).is_err());
}

#[test]
fn draft_memory_and_output_windows_are_bounded_before_allocating_state() {
    let model = loaded(64);
    assert!(memory_plan(&model, 0, BUDGET).is_err());
    assert!(memory_plan(&model, 33, BUDGET).is_err());
    let plan = memory_plan(&model, 32, BUDGET).unwrap();
    assert_eq!(plan.maximum_target_snapshots, 1);
    assert!(memory_plan(&model, 32, plan.extra_reserved_bytes - 1).is_err());
    assert!(memory_plan(&model, 32, plan.extra_reserved_bytes).is_ok());
    assert!(generate(&model, &[3], 2, 3, 1, |_| false).is_err());
}
