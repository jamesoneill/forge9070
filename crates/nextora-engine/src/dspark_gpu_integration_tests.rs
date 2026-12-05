//! End-to-end learned-draft/target contracts on an explicit Vulkan target.
use super::*;
use crate::vulkan::{KvPlacement, KvPrecision};

const BUDGET: u64 = 64 * 1024 * 1024;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures")
        .join(name)
}

fn pair(target: &str, context: usize) -> (RuntimeModel, Draft) {
    assert_eq!(std::env::var("NEXTORA_VULKAN_TEST").as_deref(), Ok("1"));
    let model = RuntimeModel::load(
        &fixture(target),
        context,
        &BackendArgs {
            cpu: false,
            backend: Some(Backend::Vulkan),
            device: None,
            allow_software_vulkan: true,
            fast_math: false,
            direct_experts: None,
            gpu_expert_bank_layers: None,
            kv_precision: KvPrecision::F32,
            kv_placement: KvPlacement::Gpu,
            kv_ram_mib: None,
            vram_mib: 64,
            expert_ram_mib: Some(0),
            ram_margin_mib: 0,
            expert_warmup: false,
            state_slots: 1,
        },
    )
    .unwrap();
    let draft = Draft::from_gguf(
        Arc::new(Gguf::open(fixture("tiny-dspark.gguf")).unwrap()),
        context,
        BUDGET,
    )
    .unwrap();
    (model, draft)
}

#[test]
fn sampling_staging_covers_small_blocks_and_preserves_strict_budget() {
    let source = Arc::new(Gguf::open(fixture("tiny-dspark.gguf")).unwrap());
    let draft = Draft::from_gguf(source, 32, BUDGET).unwrap();
    for block in [1, 2, 32] {
        let mut config = draft.config.clone();
        config.block_size = block;
        config.vocab_size = 2_000_000;
        // No allocations: exercise the planner at a large vocabulary and the
        // smallest block, where per-row probability/sort work used to dominate.
        let plan = planned_memory(&config, 0, 32, u64::MAX).unwrap();
        let vocabulary = config.vocab_size as u64;
        let live_sampling_row = vocabulary
            * (2 * std::mem::size_of::<f32>()
                + std::mem::size_of::<f64>()
                + std::mem::size_of::<usize>()) as u64;
        assert!(plan.sampling_staging_reserve_bytes >= live_sampling_row);
        assert!(
            plan.scratch_and_vectors_reserve_bytes
                >= block as u64 * vocabulary * std::mem::size_of::<f64>() as u64
                    + live_sampling_row
        );
        assert!(planned_memory(&config, 0, 32, plan.total_draft_reserve_bytes - 1).is_err());
        assert!(planned_memory(&config, 0, 32, plan.total_draft_reserve_bytes).is_ok());
    }
}

#[test]
#[ignore = "requires explicit Vulkan learned draft/target execution"]
fn speculative_dspark_cpu_and_gpu_drafts_match_gpu_target_greedy_baseline() {
    let prompt = [65; 4];
    let (model, _) = pair("tiny-dspark-target.gguf", 32);
    let baseline = crate::speculative::baseline(&model, &prompt, 11).unwrap();
    assert_eq!(baseline.token_ids, vec![65; 11]);
    for gpu_draft in [false, true] {
        let mut draft = Draft::from_gguf(
            Arc::new(Gguf::open(fixture("tiny-dspark.gguf")).unwrap()),
            32,
            BUDGET,
        )
        .unwrap();
        if gpu_draft {
            draft
                .enable_vulkan(32, model.vulkan_device().unwrap())
                .unwrap();
        }
        for (maximum, threshold) in [(1, 0.0), (6, 0.0), (11, 0.0), (6, 1.0)] {
            let result = generate_configured(
                &model,
                &draft,
                &prompt,
                maximum,
                BUDGET,
                Options {
                    block_verification: true,
                    threshold,
                    ..Options::default()
                },
            )
            .unwrap();
            assert_eq!(result.token_ids, baseline.token_ids[..maximum]);
            assert_eq!(result.finish_reason, baseline.finish_reason);
            assert_eq!(
                result.draft_cache_initialized_tokens,
                prompt.len() + maximum - 1
            );
            assert_eq!(
                result.target_verification,
                "vulkan_recorded_token_block_with_taps"
            );
            if maximum > 1 {
                assert!(result.statistics.verification_blocks > 0);
                if threshold == 1.0 {
                    assert_eq!(result.statistics.proposed_tokens, 0);
                    assert!(result.statistics.confidence_pruned_tokens > 0);
                }
            }
        }
        assert_eq!(draft.gpu.is_some(), gpu_draft);
    }
}

#[test]
#[ignore = "requires explicit Vulkan 32-input DSpark verification"]
fn speculative_dspark_gpu_target_full32_acceptance_and_rejection_keep_exact_prefix() {
    let (model, mut draft) = pair("tiny-dspark-target.gguf", 64);
    // This is an untrained boundary fixture. The selector below controls its
    // proposals; changing B tests scheduling, not a pretrained block-size claim.
    draft.config.block_size = 32;
    draft.config.validate().unwrap();
    let prompt = [65; 4];
    let baseline = crate::speculative::baseline(&model, &prompt, 34).unwrap();
    for rejection in [None, Some(0), Some(31)] {
        let mut first = true;
        let result = generate_with_selector(
            &model,
            &draft,
            &prompt,
            34,
            BUDGET,
            Options {
                block_verification: true,
                ..Options::default()
            },
            |draft, _, _, limit, _, _| {
                let mut tokens = vec![65; limit];
                if first {
                    assert_eq!(
                        limit, 32,
                        "the first verification must exercise all32 inputs"
                    );
                    if let Some(index) = rejection {
                        tokens[index] = 66;
                    }
                    first = false;
                }
                Ok((
                    Proposal {
                        tokens,
                        confidence_logits: vec![4.0; draft.config.block_size],
                        ..Proposal::default()
                    },
                    Vec::new(),
                ))
            },
        )
        .unwrap();
        assert_eq!(result.token_ids, baseline.token_ids);
        assert_eq!(result.finish_reason, baseline.finish_reason);
        assert_eq!(result.draft_cache_initialized_tokens, prompt.len() + 33);
        if rejection.is_some() {
            assert_eq!(result.statistics.rejection_events, 1);
        } else {
            assert_eq!(result.statistics.rejection_events, 0);
            assert!(result.statistics.accepted_tokens >= 32);
            assert!(result.statistics.position_limit_fallbacks > 0);
        }
        if rejection == Some(0) {
            assert!(result.statistics.rolled_back_target_tokens > 0);
        }
    }
}

#[test]
#[ignore = "requires explicit Vulkan sampled learned draft/target execution"]
fn speculative_dspark_gpu_sampling_is_repeatable_and_serial_matches_block() {
    let (model, mut draft) = pair("tiny-dspark-sampling-target.gguf", 32);
    draft
        .enable_vulkan(32, model.vulkan_device().unwrap())
        .unwrap();
    let options = Options {
        sampling: Sampling {
            temperature: 1.3,
            top_p: 0.92,
            top_k: 19,
        },
        seed: 12345,
        ..Options::default()
    };
    let serial = generate_configured(&model, &draft, &[65; 4], 12, BUDGET, options).unwrap();
    let block = generate_configured(
        &model,
        &draft,
        &[65; 4],
        12,
        BUDGET,
        Options {
            block_verification: true,
            ..options
        },
    )
    .unwrap();
    let repeated = generate_configured(
        &model,
        &draft,
        &[65; 4],
        12,
        BUDGET,
        Options {
            block_verification: true,
            ..options
        },
    )
    .unwrap();
    assert_eq!(serial.token_ids, block.token_ids);
    assert_eq!(serial.token_ids, repeated.token_ids);
    assert_eq!(serial.finish_reason, block.finish_reason);
    assert_eq!(
        serial.draft_cache_initialized_tokens,
        block.draft_cache_initialized_tokens
    );
    assert!(
        serial
            .token_ids
            .windows(2)
            .any(|tokens| tokens[0] != tokens[1]),
        "broad target must exercise a nontrivial sampled trajectory"
    );
}
