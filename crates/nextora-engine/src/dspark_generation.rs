//! DSpark acceptance and target/draft prefix synchronization.
//! A block verifies [anchor, proposal[0], ..., proposal[N-2]], so even a
//! trained N=32 block stays within the 32-input verifier bound. Its final
//! accepted proposal becomes the next known anchor; a rejection carries the
//! residual correction instead. Neither is resampled or emitted twice.
#[cfg(test)]
#[path = "dspark_gpu_integration_tests.rs"]
mod gpu_integration_tests;
use super::*;
use crate::{
    dspark_policy::{ConfidencePolicy, Controller},
    speculative_sampling::{self, Decision, Rng, Sampling},
};

#[derive(Clone, Copy)]
pub(super) struct Options {
    pub sampling: Sampling,
    pub seed: u64,
    pub policy: ConfidencePolicy,
    pub threshold: f32,
    pub block_verification: bool,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            sampling: Sampling::default(),
            seed: 0,
            policy: ConfidencePolicy::Fixed,
            threshold: 0.0,
            block_verification: false,
        }
    }
}

pub(super) fn generate_configured(
    model: &RuntimeModel,
    draft: &Draft,
    prompt: &[u32],
    maximum: usize,
    budget: u64,
    options: Options,
) -> Result<Generation> {
    generate_with_selector(
        model,
        draft,
        prompt,
        maximum,
        budget,
        options,
        |draft, state, anchor, limit, sampling, rng| {
            let mut distributions = Vec::new();
            let proposal = draft.propose_with_selector(
                state,
                anchor,
                limit,
                0.0,
                false,
                &mut |logits: &[f32]| {
                    if sampling.is_greedy() {
                        return runtime::greedy(logits);
                    }
                    let distribution = sampling.distribution(logits)?;
                    let token = rng.draw(&distribution)?;
                    distributions.push(distribution);
                    Ok(token)
                },
            )?;
            Ok((proposal, distributions))
        },
    )
}

fn generate_with_selector(
    model: &RuntimeModel,
    draft: &Draft,
    prompt: &[u32],
    maximum: usize,
    budget: u64,
    options: Options,
    mut propose: impl FnMut(
        &Draft,
        &mut State,
        u32,
        usize,
        Sampling,
        &mut Rng,
    ) -> Result<(Proposal, Vec<Vec<f64>>)>,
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
    options.sampling.validate()?;
    ensure!(
        draft.config.enable_confidence_head
            || (options.policy == ConfidencePolicy::Fixed && options.threshold == 0.0),
        "confidence threshold/adaptive policy requires a checkpoint confidence head"
    );
    ensure!(
        options.policy != ConfidencePolicy::Adaptive || options.block_verification,
        "adaptive confidence requires block verification for a measured block-cost curve"
    );
    draft.validate_target(model, model.context())?;
    model.target_tap_verification_mode()?;
    let mut controller =
        Controller::new(options.policy, draft.config.block_size, options.threshold)?;
    let mut proposal_rng = Rng::new(options.seed ^ 0xd1b54a32d192ed03);
    let mut target_rng = Rng::new(options.seed ^ 0x94d049bb133111eb);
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
        let begin = Instant::now();
        draft.append_target(&mut state, &taps)?;
        statistics.cache_append_seconds += begin.elapsed().as_secs_f64();
    }
    let prefill_seconds = prefill.elapsed().as_secs_f64();
    let decode = Instant::now();
    let mut ids = Vec::new();
    let mut finish = "length";
    let mut pending = None;
    let mut rows = Vec::<crate::model::TappedStep>::new();
    while ids.len() < maximum {
        let anchor = match pending.take() {
            Some(token) => token,
            None if options.sampling.is_greedy() => runtime::greedy(&output.logits)?,
            None => target_rng.draw(&options.sampling.distribution(&output.logits)?)?,
        };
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
        let before = target.position();
        let limit = (maximum - ids.len()).min(draft.config.block_size);
        let can_draft = state
            .position
            .checked_add(draft.config.block_size)
            .is_some_and(|n| n <= draft.config.max_position_embeddings);
        let (proposal, distributions, draft_time) = if can_draft {
            let begin = Instant::now();
            let (proposal, distributions) = propose(
                draft,
                &mut state,
                anchor,
                limit,
                options.sampling,
                &mut proposal_rng,
            )?;
            let duration = begin.elapsed().as_secs_f64();
            ensure!(
                proposal.tokens.len() == limit
                    && proposal
                        .tokens
                        .iter()
                        .all(|&t| (t as usize) < model.vocab_size()),
                "draft selector must return the requested bounded prefix"
            );
            ensure!(
                options.sampling.is_greedy()
                    || (distributions.len() >= limit
                        && distributions.iter().all(|p| p.len() == model.vocab_size())),
                "missing proposal sampling distributions"
            );
            statistics.draft_blocks += 1;
            statistics.draft_seconds += duration;
            (proposal, distributions, Some(duration))
        } else {
            statistics.position_limit_fallbacks += 1;
            (Proposal::default(), Vec::new(), None)
        };
        let selected = if can_draft {
            controller.select(&proposal.confidence_logits, limit)?
        } else {
            0
        };
        statistics.proposed_tokens += selected;
        if can_draft {
            statistics.confidence_pruned_tokens += limit - selected;
        }
        let candidates = &proposal.tokens[..selected];
        rows.clear();
        let mut verification_seconds = 0.0;
        let mut executed = 0usize;
        if options.block_verification {
            let mut inputs = Vec::with_capacity(selected.max(1));
            inputs.push(anchor);
            if selected > 1 {
                inputs.extend_from_slice(&candidates[..selected - 1]);
            }
            let begin = Instant::now();
            model.verify_tokens_with_taps(
                &mut target,
                &inputs,
                &draft.config.target_layer_ids,
                &mut rows,
            )?;
            verification_seconds += begin.elapsed().as_secs_f64();
            executed = inputs.len();
            statistics.verification_blocks += 1;
            ensure!(
                rows.len() == executed,
                "target returned an incomplete verification block"
            );
        }
        let mut kept = 0usize;
        for index in 0..selected.max(1) {
            if !options.block_verification {
                let token = if index == 0 {
                    anchor
                } else {
                    candidates[index - 1]
                };
                let mut row = crate::model::TappedStep::default();
                let begin = Instant::now();
                model.step_with_taps(
                    &mut target,
                    token,
                    &draft.config.target_layer_ids,
                    true,
                    true,
                    &mut row.output,
                    &mut row.taps,
                )?;
                verification_seconds += begin.elapsed().as_secs_f64();
                executed += 1;
                rows.push(row);
            }
            kept = index + 1;
            if selected == 0 {
                break;
            }
            let candidate = candidates[index];
            let decision = if options.sampling.is_greedy() {
                let actual = runtime::greedy(&rows[index].output.logits)?;
                if actual == candidate {
                    Decision::Accept
                } else {
                    Decision::Correct(actual)
                }
            } else {
                let target_distribution =
                    options.sampling.distribution(&rows[index].output.logits)?;
                speculative_sampling::accept_or_correct(
                    &target_distribution,
                    &distributions[index],
                    candidate,
                    &mut target_rng,
                )?
            };
            if let Some(&confidence) = proposal.confidence_logits.get(index) {
                controller.observe_acceptance(confidence, decision == Decision::Accept)?;
            }
            match decision {
                Decision::Correct(token) => {
                    statistics.rejection_events += 1;
                    pending = Some(token);
                    break;
                }
                Decision::Accept => {
                    statistics.accepted_tokens += 1;
                    if model.tokenizer.is_eos(candidate) {
                        finish = "stop";
                        break;
                    }
                    if index + 1 == selected {
                        pending = Some(candidate);
                    } else {
                        ids.push(candidate);
                    }
                }
            }
        }
        statistics.target_steps += executed;
        statistics.verification_seconds += verification_seconds;
        if target.position() != before + kept {
            ensure!(
                options.block_verification && target.position() > before + kept,
                "target verification changed the initialized prefix unexpectedly"
            );
            model.rewind_speculative(&mut target, before + kept)?;
            statistics.rolled_back_target_tokens += executed - kept;
        }
        let append = Instant::now();
        for row in &rows[..kept] {
            draft.append_target(&mut state, &row.taps)?;
        }
        statistics.cache_append_seconds += append.elapsed().as_secs_f64();
        ensure!(
            state.position == target.position(),
            "committed draft and target prefixes diverged"
        );
        output = std::mem::take(&mut rows[kept - 1].output);
        controller.observe_cost(executed, verification_seconds, draft_time)?;
        if finish == "stop" {
            break;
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
        confidence_policy: controller.report(),
        target_verification: if options.block_verification {
            model.target_tap_verification_mode()?
        } else {
            "serial_target_with_taps_no_rejected_token_execution"
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vulkan::{KvPlacement, KvPrecision};
    const BUDGET: u64 = 64 * 1024 * 1024;
    fn fixture(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures")
            .join(name)
    }
    fn pair() -> (RuntimeModel, Draft) {
        named_pair("tiny-dspark-target.gguf", 32)
    }
    fn named_pair(name: &str, context: usize) -> (RuntimeModel, Draft) {
        let model = RuntimeModel::load(
            &fixture(name),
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
    fn serial_and_block_greedy_preserve_partial_full_rejected_and_pruned_prefixes() {
        let (model, draft) = pair();
        let prompt = [65, 65, 65, 65];
        for maximum in [1, 2, 4, 5, 6, 11, 17] {
            let baseline = crate::speculative::baseline(&model, &prompt, maximum).unwrap();
            for block_verification in [false, true] {
                for threshold in [0.0, 1.0] {
                    let result = generate_configured(
                        &model,
                        &draft,
                        &prompt,
                        maximum,
                        BUDGET,
                        Options {
                            block_verification,
                            threshold,
                            ..Options::default()
                        },
                    )
                    .unwrap();
                    assert_eq!(result.token_ids, baseline.token_ids);
                    assert_eq!(result.finish_reason, baseline.finish_reason);
                    assert_eq!(
                        result.draft_cache_initialized_tokens,
                        prompt.len() + maximum - 1
                    );
                    if maximum > 1 && threshold == 1.0 {
                        assert_eq!(result.statistics.proposed_tokens, 0);
                        assert!(result.statistics.confidence_pruned_tokens > 0);
                    }
                }
            }
        }
        for rejected_at in 0..draft.config.block_size {
            let result = generate_with_selector(
                &model,
                &draft,
                &prompt,
                11,
                BUDGET,
                Options {
                    block_verification: true,
                    ..Options::default()
                },
                |draft, _, _, limit, _, _| {
                    let mut tokens = vec![65; limit];
                    if rejected_at < limit {
                        tokens[rejected_at] = 66;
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
            assert_eq!(result.token_ids, vec![65; 11]);
            assert!(result.statistics.rejection_events > 0);
            assert_eq!(result.draft_cache_initialized_tokens, 14);
        }
    }
    #[test]
    fn full_accepted_final_candidate_is_carried_once() {
        let (model, draft) = pair();
        let prompt = [65; 4];
        for block_verification in [false, true] {
            let result = generate_with_selector(
                &model,
                &draft,
                &prompt,
                11,
                BUDGET,
                Options {
                    block_verification,
                    ..Options::default()
                },
                |draft, _, _, limit, _, _| {
                    Ok((
                        Proposal {
                            tokens: vec![65; limit],
                            confidence_logits: vec![4.0; draft.config.block_size],
                            ..Proposal::default()
                        },
                        Vec::new(),
                    ))
                },
            )
            .unwrap();
            assert_eq!(result.token_ids, vec![65; 11]);
            assert_eq!(result.statistics.target_steps, 10);
            assert_eq!(result.draft_cache_initialized_tokens, 14);
        }
    }
    #[test]
    fn stochastic_fixed_policy_is_repeatable_and_serial_matches_block_token_for_token() {
        let (model, draft) = named_pair("tiny-dspark-sampling-target.gguf", 32);
        let sampling = Sampling {
            temperature: 1.3,
            top_p: 0.92,
            top_k: 19,
        };
        for seed in [0, 1, 12345] {
            let options = Options {
                sampling,
                seed,
                ..Options::default()
            };
            let serial =
                generate_configured(&model, &draft, &[65; 4], 16, BUDGET, options).unwrap();
            let block = generate_configured(
                &model,
                &draft,
                &[65; 4],
                16,
                BUDGET,
                Options {
                    block_verification: true,
                    ..options
                },
            )
            .unwrap();
            let repeated =
                generate_configured(&model, &draft, &[65; 4], 16, BUDGET, options).unwrap();
            assert_eq!(serial.token_ids, block.token_ids);
            assert_eq!(serial.token_ids, repeated.token_ids);
            assert_eq!(serial.finish_reason, block.finish_reason);
            assert_eq!(
                serial.draft_cache_initialized_tokens,
                block.draft_cache_initialized_tokens
            );
            assert!(serial.statistics.rejection_events > 0);
            assert!(
                serial
                    .token_ids
                    .iter()
                    .any(|&token| token != serial.token_ids[0])
            );
        }
    }
    #[test]
    fn sampled_eos_acceptance_and_residual_correction_are_never_emitted_or_resampled() {
        let (model, draft) = named_pair("tiny-dspark-sampling-target.gguf", 32);
        let prompt = [65; 4];
        let sampling = Sampling {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
        };
        let eos = model.tokenizer.eos_ids()[0];
        let mut prefix = model.new_sequence().unwrap();
        let first = model.prefill(&mut prefix, &prompt).unwrap();
        let first_distribution = sampling.distribution(&first.logits).unwrap();
        let mut found = false;
        for seed in 0..4096 {
            let mut target_rng = Rng::new(seed ^ 0x94d049bb133111eb);
            let anchor = target_rng.draw(&first_distribution).unwrap();
            if model.tokenizer.is_eos(anchor) {
                continue;
            }
            let mut sequence = model.new_sequence().unwrap();
            model.prefill(&mut sequence, &prompt).unwrap();
            let mut next = Step::default();
            model.step_into(&mut sequence, anchor, &mut next).unwrap();
            let p = sampling.distribution(&next.logits).unwrap();
            let mut q = p.clone();
            q[eos as usize] = 0.0;
            let remaining: f64 = q.iter().sum();
            for value in &mut q {
                *value /= remaining;
            }
            let mut proposal_rng = Rng::new(seed ^ 0xd1b54a32d192ed03);
            let candidate = proposal_rng.draw(&q).unwrap();
            let expected =
                speculative_sampling::accept_or_correct(&p, &q, candidate, &mut target_rng)
                    .unwrap();
            if expected != Decision::Correct(eos) {
                continue;
            }
            for block_verification in [false, true] {
                for accept_eos in [false, true] {
                    let result = generate_with_selector(
                        &model,
                        &draft,
                        &prompt,
                        5,
                        BUDGET,
                        Options {
                            sampling,
                            seed,
                            block_verification,
                            ..Options::default()
                        },
                        |draft, _, _, limit, _, _| {
                            Ok((
                                Proposal {
                                    tokens: vec![if accept_eos { eos } else { candidate }; limit],
                                    confidence_logits: vec![4.0; draft.config.block_size],
                                    ..Proposal::default()
                                },
                                vec![if accept_eos { p.clone() } else { q.clone() }; limit],
                            ))
                        },
                    )
                    .unwrap();
                    assert_eq!(result.token_ids, vec![anchor]);
                    assert_eq!(result.finish_reason, "stop");
                    assert_eq!(result.draft_cache_initialized_tokens, prompt.len() + 1);
                    assert_eq!(result.statistics.rejection_events, usize::from(!accept_eos));
                    assert_eq!(
                        result.statistics.rolled_back_target_tokens,
                        if block_verification { 3 } else { 0 }
                    );
                }
            }
            found = true;
            break;
        }
        assert!(
            found,
            "deterministic seed set must exercise a residual EOS correction"
        );
    }
    #[test]
    fn maximum_trained_block_uses_32_target_inputs_and_carries_the_final_token() {
        let (model, mut draft) = named_pair("tiny-dspark-target.gguf", 64);
        draft.config.block_size = 32;
        let result = generate_with_selector(
            &model,
            &draft,
            &[65; 4],
            34,
            BUDGET,
            Options {
                block_verification: true,
                ..Options::default()
            },
            |draft, _, _, limit, _, _| {
                Ok((
                    Proposal {
                        tokens: vec![65; limit],
                        confidence_logits: vec![4.0; draft.config.block_size],
                        ..Proposal::default()
                    },
                    Vec::new(),
                ))
            },
        )
        .unwrap();
        assert_eq!(result.token_ids, vec![65; 34]);
        assert_eq!(result.statistics.verification_blocks, 2);
        assert_eq!(result.statistics.target_steps, 33);
        assert_eq!(result.draft_cache_initialized_tokens, 37);
    }
    #[test]
    fn adaptive_policy_records_only_observed_acceptance_and_actual_block_costs() {
        let (model, draft) = pair();
        let result = generate_configured(
            &model,
            &draft,
            &[65; 4],
            17,
            BUDGET,
            Options {
                policy: ConfidencePolicy::Adaptive,
                block_verification: true,
                ..Options::default()
            },
        )
        .unwrap();
        assert_eq!(result.token_ids, vec![65; 17]);
        let observed = result.confidence_policy["calibration"]["observations"]
            .as_u64()
            .unwrap() as usize;
        assert_eq!(
            observed,
            result.statistics.accepted_tokens + result.statistics.rejection_events
        );
        assert!(
            result.confidence_policy["measured_lengths"]
                .as_array()
                .unwrap()
                .len()
                > 1
        );
        assert!(
            generate_configured(
                &model,
                &draft,
                &[65; 4],
                2,
                BUDGET,
                Options {
                    policy: ConfidencePolicy::Adaptive,
                    ..Options::default()
                }
            )
            .is_err()
        );
    }
}
