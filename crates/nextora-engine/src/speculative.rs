//! Experimental exact-greedy prompt lookup with full target verification.
//! Learned DSpark has its own loader and command in \`dspark\`; this module
//! does not attribute prompt lookup or recorded Vulkan token graphs to DSpark.
use crate::runtime::{self, BackendArgs, RuntimeModel};
use anyhow::{Context, Result, ensure};
use clap::Args;
use serde::Serialize;
use serde_json::{Value, json};
use std::{io::Read, path::PathBuf, time::Instant};

pub(crate) const MAX_DRAFT_TOKENS: usize = 32;
pub(crate) const SERVE_ROW_LIMIT: usize = 4 * 1024 * 1024;
const MAX_VERIFICATION_BYTES: usize = 128 * 1024 * 1024;
pub(crate) fn check_block_size(
    tokens: usize,
    vocabulary: usize,
    embedding: usize,
) -> Result<usize> {
    ensure!(
        (1..=MAX_DRAFT_TOKENS).contains(&tokens),
        "verification block must contain 1..=32 tokens"
    );
    let bytes = vocabulary
        .checked_add(embedding)
        .and_then(|n| n.checked_mul(tokens))
        .and_then(|n| n.checked_mul(4))
        .and_then(|n| n.checked_add(4))
        .context("verification output size overflow")?;
    ensure!(
        bytes <= MAX_VERIFICATION_BYTES,
        "verification output exceeds the 128 MiB bound"
    );
    Ok(bytes)
}
#[derive(Args)]
pub struct SpeculativeArgs {
    #[arg(long)]
    pub model: PathBuf,
    #[command(flatten)]
    pub backend: BackendArgs,
    #[arg(long, default_value_t = 4096)]
    pub ctx: usize,
    /// Raw prompt; '-' reads bounded UTF-8 from stdin.
    #[arg(long)]
    pub prompt: String,
    #[arg(long, default_value_t = 128)]
    pub max_tokens: usize,
    #[arg(long, default_value_t = 8)]
    pub draft_tokens: usize,
    #[arg(long, default_value_t = 2)]
    pub ngram_min: usize,
    #[arg(long, default_value_t = 8)]
    pub ngram_max: usize,
    #[arg(long, default_value_t = 32768)]
    pub lookup_tokens: usize,
    #[arg(long)]
    pub fixed_draft_window: bool,
    /// Run a fresh ordinary greedy sequence and compare every emitted token.
    #[arg(long)]
    pub verify_baseline: bool,
}
#[derive(Default, Serialize)]
pub(crate) struct Counters {
    proposal_attempts: usize,
    verification_blocks: usize,
    proposed_tokens: usize,
    accepted_draft_tokens: usize,
    discarded_draft_tokens: usize,
    rejection_events: usize,
    fallback_tokens: usize,
    bonus_tokens: usize,
    target_verification_steps: usize,
    target_single_steps: usize,
}
#[derive(Serialize)]
pub(crate) struct Generated {
    pub token_ids: Vec<u32>,
    pub finish_reason: &'static str,
    pub prefill_seconds: f64,
    pub decode_seconds: f64,
    final_window: usize,
    counters: Counters,
}
struct Window {
    current: usize,
    maximum: usize,
    adaptive: bool,
    streak: usize,
}
impl Window {
    fn new(maximum: usize, fixed: bool) -> Self {
        Self {
            current: maximum,
            maximum,
            adaptive: !fixed,
            streak: 0,
        }
    }
    fn observe(&mut self, proposed: usize, accepted: usize, rejected: bool) {
        if !self.adaptive {
            return;
        }
        if rejected {
            self.current = self.current.min(accepted.saturating_add(1)).max(1);
            self.streak = 0;
        } else if proposed == self.current {
            self.streak += 1;
            if self.streak >= 2 {
                self.current = (self.current + 1).min(self.maximum);
                self.streak = 0;
            }
        }
    }
}
pub(crate) fn lookup(
    history: &[u32],
    limit: usize,
    minimum: usize,
    maximum: usize,
    lookback: usize,
) -> Vec<u32> {
    if limit == 0 || history.len() <= minimum {
        return Vec::new();
    }
    let begin = history.len().saturating_sub(lookback);
    for width in (minimum..=maximum.min(history.len() - 1).min(lookback)).rev() {
        let suffix = &history[history.len() - width..];
        for start in (begin..history.len() - width).rev() {
            if &history[start..start + width] == suffix {
                let first = start + width;
                return history[first..first + limit.min(history.len() - first)].to_vec();
            }
        }
    }
    Vec::new()
}
fn validate_request(
    model: &RuntimeModel,
    prompt: &[u32],
    maximum: usize,
    draft: usize,
) -> Result<()> {
    model.speculative_verification_mode()?;
    ensure!(
        !prompt.is_empty() && maximum > 0,
        "prompt and output limit must be nonempty"
    );
    ensure!(
        prompt
            .len()
            .checked_add(maximum)
            .is_some_and(|n| n <= model.context()),
        "prompt plus output exceeds the context budget"
    );
    check_block_size(draft, model.vocab_size(), model.config().embedding_length)?;
    Ok(())
}
fn decode_with(
    model: &RuntimeModel,
    prompt: &[u32],
    maximum: usize,
    draft_limit: usize,
    fixed: bool,
    mut propose: impl FnMut(&[u32], usize) -> Vec<u32>,
    stop: impl Fn(u32) -> bool,
) -> Result<Generated> {
    validate_request(model, prompt, maximum, draft_limit)?;
    let mut sequence = model.new_sequence()?;
    let prefill = Instant::now();
    let mut output = model.prefill(&mut sequence, prompt)?;
    let prefill_seconds = prefill.elapsed().as_secs_f64();
    let begin = Instant::now();
    let mut history = prompt.to_vec();
    let mut ids = Vec::new();
    let mut counters = Counters::default();
    let mut window = Window::new(draft_limit, fixed);
    let mut rows = Vec::new();
    let mut finish = "length";
    'generation: while ids.len() < maximum {
        counters.proposal_attempts += 1;
        let limit = window.current.min(maximum - ids.len());
        let candidates = propose(&history, limit);
        ensure!(
            candidates.len() <= limit,
            "proposer exceeded the bounded draft window"
        );
        if candidates.is_empty() {
            let token = runtime::greedy(&output.logits)?;
            if stop(token) {
                finish = "stop";
                break;
            }
            ids.push(token);
            history.push(token);
            counters.fallback_tokens += 1;
            if ids.len() < maximum {
                model.step_into(&mut sequence, token, &mut output)?;
                counters.target_single_steps += 1;
            }
            continue;
        }
        let before = sequence.position();
        model.verify_tokens(&mut sequence, &candidates, &mut rows)?;
        counters.verification_blocks += 1;
        counters.proposed_tokens += candidates.len();
        counters.target_verification_steps += candidates.len();
        for (index, &candidate) in candidates.iter().enumerate() {
            let logits = if index == 0 {
                &output.logits
            } else {
                &rows[index - 1].logits
            };
            let target = runtime::greedy(logits)?;
            if candidate != target {
                counters.discarded_draft_tokens += candidates.len() - index;
                counters.rejection_events += 1;
                window.observe(candidates.len(), index, true);
                model.rewind_speculative(&mut sequence, before + index)?;
                if stop(target) {
                    finish = "stop";
                    break 'generation;
                }
                ids.push(target);
                history.push(target);
                counters.fallback_tokens += 1;
                if ids.len() < maximum {
                    model.step_into(&mut sequence, target, &mut output)?;
                    counters.target_single_steps += 1;
                }
                continue 'generation;
            }
            counters.accepted_draft_tokens += 1;
            if stop(candidate) {
                counters.discarded_draft_tokens += candidates.len() - index - 1;
                model.rewind_speculative(&mut sequence, before + index)?;
                finish = "stop";
                break 'generation;
            }
            ids.push(candidate);
            history.push(candidate);
        }
        window.observe(candidates.len(), candidates.len(), false);
        if ids.len() == maximum {
            break;
        }
        output.clone_from(rows.last().context("missing verified block output")?);
        let bonus = runtime::greedy(&output.logits)?;
        if stop(bonus) {
            finish = "stop";
            break;
        }
        ids.push(bonus);
        history.push(bonus);
        counters.bonus_tokens += 1;
        if ids.len() < maximum {
            model.step_into(&mut sequence, bonus, &mut output)?;
            counters.target_single_steps += 1;
        }
    }
    Ok(Generated {
        token_ids: ids,
        finish_reason: finish,
        prefill_seconds,
        decode_seconds: begin.elapsed().as_secs_f64(),
        final_window: window.current,
        counters,
    })
}
pub(crate) fn baseline(model: &RuntimeModel, prompt: &[u32], maximum: usize) -> Result<Generated> {
    decode_with(
        model,
        prompt,
        maximum,
        1,
        true,
        |_, _| Vec::new(),
        |t| model.tokenizer.is_eos(t),
    )
}
pub(crate) fn read_prompt(prompt: &str) -> Result<String> {
    if prompt != "-" {
        return Ok(prompt.to_owned());
    }
    let mut bytes = Vec::new();
    std::io::stdin()
        .take(64 * 1024 * 1024 + 1)
        .read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() <= 64 * 1024 * 1024,
        "stdin prompt exceeds 64 MiB"
    );
    Ok(String::from_utf8(bytes)?)
}
pub fn run(args: SpeculativeArgs) -> Result<Value> {
    ensure!(
        cfg!(feature = "experimental-speculative"),
        "speculate requires --features experimental-speculative"
    );
    ensure!(
        (1..=MAX_DRAFT_TOKENS).contains(&args.draft_tokens),
        "draft tokens must be 1..=32"
    );
    ensure!(
        args.ngram_min >= 1 && args.ngram_min <= args.ngram_max && args.ngram_max <= 16,
        "ngram sizes must satisfy 1 <= minimum <= maximum <= 16"
    );
    ensure!(
        (args.ngram_max..=65536).contains(&args.lookup_tokens),
        "lookup history must cover the ngram and be <=65536 tokens"
    );
    let prompt_text = read_prompt(&args.prompt)?;
    let start = Instant::now();
    let model = RuntimeModel::load(&args.model, args.ctx, &args.backend)?;
    let load_seconds = start.elapsed().as_secs_f64();
    let tokenize = Instant::now();
    let prompt = model.tokenizer.encode(&prompt_text)?;
    let tokenize_seconds = tokenize.elapsed().as_secs_f64();
    let result = decode_with(
        &model,
        &prompt,
        args.max_tokens,
        args.draft_tokens,
        args.fixed_draft_window,
        |history, limit| {
            lookup(
                history,
                limit,
                args.ngram_min,
                args.ngram_max,
                args.lookup_tokens,
            )
        },
        |token| model.tokenizer.is_eos(token),
    )?;
    let runtime_report = model.report();
    let ordinary = if args.verify_baseline {
        Some(baseline(&model, &prompt, args.max_tokens)?)
    } else {
        None
    };
    let baseline_report=ordinary.as_ref().map(|b|json!({
        "greedy_tokens_equal":b.token_ids==result.token_ids && b.finish_reason==result.finish_reason,
        "token_ids":b.token_ids,"finish_reason":b.finish_reason,"prefill_seconds":b.prefill_seconds,
        "decode_seconds":b.decode_seconds,
        "decode_time_ratio_baseline_over_speculative":if result.decode_seconds>0.0 {Some(b.decode_seconds/result.decode_seconds)} else {None},
        "measurement":"single follow-up sequence; warm caches, exploratory timing, not a controlled speedup"
    }));
    Ok(
        json!({"engine":crate::ENGINE_ID,"version":crate::ENGINE_VERSION,"experimental":true,
        "method":"prompt_lookup_greedy","dspark_checkpoint_support":false,
        "verification":model.speculative_verification_mode()?,"acceptance":"exact target argmax; lowest token ID wins ties",
        "sampling":"greedy_only","adaptive_window":!args.fixed_draft_window,"maximum_draft_tokens":args.draft_tokens,
        "ngram_min":args.ngram_min,"ngram_max":args.ngram_max,"lookup_tokens":args.lookup_tokens,
        "model":args.model,"runtime":runtime_report,"prompt_tokens":prompt.len(),"generated_tokens":result.token_ids.len(),
        "text":model.tokenizer.decode(&result.token_ids)?,"generation":result,"baseline":baseline_report,
        "load_seconds":load_seconds,"tokenize_seconds":tokenize_seconds,"gpu_performance_verified":false,
        "extra_memory":{"maximum_host_output_bytes":check_block_size(args.draft_tokens,model.vocab_size(),model.config().embedding_length)?,
            "vulkan_readback":"lazy bounded buffer under the existing device allocation ceiling"},
        "scope":"Dedicated CLI experiment. No stochastic sampling, recurrent rollback or HTTP integration. Learned DSpark uses dspark-generate."}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Step;
    use crate::runtime::Backend;
    use crate::vulkan::{KvPlacement, KvPrecision};
    pub(crate) fn args() -> BackendArgs {
        BackendArgs {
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
        }
    }
    fn target(name: &str, ctx: usize) -> RuntimeModel {
        RuntimeModel::load(
            &PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures")
                .join(name),
            ctx,
            &args(),
        )
        .unwrap()
    }
    #[test]
    fn lookup_uses_longest_most_recent_observed_continuation() {
        assert_eq!(lookup(&[1, 2, 3, 4, 1, 2], 8, 1, 3, 30), vec![3, 4, 1, 2]);
        assert_eq!(lookup(&[1, 2, 7, 1, 2, 9, 1, 2], 2, 1, 3, 30), vec![9, 1]);
        assert!(lookup(&[1, 2, 3], 5, 1, 3, 3).is_empty());
        assert!(lookup(&[1, 2, 3, 1, 2], 0, 1, 3, 30).is_empty());
        assert!(lookup(&[1, 2, 3, 1, 2], 2, 2, 3, 2).is_empty());
    }
    #[test]
    fn window_is_bounded_and_short_matches_do_not_grow_it() {
        let mut w = Window::new(8, false);
        w.observe(8, 2, true);
        assert_eq!(w.current, 3);
        for _ in 0..5 {
            w.observe(2, 2, false);
        }
        assert_eq!(w.current, 3);
        w.observe(3, 3, false);
        w.observe(3, 3, false);
        assert_eq!(w.current, 4);
        w.observe(4, 0, true);
        assert_eq!(w.current, 1);
        for _ in 0..40 {
            w.observe(w.current, w.current, false);
        }
        assert_eq!(w.current, 8);
        let mut fixed = Window::new(8, true);
        fixed.observe(8, 0, true);
        assert_eq!(fixed.current, 8);
    }
    #[test]
    fn output_bound_checks_overflow_and_block_limits() {
        assert!(check_block_size(0, 261, 32).is_err());
        assert!(check_block_size(33, 261, 32).is_err());
        assert!(check_block_size(2, usize::MAX, 32).is_err());
        assert!(check_block_size(32, 2_000_000, 32).is_err());
        assert_eq!(check_block_size(4, 261, 32).unwrap(), 4692);
    }
    #[test]
    fn verification_rewinds_valid_prefix_and_rejects_foreign_or_invalid_state() {
        for name in ["tiny-qwen3.gguf", "tiny-qwen3moe.gguf"] {
            let model = target(name, 32);
            let other = target(name, 32);
            let mut foreign = other.new_sequence().unwrap();
            assert!(
                model
                    .verify_tokens(&mut foreign, &[1], &mut Vec::new())
                    .is_err()
            );
            assert!(model.rewind_speculative(&mut foreign, 0).is_err());
            let mut state = model.new_sequence().unwrap();
            let prompt = [2, 19, 77];
            model.prefill(&mut state, &prompt).unwrap();
            assert!(
                model
                    .verify_tokens(&mut state, &[1, u32::MAX], &mut Vec::new())
                    .is_err()
            );
            assert_eq!(state.position(), 3);
            let mut rows = Vec::new();
            model
                .verify_tokens(&mut state, &[8, 9, 10], &mut rows)
                .unwrap();
            assert_eq!(rows.len(), 3);
            assert_eq!(state.position(), 6);
            assert!(model.rewind_speculative(&mut state, 7).is_err());
            model.rewind_speculative(&mut state, 4).unwrap();
            let mut actual = Step::default();
            model.step_into(&mut state, 21, &mut actual).unwrap();
            let mut fresh = model.new_sequence().unwrap();
            let expected = model.prefill(&mut fresh, &[2, 19, 77, 8, 21]).unwrap();
            assert_eq!(actual.logits, expected.logits);
            assert_eq!(actual.hidden, expected.hidden);
            state.reset().unwrap();
            assert_eq!(
                model.prefill(&mut state, &prompt).unwrap().logits,
                model
                    .prefill(&mut model.new_sequence().unwrap(), &prompt)
                    .unwrap()
                    .logits
            );
        }
    }
    #[test]
    fn exact_greedy_output_survives_full_partial_and_rejected_proposals() {
        for name in ["tiny-qwen3.gguf", "tiny-qwen3moe.gguf"] {
            let model = target(name, 32);
            let prompt = [65, 66, 90, 65];
            for maximum in [1, 2, 3, 7, 17] {
                let expected = baseline(&model, &prompt, maximum).unwrap();
                for accepted in [0, 1, 3, usize::MAX] {
                    let result = decode_with(
                        &model,
                        &prompt,
                        maximum,
                        8,
                        false,
                        |history, limit| {
                            let offset = history.len() - prompt.len();
                            let mut candidates = expected.token_ids
                                [offset..offset + limit.min(expected.token_ids.len() - offset)]
                                .to_vec();
                            if accepted < candidates.len() {
                                candidates[accepted] =
                                    (candidates[accepted] + 1) % model.vocab_size() as u32;
                            }
                            candidates
                        },
                        |t| model.tokenizer.is_eos(t),
                    )
                    .unwrap();
                    assert_eq!(result.token_ids, expected.token_ids);
                    assert_eq!(result.finish_reason, expected.finish_reason);
                    assert_eq!(
                        result.counters.accepted_draft_tokens
                            + result.counters.discarded_draft_tokens,
                        result.counters.proposed_tokens
                    );
                }
                let actual = decode_with(
                    &model,
                    &prompt,
                    maximum,
                    8,
                    false,
                    |h, n| lookup(h, n, 1, 8, 32),
                    |t| model.tokenizer.is_eos(t),
                )
                .unwrap();
                assert_eq!(actual.token_ids, expected.token_ids);
            }
        }
    }
    #[test]
    fn eos_is_not_emitted_for_match_or_correction() {
        let model = target("tiny-qwen3.gguf", 16);
        let prompt = [65, 66];
        let mut state = model.new_sequence().unwrap();
        let eos = runtime::greedy(&model.prefill(&mut state, &prompt).unwrap().logits).unwrap();
        for candidate in [eos, (eos + 1) % model.vocab_size() as u32] {
            let result = decode_with(
                &model,
                &prompt,
                3,
                3,
                true,
                |_, n| vec![candidate; n],
                |t| t == eos,
            )
            .unwrap();
            assert!(result.token_ids.is_empty());
            assert_eq!(result.finish_reason, "stop");
        }
    }
    #[test]
    fn context_limits_are_checked_before_execution() {
        let model = target("tiny-qwen3.gguf", 8);
        assert!(baseline(&model, &[65, 66], 6).is_ok());
        assert!(baseline(&model, &[65, 66], 7).is_err());
        let mut state = model.new_sequence().unwrap();
        model.prefill(&mut state, &[1, 2, 3, 4, 5, 6, 7]).unwrap();
        assert!(
            model
                .verify_tokens(&mut state, &[8, 9], &mut Vec::new())
                .is_err()
        );
        assert_eq!(state.position(), 7);
    }
}
