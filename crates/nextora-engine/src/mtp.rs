//! Native trained Qwen35 NextN/MTP drafting with exact greedy verification.
//!
//! CPU and diagnostic hybrid baseline: target verification is serial. One
//! recurrent snapshot bounds rollback memory independently of draft length.
//! Draft attention is rebuilt from verified target hidden rows after each
//! block; reusing speculative hidden rows there would corrupt later proposals.
use crate::{
    model::Step,
    qwen35::{Qwen35, Qwen35State},
    runtime::{self, BackendArgs, RuntimeModel},
};
use anyhow::{Context, Result, ensure};
use clap::Args;
use serde::Serialize;
use serde_json::{Value, json};
use std::{path::PathBuf, time::Instant};

const MAX_DRAFT_TOKENS: usize = 32;
const MAX_VERIFICATION_BYTES: usize = 128 * 1024 * 1024;

#[derive(Args)]
pub struct MtpArgs {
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
    /// Number of trained-head proposals after each target-selected seed token.
    #[arg(long, default_value_t = 3)]
    pub draft_tokens: usize,
    /// Cap for additional draft KV, scratch and bounded verification outputs.
    #[arg(long, default_value_t = 512)]
    pub mtp_ram_mib: usize,
    /// Compare every emitted token with a fresh ordinary greedy sequence.
    #[arg(long)]
    pub verify_baseline: bool,
}

#[derive(Debug, Serialize)]
struct MemoryPlan {
    draft_kv_bytes: usize,
    draft_scratch_bytes: usize,
    verification_output_bytes: usize,
    extra_reserved_bytes: usize,
    maximum_target_snapshots: usize,
    target_snapshot_policy: &'static str,
}
fn memory_plan(model: &Qwen35, draft_tokens: usize, budget: usize) -> Result<MemoryPlan> {
    ensure!(
        (1..=MAX_DRAFT_TOKENS).contains(&draft_tokens),
        "MTP draft tokens must be 1..=32"
    );
    let c = model.common_config();
    let (draft_kv_bytes, draft_scratch_bytes) = model.mtp_state_bytes()?;
    // Verification rows, current target output, current draft output, previous
    // hidden input, replay scratch, token vectors and allocation bookkeeping.
    let rows = (c.embedding_length as u128 + c.vocab_size as u128) * (draft_tokens as u128 + 5) * 4
        + 16384;
    let verification_output_bytes = usize::try_from(rows).context("MTP output reserve overflow")?;
    ensure!(
        verification_output_bytes <= MAX_VERIFICATION_BYTES,
        "MTP verification output reserve exceeds 128 MiB; reduce draft tokens"
    );
    let extra_reserved_bytes = draft_kv_bytes
        .checked_add(draft_scratch_bytes)
        .and_then(|n| n.checked_add(verification_output_bytes))
        .context("MTP reserve overflow")?;
    ensure!(
        extra_reserved_bytes <= budget,
        "MTP requires {extra_reserved_bytes} extra bytes but its budget is {budget}; reduce context/draft length or explicitly raise --mtp-ram-mib"
    );
    Ok(MemoryPlan {
        draft_kv_bytes,
        draft_scratch_bytes,
        verification_output_bytes,
        extra_reserved_bytes,
        maximum_target_snapshots: 1,
        target_snapshot_policy: "one recurrent snapshot already covered by target host state reserve; attention rollback truncates initialized history",
    })
}

#[derive(Debug, Default, Serialize)]
struct Counters {
    verification_blocks: usize,
    proposed_tokens: usize,
    accepted_draft_tokens: usize,
    discarded_draft_tokens: usize,
    rejection_events: usize,
    target_seed_tokens: usize,
    target_verification_steps: usize,
    target_rollback_replay_steps: usize,
    draft_proposal_steps: usize,
    draft_rebase_steps: usize,
}
#[derive(Debug, Serialize)]
struct Generated {
    token_ids: Vec<u32>,
    finish_reason: &'static str,
    prefill_seconds: f64,
    decode_seconds: f64,
    final_target_position: usize,
    final_draft_position: usize,
    counters: Counters,
}
struct Verified {
    rows: Vec<Step>,
    accepted: usize,
    rejected: bool,
    stopped: bool,
    replay_steps: usize,
}

/// Evaluate a bounded candidate block, select the exact greedy prefix and
/// restore recurrent+attention state before replaying only accepted tokens.
/// The first candidate is already selected from the current target logits.
fn verify_block(
    model: &Qwen35,
    state: &mut Qwen35State,
    current: &Step,
    candidates: &[u32],
    stop: &impl Fn(u32) -> bool,
) -> Result<Verified> {
    ensure!(
        !candidates.is_empty() && candidates.len() <= MAX_DRAFT_TOKENS + 1,
        "MTP verification block must contain 1..=33 tokens"
    );
    ensure!(
        candidates[0] == runtime::greedy(&current.logits)? && !stop(candidates[0]),
        "MTP verification seed must be a nonterminal target argmax"
    );
    ensure!(
        state
            .position()
            .checked_add(candidates.len())
            .is_some_and(|n| n <= model.common_config().context_length),
        "MTP verification exceeds the target context"
    );
    let checkpoint = state.checkpoint();
    let mut rows = Vec::with_capacity(candidates.len());
    for &token in candidates {
        let mut row = Step::default();
        if let Err(error) = model.step(state, token, true, &mut row) {
            state.restore_from(&checkpoint)?;
            return Err(error);
        }
        rows.push(row);
    }
    let mut accepted = 1;
    let mut rejected = false;
    let mut stopped = false;
    for index in 1..candidates.len() {
        // All outputs are finite-checked by step before state is committed.
        let expected = runtime::greedy(&rows[index - 1].logits)?;
        if candidates[index] != expected {
            rejected = true;
            break;
        }
        if stop(expected) {
            stopped = true;
            break;
        }
        accepted += 1;
    }
    let mut replay_steps = 0;
    if accepted < candidates.len() {
        state.restore_from(&checkpoint)?;
        let mut replay = Step::default();
        for &token in &candidates[..accepted] {
            if let Err(error) = model.step_with_hidden(state, token, false, &mut replay) {
                state.restore_from(&checkpoint)?;
                return Err(error);
            }
            replay_steps += 1;
        }
    }
    rows.truncate(accepted);
    Ok(Verified {
        rows,
        accepted,
        rejected,
        stopped,
        replay_steps,
    })
}

fn generate(
    model: &Qwen35,
    prompt: &[u32],
    maximum: usize,
    draft_tokens: usize,
    budget: usize,
    stop: impl Fn(u32) -> bool,
) -> Result<Generated> {
    let plan = memory_plan(model, draft_tokens, budget)?;
    let c = model.common_config();
    ensure!(
        !prompt.is_empty() && maximum > 0,
        "MTP needs a nonempty prompt and positive output limit"
    );
    ensure!(
        prompt
            .len()
            .checked_add(maximum)
            .is_some_and(|n| n <= c.context_length),
        "prompt plus output exceeds the MTP context budget"
    );
    ensure!(
        prompt.iter().all(|t| (*t as usize) < c.vocab_size),
        "invalid MTP prompt token"
    );
    let mut target = model.new_state();
    let mut draft = model.new_mtp_state(plan.extra_reserved_bytes)?;
    let mut output = Step::default();
    let mut draft_output = Step::default();
    let mut previous = vec![0.0; c.embedding_length];
    let prefill = Instant::now();
    for (index, &token) in prompt.iter().enumerate() {
        model.mtp_step(&mut draft, token, &previous, false, &mut draft_output)?;
        model.step_with_hidden(&mut target, token, index + 1 == prompt.len(), &mut output)?;
        previous.copy_from_slice(&output.hidden);
    }
    let prefill_seconds = prefill.elapsed().as_secs_f64();
    let begin = Instant::now();
    let mut ids = Vec::new();
    let mut counters = Counters::default();
    let mut finish_reason = "length";
    while ids.len() < maximum {
        let seed = runtime::greedy(&output.logits)?;
        if stop(seed) {
            finish_reason = "stop";
            break;
        }
        let start = target.position();
        ensure!(
            draft.position() == start,
            "MTP target/draft histories are misaligned"
        );
        let count = draft_tokens.min(maximum - ids.len() - 1);
        let mut candidates = Vec::with_capacity(count + 1);
        candidates.push(seed);
        previous.copy_from_slice(&output.hidden);
        for index in 0..count {
            model.mtp_step(
                &mut draft,
                candidates[index],
                &previous,
                true,
                &mut draft_output,
            )?;
            counters.draft_proposal_steps += 1;
            candidates.push(runtime::greedy(&draft_output.logits)?);
            previous.copy_from_slice(&draft_output.hidden);
        }
        let verified = verify_block(model, &mut target, &output, &candidates, &stop)?;
        counters.verification_blocks += 1;
        counters.proposed_tokens += count;
        counters.accepted_draft_tokens += verified.accepted - 1;
        counters.discarded_draft_tokens += candidates.len() - verified.accepted;
        counters.rejection_events += usize::from(verified.rejected);
        counters.target_seed_tokens += 1;
        counters.target_verification_steps += candidates.len();
        counters.target_rollback_replay_steps += verified.replay_steps;
        // Even accepted speculative KV rows were built from draft hidden rows.
        // Recreate the complete new prefix from verified target rows, shifted
        // by one. This is essential when a second round starts after rejection.
        draft.rewind(start)?;
        previous.copy_from_slice(&output.hidden);
        for (index, &token) in candidates[..verified.accepted].iter().enumerate() {
            model.mtp_step(&mut draft, token, &previous, false, &mut draft_output)?;
            previous.copy_from_slice(&verified.rows[index].hidden);
            counters.draft_rebase_steps += 1;
        }
        output = verified
            .rows
            .into_iter()
            .last()
            .context("empty MTP accepted prefix")?;
        ids.extend_from_slice(&candidates[..verified.accepted]);
        if verified.stopped {
            finish_reason = "stop";
            break;
        }
    }
    Ok(Generated {
        token_ids: ids,
        finish_reason,
        prefill_seconds,
        decode_seconds: begin.elapsed().as_secs_f64(),
        final_target_position: target.position(),
        final_draft_position: draft.position(),
        counters,
    })
}

fn baseline(
    model: &Qwen35,
    prompt: &[u32],
    maximum: usize,
    stop: impl Fn(u32) -> bool,
) -> Result<Generated> {
    let mut state = model.new_state();
    let prefill = Instant::now();
    let mut output = Step::default();
    model.prefill(&mut state, prompt, &mut output)?;
    let prefill_seconds = prefill.elapsed().as_secs_f64();
    let begin = Instant::now();
    let mut token_ids = Vec::new();
    let mut finish_reason = "length";
    while token_ids.len() < maximum {
        let token = runtime::greedy(&output.logits)?;
        if stop(token) {
            finish_reason = "stop";
            break;
        }
        token_ids.push(token);
        if token_ids.len() < maximum {
            model.step(&mut state, token, true, &mut output)?;
        }
    }
    Ok(Generated {
        token_ids,
        finish_reason,
        prefill_seconds,
        decode_seconds: begin.elapsed().as_secs_f64(),
        final_target_position: state.position(),
        final_draft_position: 0,
        counters: Counters::default(),
    })
}

pub fn run(args: MtpArgs) -> Result<Value> {
    ensure!(
        cfg!(feature = "experimental-mtp"),
        "mtp-generate requires --features experimental-mtp"
    );
    ensure!(
        (1..=MAX_DRAFT_TOKENS).contains(&args.draft_tokens),
        "MTP draft tokens must be 1..=32"
    );
    let budget = args
        .mtp_ram_mib
        .checked_mul(1024 * 1024)
        .filter(|n| *n > 0)
        .context("invalid MTP RAM budget")?;
    let text = crate::speculative::read_prompt(&args.prompt)?;
    let begin = Instant::now();
    let runtime = RuntimeModel::load(&args.model, args.ctx, &args.backend)?;
    let load_seconds = begin.elapsed().as_secs_f64();
    let model = runtime.mtp_target()?;
    let extra = memory_plan(model, args.draft_tokens, budget)?;
    let host = runtime.host_memory_plan();
    let combined = host.os_margin_bytes as u128
        + host.dense_page_allowance_bytes as u128
        + host.state_reserve_bytes as u128
        + host.expert_cache_capacity_bytes as u128
        + extra.extra_reserved_bytes as u128;
    ensure!(
        combined <= host.available_bytes as u128,
        "target plus MTP and OS reserves exceed available RAM; reduce context or the RAM margin explicitly"
    );
    let prompt = runtime.tokenizer.encode(&text)?;
    let result = generate(
        model,
        &prompt,
        args.max_tokens,
        args.draft_tokens,
        budget,
        |token| runtime.tokenizer.is_eos(token),
    )?;
    let ordinary = if args.verify_baseline {
        Some(baseline(model, &prompt, args.max_tokens, |token| {
            runtime.tokenizer.is_eos(token)
        })?)
    } else {
        None
    };
    let baseline_report = ordinary.as_ref().map(|b| json!({
        "greedy_tokens_equal": b.token_ids == result.token_ids && b.finish_reason == result.finish_reason,
        "token_ids": b.token_ids, "finish_reason": b.finish_reason,
        "prefill_seconds": b.prefill_seconds, "decode_seconds": b.decode_seconds,
        "measurement": "single follow-up sequence; exploratory timing, not a controlled speedup"
    }));
    Ok(json!({
        "engine": crate::ENGINE_ID, "version": crate::ENGINE_VERSION, "experimental": true,
        "method": "native_qwen35_trained_nextn_mtp", "sampling": "exact_greedy_only",
        "verification": "serial_target_reference_with_recurrent_checkpoint_and_prefix_replay",
        "hidden_contract": "post_final_norm_h_nextn_paired_with_next_position_token",
        "draft_layers": 1, "maximum_draft_tokens": args.draft_tokens,
        "model": args.model, "prompt_tokens": prompt.len(), "generated_tokens": result.token_ids.len(),
        "text": runtime.tokenizer.decode(&result.token_ids)?, "generation": result,
        "baseline": baseline_report, "runtime": runtime.report(), "load_seconds": load_seconds,
        "extra_memory": extra, "pretrained_mtp_parity_verified": false,
        "physical_gpu_performance_verified": false, "http_enabled": false,
        "scope": "Native trained-head CPU/hybrid correctness baseline. Serial verification and prefix replay add work; no acceleration claim. No stochastic sampling, resident Vulkan MTP, MoE MTP, compact draft vocabulary or sidecar loader."
    }))
}

#[cfg(all(test, feature = "experimental-mtp"))]
#[path = "mtp_tests.rs"]
mod tests;
