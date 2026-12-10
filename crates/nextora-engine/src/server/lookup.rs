//! Verified n-gram continuations from this request only. The target model
//! makes every token decision. Under contention no new blocks are proposed.
use super::{Admission, RuntimeModel, RuntimeSequence, Step};
use crate::{runtime::greedy, speculative::{self, SERVE_ROW_LIMIT}};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::collections::VecDeque;

#[derive(Default)]
pub(super) struct Verifier {
    width: usize,
    pending: VecDeque<(u32, Step)>,
    blocks: usize,
    extra_rows: usize,
    reused_rows: usize,
    busy_skips: usize,
}

fn idle(gate: &Admission) -> bool {
    let state = gate.state.lock().unwrap();
    !state.changing && state.active == 1 && state.queue.is_empty()
}

impl Verifier {
    pub(super) fn new(model: &RuntimeModel, enabled: bool) -> Self {
        let mut result = Self::default();
        if enabled && model.speculative_verification_mode().is_ok() {
            result.width = (2..=4).rev().find(|&n| {
                speculative::check_block_size(n, model.vocab_size(), model.config().embedding_length)
                    .is_ok_and(|size| size <= SERVE_ROW_LIMIT)
            }).unwrap_or(0);
        }
        result
    }

    pub(super) fn is_empty(&self) -> bool { self.pending.is_empty() }

    pub(super) fn report(&self) -> Value {
        json!({"width": self.width, "blocks": self.blocks, "extra_rows": self.extra_rows,
            "reused_rows": self.reused_rows, "busy_skips": self.busy_skips})
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn advance(
        &mut self, gate: &Admission, model: &RuntimeModel, state: &mut RuntimeSequence,
        output: &mut Step, history: &[u32], token: u32, remaining_steps: usize,
    ) -> Result<()> {
        if let Some((expected, row)) = self.pending.pop_front() {
            ensure!(expected == token, "verified continuation differs from greedy target");
            *output = row;
            self.reused_rows += 1;
            return Ok(());
        }
        let width = remaining_steps.min(self.width);
        if width < 2 {
            return model.step_into(state, token, output);
        }
        if !idle(gate) {
            self.busy_skips += 1;
            return model.step_into(state, token, output);
        }
        let mut proposed = speculative::lookup(history, width, 2, 6, 2048);
        // Overlapping runs have a one-token nearest match. Repeat that
        // candidate only as a proposal. The ordinary target still verifies it.
        if proposed.len() == 1 && proposed[0] == token && history.ends_with(&[token, token]) {
            proposed.resize(width, token);
        }
        if proposed.len() < 2 || proposed[0] != token {
            return model.step_into(state, token, output);
        }
        // First token already passed ordinary sampling. Each following candidate
        // must match the preceding row from the target, with no approximation.
        let mut rows = Vec::new();
        let start = state.position();
        ensure!(start == history.len(), "prompt lookup history and state differ");
        model.verify_tokens(state, &proposed, &mut rows)?;
        ensure!(rows.len() == proposed.len(), "incomplete target verification");
        self.blocks += 1;
        self.extra_rows += rows.len() - 1;
        let mut accepted = 1;
        while accepted < proposed.len() {
            let candidate = proposed[accepted];
            if model.tokenizer.is_eos(candidate) || greedy(&rows[accepted - 1].logits)? != candidate {
                break;
            }
            accepted += 1;
        }
        if accepted < proposed.len() {
            model.rewind_speculative(state, start + accepted)?;
        }
        let mut rows = rows.into_iter();
        *output = rows.next().expect("verified block starts with sampled token");
        self.pending.extend(proposed.into_iter().skip(1).zip(rows).take(accepted - 1));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::QueuedRequest;
    use std::time::Duration;

    #[test]
    fn pressure_and_reconfiguration_disable_new_drafts() {
        let gate = Admission::new(4, 8, Duration::from_secs(2), 4096);
        assert!(!idle(&gate));
        gate.state.lock().unwrap().active = 1;
        assert!(idle(&gate));
        gate.state.lock().unwrap().queue.push_back(QueuedRequest { ticket: 1, prompt_tokens: 10 });
        assert!(!idle(&gate));
        gate.state.lock().unwrap().queue.clear();
        gate.state.lock().unwrap().active = 2;
        assert!(!idle(&gate));
        gate.state.lock().unwrap().active = 1;
        gate.state.lock().unwrap().changing = true;
        assert!(!idle(&gate));
    }
}
