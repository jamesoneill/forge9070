//! In-memory replay points for one Qwen3.5 sequence. They never cross a
//! model, sequence, reset or cache namespace. Each point refers to the
//! original attention prefix, so a rewind discards all later snapshots.

use super::RuntimeSequence;
use crate::qwen35::Checkpoint;
use anyhow::{Context, Result, ensure};

const MAX_POINTS: usize = 8;

#[derive(Default)]
pub(super) struct Snapshots {
    points: Vec<(usize, Checkpoint)>,
}

impl Snapshots {
    pub(super) fn clear(&mut self) {
        self.points.clear();
    }

    pub(super) fn len(&self) -> usize {
        self.points.len()
    }

    pub(super) fn best(&self, history: &[u32], prompt: &[u32]) -> usize {
        if self.points.is_empty() { return 0; }
        let common = history.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        // Replay at least one token to recover logits for a shortened prompt.
        self.points.iter().rev().map(|(p, _)| *p)
            .find(|&p| p <= common && p < prompt.len()).unwrap_or(0)
    }

    pub(super) fn record(&mut self, state: &RuntimeSequence, end: usize, budget: usize) {
        let RuntimeSequence::Cpu(sequence) = state else { return };
        let Some(qwen) = sequence.qwen35_state() else { return };
        let position = sequence.position();
        if position == 0 || position >= end || qwen.position() != position { return; }
        let Some(bytes) = qwen.checkpoint_bytes()
            .and_then(|n| n.checked_add(std::mem::size_of::<usize>())) else { return };
        let limit = MAX_POINTS.min(budget / bytes);
        if limit == 0 { return; }
        // Space the snapshots across long prompts. Keep the earliest anchor
        // when several slots fit, plus recent boundaries after new turns.
        let previous = self.points.last().map_or(0, |(p, _)| *p);
        if position.saturating_sub(previous) < end.div_ceil(limit + 1) { return; }
        if self.points.capacity() < limit &&
            self.points.try_reserve_exact(limit - self.points.len()).is_err() {
            return;
        }
        if self.points.len() == limit {
            // Release the old recurrent arrays before cloning the current ones.
            self.points.remove(if limit > 1 { 1 } else { 0 });
        }
        self.points.push((position, qwen.checkpoint()));
    }

    pub(super) fn restore(&mut self, state: &mut RuntimeSequence, position: usize) -> Result<()> {
        let index = self.points.iter().position(|(p, _)| *p == position)
            .context("unknown recurrent replay position")?;
        let RuntimeSequence::Cpu(sequence) = state else {
            anyhow::bail!("recurrent replay requires a CPU-state sequence");
        };
        sequence.restore_recurrent(&self.points[index].1)?;
        ensure!(sequence.position() == position, "recurrent replay position mismatch");
        self.points.truncate(index + 1);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{gguf::Gguf, model::Model};
    use std::{path::Path, sync::Arc};

    #[test]
    fn bounded_replay_after_edit_matches_cold_prefill_and_rejects_foreign_state() {
        let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-qwen35.gguf");
        let model = Model::load(Arc::new(Gguf::open(file).unwrap()), 32).unwrap();
        let mut state = RuntimeSequence::Cpu(model.new_sequence());
        let mut points = Snapshots::default();
        let history = [3, 8, 19, 77, 9, 4, 22, 71, 13];
        let new = [3, 8, 19, 77, 9, 4, 23, 10, 2];
        for chunk in history.chunks(3) {
            let RuntimeSequence::Cpu(sequence) = &mut state else { unreachable!() };
            model.prefill(sequence, chunk).unwrap();
            let size = sequence.qwen35_state().unwrap().checkpoint_bytes().unwrap()
                + std::mem::size_of::<usize>();
            let mut none = Snapshots::default();
            none.record(&state, history.len(), size - 1);
            assert_eq!(none.len(), 0);
            points.record(&state, history.len(), 2 * size);
        }
        assert_eq!(points.len(), 2);
        assert_eq!(points.best(&history, &new), 6);
        assert_eq!(points.best(&history, &new[..6]), 3);
        assert_eq!(points.best(&history, &new[..3]), 0);
        assert_eq!(points.best(&history, &[8, 2, 3, 4]), 0);
        assert!(points.restore(&mut RuntimeSequence::Cpu(model.new_sequence()), 6).is_err());
        points.restore(&mut state, 6).unwrap();
        let RuntimeSequence::Cpu(sequence) = &mut state else { unreachable!() };
        let replay = model.prefill(sequence, &new[6..]).unwrap();
        let expected = model.prefill(&mut model.new_sequence(), &new).unwrap();
        assert_eq!(replay.logits, expected.logits);
        points.restore(&mut state, 3).unwrap();
        assert_eq!(points.len(), 1);
        assert!(points.restore(&mut state, 6).is_err());
    }
}
