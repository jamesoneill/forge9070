use super::RecencyIndex;
use crate::gguf::TensorKey;
use std::{
    collections::hash_map::DefaultHasher,
    hash::{Hash, Hasher},
    ops::Bound::{Excluded, Unbounded},
};

// Pressure misses are comparatively rare. Track only their recent reuse and
// inspect a bounded portion of the existing cold index on a repeated miss.
const HISTORY_SLOTS: usize = 4096;
const VICTIM_PROBES: usize = 32;

#[derive(Debug, Default)]
pub(super) struct PromptAdmission {
    history: Vec<Option<(TensorKey, u64)>>,
    cursor: Option<TensorKey>,
}

impl PromptAdmission {
    pub(super) fn victim(
        &mut self,
        recency: &RecencyIndex,
        incoming: TensorKey,
        now: u64,
        mut idle_since: impl FnMut(TensorKey, u64) -> bool,
    ) -> Option<TensorKey> {
        let mut hash = DefaultHasher::new();
        incoming.hash(&mut hash);
        if self.history.is_empty() {
            self.history.resize(HISTORY_SLOTS, None);
        }
        let slot = &mut self.history[hash.finish() as usize % HISTORY_SLOTS];
        let (previous, since) = slot.replace((incoming, now))?;
        if previous != incoming {
            return None;
        }

        // Tick zero contains only prompt residents. Wrap once and continue
        // from the last probe on the next admission, even if all were leased.
        // Matching sizes keeps the retained Vulkan allocation budget constant.
        let cursor = (0, self.cursor.unwrap_or(incoming));
        let after = recency.entries.range((Excluded(cursor), Unbounded));
        let before = recency.entries.range(..=cursor);
        for (_, key) in after
            .take_while(|(tick, _)| *tick == 0)
            .chain(before)
            .take(VICTIM_PROBES)
        {
            self.cursor = Some(*key);
            if key.length == incoming.length && idle_since(*key, since) {
                return Some(*key);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(offset: u64, length: u64) -> TensorKey {
        TensorKey {
            model: 1,
            shard: 0,
            offset,
            length,
            quantization: 12,
        }
    }

    #[test]
    fn repeated_prompt_miss_exchanges_only_same_size_older_prompt_weights() {
        let mut recency = RecencyIndex::default();
        let hot = key(1, 100);
        let wrong_size = key(2, 90);
        let old = key(3, 100);
        let decode = key(4, 100);
        let new = key(5, 100);
        for k in [hot, wrong_size, old] {
            recency.update(k, None, 0, false);
        }
        recency.update(decode, None, 7, false);
        let mut admission = PromptAdmission::default();
        assert_eq!(admission.victim(&recency, new, 11, |_, _| true), None);
        assert_eq!(
            admission.victim(&recency, new, 20, |candidate, since| {
                assert_eq!(since, 11);
                assert!(candidate == old || candidate == hot);
                candidate != hot
            }),
            Some(old)
        );
        recency.update(old, Some(0), 30, false);
        assert_eq!(
            admission.victim(&recency, new, 40, |candidate, _| {
                assert_eq!(candidate, hot);
                false
            }),
            None
        );
    }

    #[test]
    fn full_cache_search_is_incremental_and_bounded() {
        let mut recency = RecencyIndex::default();
        for i in 0..100 {
            recency.update(key(i, 10), None, 0, false);
        }
        let new = key(100, 10);
        let mut admission = PromptAdmission::default();
        let mut examined = Vec::new();
        for now in 0..4 {
            assert_eq!(
                admission.victim(&recency, new, now, |candidate, _| {
                    examined.push(candidate.offset);
                    false
                }),
                None
            );
        }
        assert_eq!(
            examined,
            (0..(VICTIM_PROBES * 3) as u64).collect::<Vec<_>>()
        );
    }
}
