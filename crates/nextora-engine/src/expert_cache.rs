//! Bounded owned expert bytes with immutable leases. Only unleased entries are
//! evicted. A pinned working set consumes the same capacity as cached entries;
//! misses that cannot fit use the mapping without allocating an overflow copy.
use super::TensorKey;
use super::expert_io::{LoadedBytes, ReadMethod};
use anyhow::Result;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, atomic::{AtomicUsize, Ordering}};

#[derive(Debug)]
pub(super) struct OwnedBytes(pub(super) Vec<u8>);

#[derive(Debug)]
struct Entry {
    bytes: Arc<OwnedBytes>,
    touched: u128,
}

#[derive(Debug, Default)]
struct State {
    entries: BTreeMap<TensorKey, Entry>,
    recency: BTreeSet<(u128, TensorKey)>,
    resident: usize,
    // At most one speculative triplet and one demand read per cache. The
    // reservation covers the complete unpublished payload, even between reads.
    reserved: usize,
    warming: BTreeSet<TensorKey>,
    loading: Option<TensorKey>,
    clock: u128,
    hits: u64,
    misses: u64,
    evictions: u64,
    mapped_bypasses: u64,
    prefill_hits: u64,
    prefill_misses: u64,
    direct_expert_loads: u64,
    buffered_expert_loads: u64,
    direct_fallbacks: u64,
    payload_bytes_read: u64,
    read_errors: u64,
}

#[derive(Debug)]
pub(super) struct ExpertCache {
    capacity: AtomicUsize,
    state: Mutex<State>,
}

/// A loader may return early or unwind. Declare its reservation before the
/// payload and reacquired lock, so both drop before cancellation refunds bytes.
struct Reservation<'a> {
    cache: Option<&'a ExpertCache>,
    bytes: usize,
    warm: bool,
}

impl Reservation<'_> {
    fn release(&mut self, state: &mut State) {
        self.cache = None;
        state.reserved -= self.bytes;
        if self.warm {
            state.warming.clear();
        } else {
            state.loading = None;
        }
    }
}

impl Drop for Reservation<'_> {
    fn drop(&mut self) {
        if let Some(cache) = self.cache {
            let mut state = cache.state.lock().unwrap_or_else(|e| e.into_inner());
            self.release(&mut state);
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct ExpertCacheStats {
    pub capacity_bytes: usize,
    /// Owned encoded weight payload, excluding map/page cache and metadata.
    pub resident_bytes: usize,
    /// In-flight payload charged against capacity but not yet published.
    pub reserved_bytes: usize,
    /// Resident entries currently borrowed by at least one immutable lease.
    pub pinned_bytes: usize,
    pub resident_entries: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub mapped_bypasses: u64,
    pub prefill_hits: u64,
    pub prefill_misses: u64,
    pub direct_expert_loads: u64,
    pub buffered_expert_loads: u64,
    pub direct_fallbacks: u64,
    pub payload_bytes_read: u64,
    pub read_errors: u64,
    pub io_scratch_max_bytes: usize,
}

impl ExpertCache {
    pub(super) fn new(capacity: usize) -> Self {
        Self {
            capacity: AtomicUsize::new(capacity),
            state: Mutex::new(State::default()),
        }
    }

    /// Change the owned-byte target while model computations hold immutable leases.
    /// Entries still borrowed remain accounted for; a smaller target is enforced
    /// on future cache admissions until the protected leases are released.
    pub(super) fn resize(&self, target: usize) -> Result<()> {
        let mut state = self.state.lock()
            .map_err(|_| anyhow::anyhow!("expert cache lock poisoned"))?;
        self.capacity.store(target, Ordering::Release);
        if state.resident <= target {
            return Ok(());
        }
        let victims: Vec<_> = state.recency.iter().map(|&(_, key)| key).collect();
        for key in victims {
            if state.resident <= target {
                break;
            }
            if state.entries.get(&key).is_some_and(|entry| Arc::strong_count(&entry.bytes) == 1) {
                let entry = state.entries.remove(&key)
                    .expect("unleased victim belongs to locked cache");
                state.recency.remove(&(entry.touched, key));
                state.resident -= entry.bytes.0.len();
                state.evictions = state.evictions.saturating_add(1);
            }
        }
        Ok(())
    }

    #[cfg(test)]
    fn lease(&self, key: TensorKey, payload: &[u8]) -> Result<Option<Arc<OwnedBytes>>> {
        self.lease_with(key, payload.len(), || {
            Ok(LoadedBytes {
                bytes: payload.to_vec(),
                method: ReadMethod::Memory,
                direct_fallback: false,
            })
        })
    }

    pub(super) fn lease_with(
        &self,
        key: TensorKey,
        length: usize,
        load: impl FnOnce() -> Result<LoadedBytes>,
    ) -> Result<Option<Arc<OwnedBytes>>> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| anyhow::anyhow!("expert cache lock poisoned"))?;
        state.clock = state.clock.saturating_add(1);
        let touched = state.clock;
        if let Some(entry) = state.entries.get_mut(&key) {
            let previous = entry.touched;
            entry.touched = touched;
            let data = Arc::clone(&entry.bytes);
            state.recency.remove(&(previous, key));
            state.recency.insert((touched, key));
            state.hits = state.hits.saturating_add(1);
            return Ok(Some(data));
        }
        state.misses = state.misses.saturating_add(1);
        // A same-key miss can immediately use the mapping while its owned copy
        // loads. Non-offset platforms share a file cursor and cannot overlap IO.
        let capacity = self.capacity.load(Ordering::Acquire).saturating_sub(state.reserved);
        if length == 0 || length > capacity || state.loading.is_some()
            || state.warming.contains(&key)
            || (cfg!(not(any(unix, windows))) && !state.warming.is_empty())
        {
            state.mapped_bypasses = state.mapped_bypasses.saturating_add(1);
            return Ok(None);
        }
        let needed = state.resident.saturating_sub(capacity - length);
        if needed != 0 {
            // Inspect only as many oldest entries as needed; avoid scanning the
            // entire (potentially tens-of-thousands-of-experts) cache per miss.
            let mut reclaimable = 0usize;
            let mut victims = Vec::new();
            for &(_, candidate) in &state.recency {
                let entry = &state.entries[&candidate];
                if Arc::strong_count(&entry.bytes) != 1 {
                    continue;
                }
                reclaimable += entry.bytes.0.len();
                victims.push(candidate);
                if reclaimable >= needed {
                    break;
                }
            }
            if reclaimable < needed {
                state.mapped_bypasses = state.mapped_bypasses.saturating_add(1);
                return Ok(None);
            }
            for victim in victims {
                let entry = state
                    .entries
                    .remove(&victim)
                    .expect("victim belongs to locked cache");
                state.recency.remove(&(entry.touched, victim));
                state.resident -= entry.bytes.0.len();
                state.evictions = state.evictions.saturating_add(1);
            }
        }
        state.loading = Some(key);
        state.reserved += length;
        let mut reservation = Reservation { cache: Some(self), bytes: length, warm: false };
        drop(state);
        let loaded = self.checked_read(length, load())?;
        let mut state = self.state.lock()
            .map_err(|_| anyhow::anyhow!("expert cache lock poisoned"))?;
        // A shrink can invalidate a reservation, never an existing lease.
        if !self.fits(&state) || state.entries.contains_key(&key) {
            state.mapped_bypasses = state.mapped_bypasses.saturating_add(1);
            return Ok(None);
        }
        reservation.release(&mut state);
        let bytes = Arc::new(OwnedBytes(loaded.bytes));
        state.resident += length;
        state.entries.insert(
            key,
            Entry {
                bytes: Arc::clone(&bytes),
                touched,
            },
        );
        state.recency.insert((touched, key));
        Ok(Some(bytes))
    }

    fn fits(&self, state: &State) -> bool {
        state.resident.checked_add(state.reserved)
            .is_some_and(|total| total <= self.capacity.load(Ordering::Acquire))
    }

    fn checked_read(&self, length: usize, result: Result<LoadedBytes>) -> Result<LoadedBytes> {
        let mut state = self.state.lock()
            .map_err(|_| anyhow::anyhow!("expert cache lock poisoned"))?;
        match result.and_then(|data| {
            anyhow::ensure!(data.bytes.len() == length, "expert loader returned wrong payload length");
            Ok(data)
        }) {
            Ok(data) => {
                Self::record_read(&mut state, &data);
                Ok(data)
            }
            Err(error) => {
                state.read_errors = state.read_errors.saturating_add(1);
                Err(error)
            }
        }
    }

    fn record_read(state: &mut State, loaded: &LoadedBytes) {
        match loaded.method {
            ReadMethod::Direct => {
                state.direct_expert_loads = state.direct_expert_loads.saturating_add(1)
            }
            ReadMethod::Buffered => {
                state.buffered_expert_loads = state.buffered_expert_loads.saturating_add(1)
            }
            #[cfg(test)]
            ReadMethod::Memory => {}
        }
        if loaded.direct_fallback {
            state.direct_fallbacks = state.direct_fallbacks.saturating_add(1);
        }
        state.payload_bytes_read = state
            .payload_bytes_read
            .saturating_add(loaded.bytes.len() as u64);
    }

    /// Admit an expert's gate/up/down as one unit only when all missing bytes
    /// fit without eviction. Nothing is published if any read fails. Returned
    /// counts describe newly loaded matrices and payload bytes, not cache hits.
    pub(super) fn warm_batch(
        &self,
        entries: &[(TensorKey, usize)],
        mut load: impl FnMut(TensorKey, usize) -> Result<LoadedBytes>,
    ) -> Result<Option<(usize, usize)>> {
        let unique: BTreeSet<_> = entries.iter().map(|(key, _)| *key).collect();
        anyhow::ensure!(
            unique.len() == entries.len(),
            "duplicate byte ranges in expert warmup batch"
        );
        let mut state = self.state.lock()
            .map_err(|_| anyhow::anyhow!("expert cache lock poisoned"))?;
        let mut needed = 0usize;
        let mut missing = Vec::new();
        for &(key, bytes) in entries {
            anyhow::ensure!(bytes > 0, "empty expert warmup payload");
            if !state.entries.contains_key(&key) {
                needed = needed
                    .checked_add(bytes)
                    .ok_or_else(|| anyhow::anyhow!("warmup payload overflow"))?;
                missing.push((key, bytes));
            }
        }
        if missing.is_empty() {
            return Ok(Some((0, 0)));
        }
        let remaining = self.capacity.load(Ordering::Acquire)
            .saturating_sub(state.resident).saturating_sub(state.reserved);
        if needed > remaining || !state.warming.is_empty()
            || state.loading.is_some_and(|key| unique.contains(&key))
            || (cfg!(not(any(unix, windows))) && state.loading.is_some())
        {
            return Ok(None);
        }
        state.warming = missing.iter().map(|&(key, _)| key).collect();
        state.reserved += needed;
        let mut reservation = Reservation { cache: Some(self), bytes: needed, warm: true };
        drop(state);
        let mut loaded = Vec::with_capacity(missing.len());
        for (key, length) in missing {
            if self.capacity.load(Ordering::Acquire) < needed {
                return Ok(None);
            }
            let data = self.checked_read(length, load(key, length))?;
            loaded.push((key, Arc::new(OwnedBytes(data.bytes))));
        }
        let mut state = self.state.lock()
            .map_err(|_| anyhow::anyhow!("expert cache lock poisoned"))?;
        // Do not pin earlier hits speculatively. A resize or demand eviction
        // may have removed them. Publish only a complete, still-fitting batch.
        if !self.fits(&state)
            || loaded.iter().any(|(key, _)| state.entries.contains_key(key))
            || entries.iter().any(|(key, _)|
                !state.warming.contains(key) && !state.entries.contains_key(key))
        {
            return Ok(None);
        }
        let matrices = loaded.len();
        reservation.release(&mut state);
        for (key, bytes) in loaded {
            state.clock = state.clock.saturating_add(1);
            let touched = state.clock;
            state.entries.insert(key, Entry { bytes, touched });
            state.recency.insert((touched, key));
        }
        state.resident += needed;
        Ok(Some((matrices, needed)))
    }

    /// Prompt processing can reuse hot experts, but never displace them or
    /// refresh decode recency merely because a long prompt visits an expert.
    pub(super) fn prefill_lease(&self, key: TensorKey) -> Result<Option<Arc<OwnedBytes>>> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| anyhow::anyhow!("expert cache lock poisoned"))?;
        let bytes = state
            .entries
            .get(&key)
            .map(|entry| Arc::clone(&entry.bytes));
        if bytes.is_some() {
            state.hits = state.hits.saturating_add(1);
            state.prefill_hits = state.prefill_hits.saturating_add(1);
        } else {
            state.misses = state.misses.saturating_add(1);
            state.prefill_misses = state.prefill_misses.saturating_add(1);
            state.mapped_bypasses = state.mapped_bypasses.saturating_add(1);
        }
        Ok(bytes)
    }

    pub(super) fn stats(&self) -> Result<ExpertCacheStats> {
        let state = self
            .state
            .lock()
            .map_err(|_| anyhow::anyhow!("expert cache lock poisoned"))?;
        Ok(ExpertCacheStats {
            capacity_bytes: self.capacity.load(Ordering::Acquire),
            resident_bytes: state.resident,
            reserved_bytes: state.reserved,
            pinned_bytes: state
                .entries
                .values()
                .filter(|e| Arc::strong_count(&e.bytes) > 1)
                .map(|e| e.bytes.0.len())
                .sum(),
            resident_entries: state.entries.len(),
            hits: state.hits,
            misses: state.misses,
            evictions: state.evictions,
            mapped_bypasses: state.mapped_bypasses,
            prefill_hits: state.prefill_hits,
            prefill_misses: state.prefill_misses,
            direct_expert_loads: state.direct_expert_loads,
            buffered_expert_loads: state.buffered_expert_loads,
            direct_fallbacks: state.direct_fallbacks,
            payload_bytes_read: state.payload_bytes_read,
            read_errors: state.read_errors,
            io_scratch_max_bytes: 64 * 1024,
        })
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
            quantization: 0,
        }
    }

    fn payload(length: usize) -> LoadedBytes {
        LoadedBytes { bytes: vec![3; length], method: ReadMethod::Memory, direct_fallback: false }
    }

    #[test]
    fn paused_warmup_does_not_block_hits_or_allow_duplicate_reads() {
        use std::{sync::mpsc::channel, time::Duration};
        let cache = Arc::new(ExpertCache::new(16));
        drop(cache.lease(key(0, 4), &[7; 4]).unwrap());
        let other = Arc::clone(&cache);
        let (started, ready) = channel();
        let (resume, paused) = channel();
        let wait = Duration::from_secs(5);
        let worker = std::thread::spawn(move || {
            other.warm_batch(&[(key(4, 4), 4), (key(8, 4), 4)], |k, n| {
                if k == key(4, 4) {
                    started.send(()).unwrap();
                    paused.recv_timeout(wait).expect("cache stalled behind prefetch IO");
                }
                Ok(payload(n))
            })
        });
        ready.recv_timeout(wait).unwrap();
        let stats = cache.stats().unwrap();
        assert_eq!((stats.resident_bytes, stats.reserved_bytes), (4, 8));
        let pinned = cache.prefill_lease(key(0, 4)).unwrap().unwrap();
        assert!(cache.prefill_lease(key(4, 4)).unwrap().is_none());
        assert!(cache.lease_with(key(4, 4), 4, || panic!("duplicate read")).unwrap().is_none());
        assert!(cache.warm_batch(&[(key(8, 4), 4)], |_, _| panic!("overlap")).unwrap().is_none());
        assert!(cache.lease_with(key(16, 8), 8, || panic!("over budget")).unwrap().is_none());
        #[cfg(any(unix, windows))]
        let demand = cache.lease_with(key(12, 4), 4, || {
            let stats = cache.stats()?;
            assert_eq!((stats.resident_bytes, stats.reserved_bytes), (4, 12));
            Ok(payload(4))
        }).unwrap().unwrap();
        resume.send(()).unwrap();
        assert_eq!(worker.join().unwrap().unwrap(), Some((2, 8)));
        let stats = cache.stats().unwrap();
        assert_eq!(stats.reserved_bytes, 0);
        assert!(stats.resident_bytes <= 16);
        assert_eq!(pinned.0, [7; 4]);
        #[cfg(any(unix, windows))]
        assert_eq!(demand.0, [3; 4]);
    }

    #[test]
    fn shrink_during_read_cancels_publication_and_refunds_reserved_bytes() {
        let cache = ExpertCache::new(12);
        let entries = [(key(0, 4), 4), (key(4, 4), 4), (key(8, 4), 4)];
        let mut calls = 0;
        let result = cache.warm_batch(&entries, |_, n| {
            calls += 1;
            if calls == 3 {
                assert!(cache.state.try_lock().is_ok());
                cache.resize(4)?;
                assert!(cache.lease_with(key(20, 4), 4, || panic!("still reserved"))?.is_none());
            }
            Ok(payload(n))
        }).unwrap();
        assert_eq!(result, None);
        let stats = cache.stats().unwrap();
        assert_eq!((stats.resident_entries, stats.reserved_bytes), (0, 0));
        let result = cache.lease_with(key(0, 4), 4, || {
            assert!(cache.state.try_lock().is_ok());
            cache.resize(0)?;
            Ok(payload(4))
        }).unwrap();
        assert!(result.is_none());
        assert_eq!(cache.stats().unwrap().reserved_bytes, 0);
        cache.resize(12).unwrap();
        assert_eq!(cache.warm_batch(&entries, |_, n| Ok(payload(n))).unwrap(), Some((3, 12)));
    }

    #[test]
    fn evicted_hit_invalidates_whole_triplet_even_if_capacity_recovers() {
        let cache = ExpertCache::new(12);
        drop(cache.lease(key(0, 4), &[1; 4]).unwrap());
        let ranges = [(key(0, 4), 4), (key(4, 4), 4), (key(8, 4), 4)];
        let result = cache.warm_batch(&ranges, |k, n| {
            assert_ne!(k, key(0, 4));
            if k == key(8, 4) {
                cache.resize(0)?;
                cache.resize(12)?;
            }
            Ok(payload(n))
        }).unwrap();
        assert_eq!(result, None);
        let stats = cache.stats().unwrap();
        assert_eq!((stats.resident_entries, stats.reserved_bytes), (0, 0));
    }

    #[test]
    fn short_read_error_or_loader_unwind_never_leaks_a_reservation() {
        let cache = ExpertCache::new(4);
        let entries = [(key(0, 4), 4)];
        assert!(cache.warm_batch(&entries, |_, _| Ok(payload(3))).is_err());
        assert!(cache.lease_with(key(0, 4), 4, || anyhow::bail!("demand failed")).is_err());
        assert_eq!(cache.stats().unwrap().read_errors, 2);
        let failure = std::panic::catch_unwind(|| {
            let _ = cache.warm_batch(&entries, |_, _| panic!("injected loader panic"));
        });
        assert!(failure.is_err());
        assert_eq!(cache.stats().unwrap().reserved_bytes, 0);
        assert_eq!(cache.warm_batch(&entries, |_, n| Ok(payload(n))).unwrap(), Some((1, 4)));
    }

    #[test]
    fn shrinking_under_active_lease_never_invalidates_expert_or_overallocates() {
        let cache = ExpertCache::new(16);
        let active = cache.lease(key(0, 8), &[1; 8]).unwrap().unwrap();
        let cold = cache.lease(key(8, 8), &[2; 8]).unwrap().unwrap();
        drop(cold);
        cache.resize(0).unwrap();
        let stats = cache.stats().unwrap();
        assert_eq!(stats.capacity_bytes, 0);
        assert_eq!(stats.resident_bytes, 8);
        assert_eq!(stats.pinned_bytes, 8);
        assert_eq!(active.0, [1; 8]);
        assert!(cache.lease(key(16, 8), &[3; 8]).unwrap().is_none());
        drop(active);
        cache.resize(0).unwrap();
        assert_eq!(cache.stats().unwrap().resident_bytes, 0);
        cache.resize(8).unwrap();
        let resumed = cache.lease(key(16, 8), &[3; 8]).unwrap().unwrap();
        assert_eq!(resumed.0, [3; 8]);
        assert_eq!(cache.stats().unwrap().resident_bytes, 8);
    }

    #[test]
    fn shrinking_below_pinned_bytes_never_underflows_warmup_budget() {
        let cache = ExpertCache::new(8);
        let held = cache.lease(key(0, 8), &[1; 8]).unwrap().unwrap();
        cache.resize(1).unwrap();
        assert!(cache.warm_batch(&[(key(8, 4), 4)], |_, _|
            panic!("warmup cannot fit below pinned bytes")).unwrap().is_none());
        assert_eq!(cache.stats().unwrap().resident_bytes, 8);
        drop(held);
        cache.resize(1).unwrap();
        assert_eq!(cache.stats().unwrap().resident_bytes, 0);
    }

    #[test]
    fn pinned_leases_block_eviction_without_overflow_allocations() {
        let cache = ExpertCache::new(8);
        let a = cache.lease(key(0, 4), &[1; 4]).unwrap().unwrap();
        let b = cache.lease(key(4, 4), &[2; 4]).unwrap().unwrap();
        assert!(cache.lease(key(8, 4), &[3; 4]).unwrap().is_none());
        let stats = cache.stats().unwrap();
        assert_eq!(
            (
                stats.resident_bytes,
                stats.pinned_bytes,
                stats.evictions,
                stats.mapped_bypasses
            ),
            (8, 8, 0, 1)
        );
        assert_eq!(a.0, [1; 4]);
        drop(a);
        let c = cache.lease(key(8, 4), &[3; 4]).unwrap().unwrap();
        assert_eq!(b.0, [2; 4]);
        assert_eq!(c.0, [3; 4]);
        assert_eq!(cache.stats().unwrap().resident_bytes, 8);
        assert_eq!(cache.stats().unwrap().evictions, 1);
    }

    #[test]
    fn hits_share_bytes_and_lru_replaces_only_unleased_entries() {
        let cache = ExpertCache::new(8);
        let a = cache.lease(key(0, 4), &[1; 4]).unwrap().unwrap();
        let hit = cache.lease(key(0, 4), &[1; 4]).unwrap().unwrap();
        assert!(Arc::ptr_eq(&a, &hit));
        drop(a);
        drop(hit);
        drop(cache.lease(key(4, 4), &[2; 4]).unwrap());
        drop(cache.lease(key(0, 4), &[1; 4]).unwrap());
        drop(cache.lease(key(8, 4), &[3; 4]).unwrap());
        assert_eq!(cache.stats().unwrap().hits, 2);
        assert!(cache.state.lock().unwrap().entries.contains_key(&key(0, 4)));
        assert!(!cache.state.lock().unwrap().entries.contains_key(&key(4, 4)));
        assert!(cache.lease(key(16, 9), &[9; 9]).unwrap().is_none());
        assert!(cache.stats().unwrap().resident_bytes <= 8);
    }

    #[test]
    fn concurrent_misses_never_exceed_capacity_and_retained_leases_stay_valid() {
        let cache = Arc::new(ExpertCache::new(64));
        let barrier = Arc::new(std::sync::Barrier::new(8));
        let workers: Vec<_> = (0..8)
            .map(|i| {
                let cache = Arc::clone(&cache);
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    let lease = cache.lease(key(i * 32, 32), &[i as u8; 32]).unwrap();
                    barrier.wait();
                    assert!(cache.stats().unwrap().resident_bytes <= 64);
                    if let Some(lease) = lease {
                        assert_eq!(lease.0, [i as u8; 32]);
                    }
                })
            })
            .collect();
        for thread in workers {
            thread.join().unwrap();
        }
        assert!(cache.stats().unwrap().resident_bytes <= 64);
    }
    #[test]
    fn warmup_budget_and_read_failure_do_not_publish_partial_experts() {
        let cache = ExpertCache::new(12);
        let entries = [(key(0, 4), 4), (key(4, 4), 4), (key(8, 4), 4)];
        let mut calls = 0;
        let result = cache.warm_batch(&entries, |_, len| {
            calls += 1;
            if calls == 2 {
                anyhow::bail!("injected read error");
            }
            Ok(LoadedBytes {
                bytes: vec![9; len],
                method: ReadMethod::Memory,
                direct_fallback: false,
            })
        });
        assert!(result.is_err());
        assert_eq!(
            (
                cache.stats().unwrap().resident_bytes,
                cache.stats().unwrap().resident_entries
            ),
            (0, 0)
        );
        assert_eq!(cache.stats().unwrap().read_errors, 1);
        let oversized = [(key(0, 8), 8), (key(8, 8), 8)];
        assert!(
            cache
                .warm_batch(&oversized, |_, _| panic!("budget rejected before read"))
                .unwrap()
                .is_none()
        );
        let good = cache
            .warm_batch(&entries, |_, len| {
                Ok(LoadedBytes {
                    bytes: vec![3; len],
                    method: ReadMethod::Memory,
                    direct_fallback: false,
                })
            })
            .unwrap();
        assert_eq!(good, Some((3, 12)));
        assert_eq!(
            (
                cache.stats().unwrap().resident_bytes,
                cache.stats().unwrap().evictions
            ),
            (12, 0)
        );
    }
}
