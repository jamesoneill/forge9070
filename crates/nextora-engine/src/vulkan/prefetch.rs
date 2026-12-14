//! Opportunistic bounded MoE host-cache prefetch, driven by observed router IDs.
//! Prediction never changes model routing or the set of evaluated experts.
use crate::gguf::Gguf;
use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
        mpsc::{SyncSender, Receiver, TrySendError, sync_channel},
    },
};

const MIN_OBSERVATIONS: u32 = 16;
const SCHEDULE_EVERY_DECODE_TOKENS: usize = 32;
// Halve stale observations so a changed workload can displace old hotspots.
const HISTORY_LIMIT: u32 = 128;
const STREAM_INTERVAL: usize = 4;
const ONE_REQUEST_CAPACITY: usize = 1;

#[derive(Debug)]
struct Forecast {
    counts: Vec<Vec<u32>>,
    samples: Vec<u32>,
    cursor: usize,
    last_hint: Vec<Option<usize>>,
}

impl Forecast {
    fn new(layers: usize, experts: usize) -> Self {
        Self { counts: vec![vec![0; experts]; layers], samples: vec![0; layers], cursor: 0, last_hint: vec![None; layers] }
    }

    fn observe(&mut self, layer: usize, selected: &[(usize, f32)]) {
        let Some(counts) = self.counts.get_mut(layer) else { return };
        if self.samples[layer] >= HISTORY_LIMIT {
            for count in counts.iter_mut() { *count /= 2; }
            self.samples[layer] /= 2;
        }
        self.samples[layer] += 1;
        for &(id, _) in selected {
            if let Some(count) = counts.get_mut(id) {
                *count = count.saturating_add(1);
            }
        }
    }

    fn prediction(&mut self, rotate: bool) -> Option<(usize, usize)> {
        if self.counts.is_empty() { return None }
        // Round-robin prevents fast layers from starving other layers.
        for _ in 0..self.counts.len() {
            let layer = self.cursor % self.counts.len();
            self.cursor = (layer + 1) % self.counts.len();
            let samples = self.samples[layer];
            if samples < MIN_OBSERVATIONS { continue }
            let previous = self.last_hint[layer];
            // An NVMe stream can warm a second frequent route instead of
            // resubmitting the same already-resident triplet on every pass.
            let candidate = self.counts[layer].iter().copied().enumerate()
                .filter(|&(_, count)| count.saturating_mul(4) >= samples)
                .max_by_key(|&(id, count)| {
                    (!rotate || previous != Some(id), count, std::cmp::Reverse(id))
                });
            if let Some((id, _)) = candidate {
                return Some((layer, id));
            }
        }
        None
    }
}

#[derive(Debug, Default)]
pub(super) struct Counts {
    pub(super) scheduled: AtomicU64,
    pub(super) busy_skips: AtomicU64,
    pub(super) completed: AtomicU64,
    pub(super) bytes_loaded: AtomicU64,
    pub(super) budget_skips: AtomicU64,
    pub(super) errors: AtomicU64,
}

#[derive(Debug)]
pub(super) struct Prefetcher {
    forecast: Mutex<Forecast>,
    sender: Option<SyncSender<(usize, usize)>>,
    pub(super) enabled: bool,
    pub(super) streaming: bool,
    thread: Option<std::thread::JoinHandle<()>>,
    pub(super) counts: Arc<Counts>,
}

fn worker(source: Arc<Gguf>, receiver: Receiver<(usize, usize)>, counts: Arc<Counts>) {
    while let Ok((layer, expert)) = receiver.recv() {
        match source.prefetch_expert_triplet(layer, expert) {
            Ok(Some((_, bytes))) => {
                counts.completed.fetch_add(1, Ordering::Relaxed);
                counts.bytes_loaded.fetch_add(bytes as u64, Ordering::Relaxed);
            }
            Ok(None) => {
                counts.budget_skips.fetch_add(1, Ordering::Relaxed);
            }
            Err(_) => {
                // Opportunistic hints never fail user requests.
                counts.errors.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

fn prefetch_enabled(value: Option<&str>) -> bool {
    value.is_some_and(|value| {
        matches!(value.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on")
    })
}

impl Drop for Prefetcher {
    fn drop(&mut self) {
        // A detached reader otherwise keeps the GGUF mapping and its owned
        // cache alive after an unload. The receiver has exactly one sender.
        drop(self.sender.take());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl Prefetcher {
    pub(super) fn new(source: Arc<Gguf>, layers: usize, experts: usize) -> Self {
        // Explicit opt-in while target-device speed and contention remain
        // unverified. A merge must never silently introduce disk activity.
        let streaming = prefetch_enabled(std::env::var("NEXTORA_MOE_NVME_STREAM").ok().as_deref());
        let requested = streaming || prefetch_enabled(std::env::var("NEXTORA_MOE_PREFETCH").ok().as_deref());
        let counts = Arc::new(Counts::default());
        let (sender, thread) = if requested && layers != 0 && experts != 0 {
            let (sender, receiver) = sync_channel(ONE_REQUEST_CAPACITY);
            let worker_counts = Arc::clone(&counts);
            match std::thread::Builder::new().name("nextora-moe-io".into())
                .spawn(move || worker(source, receiver, worker_counts))
            {
                Ok(handle) => (Some(sender), Some(handle)),
                Err(_) => {
                    counts.errors.fetch_add(1, Ordering::Relaxed);
                    (None, None)
                }
            }
        } else {
            (None, None)
        };
        let enabled = sender.is_some();
        let forecast = Forecast::new(if enabled { layers } else { 0 }, experts);
        Self { forecast: Mutex::new(forecast), sender, thread, enabled, streaming: enabled && streaming, counts }
    }

    pub(super) fn observe(&self, layer: usize, selected: &[(usize, f32)], decode: bool) {
        if !self.enabled || !decode { return }
        if let Ok(mut forecast) = self.forecast.lock() {
            forecast.observe(layer, selected);
        }
    }

    pub(super) fn schedule(&self, position: usize, decode: bool) {
        let interval = if self.streaming { STREAM_INTERVAL } else { SCHEDULE_EVERY_DECODE_TOKENS };
        if !decode || position % interval != 0 { return }
        let Some(sender) = &self.sender else { return };
        let Ok(mut forecast) = self.forecast.lock() else { return };
        if let Some((layer, expert)) = forecast.prediction(self.streaming) {
            match sender.try_send((layer, expert)) {
                Ok(()) => {
                    forecast.last_hint[layer] = Some(expert);
                    self.counts.scheduled.fetch_add(1, Ordering::Relaxed);
                }
                Err(TrySendError::Full(_)) => {
                    self.counts.busy_skips.fetch_add(1, Ordering::Relaxed);
                }
                Err(TrySendError::Disconnected(_)) => {
                    self.counts.errors.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn background_disk_prefetch_requires_explicit_opt_in() {
        assert!(!prefetch_enabled(None));
        for value in ["", "0", "false", "off", "unexpected"] {
            assert!(!prefetch_enabled(Some(value)));
        }
        for value in ["1", "true", "on", "TRUE", " On "] {
            assert!(prefetch_enabled(Some(value)));
        }
    }

    #[test]
    fn routing_hotspots_need_repeated_evidence() {
        let mut model = Forecast::new(2, 10);
        for i in 0..15 {
            model.observe(0, &[(if i % 2 == 0 { 2 } else { 3 }, 1.0)]);
        }
        assert!(model.prediction(false).is_none());
        model.observe(0, &[(2, 1.0)]);
        assert_eq!(model.prediction(false), Some((0, 2)));
    }

    #[test]
    fn equal_hotspots_have_stable_lowest_id_tie_break() {
        let mut model = Forecast::new(1, 6);
        for _ in 0..32 { model.observe(0, &[(4, 0.5), (1, 0.5)]); }
        assert_eq!(model.prediction(false), Some((0, 1)));
    }

    #[test]
    fn stream_rotates_only_between_frequent_experts_and_forgets_old_routes() {
        let mut model = Forecast::new(1, 6);
        for _ in 0..128 {
            model.observe(0, &[(0, 0.6), (2, 0.4)]);
        }
        assert_eq!(model.prediction(true), Some((0, 0)));
        model.last_hint[0] = Some(0);
        assert_eq!(model.prediction(true), Some((0, 2)));
        model.last_hint[0] = Some(2);
        for _ in 0..192 { model.observe(0, &[(4, 1.0)]); }
        assert_eq!(model.prediction(true), Some((0, 4)));
        model.last_hint[0] = Some(4);
        assert_eq!(model.prediction(true), Some((0, 4)));
    }

    #[test]
    fn busy_stream_does_not_advance_the_accepted_hint() {
        let (sender, receiver) = sync_channel(1);
        let prefetch = Prefetcher {
            forecast: Mutex::new(Forecast::new(1, 2)), sender: Some(sender), thread: None,
            enabled: true, streaming: true, counts: Arc::new(Counts::default()),
        };
        for _ in 0..16 { prefetch.observe(0, &[(0, 0.5), (1, 0.5)], true); }
        prefetch.schedule(16, true);
        prefetch.schedule(20, true);
        assert_eq!(prefetch.counts.busy_skips.load(Ordering::Relaxed), 1);
        assert_eq!(receiver.try_recv().unwrap(), (0, 0));
        prefetch.schedule(24, true);
        assert_eq!(receiver.try_recv().unwrap(), (0, 1));
    }

    #[test]
    fn dropping_prefetcher_closes_the_channel_and_joins_the_reader() {
        let (sender, receiver) = sync_channel(1);
        let counts = Arc::new(Counts::default());
        let observed = Arc::clone(&counts);
        let thread = std::thread::spawn(move || {
            while receiver.recv().is_ok() {}
            observed.completed.fetch_add(1, Ordering::Relaxed);
        });
        let worker = Prefetcher {
            forecast: Mutex::new(Forecast::new(1, 1)),
            sender: Some(sender), thread: Some(thread), enabled: true,
            streaming: true, counts: Arc::clone(&counts),
        };
        drop(worker);
        assert_eq!(counts.completed.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn no_prediction_for_sparse_random_routes_or_unseen_layers() {
        let mut model = Forecast::new(2, 128);
        for id in 0..32 { model.observe(0, &[(id, 1.0)]); }
        assert_eq!(model.prediction(false), None);
        assert_eq!(Forecast::new(0, 0).prediction(false), None);
    }
}
