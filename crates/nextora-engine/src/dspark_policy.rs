//! Per-request confidence calibration and latency-adaptive prefix scheduling.
//! Selection is a stopping rule: the decision to verify candidate i uses only
//! confidences up to i (which depend on already proposed earlier tokens), and
//! timing/calibration observations from previous blocks. It never ranks a
//! prefix using future-token confidences, which could bias sampled proposals.
use anyhow::{Result, ensure};
use clap::ValueEnum;
use serde::Serialize;
use serde_json::{Value, json};

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfidencePolicy {
    Fixed,
    Adaptive,
}
#[derive(Clone, Copy, Default)]
struct Cost {
    count: u64,
    seconds: f64,
}
#[derive(Clone, Copy, Default)]
struct Bin {
    count: u64,
    accepted: u64,
    probability_sum: f64,
    squared_error: f64,
}
pub(crate) struct Controller {
    mode: ConfidencePolicy,
    maximum: usize,
    threshold: f64,
    rounds: usize,
    costs: [Cost; 33],
    draft_cost: Cost,
    bins: [Bin; 10],
    selected_lengths: [usize; 33],
}
pub(crate) fn probability(logit: f32) -> Result<f64> {
    ensure!(logit.is_finite(), "nonfinite confidence logit");
    let x = logit as f64;
    Ok(if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    })
}
impl Controller {
    pub fn new(mode: ConfidencePolicy, maximum: usize, threshold: f32) -> Result<Self> {
        ensure!(
            (1..=32).contains(&maximum),
            "confidence scheduling requires a bounded block"
        );
        ensure!(
            threshold.is_finite() && (0.0..=1.0).contains(&threshold),
            "confidence threshold must be finite in [0,1]"
        );
        Ok(Self {
            mode,
            maximum,
            threshold: threshold as f64,
            rounds: 0,
            costs: [Cost::default(); 33],
            draft_cost: Cost::default(),
            bins: [Bin::default(); 10],
            selected_lengths: [0; 33],
        })
    }
    fn calibrated(&self, raw: f64) -> f64 {
        let b = &self.bins[((raw * 10.0) as usize).min(9)];
        // Two prior observations preserve the trained head before real data.
        (b.accepted as f64 + 2.0 * raw) / (b.count as f64 + 2.0)
    }
    fn estimate(&self, length: usize) -> f64 {
        let length = length.max(1).min(self.maximum);
        if self.costs[length].count > 0 {
            return self.costs[length].seconds;
        }
        let closest = (1..=self.maximum)
            .filter(|&i| self.costs[i].count > 0)
            .min_by_key(|&i| i.abs_diff(length));
        closest
            .map(|i| self.costs[i].seconds * length as f64 / i as f64)
            .unwrap_or(length as f64)
    }
    pub fn select(&mut self, logits: &[f32], limit: usize) -> Result<usize> {
        ensure!(
            limit <= self.maximum,
            "confidence prefix exceeds block limit"
        );
        if logits.is_empty() {
            ensure!(
                self.mode == ConfidencePolicy::Fixed && self.threshold == 0.0,
                "adaptive confidence requires a checkpoint confidence head"
            );
            self.selected_lengths[limit] += 1;
            return Ok(limit);
        }
        ensure!(logits.len() >= limit, "missing per-token confidence values");
        let probabilities: Vec<f64> = logits[..limit]
            .iter()
            .map(|&x| probability(x))
            .collect::<Result<_>>()?;
        let hard_limit = probabilities
            .iter()
            .position(|&p| p < self.threshold)
            .unwrap_or(limit);
        let mut selected = hard_limit;
        if self.mode == ConfidencePolicy::Adaptive && hard_limit > 0 {
            if self.rounds < self.maximum {
                // Explore lengths independently of the current candidate IDs.
                selected = hard_limit.min(1 + self.rounds % self.maximum);
            } else {
                selected = 1;
                let mut reward = 1.0;
                let mut accepted_prefix = self.calibrated(probabilities[0]);
                let mut cost = self.estimate(1) + self.draft_cost.seconds;
                for length in 2..=hard_limit {
                    let next_cost = (self.estimate(length) + self.draft_cost.seconds).max(cost);
                    let next_reward = reward + accepted_prefix;
                    if next_reward / next_cost < reward / cost {
                        break;
                    }
                    selected = length;
                    reward = next_reward;
                    cost = next_cost;
                    accepted_prefix *= self.calibrated(probabilities[length - 1]);
                }
            }
        }
        self.selected_lengths[selected] += 1;
        Ok(selected)
    }
    pub fn observe_acceptance(&mut self, logit: f32, accepted: bool) -> Result<()> {
        let p = probability(logit)?;
        let bin = &mut self.bins[((p * 10.0) as usize).min(9)];
        bin.count = bin.count.saturating_add(1);
        bin.accepted = bin.accepted.saturating_add(u64::from(accepted));
        bin.probability_sum += p;
        bin.squared_error += (p - if accepted { 1.0 } else { 0.0 }).powi(2);
        Ok(())
    }
    pub fn observe_cost(
        &mut self,
        inputs: usize,
        verify_seconds: f64,
        draft_seconds: Option<f64>,
    ) -> Result<()> {
        ensure!(
            (1..=self.maximum).contains(&inputs),
            "invalid profiled verification length"
        );
        ensure!(
            verify_seconds.is_finite() && verify_seconds >= 0.0,
            "invalid verification duration"
        );
        fn update(cost: &mut Cost, seconds: f64) {
            let seconds = seconds.max(1e-9);
            cost.seconds = if cost.count == 0 {
                seconds
            } else {
                0.8 * cost.seconds + 0.2 * seconds
            };
            cost.count = cost.count.saturating_add(1);
        }
        update(&mut self.costs[inputs], verify_seconds);
        if let Some(seconds) = draft_seconds {
            ensure!(
                seconds.is_finite() && seconds >= 0.0,
                "invalid draft duration"
            );
            update(&mut self.draft_cost, seconds);
        }
        self.rounds = self.rounds.saturating_add(1);
        Ok(())
    }
    pub fn report(&self) -> Value {
        let observations: u64 = self.bins.iter().map(|b| b.count).sum();
        let ece = if observations == 0 {
            None
        } else {
            Some(
                self.bins
                    .iter()
                    .map(|b| (b.probability_sum - b.accepted as f64).abs())
                    .sum::<f64>()
                    / observations as f64,
            )
        };
        let brier = if observations == 0 {
            None
        } else {
            Some(self.bins.iter().map(|b| b.squared_error).sum::<f64>() / observations as f64)
        };
        json!({"policy":self.mode,"threshold":self.threshold,"rounds":self.rounds,
            "selection":"causal_confidence_prefix_with_prior_block_timing",
            "cost_source":"observed_target_verification_wall_time_including_contention",
            "profiling_rounds_completed":self.rounds.min(self.maximum),
            "measured_lengths":(1..=self.maximum).filter(|&i|self.costs[i].count>0).collect::<Vec<_>>(),
            "verification_costs":(1..=self.maximum).map(|i|json!({"inputs":i,
                "observations":self.costs[i].count,
                "ewma_seconds":if self.costs[i].count>0 {Some(self.costs[i].seconds)} else {None}})).collect::<Vec<_>>(),
            "draft_cost_ewma_seconds":if self.draft_cost.count>0 {Some(self.draft_cost.seconds)} else {None},
            "selected_prefix_counts":self.selected_lengths[..=self.maximum],
            "calibration":{"observations":observations,"expected_calibration_error":ece,"brier_score":brier,
                "bins":self.bins.iter().enumerate().map(|(i,b)|json!({"index":i,"observations":b.count,
                    "accepted":b.accepted,"probability_sum":b.probability_sum})).collect::<Vec<_>>()},
            "scope":"single-request online calibration and latency adaptation; no claim of a global multi-request scheduler"})
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn logit(p: f64) -> f32 {
        (p / (1.0 - p)).ln() as f32
    }
    #[test]
    fn fixed_threshold_stops_at_first_failure() {
        let mut c = Controller::new(ConfidencePolicy::Fixed, 4, 0.5).unwrap();
        assert_eq!(
            c.select(&[logit(0.9), logit(0.2), logit(0.99), logit(0.99)], 4)
                .unwrap(),
            1
        );
        assert!(c.select(&[f32::NAN], 1).is_err());
    }
    #[test]
    fn measured_cost_and_empirical_confidence_change_the_prefix() {
        let mut c = Controller::new(ConfidencePolicy::Adaptive, 4, 0.0).unwrap();
        for n in 1..=4 {
            c.observe_cost(n, 1.0 + 0.1 * n as f64, Some(0.1)).unwrap();
        }
        let confidence = [logit(0.9); 4];
        assert_eq!(c.select(&confidence, 4).unwrap(), 4);
        for _ in 0..100 {
            c.observe_acceptance(logit(0.9), false).unwrap();
        }
        assert_eq!(c.select(&confidence, 4).unwrap(), 1);
        assert_eq!(c.report()["calibration"]["observations"], 100);
        let mut linear = Controller::new(ConfidencePolicy::Adaptive, 4, 0.0).unwrap();
        for n in 1..=4 {
            linear.observe_cost(n, n as f64, Some(0.0)).unwrap();
        }
        assert_eq!(linear.select(&confidence, 4).unwrap(), 1);
    }
    #[test]
    fn future_confidences_cannot_resurrect_a_stopped_prefix() {
        let mut c = Controller::new(ConfidencePolicy::Adaptive, 4, 0.0).unwrap();
        for n in 1..=4 {
            c.observe_cost(n, n as f64, Some(0.0)).unwrap();
        }
        assert_eq!(
            c.select(&[logit(0.1), logit(0.1), logit(0.1), logit(0.1)], 4)
                .unwrap(),
            1
        );
        assert_eq!(
            c.select(&[logit(0.1), logit(0.999), logit(0.999), logit(0.999)], 4)
                .unwrap(),
            1
        );
    }
}
