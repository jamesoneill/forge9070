//! Distribution-preserving speculative sampling for the native CLI experiments.
//! The acceptance probability is min(1, p[token]/q[token]); a rejection draws
//! from normalized max(p-q,0). See Leviathan et al., ICML 2023, Appendix A.1:
//! https://proceedings.mlr.press/v202/leviathan23a.html
use anyhow::{Result, ensure};
use serde::Serialize;

#[derive(Clone, Copy, Debug, Serialize)]
pub(crate) struct Sampling {
    pub temperature: f64,
    pub top_p: f64,
    /// Zero retains the full vocabulary.
    pub top_k: usize,
}
impl Default for Sampling {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
        }
    }
}
impl Sampling {
    pub fn validate(self) -> Result<()> {
        ensure!(
            self.temperature.is_finite() && (0.0..=2.0).contains(&self.temperature),
            "temperature must be finite in [0,2]"
        );
        ensure!(
            self.top_p.is_finite() && self.top_p > 0.0 && self.top_p <= 1.0,
            "top-p must be finite in (0,1]"
        );
        ensure!(
            self.top_k <= 2_000_000,
            "top-k exceeds the supported vocabulary bound"
        );
        Ok(())
    }
    pub fn is_greedy(self) -> bool {
        self.temperature == 0.0
    }
    pub fn distribution(self, logits: &[f32]) -> Result<Vec<f64>> {
        self.validate()?;
        ensure!(
            !logits.is_empty() && logits.len() <= 2_000_000 && logits.iter().all(|x| x.is_finite()),
            "invalid sampling logits"
        );
        let best = crate::runtime::greedy(logits)? as usize;
        let mut probabilities = vec![0.0; logits.len()];
        if self.is_greedy() {
            probabilities[best] = 1.0;
            return Ok(probabilities);
        }
        let maximum = logits[best] as f64;
        for (p, &logit) in probabilities.iter_mut().zip(logits) {
            *p = ((logit as f64 - maximum) / self.temperature).exp();
        }
        if self.top_k > 0 || self.top_p < 1.0 {
            let mut order: Vec<_> = (0..logits.len()).collect();
            // Finite signed zero logits compare equal, like the greedy path.
            order.sort_unstable_by(|&a, &b| {
                logits[b].partial_cmp(&logits[a]).unwrap().then(a.cmp(&b))
            });
            let k = if self.top_k == 0 {
                order.len()
            } else {
                self.top_k.min(order.len())
            };
            let mass: f64 = order[..k].iter().map(|&i| probabilities[i]).sum();
            let mut retained = 0.0;
            let mut end = 0;
            for &i in &order[..k] {
                retained += probabilities[i];
                end += 1;
                if retained >= mass * self.top_p {
                    break;
                }
            }
            for &i in &order[end..] {
                probabilities[i] = 0.0;
            }
        }
        normalize(&mut probabilities)?;
        Ok(probabilities)
    }
}

fn normalize(weights: &mut [f64]) -> Result<()> {
    ensure!(
        !weights.is_empty() && weights.iter().all(|&p| p.is_finite() && p >= 0.0),
        "invalid probability weights"
    );
    let total: f64 = weights.iter().sum();
    ensure!(
        total.is_finite() && total > 0.0,
        "probability distribution has no finite positive mass"
    );
    for p in weights {
        *p /= total;
    }
    Ok(())
}

/// SplitMix64, identical integer operations on every platform. Independent
/// stream seeds separate proposal draws from target/acceptance draws. This is
/// a reproducibility PRNG, not a cryptographic primitive.
#[derive(Clone, Debug)]
pub(crate) struct Rng {
    state: u64,
}
impl Rng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }
    pub fn uniform(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^= z >> 31;
        (z >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
    pub fn draw(&mut self, probabilities: &[f64]) -> Result<u32> {
        ensure!(
            !probabilities.is_empty()
                && probabilities.len() <= u32::MAX as usize
                && probabilities.iter().all(|&p| p.is_finite() && p >= 0.0),
            "invalid draw probabilities"
        );
        let total: f64 = probabilities.iter().sum();
        ensure!(total.is_finite() && total > 0.0, "empty draw mass");
        let mut pick = self.uniform() * total;
        let mut last_positive = 0;
        for (i, &p) in probabilities.iter().enumerate() {
            if p > 0.0 {
                last_positive = i as u32;
                if pick < p {
                    return Ok(i as u32);
                }
                pick -= p;
            }
        }
        // Floating-point subtraction can leave a tiny positive tail.
        Ok(last_positive)
    }
}

pub(crate) fn residual(target: &[f64], draft: &[f64]) -> Result<Vec<f64>> {
    check_pair(target, draft)?;
    let mut weights: Vec<_> = target
        .iter()
        .zip(draft)
        .map(|(&p, &q)| (p - q).max(0.0))
        .collect();
    normalize(&mut weights)?;
    Ok(weights)
}
fn check_pair(target: &[f64], draft: &[f64]) -> Result<()> {
    ensure!(
        !target.is_empty() && target.len() == draft.len(),
        "probability geometry differs"
    );
    for distribution in [target, draft] {
        ensure!(
            distribution.iter().all(|&p| p.is_finite() && p >= 0.0),
            "probabilities must be finite and nonnegative"
        );
        let sum: f64 = distribution.iter().sum();
        ensure!(
            (sum - 1.0).abs() <= 1e-10,
            "acceptance requires normalized distributions"
        );
    }
    Ok(())
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Decision {
    Accept,
    Correct(u32),
}
pub(crate) fn accept_or_correct(
    target: &[f64],
    draft: &[f64],
    candidate: u32,
    rng: &mut Rng,
) -> Result<Decision> {
    check_pair(target, draft)?;
    let index = candidate as usize;
    ensure!(
        index < draft.len() && draft[index] > 0.0,
        "candidate is outside the proposal distribution's support"
    );
    if target[index] >= draft[index] || rng.uniform() < target[index] / draft[index] {
        return Ok(Decision::Accept);
    }
    Ok(Decision::Correct(rng.draw(&residual(target, draft)?)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn close(a: f64, b: f64) {
        assert!((a - b).abs() < 2e-12, "{a} != {b}");
    }

    #[test]
    fn temperature_top_k_top_p_order_ties_and_extremes() {
        let s = Sampling {
            temperature: 1.0,
            top_p: 0.6,
            top_k: 3,
        };
        let p = s.distribution(&[0.0, 0.0, 0.0, 0.0]).unwrap();
        assert_eq!(p, vec![0.5, 0.5, 0.0, 0.0]);
        let p = Sampling {
            temperature: 0.5,
            top_p: 1.0,
            top_k: 0,
        }
        .distribution(&[0.0, 1.0, 2.0])
        .unwrap();
        let z = (-4.0f64).exp() + (-2.0f64).exp() + 1.0;
        close(p[0], (-4.0f64).exp() / z);
        close(p[2], 1.0 / z);
        assert_eq!(
            Sampling::default().distribution(&[2.0, 2.0, 1.0]).unwrap(),
            vec![1.0, 0.0, 0.0]
        );
        assert_eq!(
            Sampling {
                temperature: 1.0,
                top_p: 1.0,
                top_k: 1
            }
            .distribution(&[-0.0, 0.0])
            .unwrap(),
            vec![1.0, 0.0]
        );
        let p = Sampling {
            temperature: 0.00001,
            top_p: 1.0,
            top_k: 0,
        }
        .distribution(&[-f32::MAX, f32::MAX])
        .unwrap();
        assert_eq!(p, [0.0, 1.0]);
        for s in [
            Sampling {
                temperature: f64::NAN,
                ..Sampling::default()
            },
            Sampling {
                top_p: 0.0,
                ..Sampling::default()
            },
        ] {
            assert!(s.validate().is_err());
        }
        assert!(s.distribution(&[f32::NAN]).is_err());
    }

    #[test]
    fn analytic_acceptance_mass_plus_residual_equals_target_for_every_token() {
        for (p, q) in [
            (vec![0.1, 0.2, 0.7], vec![0.6, 0.3, 0.1]),
            (vec![0.0, 0.25, 0.75], vec![0.75, 0.25, 0.0]),
            (vec![1.0, 0.0, 0.0], vec![0.0, 0.0, 1.0]),
            (vec![0.50000000001, 0.49999999999], vec![0.5, 0.5]),
        ] {
            let accepted: f64 = p.iter().zip(&q).map(|(&a, &b)| f64::min(a, b)).sum();
            let r = residual(&p, &q).unwrap();
            for i in 0..p.len() {
                close(p[i].min(q[i]) + (1.0 - accepted) * r[i], p[i]);
            }
        }
    }

    #[test]
    fn rejection_sampling_matches_target_histogram_with_different_proposal_support() {
        let p = [0.15, 0.25, 0.60];
        let q = [0.8, 0.2, 0.0];
        let mut proposal_rng = Rng::new(10);
        let mut target_rng = Rng::new(99);
        let mut counts = [0usize; 3];
        for _ in 0..100_000 {
            let candidate = proposal_rng.draw(&q).unwrap();
            let output = match accept_or_correct(&p, &q, candidate, &mut target_rng).unwrap() {
                Decision::Accept => candidate,
                Decision::Correct(token) => token,
            };
            counts[output as usize] += 1;
        }
        for i in 0..3 {
            assert!(
                (counts[i] as f64 / 100_000.0 - p[i]).abs() < 0.006,
                "{counts:?}"
            );
        }
    }

    #[test]
    fn identical_distributions_accept_and_invalid_support_is_rejected() {
        let mut rng = Rng::new(0);
        assert_eq!(
            accept_or_correct(&[0.4, 0.6], &[0.4, 0.6], 1, &mut rng).unwrap(),
            Decision::Accept
        );
        assert!(accept_or_correct(&[0.4, 0.6], &[0.0, 1.0], 0, &mut rng).is_err());
        assert!(accept_or_correct(&[0.2, 0.2], &[0.4, 0.6], 1, &mut rng).is_err());
        let mut a = Rng::new(123);
        let mut b = Rng::new(123);
        for _ in 0..100 {
            assert_eq!(a.draw(&[0.2, 0.8]).unwrap(), b.draw(&[0.2, 0.8]).unwrap());
        }
    }
}
