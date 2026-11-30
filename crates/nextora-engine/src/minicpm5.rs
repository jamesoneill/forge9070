//! MiniCPM5 routing reference, based on documented GGUF semantics.
//! Reference: https://github.com/ggml-org/llama.cpp/pull/32644
use anyhow::{Result, ensure};
const MIN_SELECTED_SUM: f32 = 1.0 / 16384.0;

pub(crate) fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 { 1.0 / (1.0 + (-x).exp()) }
    else { let e = x.exp(); e / (1.0 + e) }
}
pub(crate) fn route(logits: &[f32], bias: &[f32], k: usize, normalize: bool, scale: f32,
    selected: &mut Vec<(usize, f32)>, probabilities: &mut Vec<f32>) -> Result<()> {
    ensure!(logits.len() == bias.len() && k > 0 && k <= logits.len()
        && scale.is_finite() && scale > 0.0, "invalid MiniCPM5 routing geometry");
    crate::math::finite(logits, "router logits")?;
    crate::math::finite(bias, "selection bias")?;
    probabilities.clear();
    probabilities.extend(logits.iter().map(|&x| sigmoid(x)));
    selected.clear();
    selected.extend(probabilities.iter().zip(bias).enumerate().map(|(i, (&p, &b))| (i, p+b)));
    ensure!(selected.iter().all(|x| x.1.is_finite()), "nonfinite selection score");
    selected.sort_unstable_by(|a,b| if a.1 == b.1 { a.0.cmp(&b.0) } else { b.1.total_cmp(&a.1) });
    selected.truncate(k);
    let sum = selected.iter().map(|x| probabilities[x.0]).sum::<f32>();
    let denominator = if normalize { sum.max(MIN_SELECTED_SUM) } else { 1.0 };
    for (index, weight) in selected { *weight = probabilities[*index] / denominator * scale; }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn minicpm5_bias_changes_selection_not_weight() {
        let mut s = vec![]; let mut p = vec![];
        route(&[0., 2., -2.], &[0., 0., 2.], 2, true, 2., &mut s, &mut p).unwrap();
        assert_eq!(s.iter().map(|x| x.0).collect::<Vec<_>>(), vec![2, 1]);
        assert!((s[0].1 - 2. * sigmoid(-2.)).abs() < 1e-6);
        assert!((s.iter().map(|x| x.1).sum::<f32>() - 2.).abs() < 1e-6);
        route(&[0., 0.], &[0., 0.], 1, false, 3., &mut s, &mut p).unwrap();
        assert_eq!(s, vec![(0, 1.5)]);
    }
    #[test]
    fn minicpm5_tiny_probability_clamp_and_saturated_sigmoid() {
        let mut s = vec![]; let mut p = vec![];
        route(&[-30., -31.], &[0., 0.], 2, true, 1.7, &mut s, &mut p).unwrap();
        assert!((s[0].1 - sigmoid(-30.) / MIN_SELECTED_SUM * 1.7).abs() < 1e-12);
        assert!(s.iter().map(|x| x.1).sum::<f32>() < 1e-6);
        route(&[f32::MAX, -f32::MAX], &[0., 0.], 2, false, 2., &mut s, &mut p).unwrap();
        assert_eq!(p, vec![1., 0.]);
        assert_eq!(s, vec![(0, 2.), (1, 0.)]);
    }
    #[test]
    fn minicpm5_invalid_router_inputs_fail_closed() {
        let mut s = vec![]; let mut p = vec![];
        for logits in [vec![f32::NAN], vec![f32::INFINITY]] {
            assert!(route(&logits, &[0.], 1, true, 1., &mut s, &mut p).is_err());
        }
        assert!(route(&[0.], &[f32::NAN], 1, true, 1., &mut s, &mut p).is_err());
        for scale in [0., -1., f32::INFINITY] {
            assert!(route(&[0.], &[0.], 1, true, scale, &mut s, &mut p).is_err());
        }
        assert!(route(&[0.], &[], 1, true, 1., &mut s, &mut p).is_err());
        assert!(route(&[0.], &[0.], 0, true, 1., &mut s, &mut p).is_err());
        assert!(route(&[0.], &[0.], 2, true, 1., &mut s, &mut p).is_err());
    }
}
