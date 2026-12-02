//! Bounded, deterministic routing policy. Scores are supplied by a trusted
//! local caller; this module does not run a classifier or calibrate its scores.
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Candidate {
    pub model: String,
    pub score: f64,
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionRequest {
    pub candidates: Vec<Candidate>,
    pub fallback: String,
    #[serde(default = "threshold")]
    pub min_score: f64,
    #[serde(default = "margin")]
    pub min_margin: f64,
}
fn threshold() -> f64 { 0.8 }
fn margin() -> f64 { 0.1 }
#[derive(Debug, Serialize)]
pub struct Decision {
    pub model: String,
    pub reason: &'static str,
    pub score: f64,
    pub margin: f64,
    pub loaded: bool,
    pub requires_load: bool,
    pub policy: &'static str,
}
pub fn decide(
    mut request: DecisionRequest,
    catalogue: &BTreeSet<String>,
    active: Option<&str>,
) -> Result<Decision, &'static str> {
    let valid_score = |v: f64| v.is_finite() && (0.0..=1.0).contains(&v);
    if !valid_score(request.min_score) || !valid_score(request.min_margin) {
        return Err("thresholds must be finite and in 0..=1");
    }
    if !catalogue.contains(&request.fallback) {
        return Err("fallback must be an exact catalogue model ID");
    }
    if request.candidates.is_empty() || request.candidates.len() > 64 {
        return Err("provide 1..=64 candidates");
    }
    let mut seen = BTreeSet::new();
    for candidate in &request.candidates {
        if !catalogue.contains(&candidate.model) || !seen.insert(candidate.model.as_str())
            || !valid_score(candidate.score) {
            return Err("candidates require unique catalogue IDs and finite scores in 0..=1");
        }
    }
    request.candidates.sort_by(|a,b| b.score.total_cmp(&a.score).then_with(|| a.model.cmp(&b.model)));
    let best = &request.candidates[0];
    let runner_up = request.candidates.get(1).map_or(0.0, |c| c.score);
    let gap = best.score - runner_up;
    let (model, reason) = if best.score < request.min_score {
        (request.fallback, "below_score_threshold")
    } else if gap <= 0.0 || gap < request.min_margin {
        (request.fallback, "ambiguous_scores")
    } else {
        (best.model.clone(), "highest_score")
    };
    let loaded = active == Some(model.as_str());
    Ok(Decision { model, reason, score: best.score, margin: gap, loaded,
        requires_load: !loaded, policy: "caller_scores_v1" })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn run(a: f64, b: f64) -> Decision {
        let catalogue = ["tiny", "large"].into_iter().map(str::to_owned).collect();
        decide(DecisionRequest {
            candidates: vec![Candidate { model: "tiny".into(), score: a },
                Candidate { model: "large".into(), score: b }],
            fallback: "large".into(), min_score: 0.8, min_margin: 0.1,
        }, &catalogue, Some("tiny")).unwrap()
    }
    #[test]
    fn confident_route() {
        let d = run(0.95, 0.2);
        assert_eq!(d.model, "tiny");
        assert!(d.loaded);
        assert!(!d.requires_load);
    }
    #[test]
    fn uncertain_routes_escalate() {
        for (a,b) in [(0.7,0.2),(0.95,0.94),(0.95,0.95)] {
            let d = run(a,b);
            assert_eq!(d.model, "large");
            assert!(d.requires_load);
        }
    }
    #[test]
    fn rejects_unknown_duplicate_and_nan() {
        let catalogue = ["tiny"].into_iter().map(str::to_owned).collect();
        for candidates in [
            vec![Candidate { model: "other".into(), score: 0.9 }],
            vec![Candidate { model: "tiny".into(), score: f64::NAN }],
            vec![Candidate { model: "tiny".into(), score: 0.9 },
                 Candidate { model: "tiny".into(), score: 0.1 }],
        ] {
            assert!(decide(DecisionRequest { candidates, fallback: "tiny".into(),
                min_score: 0.8, min_margin: 0.1 }, &catalogue, None).is_err());
        }
    }
}
