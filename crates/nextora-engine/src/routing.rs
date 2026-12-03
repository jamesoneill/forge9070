//! Native label-scoring policy. Probabilities are model scores over the supplied
//! options, not measured task success rates. Uncertain decisions use a configured
//! fallback. No keyword heuristic or caller-supplied score is called a classifier.
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

fn default_alias() -> String {
    "auto".into()
}
fn default_tokens() -> usize {
    2048
}
fn default_probability() -> f64 {
    0.8
}
fn default_margin() -> f64 {
    0.1
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Route {
    pub model: String,
    pub description: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionConfig {
    #[serde(default = "default_alias")]
    pub alias: String,
    pub model: String,
    pub label_profile: String,
    pub instruction: String,
    pub routes: Vec<Route>,
    pub fallback: String,
    #[serde(default = "default_tokens")]
    pub max_input_tokens: usize,
    #[serde(default = "default_probability")]
    pub min_probability: f64,
    #[serde(default = "default_margin")]
    pub min_margin: f64,
}
impl DecisionConfig {
    pub fn validate(&self, catalogue: &BTreeSet<&str>) -> Result<()> {
        ensure!(
            !self.alias.is_empty()
                && self.alias.len() <= 256
                && !catalogue.contains(self.alias.as_str()),
            "decision alias must be nonempty and distinct from exact model IDs"
        );
        ensure!(
            catalogue.contains(self.model.as_str()),
            "decision model must be an exact registered ID"
        );
        ensure!(
            catalogue.contains(self.fallback.as_str()) && self.fallback != self.model,
            "decision fallback must be an exact registered generation model ID"
        );
        ensure!(
            (2..=256).contains(&self.routes.len()),
            "decision requires 2..=256 routes"
        );
        ensure!(
            (1..=32768).contains(&self.max_input_tokens),
            "decision token limit must be in 1..=32768"
        );
        ensure!(
            !self.instruction.is_empty() && self.instruction.len() <= 32768,
            "decision instruction requires 1..=32768 bytes"
        );
        ensure!(
            !self.label_profile.is_empty() && self.label_profile.len() <= 32768,
            "decision requires a local label profile path"
        );
        for x in [self.min_probability, self.min_margin] {
            ensure!(
                x.is_finite() && (0.0..=1.0).contains(&x),
                "decision thresholds must be finite probabilities"
            );
        }
        let mut seen = BTreeSet::new();
        for route in &self.routes {
            ensure!(
                catalogue.contains(route.model.as_str())
                    && route.model != self.model
                    && seen.insert(route.model.as_str()),
                "decision routes require distinct exact generation model IDs"
            );
            ensure!(
                !route.description.is_empty() && route.description.len() <= 8192,
                "decision route descriptions require 1..=8192 bytes"
            );
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct LabelProfile {
    pub contract_id: String,
    pub status: String,
    pub labels: Vec<String>,
    pub token_ids: Vec<u32>,
}
impl LabelProfile {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.contract_id == "oss-new256-ascii-v1" && self.status == "verified",
            "decision profile must declare the verified oss-new256-ascii-v1 contract"
        );
        ensure!(
            self.labels.len() == 256 && self.token_ids.len() == 256,
            "decision profile requires exactly 256 labels and token IDs"
        );
        ensure!(
            self.token_ids.iter().collect::<BTreeSet<_>>().len() == 256,
            "decision profile token IDs must be unique"
        );
        ensure!(
            self.labels.iter().collect::<BTreeSet<_>>().len() == 256
                && self.labels.iter().all(
                    |x| (1..=2).contains(&x.len()) && x.bytes().all(|b| b.is_ascii_uppercase())
                ),
            "decision profile requires distinct one- or two-letter ASCII labels"
        );
        Ok(())
    }
}

#[derive(Debug, Serialize)]
pub struct Score {
    pub model: String,
    pub label: String,
    pub probability: f64,
}

#[derive(Debug, Serialize)]
pub struct Decision {
    pub model: String,
    pub reason: &'static str,
    pub probability: f64,
    pub margin: f64,
    pub scores: Vec<Score>,
}

pub fn select(config: &DecisionConfig, profile: &LabelProfile, logits: &[f32]) -> Result<Decision> {
    ensure!(
        (2..=256).contains(&config.routes.len()),
        "invalid decision route count"
    );
    profile.validate()?;
    let values = profile.token_ids[..config.routes.len()]
        .iter()
        .map(|id| {
            logits
                .get(*id as usize)
                .copied()
                .filter(|v| v.is_finite())
                .map(f64::from)
                .context("decision label logit missing or nonfinite")
        })
        .collect::<Result<Vec<_>>>()?;
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = values.iter().map(|x| (x - max).exp()).sum();
    let mut scores = config
        .routes
        .iter()
        .enumerate()
        .map(|(i, route)| Score {
            model: route.model.clone(),
            label: profile.labels[i].clone(),
            probability: (values[i] - max).exp() / sum,
        })
        .collect::<Vec<_>>();
    scores.sort_by(|a, b| {
        b.probability
            .total_cmp(&a.probability)
            .then_with(|| a.model.cmp(&b.model))
    });
    let probability = scores[0].probability;
    let margin = probability - scores[1].probability;
    let (model, reason) = if probability < config.min_probability {
        (config.fallback.clone(), "below_probability_threshold")
    } else if margin <= 0.0 || margin < config.min_margin {
        (config.fallback.clone(), "ambiguous_labels")
    } else {
        (scores[0].model.clone(), "native_label_probability")
    };
    Ok(Decision {
        model,
        reason,
        probability,
        margin,
        scores,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn policy() -> (DecisionConfig, LabelProfile) {
        let c: DecisionConfig = serde_json::from_value(serde_json::json!({
            "model":"router.gguf","label_profile":"profile.json","instruction":"Select a model",
            "routes":[{"model":"small.gguf","description":"short questions"},{"model":"large.gguf","description":"complex questions"}],
            "fallback":"large.gguf"})).unwrap();
        let p: LabelProfile = serde_json::from_str(include_str!(
            "../../../tests/fixtures/tdecision-new256-profile.json"
        ))
        .unwrap();
        (c, p)
    }
    #[test]
    fn native_scores_are_stable_and_uncertainty_falls_back() {
        let (c, p) = policy();
        c.validate(
            &["router.gguf", "small.gguf", "large.gguf"]
                .into_iter()
                .collect(),
        )
        .unwrap();
        let mut logits = vec![0.0; 248320];
        logits[p.token_ids[0] as usize] = 10000.0;
        logits[p.token_ids[1] as usize] = 9990.0;
        assert_eq!(select(&c, &p, &logits).unwrap().model, "small.gguf");
        logits[p.token_ids[1] as usize] = 10000.0;
        let uncertain = select(&c, &p, &logits).unwrap();
        assert_eq!(uncertain.model, "large.gguf");
        assert_eq!(uncertain.probability, 0.5);
        logits[p.token_ids[0] as usize] = f32::NAN;
        assert!(select(&c, &p, &logits).is_err());
    }
}
