//! Opt-in validation against complete externally downloaded pretrained draft weights.
//! Run the bounded Python reference first; no weights are bundled in the repository.
use super::*;
use std::{
    fs::File,
    io::Read,
    path::{Component, Path},
};

fn reference_values(directory: &Path, entry: &Value) -> Vec<f64> {
    let name = entry["file"].as_str().unwrap();
    assert!(
        Path::new(name)
            .components()
            .all(|c| matches!(c, Component::Normal(_)))
    );
    let shape: Vec<usize> = serde_json::from_value(entry["shape"].clone()).unwrap();
    let count = shape
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .unwrap();
    assert!(count <= 8 * 1024 * 1024);
    let bytes = std::fs::read(directory.join(name)).unwrap();
    assert_eq!(bytes.len(), count * 8);
    assert_eq!(
        format!("{:x}", Sha256::digest(&bytes)),
        entry["sha256"].as_str().unwrap()
    );
    bytes
        .chunks_exact(8)
        .map(|v| f64::from_le_bytes(v.try_into().unwrap()))
        .collect()
}
fn compare(directory: &Path, actual: &[f32], entry: &Value, atol: f64, rtol: f64) -> Value {
    let expected = reference_values(directory, entry);
    assert_eq!(actual.len(), expected.len());
    let (mut max_abs, mut square, mut failed, mut worst) = (0.0f64, 0.0f64, 0usize, 0usize);
    for (index, (&a, &e)) in actual.iter().zip(&expected).enumerate() {
        let error = (f64::from(a) - e).abs();
        if !a.is_finite() || !e.is_finite() || error > atol + rtol * e.abs() {
            failed += 1;
        }
        if error > max_abs {
            max_abs = error;
            worst = index;
        }
        square += error * error;
    }
    json!({"elements":actual.len(),"max_absolute_error":max_abs,
        "rmse":(square/actual.len().max(1) as f64).sqrt(),"outside_tolerance":failed,"worst_index":worst})
}
fn file_hash(path: &Path) -> String {
    let mut source = File::open(path).unwrap();
    let mut hash = Sha256::new();
    let mut bytes = [0u8; 65536];
    loop {
        let n = source.read(&mut bytes).unwrap();
        if n == 0 {
            break;
        }
        hash.update(&bytes[..n]);
    }
    format!("{:x}", hash.finalize())
}

#[test]
#[ignore = "requires complete pretrained weights and separately generated NumPy reference"]
fn pretrained_draft_matches_independent_reference() {
    let model = PathBuf::from(std::env::var("NEXTORA_DSPARK_MODEL").expect("NEXTORA_DSPARK_MODEL"));
    let reference =
        PathBuf::from(std::env::var("NEXTORA_DSPARK_REFERENCE").expect("NEXTORA_DSPARK_REFERENCE"));
    let report =
        PathBuf::from(std::env::var("NEXTORA_DSPARK_REPORT").expect("NEXTORA_DSPARK_REPORT"));
    let golden: Value = serde_json::from_slice(&std::fs::read(&reference).unwrap()).unwrap();
    let directory = reference.parent().unwrap();
    let atol = golden["atol"].as_f64().unwrap();
    let rtol = golden["rtol"].as_f64().unwrap();
    assert!(atol > 0.0 && atol <= 0.0005 && rtol > 0.0 && rtol <= 0.00005);
    let budget = 3u64 * 1024 * 1024 * 1024;
    let draft = Draft::from_gguf(Arc::new(Gguf::open(&model).unwrap()), 16, budget).unwrap();
    let mut state = draft.new_state(16, budget).unwrap();
    let mut results = serde_json::Map::new();
    let mut passed = true;
    for (features, name) in [
        ("initial_features", "initial"),
        ("appended_features", "appended"),
    ] {
        let features: Vec<Vec<f32>> = serde_json::from_value(golden[features].clone()).unwrap();
        for row in features {
            draft.append_target(&mut state, &row).unwrap();
        }
        let expected = &golden["cases"][name];
        assert_eq!(
            state.position,
            expected["context_rows"].as_u64().unwrap() as usize
        );
        let keys: Vec<f32> = state.keys.iter().flatten().copied().collect();
        let values: Vec<f32> = state.values.iter().flatten().copied().collect();
        let original_keys = state.keys.clone();
        let original_values = state.values.clone();
        let proposed = draft
            .propose(
                &mut state,
                expected["anchor"].as_u64().unwrap() as u32,
                expected["count"].as_u64().unwrap() as usize,
                0.0,
                true,
            )
            .unwrap();
        assert_eq!(state.keys, original_keys);
        assert_eq!(state.values, original_values);
        let hidden: Vec<f32> = proposed.hidden.iter().flatten().copied().collect();
        let logits: Vec<f32> = proposed.logits.iter().flatten().copied().collect();
        let mut numeric = serde_json::Map::new();
        for (key, actual) in [
            ("keys", keys.as_slice()),
            ("values", values.as_slice()),
            ("hidden", hidden.as_slice()),
            ("logits", logits.as_slice()),
            ("confidence_logits", proposed.confidence_logits.as_slice()),
        ] {
            let error = compare(directory, actual, &expected["arrays"][key], atol, rtol);
            passed &= error["outside_tolerance"].as_u64() == Some(0);
            numeric.insert(key.into(), error);
        }
        let full: Vec<u32> = proposed
            .logits
            .iter()
            .map(|row| runtime::greedy(row).unwrap())
            .collect();
        let wanted: Vec<u32> = serde_json::from_value(expected["tokens"].clone()).unwrap();
        let full_wanted: Vec<u32> =
            serde_json::from_value(expected["full_tokens"].clone()).unwrap();
        let tokens_equal = proposed.tokens == wanted && full == full_wanted;
        passed &= tokens_equal;
        results.insert(
            name.into(),
            json!({"numeric":numeric,"native_tokens":proposed.tokens,
            "reference_tokens":wanted,"all_block_argmax_equal":tokens_equal,
            "block_rows":draft.config.block_size,"vocabulary":draft.config.vocab_size}),
        );
    }
    let output = json!({"passed":passed,"scope":golden["scope"],
        "source_model":golden["source_model"],"source_revision":golden["source_revision"],
        "source_safetensors_sha256":golden["source_safetensors_sha256"],
        "gguf_sha256":file_hash(&model),"reference_json_sha256":file_hash(&reference),
        "reference_arithmetic":golden["reference_arithmetic"],"numpy_version":golden["numpy_version"],
        "native_arithmetic":"CPU F32 accumulation over original BF16 weights",
        "atol":atol,"rtol":rtol,"cases":results,
        "pretrained_target_pair_verified":false,"language_quality_verified":false,
        "hardware_performance_verified":false});
    std::fs::write(&report, serde_json::to_vec_pretty(&output).unwrap()).unwrap();
    println!("{}", serde_json::to_string_pretty(&output).unwrap());
    assert!(
        passed,
        "pretrained draft differs from independent reference; see report"
    );
}
