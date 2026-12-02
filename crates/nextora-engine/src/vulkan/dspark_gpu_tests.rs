//! Explicit software/hardware Vulkan gates for the learned draft equations.
use super::*;
use crate::vulkan::DeviceOptions;
use std::path::PathBuf;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures")
        .join(name)
}
fn reference() -> Value {
    serde_json::from_slice(&std::fs::read(fixture("tiny-dspark.reference.json")).unwrap()).unwrap()
}
fn values(value: &Value) -> Vec<f32> {
    serde_json::from_value(value.clone()).unwrap()
}
fn rows(value: &Value) -> Vec<Vec<f32>> {
    serde_json::from_value(value.clone()).unwrap()
}
fn compare(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && (a - b).abs() <= 5e-5 + 3e-5 * b.abs(),
            "element {index}: GPU {a}, independent reference {b}"
        );
    }
}
fn device() -> Arc<Device> {
    assert_eq!(std::env::var("NEXTORA_VULKAN_TEST").as_deref(), Ok("1"));
    Device::new(&DeviceOptions {
        allow_software: true,
        memory_budget_bytes: 64 * 1024 * 1024,
        host_memory_budget_bytes: 64 * 1024 * 1024,
        ..Default::default()
    })
    .unwrap()
}
fn draft(name: &str, device: Arc<Device>) -> GpuDraft {
    let source = Arc::new(Gguf::open(fixture(name)).unwrap());
    let config: Config =
        serde_json::from_str(source.meta["nextora_dspark.config_json"].as_str().unwrap()).unwrap();
    let rope = math::rope_inverse_frequencies(config.head_dim, 10000.0).unwrap();
    GpuDraft::load(source, config, 32, device, rope).unwrap()
}
fn snapshot(model: &GpuDraft, state: &mut GpuState, layer: usize) -> (Vec<f32>, Vec<f32>) {
    let size = state.position * model.config.kv_width();
    let host = model.device.host((size * 8).max(4)).unwrap();
    state.commands.begin().unwrap();
    state.commands.compute_to_transfer();
    if size > 0 {
        unsafe {
            model.device.raw.cmd_copy_buffer(
                state.commands.raw,
                state.keys[layer].raw,
                host.raw,
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: (size * 4) as u64,
                }],
            );
            model.device.raw.cmd_copy_buffer(
                state.commands.raw,
                state.values[layer].raw,
                host.raw,
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: (size * 4) as u64,
                    size: (size * 4) as u64,
                }],
            );
        }
    }
    state.commands.transfer_to_host();
    state.commands.submit().unwrap();
    let mut keys = vec![0.0; size];
    let mut values = vec![0.0; size];
    if size > 0 {
        host.read(0, bytes_of_f32_mut(&mut keys)).unwrap();
        host.read(size * 4, bytes_of_f32_mut(&mut values)).unwrap();
    }
    (keys, values)
}
fn check(model: &GpuDraft, state: &mut GpuState, expected: &Value) {
    let mut before = Vec::new();
    for layer in 0..model.config.num_hidden_layers {
        let actual = snapshot(model, state, layer);
        let keys: Vec<f32> = rows(&expected["context_keys"][layer])
            .into_iter()
            .flatten()
            .collect();
        let vals: Vec<f32> = rows(&expected["context_values"][layer])
            .into_iter()
            .flatten()
            .collect();
        compare(&actual.0, &keys);
        compare(&actual.1, &vals);
        before.push(actual);
    }
    let submissions = model.device.submissions.load(Ordering::Relaxed);
    let proposal = model
        .propose(
            state,
            expected["anchor"].as_u64().unwrap() as u32,
            expected["count"].as_u64().unwrap() as usize,
            0.0,
            true,
            &mut crate::runtime::greedy,
        )
        .unwrap();
    assert_eq!(
        model.device.submissions.load(Ordering::Relaxed) - submissions,
        1 + model.config.block_size as u64
    );
    assert_eq!(
        proposal.tokens,
        serde_json::from_value::<Vec<u32>>(expected["requested_tokens"].clone()).unwrap()
    );
    compare(
        &proposal.confidence_logits,
        &values(&expected["confidence_logits"]),
    );
    for row in 0..model.config.block_size {
        compare(&proposal.hidden[row], &values(&expected["hidden"][row]));
        compare(&proposal.logits[row], &values(&expected["logits"][row]));
    }
    for (layer, old) in before.iter().enumerate() {
        assert_eq!(&snapshot(model, state, layer), old);
    }
}
#[test]
#[ignore = "requires explicit Vulkan learned-draft execution"]
fn dspark_vulkan_f32_f16_bf16_match_independent_backbone_and_heads() {
    let device = device();
    let reference = reference();
    for (name, key) in [
        ("tiny-dspark.gguf", "initial"),
        ("tiny-dspark-f16.gguf", "f16"),
        ("tiny-dspark-bf16.gguf", "bf16"),
    ] {
        let model = draft(name, device.clone());
        let mut state = model.new_state(32).unwrap();
        for features in rows(&reference["initial_features"]) {
            model.append_target(&mut state, &features).unwrap();
        }
        let expected = if key == "initial" {
            &reference[key]
        } else {
            &reference[key]["initial"]
        };
        check(&model, &mut state, expected);
        if key == "initial" {
            for features in rows(&reference["appended_features"]) {
                model.append_target(&mut state, &features).unwrap();
            }
            check(&model, &mut state, &reference["appended"]);
        }
        assert_eq!(model.report()["cpu_projection_fallbacks"], 0);
        assert_eq!(model.report()["backend"], "native_resident_vulkan");
        assert_eq!(state.capacity_bytes(), model.plan.kv_payload_bytes as usize);
    }
}
#[test]
#[ignore = "requires explicit Vulkan learned-draft execution"]
fn dspark_vulkan_selector_prefix_rollback_and_ownership_are_exact() {
    let device = device();
    let reference = reference();
    let model = draft("tiny-dspark.gguf", device.clone());
    let mut state = model.new_state(32).unwrap();
    let features = rows(&reference["initial_features"]);
    for row in &features {
        model.append_target(&mut state, row).unwrap();
    }
    let mut selected = 0usize;
    let proposal = model
        .propose(&mut state, 65, 3, 0.0, true, &mut |_| {
            selected += 1;
            Ok(66)
        })
        .unwrap();
    assert_eq!(selected, model.config.block_size);
    assert_eq!(proposal.tokens, vec![66; 3]);
    // The Markov predecessor is the selected token, including for non-greedy
    // selectors. Compare with the independent backbone's base logits.
    for row in 0..model.config.block_size {
        let previous = if row == 0 { 65 } else { 66 };
        let embedding = model
            .source
            .tensor("markov_head.markov_w1.weight")
            .unwrap()
            .row(previous)
            .unwrap();
        let mut expected = model
            .source
            .tensor("markov_head.markov_w2.weight")
            .unwrap()
            .matvec(&embedding)
            .unwrap();
        let base = values(&reference["initial"]["base_logits"][row]);
        for (bias, base) in expected.iter_mut().zip(base) {
            *bias += base;
        }
        compare(&proposal.logits[row], &expected);
        let mut confidence_input = values(&reference["initial"]["hidden"][row]);
        confidence_input.extend(embedding);
        let mut confidence = model
            .source
            .tensor("confidence_head.proj.weight")
            .unwrap()
            .matvec(&confidence_input)
            .unwrap();
        confidence[0] += model
            .source
            .tensor("confidence_head.proj.bias")
            .unwrap()
            .row(0)
            .unwrap()[0];
        compare(&[proposal.confidence_logits[row]], &confidence);
    }
    let full = model
        .propose(&mut state, 65, 4, 0.0, true, &mut crate::runtime::greedy)
        .unwrap();
    let short = model
        .propose(&mut state, 65, 1, 0.0, true, &mut crate::runtime::greedy)
        .unwrap();
    assert_eq!(short.logits, full.logits);
    assert_eq!(short.hidden, full.hidden);
    assert_eq!(short.tokens, full.tokens[..1]);
    let rejected = model
        .propose(&mut state, 65, 4, 1.0, false, &mut crate::runtime::greedy)
        .unwrap();
    assert!(rejected.tokens.is_empty());
    assert!(rejected.hidden.is_empty());
    assert!(rejected.logits.is_empty());
    let old = snapshot(&model, &mut state, 0);
    assert!(
        model
            .propose(
                &mut state,
                u32::MAX,
                4,
                0.0,
                false,
                &mut crate::runtime::greedy
            )
            .is_err()
    );
    assert!(
        model
            .propose(&mut state, 65, 5, 0.0, false, &mut crate::runtime::greedy)
            .is_err()
    );
    let mut bad = features[0].clone();
    bad[0] = f32::NAN;
    assert!(model.append_target(&mut state, &bad).is_err());
    assert!(!state.poisoned);
    assert_eq!(state.position, 3);
    assert_eq!(snapshot(&model, &mut state, 0), old);
    model.rewind(&mut state, 2).unwrap();
    model.append_target(&mut state, &features[2]).unwrap();
    assert_eq!(snapshot(&model, &mut state, 0), old);
    let again = model
        .propose(&mut state, 65, 4, 0.0, true, &mut crate::runtime::greedy)
        .unwrap();
    assert_eq!(again.logits, full.logits);
    model.rewind(&mut state, 0).unwrap();
    for row in &features {
        model.append_target(&mut state, row).unwrap();
    }
    assert_eq!(
        model
            .propose(&mut state, 65, 4, 0.0, true, &mut crate::runtime::greedy)
            .unwrap()
            .logits,
        full.logits
    );
    let other = draft("tiny-dspark.gguf", device);
    assert!(other.rewind(&mut state, 0).is_err());
    assert!(other.append_target(&mut state, &features[0]).is_err());
    assert!(
        other
            .propose(&mut state, 65, 4, 0.0, false, &mut crate::runtime::greedy)
            .is_err()
    );
}
#[test]
#[ignore = "requires explicit Vulkan learned-draft execution"]
fn dspark_vulkan_budget_and_nonfinite_execution_fail_closed() {
    let device = device();
    let mut model = draft("tiny-dspark.gguf", device.clone());
    let reference = reference();
    let before = device.reserved();
    assert!(model.new_state(33).is_err());
    assert_eq!(device.reserved(), before);
    let norm = model
        .weights
        .get_mut("layers.1.input_layernorm.weight")
        .unwrap();
    let mut nonfinite = vec![1.0; model.config.hidden_size];
    nonfinite[0] = f32::NAN;
    norm.buffer = device.upload(bytes_of_f32(&nonfinite)).unwrap();
    let mut state = model.new_state(32).unwrap();
    for features in rows(&reference["initial_features"]) {
        model.append_target(&mut state, &features).unwrap();
    }
    let prefix = snapshot(&model, &mut state, 0);
    assert!(
        model
            .propose(&mut state, 65, 4, 0.0, true, &mut crate::runtime::greedy)
            .is_err()
    );
    assert!(state.poisoned);
    assert_eq!(state.position, 3);
    assert_eq!(snapshot(&model, &mut state, 0), prefix);
    assert!(model.rewind(&mut state, 0).is_err());
    assert!(
        model
            .append_target(&mut state, &vec![0.0; model.config.tap_width()])
            .is_err()
    );
    drop(state);
    drop(model);
    let tiny = Device::new(&DeviceOptions {
        allow_software: true,
        memory_budget_bytes: 1024 * 1024,
        host_memory_budget_bytes: 1024 * 1024,
        ..Default::default()
    })
    .unwrap();
    let source = Arc::new(Gguf::open(fixture("tiny-dspark.gguf")).unwrap());
    let config: Config =
        serde_json::from_str(source.meta["nextora_dspark.config_json"].as_str().unwrap()).unwrap();
    let mut config = config;
    config.max_position_embeddings = 8192;
    assert!(GpuDraft::load(source, config, 8192, tiny.clone(), vec![1.0; 4]).is_err());
    assert_eq!(tiny.reserved(), 0);
    assert_eq!(tiny.host_reserved(), 0);
}
