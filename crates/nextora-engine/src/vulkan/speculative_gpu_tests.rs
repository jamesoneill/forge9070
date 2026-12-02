//! Explicit GPU gates for exact target verification and ordinary-KV rollback.
use super::*;
use crate::vulkan::KvPrecision;

#[test]
#[ignore = "requires explicit Vulkan execution"]
fn speculative_vulkan_block_matches_serial_and_rolls_back_exactly() {
    assert_eq!(std::env::var("NEXTORA_VULKAN_TEST").as_deref(), Ok("1"));
    for (fixture, precision, dense) in [
        ("tiny-qwen3.gguf", KvPrecision::F32, true),
        ("tiny-qwen3.gguf", KvPrecision::Q4_64, true),
        ("tiny-qwen3moe.gguf", KvPrecision::F32, false),
    ] {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures")
            .join(fixture);
        let source = Arc::new(Gguf::open(path).unwrap());
        let gpu = GpuModel::load(
            source,
            32,
            DeviceOptions {
                allow_software: true,
                memory_budget_bytes: 64 * 1024 * 1024,
                host_memory_budget_bytes: 64 * 1024 * 1024,
                kv_precision: precision,
                ..Default::default()
            },
            &|_, _, _, _, _| {},
        )
        .unwrap();
        assert_eq!(
            gpu.speculative_verification_mode().unwrap(),
            if dense {
                "vulkan_recorded_token_block"
            } else {
                "serial_target_reference"
            },
        );
        let mut block = gpu.new_sequence().unwrap();
        let mut serial = gpu.new_sequence().unwrap();
        assert!(block.verification_readback.is_none());
        let prefix = [2, 19, 77];
        assert_eq!(
            gpu.prefill(&mut block, &prefix).unwrap().logits,
            gpu.prefill(&mut serial, &prefix).unwrap().logits,
        );
        let candidates = [8, 9, 10, 11];
        let mut rows = Vec::new();
        let before = gpu.device.submissions.load(Ordering::Relaxed);
        gpu.verify_tokens(&mut block, &candidates, &mut rows)
            .unwrap();
        let submissions = gpu.device.submissions.load(Ordering::Relaxed) - before;
        if dense {
            assert_eq!(
                submissions, 1,
                "dense block must share one command submission"
            );
            assert!(block.verification_readback.is_some());
        } else {
            assert!(block.verification_readback.is_none());
        }
        assert_eq!(rows.len(), candidates.len());
        assert_eq!(block.position(), prefix.len() + candidates.len());
        for (&token, actual) in candidates.iter().zip(&rows) {
            let expected = gpu.step(&mut serial, token).unwrap();
            assert_eq!(
                actual.logits, expected.logits,
                "{fixture} {precision:?} logits"
            );
            assert_eq!(
                actual.hidden, expected.hidden,
                "{fixture} {precision:?} hidden"
            );
        }
        let position = block.position();
        assert!(
            gpu.verify_tokens(&mut block, &[1, u32::MAX], &mut rows)
                .is_err()
        );
        assert_eq!(block.position(), position);
        assert!(
            !block.poisoned,
            "validation failure must not poison valid state"
        );
        assert!(gpu.rewind_speculative(&mut block, position + 1).is_err());
        gpu.rewind_speculative(&mut block, prefix.len() + 1)
            .unwrap();
        let mut fresh = gpu.new_sequence().unwrap();
        gpu.prefill(&mut fresh, &[2, 19, 77, 8]).unwrap();
        let corrected = [23, 24];
        gpu.verify_tokens(&mut block, &corrected, &mut rows)
            .unwrap();
        for (&token, actual) in corrected.iter().zip(&rows) {
            let expected = gpu.step(&mut fresh, token).unwrap();
            assert_eq!(actual.logits, expected.logits);
            assert_eq!(actual.hidden, expected.hidden);
        }
        for layer in 0..gpu.config().block_count {
            assert_eq!(block.read_kv(layer).unwrap(), fresh.read_kv(layer).unwrap());
        }
        block.reset().unwrap();
        serial.reset().unwrap();
        gpu.verify_tokens(&mut block, &[11, 12], &mut rows).unwrap();
        for (&token, actual) in [11, 12].iter().zip(&rows) {
            let expected = gpu.step(&mut serial, token).unwrap();
            assert_eq!(actual.logits, expected.logits);
            assert_eq!(actual.hidden, expected.hidden);
        }
        for layer in 0..gpu.config().block_count {
            assert_eq!(
                block.read_kv(layer).unwrap(),
                serial.read_kv(layer).unwrap()
            );
        }
    }
}

#[test]
#[ignore = "requires explicit Vulkan execution with YaRN tables and KV growth"]
fn speculative_maximum_block_preserves_yarn_and_growing_kv() {
    assert_eq!(std::env::var("NEXTORA_VULKAN_TEST").as_deref(), Ok("1"));
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/tiny-qwen3.gguf");
    let mut source = Gguf::open(path).unwrap();
    source
        .meta
        .insert("qwen3.context_length".into(), crate::gguf::Value::U32(512));
    source.meta.insert(
        "qwen3.rope.scaling.type".into(),
        crate::gguf::Value::String("yarn".into()),
    );
    source.meta.insert(
        "qwen3.rope.scaling.factor".into(),
        crate::gguf::Value::F32(4.0),
    );
    source.meta.insert(
        "qwen3.rope.scaling.original_context_length".into(),
        crate::gguf::Value::U32(128),
    );
    let source = Arc::new(source);
    for (precision, placement) in [
        (KvPrecision::Q4_64, KvPlacement::Gpu),
        (KvPrecision::F32, KvPlacement::Ram),
    ] {
        let gpu = GpuModel::load(
            Arc::clone(&source),
            512,
            DeviceOptions {
                allow_software: true,
                memory_budget_bytes: 64 * 1024 * 1024,
                host_memory_budget_bytes: 64 * 1024 * 1024,
                kv_precision: precision,
                kv_placement: placement,
                ..Default::default()
            },
            &|_, _, _, _, _| {},
        )
        .unwrap();
        let mut block = gpu.new_sequence().unwrap();
        let mut serial = gpu.new_sequence().unwrap();
        assert_eq!(block.kv_capacity, 256);
        assert!(block.rope.is_some());
        let prefix = (0..250).map(|i| [2, 19, 77, 5][i % 4]).collect::<Vec<_>>();
        assert_eq!(
            gpu.prefill(&mut block, &prefix).unwrap().logits,
            gpu.prefill(&mut serial, &prefix).unwrap().logits,
        );
        let candidates = (0..32)
            .map(|i| [8, 9, 10, 11, 12][i % 5])
            .collect::<Vec<_>>();
        let mut rows = Vec::new();
        gpu.verify_tokens_with_taps(&mut block, &candidates, &[0], &mut rows)
            .unwrap();
        assert_eq!(block.position(), 282);
        assert_eq!(block.kv_capacity, 512);
        assert_eq!(rows.len(), 32);
        for (&token, actual) in candidates.iter().zip(&rows) {
            let mut expected = Step::default();
            let mut expected_taps = Vec::new();
            gpu.step_with_taps(
                &mut serial,
                token,
                &[0],
                true,
                &mut expected,
                &mut expected_taps,
            )
            .unwrap();
            assert_eq!(actual.taps, expected_taps);
            assert_eq!(
                actual.output.logits, expected.logits,
                "{precision:?} logits"
            );
            assert_eq!(
                actual.output.hidden, expected.hidden,
                "{precision:?} hidden"
            );
        }
        gpu.rewind_speculative(&mut block, 253).unwrap();
        gpu.rewind_speculative(&mut serial, 253).unwrap();
        let corrected = [21, 22, 23, 24, 25, 26, 27];
        gpu.verify_tokens_with_taps(&mut block, &corrected, &[0], &mut rows)
            .unwrap();
        for (&token, actual) in corrected.iter().zip(&rows) {
            let mut expected = Step::default();
            let mut expected_taps = Vec::new();
            gpu.step_with_taps(
                &mut serial,
                token,
                &[0],
                true,
                &mut expected,
                &mut expected_taps,
            )
            .unwrap();
            assert_eq!(actual.taps, expected_taps);
            assert_eq!(actual.output.logits, expected.logits);
            assert_eq!(actual.output.hidden, expected.hidden);
        }
        for layer in 0..gpu.config().block_count {
            assert_eq!(
                block.read_kv(layer).unwrap(),
                serial.read_kv(layer).unwrap()
            );
        }
    }
}
