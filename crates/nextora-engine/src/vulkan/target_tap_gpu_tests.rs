//! Resident target taps must match CPU post-block residuals and leave the
//! ordinary dense trajectory unchanged.
use super::*;

fn close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            actual.is_finite() && (actual - expected).abs() <= 3e-4 + 3e-4 * expected.abs(),
            "index={i}: GPU {actual} CPU {expected}"
        );
    }
}

#[test]
#[ignore = "requires explicit Vulkan target-tap execution"]
fn speculative_vulkan_target_taps_match_cpu_and_dense_greedy() {
    assert_eq!(std::env::var("NEXTORA_VULKAN_TEST").as_deref(), Ok("1"));
    let source = crate::model::target_tap_tests::fixture();
    let cpu = Model::load(Arc::clone(&source), 32).unwrap();
    let gpu = GpuModel::load(
        source,
        32,
        DeviceOptions {
            allow_software: true,
            memory_budget_bytes: 64 * 1024 * 1024,
            host_memory_budget_bytes: 64 * 1024 * 1024,
            ..Default::default()
        },
        &|_, _, _, _, _| {},
    )
    .unwrap();
    let layers = [0, 2];
    let mut host = cpu.new_sequence();
    let mut block = gpu.new_sequence().unwrap();
    let mut ordinary = gpu.new_sequence().unwrap();
    assert!(Arc::ptr_eq(&gpu.shared_device(), &gpu.device));
    let mut cpu_output = Step::default();
    let mut gpu_output = Step::default();
    let mut ordinary_output = Step::default();
    let mut cpu_taps = Vec::new();
    let mut gpu_taps = Vec::new();
    let prefix = [2, 19, 77];
    for (i, &token) in prefix.iter().enumerate() {
        let project = i + 1 == prefix.len();
        cpu.step_with_taps(
            &mut host,
            token,
            &layers,
            project,
            false,
            &mut cpu_output,
            &mut cpu_taps,
        )
        .unwrap();
        gpu.step_with_taps(
            &mut block,
            token,
            &layers,
            project,
            &mut gpu_output,
            &mut gpu_taps,
        )
        .unwrap();
        ordinary_output = gpu.step(&mut ordinary, token).unwrap();
        close(&gpu_taps, &cpu_taps);
        if project {
            close(&gpu_output.logits, &cpu_output.logits);
            close(&gpu_output.hidden, &cpu_output.hidden);
            assert_eq!(gpu_output.logits, ordinary_output.logits);
            assert_eq!(gpu_output.hidden, ordinary_output.hidden);
        } else {
            assert!(gpu_output.logits.is_empty() && gpu_output.hidden.is_empty());
        }
    }
    let candidates = [8, 9, 10, 11];
    let mut rows = Vec::new();
    let mut cpu_rows = Vec::new();
    let before = gpu.device.submissions.load(Ordering::Relaxed);
    gpu.verify_tokens_with_taps(&mut block, &candidates, &layers, &mut rows)
        .unwrap();
    assert_eq!(gpu.device.submissions.load(Ordering::Relaxed) - before, 1);
    cpu.verify_tokens_with_taps(&mut host, &candidates, &layers, &mut cpu_rows)
        .unwrap();
    for ((&token, row), expected) in candidates.iter().zip(&rows).zip(&cpu_rows) {
        ordinary_output = gpu.step(&mut ordinary, token).unwrap();
        assert_eq!(row.output.logits, ordinary_output.logits);
        assert_eq!(row.output.hidden, ordinary_output.hidden);
        close(&row.output.logits, &expected.output.logits);
        close(&row.output.hidden, &expected.output.hidden);
        close(&row.taps, &expected.taps);
    }

    let position = block.position();
    let submissions = gpu.device.submissions.load(Ordering::Relaxed);
    for invalid in [&[][..], &[0, 0], &[2, 0], &[4]] {
        assert!(
            gpu.verify_tokens_with_taps(&mut block, &[1], invalid, &mut rows)
                .is_err()
        );
    }
    assert!(
        gpu.verify_tokens_with_taps(&mut block, &[1, u32::MAX], &layers, &mut rows)
            .is_err()
    );
    assert!(
        gpu.verify_tokens_with_taps(&mut block, &[1; 33], &layers, &mut rows)
            .is_err()
    );
    assert_eq!(block.position(), position);
    assert!(!block.poisoned);
    assert_eq!(gpu.device.submissions.load(Ordering::Relaxed), submissions);

    gpu.rewind_speculative(&mut block, 4).unwrap();
    gpu.rewind_speculative(&mut ordinary, 4).unwrap();
    cpu.rewind_speculative(&mut host, 4).unwrap();
    let corrected = [23, 24];
    gpu.verify_tokens_with_taps(&mut block, &corrected, &layers, &mut rows)
        .unwrap();
    cpu.verify_tokens_with_taps(&mut host, &corrected, &layers, &mut cpu_rows)
        .unwrap();
    for ((&token, row), expected) in corrected.iter().zip(&rows).zip(&cpu_rows) {
        ordinary_output = gpu.step(&mut ordinary, token).unwrap();
        assert_eq!(row.output.logits, ordinary_output.logits);
        assert_eq!(row.output.hidden, ordinary_output.hidden);
        close(&row.taps, &expected.taps);
    }
    cpu_output = cpu_rows.last().unwrap().output.clone();
    gpu_output = rows.last().unwrap().output.clone();
    // Follow the actual greedy trajectory, not only teacher-forced test IDs.
    for _ in 0..12 {
        let token = crate::runtime::greedy(&cpu_output.logits).unwrap();
        assert_eq!(token, crate::runtime::greedy(&gpu_output.logits).unwrap());
        assert_eq!(
            token,
            crate::runtime::greedy(&ordinary_output.logits).unwrap()
        );
        cpu.step_with_taps(
            &mut host,
            token,
            &layers,
            true,
            true,
            &mut cpu_output,
            &mut cpu_taps,
        )
        .unwrap();
        gpu.step_with_taps(
            &mut block,
            token,
            &layers,
            true,
            &mut gpu_output,
            &mut gpu_taps,
        )
        .unwrap();
        ordinary_output = gpu.step(&mut ordinary, token).unwrap();
        assert_eq!(gpu_output.logits, ordinary_output.logits);
        assert_eq!(gpu_output.hidden, ordinary_output.hidden);
        close(&gpu_output.logits, &cpu_output.logits);
        close(&gpu_output.hidden, &cpu_output.hidden);
        close(&gpu_taps, &cpu_taps);
    }
    // Changing the requested layer set reuses/grows the bounded row storage
    // without leaking taps from the prior layout.
    for dynamic_layers in [&[1][..], &[0, 1, 2]] {
        cpu.step_with_taps(
            &mut host,
            11,
            dynamic_layers,
            true,
            true,
            &mut cpu_output,
            &mut cpu_taps,
        )
        .unwrap();
        gpu.step_with_taps(
            &mut block,
            11,
            dynamic_layers,
            true,
            &mut gpu_output,
            &mut gpu_taps,
        )
        .unwrap();
        ordinary_output = gpu.step(&mut ordinary, 11).unwrap();
        assert_eq!(gpu_output.logits, ordinary_output.logits);
        close(&gpu_taps, &cpu_taps);
    }
    for layer in 0..gpu.config().block_count {
        assert_eq!(
            block.read_kv(layer).unwrap(),
            ordinary.read_kv(layer).unwrap()
        );
    }
    block.reset().unwrap();
    ordinary.reset().unwrap();
    host.reset();
    cpu.step_with_taps(
        &mut host,
        11,
        &layers,
        true,
        true,
        &mut cpu_output,
        &mut cpu_taps,
    )
    .unwrap();
    gpu.step_with_taps(
        &mut block,
        11,
        &layers,
        true,
        &mut gpu_output,
        &mut gpu_taps,
    )
    .unwrap();
    ordinary_output = gpu.step(&mut ordinary, 11).unwrap();
    assert_eq!(gpu_output.logits, ordinary_output.logits);
    close(&gpu_taps, &cpu_taps);

    // A prompt tap from an early layer does not permit skipping or ignoring a
    // later layer, even when the vocabulary projection is omitted.
    let mut failed = gpu.new_sequence().unwrap();
    let corrupt = Arc::clone(gpu.weight("blk.3.ffn_down.weight").unwrap());
    let mut commands = Commands::new(Arc::clone(&gpu.device), 1).unwrap();
    commands.begin().unwrap();
    unsafe {
        gpu.device
            .raw
            .cmd_fill_buffer(commands.raw, corrupt.raw, 0, corrupt.size, 0x7fc0_0000);
    }
    commands.transfer_to_compute();
    commands.submit().unwrap();
    let error = gpu
        .step_with_taps(&mut failed, 11, &[0], false, &mut gpu_output, &mut gpu_taps)
        .unwrap_err();
    assert!(error.to_string().contains("non-finite"), "{error}");
    assert_eq!(failed.position(), 0);
    assert!(failed.poisoned);
    assert!(gpu_taps.is_empty());
    assert!(gpu.rewind_speculative(&mut failed, 0).is_err());
}
