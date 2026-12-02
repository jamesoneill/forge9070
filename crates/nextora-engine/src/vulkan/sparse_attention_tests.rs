//! Explicit software/physical Vulkan correctness gates for the opt-in module.
use super::*;
use crate::sparse_attention::{CHUNK_CELLS, Shape, partial_elements};

fn options() -> DeviceOptions {
    DeviceOptions {
        allow_software: true,
        memory_budget_bytes: 128 * 1024 * 1024,
        ..Default::default()
    }
}

fn run_kernel(
    device: &Arc<Device>,
    shape: Shape,
    tokens: usize,
    capacity: usize,
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    cells: &[f32],
) -> (Vec<f32>, u32) {
    let dummy = device.storage(4).unwrap();
    let query = device.upload(bytes_of_f32(query)).unwrap();
    let keys = device.upload(bytes_of_f32(keys)).unwrap();
    let values = device.upload(bytes_of_f32(values)).unwrap();
    let cells = device.upload(bytes_of_f32(cells)).unwrap();
    let partials = device
        .storage(partial_elements(shape, capacity).unwrap() * 4)
        .unwrap();
    let output = device.storage(shape.heads * shape.width * 4).unwrap();
    let status = device.storage(4).unwrap();
    let host = device.host(output.size as usize + 4).unwrap();
    let mut commands = Commands::new(Arc::clone(device), 2).unwrap();
    let chunks = capacity.div_ceil(CHUNK_CELLS);
    let push = Push::new(135)
        .n(0, capacity)
        .unwrap()
        .n(1, shape.heads)
        .unwrap()
        .n(2, shape.kv_heads)
        .unwrap()
        .n(3, shape.width)
        .unwrap()
        .n(4, chunks)
        .unwrap()
        .n(5, tokens)
        .unwrap();
    let partial = commands
        .operation(
            push.clone(),
            bind(&dummy, &query, &keys, &partials, &values, &cells, &status),
            [chunks, shape.heads, 1],
        )
        .unwrap();
    let mut merge_push = push;
    merge_push.0[0] = 136;
    let merge = commands
        .operation(
            merge_push,
            bind(&dummy, &partials, &dummy, &output, &dummy, &cells, &status),
            [shape.heads, 1, 1],
        )
        .unwrap();
    commands.begin().unwrap();
    unsafe {
        device
            .raw
            .cmd_fill_buffer(commands.raw, status.raw, 0, status.size, 0);
        device
            .raw
            .cmd_fill_buffer(commands.raw, partials.raw, 0, partials.size, 0x7fc00000);
        device
            .raw
            .cmd_fill_buffer(commands.raw, output.raw, 0, output.size, 0x7fc00000);
    }
    commands.transfer_to_compute();
    commands.record(&partial, &partial.push, partial.groups);
    commands.record(&merge, &merge.push, merge.groups);
    commands.compute_to_transfer();
    unsafe {
        device.raw.cmd_copy_buffer(
            commands.raw,
            output.raw,
            host.raw,
            &[vk::BufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: output.size,
            }],
        );
        device.raw.cmd_copy_buffer(
            commands.raw,
            status.raw,
            host.raw,
            &[vk::BufferCopy {
                src_offset: 0,
                dst_offset: output.size,
                size: 4,
            }],
        );
    }
    commands.transfer_to_host();
    commands.submit().unwrap();
    let mut actual = vec![f32::NAN; shape.heads * shape.width];
    host.read(0, bytes_of_f32_mut(&mut actual)).unwrap();
    let mut status_bytes = [0u8; 4];
    host.read(output.size as usize, &mut status_bytes).unwrap();
    (actual, u32::from_le_bytes(status_bytes))
}

#[test]
#[ignore = "requires explicit Vulkan shader execution environment"]
fn sparse_flash_vulkan_matches_f64_reference_and_rejects_invalid_cells() {
    assert_eq!(std::env::var("NEXTORA_VULKAN_TEST").as_deref(), Ok("1"));
    let device = Device::new(&options()).unwrap();
    assert!(device.sparse_flash_available());
    let capacity = 1027;
    let tokens = 2055;
    for width in [1, 7, 64, 128, 256] {
        let shape = Shape {
            heads: 4,
            kv_heads: 2,
            width,
        };
        let query = (0..shape.heads * width)
            .map(|i| ((i * 17 % 43) as f32 - 21.0) / 13.0)
            .collect::<Vec<_>>();
        let mut keys = (0..tokens * shape.kv_heads * width)
            .map(|i| ((i * 29 % 101) as f32 - 50.0) / 19.0)
            .collect::<Vec<_>>();
        let mut values = (0..keys.len())
            .map(|i| ((i * 37 % 137) as f32 - 68.0) / 23.0)
            .collect::<Vec<_>>();
        // Unselected cells must not be read, even by a masked dense loop.
        for token in (1..tokens).step_by(2) {
            let base = token * shape.kv_heads * width;
            keys[base..base + shape.kv_heads * width].fill(f32::NAN);
            values[base..base + shape.kv_heads * width].fill(f32::NAN);
        }
        for count in [1, 15, 16, 17, 511, 512, 513, 1027] {
            let selected = (0..count).map(|i| i * 2).collect::<Vec<_>>();
            let mut cells = vec![f32::NAN; capacity + 1];
            cells[0] = count as f32;
            for (slot, &token) in cells[1..].iter_mut().zip(&selected) {
                *slot = token as f32;
            }
            let expected =
                crate::sparse_attention::tests::reference(&query, &keys, &values, &selected, shape);
            let (actual, status) = run_kernel(
                &device, shape, tokens, capacity, &query, &keys, &values, &cells,
            );
            assert_eq!(status, 0, "width={width}, count={count}");
            for (i, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
                assert!(
                    (actual - expected).abs() <= 4e-5 + 4e-5 * expected.abs(),
                    "width={width}, count={count}, index={i}: {actual} != {expected}"
                );
            }
        }
    }
    let shape = Shape {
        heads: 1,
        kv_heads: 1,
        width: 1,
    };
    let mut cells = vec![f32::NAN; 514];
    cells[..3].copy_from_slice(&[2.0, 0.0, 2.0]);
    for (query, expected) in [(1000.0, 3.0), (-1000.0, 9.0)] {
        let (actual, status) = run_kernel(
            &device,
            shape,
            3,
            513,
            &[query],
            &[1.0, f32::NAN, -1.0],
            &[3.0, f32::NAN, 9.0],
            &cells,
        );
        assert_eq!(status, 0);
        assert_eq!(actual, [expected]);
    }
    for cells in [
        [0.0, 0.0, 1.0],
        [3.0, 0.0, 1.0],
        [2.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [2.0, 0.0, 2.0],
        [2.0, 0.0, 0.5],
        [2.0, 0.0, f32::NAN],
        [1.5, 0.0, 1.0],
        [f32::NAN, 0.0, 1.0],
    ] {
        let (_, status) = run_kernel(&device, shape, 2, 2, &[1.0], &[1.0; 2], &[1.0; 2], &cells);
        assert_ne!(status, 0, "accepted malformed cells {cells:?}");
    }
    assert!(
        device.stats()["sparse_flash_attention_dispatches"]
            .as_u64()
            .unwrap()
            >= 80
    );
}

#[test]
#[ignore = "requires explicit Vulkan shader execution environment"]
fn sparse_flash_full_qwen_trajectory_matches_reference_and_reset() {
    assert_eq!(std::env::var("NEXTORA_VULKAN_TEST").as_deref(), Ok("1"));
    let fixture = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/tiny-qwen38.gguf");
    let source = Arc::new(Gguf::open(&fixture).unwrap());
    let mut reference = Qwen38::load(Arc::clone(&source), 32, Arc::new(CpuMatvec)).unwrap();
    let mut online = Qwen38::load(Arc::clone(&source), 32, Arc::new(CpuMatvec)).unwrap();
    reference.architecture.sparse_flash_attention = false;
    online.architecture.sparse_flash_attention = true;
    let mut gpu = QwenGpuModel::load(source, 32, options()).unwrap();
    gpu.plan.architecture.sparse_flash_attention = true;
    let mut expected_state = reference.new_state();
    let mut online_state = online.new_state();
    let mut gpu_state = gpu.new_sequence().unwrap();
    assert_eq!(gpu_state.scratch["scores"].size, 4);
    let mut expected = Step::default();
    let mut actual = Step::default();
    let tokens = [
        2, 19, 77, 5, 3, 11, 71, 8, 99, 101, 12, 13, 7, 17, 23, 1, 9, 22, 15, 6,
    ];
    assert!(gpu.plan.architecture.indexer_token_budget < tokens.len());
    for _ in 0..2 {
        for &token in &tokens {
            reference
                .step(&mut expected_state, token, true, true, &mut expected)
                .unwrap();
            online
                .step(&mut online_state, token, true, true, &mut actual)
                .unwrap();
            let device_output = gpu.step(&mut gpu_state, token).unwrap();
            for result in [&actual, &device_output] {
                for (&actual, &expected) in result
                    .logits
                    .iter()
                    .chain(&result.hidden)
                    .zip(expected.logits.iter().chain(&expected.hidden))
                {
                    assert!(
                        (actual - expected).abs() <= 3e-5 + 5e-5 * expected.abs(),
                        "token={token}: {actual} != {expected}"
                    );
                }
            }
        }
        expected_state.reset();
        online_state.reset();
        gpu_state.reset().unwrap();
    }
    let stats = gpu.memory_stats();
    assert_eq!(stats["sparse_flash_attention_enabled"], true);
    assert!(stats["sparse_flash_attention_dispatches"].as_u64().unwrap() > 0);
}
