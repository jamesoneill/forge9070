use super::{Arc, DeviceOptions, options};
use crate::vulkan::context::{
    Buffer, Commands, Device, HEAD_NORM_ROPE, Operation, Push, bytes_of_f32, compile_compute_shader,
};
use ash::vk;
use std::time::{Duration, Instant};

const WIDTH: usize = 128;
const EPSILON: f32 = 1e-6;
const BASE: f32 = 1_000_000.0;

struct Shader(Arc<Device>, vk::Pipeline);
impl Drop for Shader {
    fn drop(&mut self) {
        unsafe { self.0.raw.destroy_pipeline(self.1, None) };
    }
}

struct Head {
    input: Arc<Buffer>,
    values: Arc<Buffer>,
    rms: Operation,
    rope: Operation,
    fused: Operation,
}

impl Head {
    fn new(commands: &mut Commands, shader: &Shader, status: &Arc<Buffer>, heads: usize) -> Self {
        let device = &shader.0;
        let weights: Vec<f32> = (0..WIDTH)
            .map(|i| 0.625 + ((i * 17) % 97) as f32 / 64.0)
            .collect();
        let weight = device.upload(bytes_of_f32(&weights)).unwrap();
        let values = device.storage(heads * WIDTH * 4).unwrap();
        let input = device.host(heads * WIDTH * 4).unwrap();
        let dummy = device.storage(4).unwrap();
        let bindings = |w: &Arc<Buffer>| {
            [
                w.clone(),
                values.clone(),
                dummy.clone(),
                values.clone(),
                dummy.clone(),
                dummy.clone(),
                status.clone(),
            ]
        };
        let norm_push = Push::new(1)
            .n(0, WIDTH)
            .unwrap()
            .n(1, heads)
            .unwrap()
            .f(0, EPSILON);
        let rope_push = Push::new(2)
            .n(0, WIDTH)
            .unwrap()
            .n(1, heads)
            .unwrap()
            .f(0, BASE)
            .f(1, 1.0);
        let rms = commands
            .operation(norm_push, bindings(&weight), [heads, 1, 1])
            .unwrap();
        let rope = commands
            .operation(
                rope_push,
                bindings(&dummy),
                [(heads * WIDTH / 2).div_ceil(128), 1, 1],
            )
            .unwrap();
        // Use an ordinary compatible descriptor set so the component can be
        // checked on drivers where the production fused path is disabled.
        let mut fused = commands
            .operation(rms.push.clone(), bindings(&weight), [heads, 1, 1])
            .unwrap();
        fused.pipeline = shader.1;
        fused.push.0[0] = HEAD_NORM_ROPE;
        fused.push.0[9] = BASE.to_bits();
        Self {
            input,
            values,
            rms,
            rope,
            fused,
        }
    }

    fn seed(&self, nonfinite: bool) {
        let mut data: Vec<f32> = (0..self.input.size as usize / 4)
            .map(|i| match (i / WIDTH) % 4 {
                0 => (((i.wrapping_mul(7919) + 47) % 257) as f32 - 127.0) / 37.03125,
                1 => {
                    if i % 4 < 2 {
                        -0.75
                    } else {
                        0.75
                    }
                }
                2 => ((i % 29) as f32 - 14.0) * 1e-7,
                _ => 0.0,
            })
            .collect();
        if nonfinite {
            data[33] = f32::NAN;
            data[WIDTH + 81] = f32::INFINITY;
        }
        self.input.write(0, bytes_of_f32(&data)).unwrap();
    }
}

#[test]
#[ignore = "requires explicit Vulkan shader execution"]
fn software_vulkan_fused_head_norm_rope_matches_two_dispatches() {
    assert_eq!(std::env::var("NEXTORA_VULKAN_TEST").as_deref(), Ok("1"));
    let device = Device::new(&DeviceOptions {
        fast_math: true,
        direct_experts: Some(true),
        ..options(32 * 1024 * 1024)
    })
    .unwrap();
    let pipeline = compile_compute_shader(
        &device.raw,
        device.pipeline_layout,
        include_bytes!("head_norm_rope.spv"),
    )
    .unwrap();
    let shader = Shader(device.clone(), pipeline);
    let status = device.storage(4).unwrap();
    let mut commands = Commands::new(device.clone(), 6).unwrap();
    let heads = [32, 4].map(|n| Head::new(&mut commands, &shader, &status, n));
    let bytes = (32 + 4) * WIDTH * 4;
    let readback = device.host(bytes + 4).unwrap();

    let mut run = |fused: bool, pos: u32, repeats: usize, read: bool| {
        commands.begin().unwrap();
        unsafe {
            device
                .raw
                .cmd_fill_buffer(commands.raw, status.raw, 0, 4, 0);
            for head in &heads {
                device.raw.cmd_copy_buffer(
                    commands.raw,
                    head.input.raw,
                    head.values.raw,
                    &[vk::BufferCopy::default().size(head.values.size)],
                );
            }
        }
        commands.transfer_to_compute();
        for _ in 0..repeats {
            // Match the production Q/K order, including its device-specific
            // independent-dispatch barrier grouping in both arms.
            let barrier = |i| i == 1 || !device.group_compute_barriers;
            if !fused {
                for (i, head) in heads.iter().enumerate() {
                    commands.record_dispatch(
                        &head.rms,
                        &head.rms.push,
                        head.rms.groups,
                        barrier(i),
                    );
                }
            }
            for (i, head) in heads.iter().enumerate() {
                let op = if fused { &head.fused } else { &head.rope };
                let mut push = op.push.clone();
                push.0[3] = pos;
                commands.record_dispatch(op, &push, op.groups, barrier(i));
            }
        }
        if read {
            commands.compute_to_transfer();
            let mut offset = 0;
            for buffer in [&heads[0].values, &heads[1].values, &status] {
                unsafe {
                    device.raw.cmd_copy_buffer(
                        commands.raw,
                        buffer.raw,
                        readback.raw,
                        &[vk::BufferCopy::default()
                            .dst_offset(offset)
                            .size(buffer.size)],
                    );
                }
                offset += buffer.size;
            }
            commands.transfer_to_host();
        }
        let start = Instant::now();
        commands.submit().unwrap();
        start.elapsed()
    };

    for nonfinite in [false, true] {
        for head in &heads {
            head.seed(nonfinite);
        }
        for pos in [0, 1, 129, 4096, 40_959, 524_287] {
            let mut reference = vec![0; bytes + 4];
            let mut actual = vec![0; bytes + 4];
            run(false, pos, 1, true);
            readback.read(0, &mut reference).unwrap();
            run(true, pos, 1, true);
            readback.read(0, &mut actual).unwrap();
            for values in [&reference, &actual] {
                assert_eq!(
                    u32::from_ne_bytes(values[bytes..].try_into().unwrap()),
                    u32::from(nonfinite)
                );
            }
            for (i, (a, b)) in actual[..bytes]
                .chunks_exact(4)
                .zip(reference[..bytes].chunks_exact(4))
                .enumerate()
            {
                let a = f32::from_ne_bytes(a.try_into().unwrap());
                let b = f32::from_ne_bytes(b.try_into().unwrap());
                if b.is_nan() && nonfinite {
                    assert!(a.is_nan(), "position {pos}, component {i}");
                } else {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "position {pos}, component {i}: {a} vs {b}"
                    );
                    assert!(nonfinite || a.is_finite());
                }
            }
        }
    }

    for head in &heads {
        head.seed(false);
    }
    const REPEATS: usize = 48;
    let mut samples = [Vec::new(), Vec::new()];
    for round in 0..6 {
        for fused in [round % 2 != 0, round % 2 == 0] {
            let elapsed = run(fused, 4096, REPEATS, false);
            if round > 0 {
                samples[usize::from(fused)].push(elapsed);
            }
        }
    }
    let micros = samples.map(|mut durations: Vec<Duration>| {
        durations.sort_unstable();
        durations[durations.len() / 2].as_secs_f64() * 1e6 / REPEATS as f64
    });
    println!(
        "HEAD_NORM_ROPE_PAIRED {}",
        serde_json::json!({
            "adapter":device.info()["name"], "q_heads":32, "kv_heads":4, "width":WIDTH, "position":4096,
            "iterations_per_submission":REPEATS, "paired_samples":5,
            "grouped_qk_barriers":device.group_compute_barriers,
            "reference_median_us_per_qk_pair":micros[0], "fused_median_us_per_qk_pair":micros[1]
        })
    );
}
