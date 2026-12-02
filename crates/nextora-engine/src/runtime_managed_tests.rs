use super::*;
use std::sync::atomic::AtomicU64;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures")
        .join(name)
}
fn options(backend: Backend, slots: usize) -> BackendArgs {
    BackendArgs {
        cpu: false,
        backend: Some(backend),
        device: None,
        allow_software_vulkan: backend == Backend::Vulkan,
        fast_math: false,
        direct_experts: None,
        kv_precision: KvPrecision::F32,
        kv_placement: KvPlacement::Gpu,
        kv_ram_mib: None,
        vram_mib: 0,
        expert_ram_mib: Some(0),
        ram_margin_mib: 0,
        expert_warmup: false,
        state_slots: slots,
    }
}
fn number(report: Value, key: &str) -> u64 {
    report[key].as_u64().unwrap()
}

#[test]
fn managed_cpu_two_models_keep_owner_slots_and_reservations_until_state_drops() {
    let path = fixture("tiny-qwen3.gguf");
    let args = options(Backend::Cpu, 2);
    let sizing = ManagedResources::new(2 * 1024 * MIB, 0).unwrap();
    let one = sizing
        .preflight(&path, 32, &args)
        .unwrap()
        .host_reserve_bytes;
    let resources = ManagedResources::new(one * 2, 0).unwrap();
    let first = resources
        .load(resources.preflight(&path, 32, &args).unwrap(), |_| {})
        .unwrap();
    let second = resources
        .load(resources.preflight(&path, 32, &args).unwrap(), |_| {})
        .unwrap();
    assert_eq!(number(resources.report(), "resident_models"), 2);
    assert_eq!(number(resources.report(), "host_reserved_bytes"), one * 2);
    let waiting = resources.preflight(&path, 32, &args).unwrap();
    assert!(!resources.can_admit(&waiting).unwrap());
    assert!(resources.load(waiting, |_| {}).is_err());
    assert_eq!(number(resources.report(), "host_reserved_bytes"), one * 2);
    let mut a = first.new_sequence().unwrap();
    let a_idle = first.new_sequence().unwrap();
    assert!(first.new_sequence().is_err());
    let mut b = second.new_sequence().unwrap();
    let a_out = first.prefill(&mut a, &[2, 4, 6]).unwrap();
    let b_out = second.prefill(&mut b, &[2, 4, 6]).unwrap();
    assert_eq!(a_out.logits, b_out.logits);
    assert_eq!(a_out.hidden, b_out.hidden);
    assert!(second.prefill(&mut a, &[3]).is_err());
    assert_eq!(a.position(), 3);
    let ordinary = RuntimeModel::load(&path, 32, &options(Backend::Cpu, 1)).unwrap();
    let mut reference = ordinary.new_sequence().unwrap();
    assert_eq!(
        a_out.logits,
        ordinary.prefill(&mut reference, &[2, 4, 6]).unwrap().logits
    );
    assert!(first.speculative_verification_mode().is_err());
    assert!(first.vulkan_device().is_none());
    drop(first);
    assert_eq!(number(resources.report(), "resident_models"), 2);
    drop(a);
    assert_eq!(number(resources.report(), "resident_models"), 2);
    drop(a_idle);
    assert_eq!(number(resources.report(), "resident_models"), 1);
    assert_eq!(number(resources.report(), "host_reserved_bytes"), one);
    let replacement = resources.preflight(&path, 32, &args).unwrap();
    assert!(resources.can_admit(&replacement).unwrap());
    drop(second);
    assert_eq!(number(resources.report(), "resident_models"), 1);
    drop(b);
    assert_eq!(number(resources.report(), "host_reserved_bytes"), 0);
    assert_eq!(number(resources.report(), "resident_models"), 0);
}

fn managed_cpu_moe_matches_ordinary_and_keeps_dense_state_isolated(
    file: &str,
    architecture: &str,
) {
    let args = options(Backend::Cpu, 2);
    let path = fixture(file);
    let dense_path = fixture("tiny-qwen3.gguf");
    let sizing = ManagedResources::new(2 * 1024 * MIB, 0).unwrap();
    let dense_bytes = sizing.preflight(&dense_path, 16, &args).unwrap().host_reserve_bytes;
    let moe_bytes = sizing.preflight(&path, 16, &args).unwrap().host_reserve_bytes;
    let resources = ManagedResources::new(dense_bytes + moe_bytes, 0).unwrap();
    let dense = resources.load(resources.preflight(&dense_path, 16, &args).unwrap(), |_| {}).unwrap();
    let moe_plan = resources.preflight(&path, 16, &args).unwrap();
    assert_eq!(moe_plan.backend, Backend::Cpu);
    assert_eq!(moe_plan.device_reserve_bytes, 0);
    assert_eq!(moe_plan.host_plan.expert_cache_capacity_bytes, 0);
    assert_eq!(moe_plan.report()["expert_cache_policy"], "mapped_experts_no_owned_cache");
    let moe = resources.load(moe_plan, |_| {}).unwrap();
    assert_eq!(moe.config().architecture, architecture);
    assert!(moe.config().expert_count > 0);
    assert!(resources.report()["shared_device"].is_null());
    assert_eq!(number(resources.report(), "resident_models"), 2);
    assert!(!resources.can_admit(&resources.preflight(&path, 16, &args).unwrap()).unwrap());

    let ordinary = RuntimeModel::load(&path, 16, &options(Backend::Cpu, 1)).unwrap();
    let mut reference = ordinary.new_sequence().unwrap();
    let mut a = moe.new_sequence().unwrap();
    let mut b = moe.new_sequence().unwrap();
    let mut dense_state = dense.new_sequence().unwrap();
    assert!(moe.new_sequence().is_err());
    let prompt = [2, 4, 6];
    let expected = ordinary.prefill(&mut reference, &prompt).unwrap();
    let first = moe.prefill(&mut a, &prompt).unwrap();
    let second = moe.prefill(&mut b, &prompt).unwrap();
    assert_eq!(first.logits, expected.logits);
    assert_eq!(first.hidden, expected.hidden);
    assert_eq!(first.logits, second.logits);
    assert_eq!(first.hidden, second.hidden);
    assert!(dense.prefill(&mut a, &[3]).is_err());
    assert!(moe.prefill(&mut dense_state, &[3]).is_err());
    assert_eq!(a.position(), prompt.len());
    assert_eq!(dense_state.position(), 0);

    // Fill the promised context using ordinary decode, exercising routed
    // execution and MiniCPM's leading-dense/shared/gated state transitions.
    let mut actual = Step::default();
    let mut wanted = Step::default();
    for position in prompt.len()..16 {
        let token = (position % moe.vocab_size()) as u32;
        moe.step_into(&mut a, token, &mut actual).unwrap();
        ordinary.step_into(&mut reference, token, &mut wanted).unwrap();
        assert_eq!(actual.logits, wanted.logits);
        assert_eq!(actual.hidden, wanted.hidden);
    }
    assert_eq!(a.position(), 16);
    assert_eq!(b.position(), prompt.len());
    assert!(moe.prefill(&mut a, &[3]).is_err());
    assert_eq!(a.position(), 16);
    a.reset().unwrap();
    reference.reset().unwrap();
    assert_eq!(
        moe.prefill(&mut a, &[6, 4, 2]).unwrap().logits,
        ordinary.prefill(&mut reference, &[6, 4, 2]).unwrap().logits
    );
    let cache = moe.source.expert_cache_stats().unwrap();
    assert_eq!(cache.capacity_bytes, 0);
    assert_eq!(cache.resident_bytes, 0);
    assert_eq!(cache.payload_bytes_read, 0);
    assert!(cache.mapped_bypasses > 0);
    assert_eq!(moe.report()["expert_warmup"]["enabled"], false);
    assert_eq!(number(resources.report(), "host_reserved_bytes"), dense_bytes + moe_bytes);

    drop(moe);
    assert_eq!(number(resources.report(), "resident_models"), 2);
    drop(a);
    assert_eq!(number(resources.report(), "resident_models"), 2);
    drop(b);
    assert_eq!(number(resources.report(), "resident_models"), 1);
    assert_eq!(number(resources.report(), "host_reserved_bytes"), dense_bytes);
    drop(dense);
    assert_eq!(number(resources.report(), "resident_models"), 1);
    drop(dense_state);
    assert_eq!(number(resources.report(), "resident_models"), 0);
    assert_eq!(number(resources.report(), "host_reserved_bytes"), 0);
}

#[test]
fn managed_cpu_qwen3_moe_matches_ordinary_and_keeps_dense_state_isolated() {
    managed_cpu_moe_matches_ordinary_and_keeps_dense_state_isolated("tiny-qwen3moe.gguf", "qwen3moe");
}

#[test]
#[cfg(feature = "experimental-minicpm5")]
fn managed_cpu_minicpm5_matches_ordinary_and_keeps_dense_state_isolated() {
    managed_cpu_moe_matches_ordinary_and_keeps_dense_state_isolated("tiny-minicpm5.gguf", "minicpm5_moe");
}

#[test]
fn managed_moe_backend_policy_selects_cpu_before_discovery_and_preserves_gpu_intent() {
    let mut automatic = options(Backend::Auto, 1);
    automatic.expert_ram_mib = None;
    automatic.expert_warmup = true;
    let selected = resolve_managed_backend_with_probe("qwen3moe", &automatic, |_| {
        panic!("managed CPU-only architecture must not probe Vulkan")
    }).unwrap();
    assert_eq!(selected.selection.selected, Backend::Cpu);
    assert!(selected.selection.automatic);
    assert!(selected.selection.reason.contains("before hardware discovery"));

    let resources = ManagedResources::new(1024 * MIB, 128 * MIB).unwrap();
    let plan = resources.preflight(&fixture("tiny-qwen3moe.gguf"), 16, &automatic).unwrap();
    assert_eq!(plan.backend, Backend::Cpu);
    assert!(resources.report()["shared_device"].is_null());
    for setting in ["device", "vram", "software"] {
        let mut explicit = automatic.clone();
        match setting {
            "device" => explicit.device = Some(0),
            "vram" => explicit.vram_mib = 128,
            _ => explicit.allow_software_vulkan = true,
        }
        let error = resolve_managed_backend_with_probe("qwen3moe", &explicit, |_| {
            panic!("invalid managed policy must not probe Vulkan")
        }).err().unwrap();
        assert!(error.to_string().contains("explicit Vulkan settings"));
    }
    assert!(validate_managed_model_policy("qwen3moe", &options(Backend::Vulkan, 1)).is_err());
    for arch in ["qwen35", "qwen4exp", "unknown"] {
        assert!(validate_managed_model_policy(arch, &automatic).is_err());
    }
    assert_eq!(
        validate_managed_model_policy("minicpm5_moe", &automatic).is_ok(),
        cfg!(feature = "experimental-minicpm5")
    );
}

#[test]
fn managed_owned_expert_cache_conflicts_fail_before_admission() {
    let resources = ManagedResources::new(1024 * MIB, 0).unwrap();
    let mut args = options(Backend::Cpu, 1);
    args.expert_ram_mib = Some(64);
    for (file, architecture) in [("tiny-qwen3.gguf", "qwen3"), ("tiny-qwen3moe.gguf", "qwen3moe")] {
        let error = validate_managed_model_policy(architecture, &args).unwrap_err();
        assert!(error.to_string().contains("no owned expert cache"));
        assert!(resources.preflight(&fixture(file), 16, &args).is_err());
    }
    assert_eq!(number(resources.report(), "resident_models"), 0);
    assert_eq!(number(resources.report(), "host_reserved_bytes"), 0);
    assert!(resources.report()["shared_device"].is_null());
}

#[test]
fn managed_moe_reservation_covers_routing_ffn_growth_and_all_promised_states() {
    let resources = ManagedResources::new(2 * 1024 * MIB, 0).unwrap();
    let plan = resources.preflight(&fixture("tiny-qwen3moe.gguf"), 16, &options(Backend::Cpu, 1)).unwrap();
    let reserve = |config: &Config| host_reserve(&plan.source, config, 1, Backend::Cpu, &plan.host_plan, None).unwrap().state;
    let base = reserve(&plan.config);
    let mut wider = plan.config.clone();
    wider.expert_feed_forward_length = 1_048_576;
    assert!(reserve(&wider) >= base + 16 * MIB);
    let mut more_routing = plan.config.clone();
    more_routing.expert_count = 65_536;
    more_routing.experts_per_token = 65_536;
    assert!(reserve(&more_routing) >= base + 64 * MIB);
    let mut gated = plan.config.clone();
    gated.architecture = "minicpm5_moe".into();
    assert_eq!(reserve(&gated) - base, (gated.head_count * gated.head_dim * 4) as u64);
    let four = resources.preflight(&fixture("tiny-qwen3moe.gguf"), 16, &options(Backend::Cpu, 4)).unwrap();
    assert_eq!(four.host_plan.state_reserve_bytes, 4 * plan.host_plan.state_reserve_bytes);
    let longer = resources.preflight(&fixture("tiny-qwen3moe.gguf"), 32, &options(Backend::Cpu, 1)).unwrap();
    assert!(longer.host_plan.state_reserve_bytes > plan.host_plan.state_reserve_bytes);
}

#[test]
fn managed_cpu_kv_reservation_covers_moving_vec_growth_for_all_promised_slots() {
    // Trace the actual reserve/append pattern used by ordinary CPU K/V state.
    // The last array to grow can overlap its old allocation with its new one
    // while every earlier array already retains the enlarged capacity.
    let row_width = 4usize;
    let rows = 33usize;
    let mut arrays = [Vec::<f32>::new(), Vec::<f32>::new()];
    let mut possible_peak_floats = 0usize;
    for _ in 0..rows {
        for index in 0..arrays.len() {
            let old = arrays[index].capacity();
            arrays[index].try_reserve(row_width).unwrap();
            let overlap = if arrays[index].capacity() > old { old } else { 0 };
            possible_peak_floats = possible_peak_floats
                .max(arrays.iter().map(Vec::capacity).sum::<usize>() + overlap);
        }
        for array in &mut arrays {
            array.extend_from_slice(&[0.0; 4]);
        }
    }
    let twice_full_payload_floats = 2 * arrays.len() * row_width * rows;
    assert!(possible_peak_floats > twice_full_payload_floats);

    // Scale the same power-of-two boundary analytically, so the allocation
    // overlap is larger than the fixed64MiB allowance without allocating GiB
    // in the test. Only the tiny capacity trace above allocates K/V arrays.
    let scale = 1024usize;
    let resources = ManagedResources::new(2 * 1024 * MIB, 0).unwrap();
    let plan = resources.preflight(&fixture("tiny-qwen3.gguf"), 16, &options(Backend::Cpu, 1)).unwrap();
    let mut geometry = plan.config.clone();
    geometry.block_count = 1;
    geometry.head_count = 1;
    geometry.head_count_kv = 1;
    geometry.head_dim = row_width * scale;
    geometry.embedding_length = geometry.head_dim;
    geometry.rope_dimension_count = geometry.head_dim;
    geometry.context_length = (rows - 1) * scale + 1;
    geometry.training_context_length = geometry.context_length;
    let moving_peak_bytes = possible_peak_floats as u128 * scale as u128 * scale as u128 * 4;
    let one = host_reserve(&plan.source, &geometry, 1, Backend::Cpu, &plan.host_plan, None).unwrap();
    let four = host_reserve(&plan.source, &geometry, 4, Backend::Cpu, &plan.host_plan, None).unwrap();
    assert!(one.state as u128 >= moving_peak_bytes);
    assert!(four.state as u128 >= moving_peak_bytes * 4);
    assert_eq!(four.state, one.state * 4);
}

#[test]
#[cfg(feature = "experimental-minicpm5")]
fn managed_minicpm5_shared_ffn_geometry_contributes_to_state_reservation() {
    let path = fixture("tiny-minicpm5.gguf");
    let resources = ManagedResources::new(2 * 1024 * MIB, 0).unwrap();
    let plan = resources.preflight(&path, 16, &options(Backend::Cpu, 1)).unwrap();
    let mut source = Gguf::open(&path).unwrap();
    let base = host_reserve(&source, &plan.config, 1, Backend::Cpu, &plan.host_plan, None).unwrap().state;
    // Exercise planning at the accepted maximum FFN width using descriptor
    // geometry only. Execution never loads this deliberately modified header.
    let shared = source.tensors.iter_mut().find(|(name, _)| name.ends_with(".ffn_gate_shexp.weight")).unwrap().1;
    shared.dims[1] = 1_048_576;
    let wider = host_reserve(&source, &plan.config, 1, Backend::Cpu, &plan.host_plan, None).unwrap().state;
    assert!(wider >= base + 16 * MIB);
}

#[test]
fn managed_plans_reject_foreign_owner_and_failed_load_releases_reservation() {
    let path = fixture("tiny-qwen3.gguf");
    let resources = ManagedResources::new(1024 * MIB, 0).unwrap();
    let other = ManagedResources::new(1024 * MIB, 0).unwrap();
    let plan = resources
        .preflight(&path, 16, &options(Backend::Cpu, 1))
        .unwrap();
    assert!(other.can_admit(&plan).is_err());
    assert!(other.load(plan, |_| {}).is_err());
    assert_eq!(number(resources.report(), "resident_models"), 0);
    let mut bad = resources
        .preflight(&path, 16, &options(Backend::Cpu, 1))
        .unwrap();
    Arc::get_mut(&mut bad.source).unwrap().meta.insert(
        "tokenizer.ggml.model".into(),
        GgufValue::String("unsupported".into()),
    );
    assert!(resources.load(bad, |_| {}).is_err());
    assert_eq!(number(resources.report(), "host_reserved_bytes"), 0);
    let ready = resources
        .preflight(&path, 16, &options(Backend::Cpu, 1))
        .unwrap();
    assert!(resources.can_admit(&ready).unwrap());
    let model = resources.load(ready, |_| {}).unwrap();
    drop(model);
    assert_eq!(number(resources.report(), "resident_models"), 0);
}

#[test]
fn managed_scope_is_checked_before_device_creation_and_slots_change_reserve() {
    let path = fixture("tiny-qwen3.gguf");
    let resources = ManagedResources::new(2 * 1024 * MIB, 0).unwrap();
    let one = resources
        .preflight(&path, 32, &options(Backend::Cpu, 1))
        .unwrap();
    let four = resources
        .preflight(&path, 32, &options(Backend::Cpu, 4))
        .unwrap();
    assert!(four.host_reserve_bytes > one.host_reserve_bytes + 3 * 64 * MIB);
    assert_eq!(four.state_slots, 4);
    assert_eq!(one.device_reserve_bytes, 0);
    assert!(
        resources
            .preflight(
                &fixture("tiny-qwen3moe.gguf"),
                16,
                &options(Backend::Vulkan, 1)
            )
            .is_err()
    );
    assert!(
        resources
            .preflight(&path, 16, &options(Backend::Hybrid, 1))
            .is_err()
    );
    let mut fast = options(Backend::Vulkan, 1);
    fast.fast_math = true;
    assert!(resources.preflight(&path, 16, &fast).is_err());
    assert!(resources.report()["shared_device"].is_null());
    assert_eq!(number(resources.report(), "resident_models"), 0);
}

#[test]
fn managed_ram_headroom_includes_existing_promises_and_largest_os_margin() {
    let resources = ManagedResources::new(1024 * MIB, 0).unwrap();
    let mut args = options(Backend::Cpu, 1);
    args.ram_margin_mib = 64;
    let mut plan = resources
        .preflight(&fixture("tiny-qwen3.gguf"), 16, &args)
        .unwrap();
    assert_eq!(plan.host_plan.available_bytes, 1088 * MIB);
    let mut state = ResourceState {
        host_reserved: plan.host_reserve_bytes,
        ..Default::default()
    };
    state.os_margins.insert(128 * MIB, 1);
    let required = 2 * plan.host_reserve_bytes + 128 * MIB;
    assert!(!ManagedResources::host_headroom(
        &state,
        &plan,
        required - 1
    ));
    assert!(ManagedResources::host_headroom(&state, &plan, required));
    // Evicting the idle model releases its future-state promise and OS policy.
    state.host_reserved = 0;
    state.os_margins.clear();
    assert!(ManagedResources::host_headroom(&state, &plan, required - 1));
    plan.host_reserve_bytes = u64::MAX;
    assert!(!ManagedResources::host_headroom(&state, &plan, u64::MAX));
    assert!(!resources.fits(&state, &plan));
}

struct Temporary(PathBuf);
impl Temporary {
    fn copy_fixture() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "nextora-managed-{}-{}.gguf",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::copy(fixture("tiny-qwen3.gguf"), &path).unwrap();
        Self(path)
    }
}
impl Drop for Temporary {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[test]
fn managed_source_change_after_preflight_is_rejected_before_admission() {
    let file = Temporary::copy_fixture();
    let resources = ManagedResources::new(1024 * MIB, 0).unwrap();
    let plan = resources
        .preflight(&file.0, 16, &options(Backend::Cpu, 1))
        .unwrap();
    // Changing the timestamp leaves the live mapping intact on Windows too.
    let write = std::fs::OpenOptions::new()
        .write(true)
        .open(&file.0)
        .unwrap();
    let changed = std::fs::metadata(&file.0).unwrap().modified().unwrap()
        + std::time::Duration::from_secs(60);
    write
        .set_times(std::fs::FileTimes::new().set_modified(changed))
        .unwrap();
    drop(write);
    let error = resources.load(plan, |_| {}).err().unwrap();
    assert!(
        error.to_string().contains("changed after preflight"),
        "{error:#}"
    );
    assert_eq!(number(resources.report(), "host_reserved_bytes"), 0);
}

#[test]
#[ignore = "requires an explicitly enabled Vulkan adapter"]
fn managed_vulkan_two_models_share_cap_and_preserve_all_slot_outputs() {
    assert_eq!(std::env::var("NEXTORA_VULKAN_TEST").as_deref(), Ok("1"));
    let path = fixture("tiny-qwen3.gguf");
    let args = options(Backend::Vulkan, 2);
    let sizing = ManagedResources::new(2 * 1024 * MIB, 128 * MIB).unwrap();
    let size_plan = sizing.preflight(&path, 32, &args).unwrap();
    let per_model = size_plan.device_reserve_bytes;
    assert!(size_plan.gpu_plan.as_ref().unwrap().state_device_bytes > 0);
    drop(size_plan);
    drop(sizing);
    let resources = ManagedResources::new(2 * 1024 * MIB, per_model * 2).unwrap();
    let first_plan = resources.preflight(&path, 32, &args).unwrap();
    let exact = first_plan.gpu_plan.clone().unwrap();
    if first_plan.device.as_ref().unwrap().info()["software"] == true {
        assert_eq!(
            exact.device_local_host_charge_bytes,
            first_plan.device_reserve_bytes
        );
        let mut without_dual_charge = exact.clone();
        without_dual_charge.device_local_host_charge_bytes = 0;
        let host_without_dual_charge = host_reserve(
            &first_plan.source,
            &first_plan.config,
            first_plan.state_slots,
            Backend::Vulkan,
            &first_plan.host_plan,
            Some(&without_dual_charge),
        )
        .unwrap();
        assert_eq!(
            first_plan.host_reserve_bytes,
            host_without_dual_charge.total + first_plan.device_reserve_bytes
        );
    }
    let first = resources.load(first_plan, |_| {}).unwrap();
    let second = resources
        .load(resources.preflight(&path, 32, &args).unwrap(), |_| {})
        .unwrap();
    let gpu = |model: &RuntimeModel| match &model.execution {
        Execution::Vulkan(gpu) => gpu.shared_device().unwrap(),
        _ => panic!("managed Vulkan must not silently fall back"),
    };
    let device = gpu(&first);
    assert!(Arc::ptr_eq(&device, &gpu(&second)));
    assert_eq!(device.budget, per_model * 2);
    let waiting = resources.preflight(&path, 32, &args).unwrap();
    assert!(!resources.can_admit(&waiting).unwrap());
    let before = device.reserved();
    assert!(resources.load(waiting, |_| {}).is_err());
    assert_eq!(device.reserved(), before);
    let mut a = first.new_sequence().unwrap();
    let a_idle = first.new_sequence().unwrap();
    let mut b = second.new_sequence().unwrap();
    let b_idle = second.new_sequence().unwrap();
    assert!(first.new_sequence().is_err());
    let cpu = RuntimeModel::load(&path, 32, &options(Backend::Cpu, 1)).unwrap();
    let mut reference = cpu.new_sequence().unwrap();
    let expected = cpu.prefill(&mut reference, &[2, 4, 6]).unwrap();
    let (left, right) = std::thread::scope(|scope| {
        let left = scope.spawn(|| first.prefill(&mut a, &[2, 4, 6]).unwrap());
        let right = scope.spawn(|| second.prefill(&mut b, &[2, 4, 6]).unwrap());
        (left.join().unwrap(), right.join().unwrap())
    });
    assert_eq!(left.logits, right.logits);
    assert_eq!(left.hidden, right.hidden);
    for (actual, expected) in left.logits.iter().zip(&expected.logits) {
        assert!((actual - expected).abs() <= 3e-4 + expected.abs() * 3e-4);
    }
    assert!(first.prefill(&mut b, &[3]).is_err());
    assert_eq!(b.position(), 3);
    assert!(device.reserved() <= number(resources.report(), "device_reserved_bytes"));
    assert!(device.host_reserved() <= number(resources.report(), "host_reserved_bytes"));
    // The plan includes constructor peaks: dense graphs release unused router,
    // probability and expert-output scratch after graph creation. Compare live
    // bytes to the queried buffer bound before the separate overhead allowance.
    assert!(device.reserved() <= 2 * exact.weight_device_bytes + 4 * exact.state_device_bytes);
    assert_eq!(device.host_reserved(), 4 * exact.state_host_bytes);
    assert_eq!(
        first.report()["execution"]["shared_device_statistics"],
        "reported_once_by_managed_resources"
    );
    assert!(
        first.report()["execution"]["memory"]
            .get("live_allocation_bytes")
            .is_none()
    );
    drop(first);
    assert_eq!(number(resources.report(), "resident_models"), 2);
    drop(a);
    drop(a_idle);
    assert_eq!(number(resources.report(), "resident_models"), 1);
    let replacement = resources.preflight(&path, 32, &args).unwrap();
    assert!(resources.can_admit(&replacement).unwrap());
    drop(replacement);
    drop(second);
    drop(b);
    drop(b_idle);
    assert_eq!(device.reserved(), 0);
    assert_eq!(device.host_reserved(), 0);
    assert_eq!(number(resources.report(), "device_reserved_bytes"), 0);

    // An already-created shared GPU must not inject its adapter index into an
    // otherwise permitted Auto -> CPU choice for a managed MoE architecture.
    let automatic = options(Backend::Auto, 1);
    let cpu_plan = resources
        .preflight(&fixture("tiny-qwen3moe.gguf"), 16, &automatic)
        .unwrap();
    assert_eq!(cpu_plan.backend, Backend::Cpu);
    assert!(cpu_plan.device.is_none());
    let cpu_moe = resources.load(cpu_plan, |_| {}).unwrap();
    assert_eq!(cpu_moe.backend(), Backend::Cpu);
    assert_eq!(device.reserved(), 0);
    drop(cpu_moe);
    assert_eq!(number(resources.report(), "host_reserved_bytes"), 0);
    assert_eq!(number(resources.report(), "resident_models"), 0);
}
