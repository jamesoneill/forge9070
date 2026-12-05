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
        gpu_expert_bank_layers: None,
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
    let mut b_out = Step::default();
    second.prefill_chunk_into(&mut b, &[2, 4], 3, &mut b_out).unwrap();
    second.prefill_chunk_into(&mut b, &[6], 3, &mut b_out).unwrap();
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

#[test]
fn managed_cpu_qwen35_specialist_matches_standalone_and_releases_recurrent_reserve() {
    let path = fixture("tiny-qwen35.gguf");
    let args = options(Backend::Cpu, 2);
    let resources = ManagedResources::new(2 * 1024 * MIB, 0).unwrap();
    let plan = resources.preflight(&path, 64, &args).unwrap();
    assert_eq!(plan.backend, Backend::Cpu);
    assert_eq!(plan.device_reserve_bytes, 0);
    let model = resources.load(plan, |_| {}).unwrap();
    let standalone = RuntimeModel::load(&path, 64, &options(Backend::Cpu, 1)).unwrap();
    let mut sequence = model.new_sequence().unwrap();
    let mut expected = standalone.new_sequence().unwrap();
    assert_eq!(model.prefill(&mut sequence, &[3, 8, 19, 77]).unwrap().logits,
        standalone.prefill(&mut expected, &[3, 8, 19, 77]).unwrap().logits);
    assert!(resources.report()["shared_device"].is_null());
    drop(model);
    assert_eq!(number(resources.report(), "resident_models"), 1);
    drop(sequence);
    assert_eq!(number(resources.report(), "host_reserved_bytes"), 0);
    // A configured native Vulkan choice cannot silently use CPU.
    assert!(resources.preflight(&path, 64, &options(Backend::Vulkan, 1)).is_err());
}

#[test]
fn managed_decision_model_does_not_allocate_an_idle_generation_slot() {
    let path = fixture("tiny-tdecision.gguf");
    let args = options(Backend::Cpu, 1);
    let resources = ManagedResources::new(2 * 1024 * MIB, 0).unwrap();
    let model = resources.load(resources.preflight(&path, 32, &args).unwrap(), |_| {}).unwrap();
    assert!(model.is_decision_model());
    assert!(model.new_sequence().is_err());
    let expected = model.decision_logits(&[3, 8, 19, 77], || false).unwrap();
    assert!(model.new_sequence().is_err());
    assert_eq!(expected, model.decision_logits(&[3, 8, 19, 77], || false).unwrap());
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
    let mut banked = fast.clone();
    banked.gpu_expert_bank_layers = Some(1);
    assert!(resources.preflight(&path, 16, &banked).err().unwrap().to_string().contains("expert banks"));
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
}
