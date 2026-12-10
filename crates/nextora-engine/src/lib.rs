//! Independently implemented Forge model runtime.
//!
//! This crate has no RustingStrata runtime dependency. CPU, Vulkan,
//! and diagnostic hybrid backends share a checked GGUF loader; the explicit
//! auto policy chooses compatible Vulkan hardware or reports CPU selection. Numerical gates
//! and measured target-hardware performance are separate acceptance criteria.

pub(crate) mod autotune;
pub mod cli;
pub mod dspark;
#[cfg(test)]
mod dr_tulu2_tests;
#[cfg(test)]
mod tdecision_header_tests;
// Preserve the existing bounded, tracked-only repository context packer.
#[path = "../../../src/code_context.rs"]
pub mod context;
pub mod context_compaction;
pub mod gguf;
mod host_kv;
pub mod insight;
pub mod inkling_plan;
pub mod inkling;
pub mod math;
pub(crate) mod sparse_attention;
pub mod model_fit;
pub mod offline_quant;
pub mod memory;
pub mod model;
pub mod mtp;
pub mod olmicro;
pub(crate) mod minicpm5;
pub mod performance;
pub mod protocol;
pub mod quant;
pub mod quality;
pub mod qwen38;
pub mod qwen35;
pub(crate) mod prism;
pub mod rope;
pub mod runtime;
pub mod routing;
pub mod server;
pub mod speculative;
pub(crate) mod speculative_sampling;
pub(crate) mod dspark_policy;
pub mod tokenizer;
pub mod vulkan;

pub const ENGINE_ID: &str = "nextora-native";
pub const ENGINE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Discovery, planning and execution use the same build-time contract.
pub(crate) fn architecture_backends(architecture: &str) -> &'static [&'static str] {
    match architecture {
        "qwen3" | "qwen3moe" | "qwen4exp" => &["cpu", "vulkan", "hybrid"],
        "qwen35" => &["cpu", "hybrid"],
        "olmicro" => &["cpu"],
        "inkling2_loop" if cfg!(feature = "experimental-inkling2") => &["cpu"],
        "minicpm5_moe" if cfg!(feature = "experimental-minicpm5") => &["cpu", "hybrid"],
        _ => &[],
    }
}

pub(crate) fn supports_architecture(architecture: &str) -> bool {
    !architecture_backends(architecture).is_empty()
}

pub fn capabilities() -> serde_json::Value {
    let architectures: Vec<_> = ["qwen3", "qwen3moe", "qwen35", "qwen4exp", "olmicro", "minicpm5_moe", "inkling2_loop"]
        .into_iter().filter(|arch| supports_architecture(arch)).collect();
    let architecture_backends: serde_json::Map<_, _> = architectures.iter()
        .map(|arch| (arch.to_string(), serde_json::json!(architecture_backends(arch)))).collect();
    let direct_experts = serde_json::json!({
            "automatic":false,"automatic_uses":"packed","explicit_opt_in":true,
            "nonexpert_pipeline":"ordinary_single_buffer_with_verified_f32_specializations",
            "fast_f32_attention":{"query_heads":32,"kv_heads":4,"head_width":128,
                "original_history":"all_initialized_tokens","selection":"verified_driver_and_active_shape",
                "active_kernels":"see_runtime_adapter_and_dispatch_counters"},
            "fast_f32_router":{"input_width":2048,"output_rows":128,"zero_offsets":true,
                "hardware":"Windows RX 9070 XT, Vulkan driver 8389024, API 1.4.359"},
            "fast_q4_q6_expert_pipeline":"batched_array_64_lanes_packed_word_reads",
            "fast_decode_requires":["direct_experts","fast_math"],
            "specialized_shader_creation_fallback":"existing_direct_and_ordinary_pipelines",
            "fast_q6_expert_pipeline":"batched_array_explicit_scale_order_and_fma",
            "production_unsafe_array_override":false,
            "numerical_validation":{"model":"Qwen3-30B-A3B-abliterated.Q4_K_M","gpu":"AMD Radeon RX 9070 XT",
                "fast_math":true,"context_tokens":40960,"prompt_tokens":21,"forced_decode_steps":128,
                "compared_logits":19447808,"bit_exact_to_packed":true,"scope":"specified model, hardware and trajectory only"},
            "other_models_and_hardware":"experimental; numerical equivalence not verified"
        });
    let mut capabilities = serde_json::json!({
        "engine": ENGINE_ID,
        "version": ENGINE_VERSION,
        "independent_runtime": true,
        "rusting_strata_dependency": false,
        "stage": "native_gpu_and_coding_api_target_hardware_acceptance_pending",
        "architectures": architectures,
        "architecture_backends": architecture_backends,
        "weight_formats": ["F32", "F16", "BF16", "Q4_0", "Q8_0", "Q2_0", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_NL", "IQ4_XS", "NVFP4"],
        "cpu_only_weight_formats": ["NVFP4"],
        "backends": ["cpu", "vulkan", "hybrid"],
        "backend_policies": ["auto", "cpu", "vulkan", "hybrid"],
        "requires_explicit_backend": true,
        "unloaded_service_default_backend": "auto",
        "gpu_vendor_policy": "capabilities_not_vendor_or_model",
        "supported_host_os": ["windows", "linux"],
        "native_accelerator_apis": ["vulkan"],
        "auto_backend": {"preference": "architecture_supported_compatible_vulkan_then_cpu", "resolution": "before_host_memory_planning", "explicit_vulkan_options_disable_cpu_fallback": true, "model_or_execution_errors_trigger_fallback": false},
        "vulkan": true,
        "qwen3_8": true,
        "gguf_shards": true,
        "tool_calling_api": true,
        "http_server": true,
        "configuration_ui": true,
        "startup_without_model": true,
        "settings_persistence": "explicit_json_file",
        "model_discovery": "bounded_read_only_complete_gguf_scan",
        "model_router": {"enabled_by":"serve --router-config FILE","architectures":["qwen3","qwen35"],"backends":["cpu","vulkan"],"per_model_backend":true,"qwen35_backend":"cpu","selection":["exact_id","configured_alias","native_tdecision_label_scores"],"lazy_loading":true,"shared_device_budget":true,"learned_routing":true,"decision_preview":"/api/router/decide","decision_probability_scope":"allowed_label_scores_not_task_success_guarantees","configuration":"immutable_per_service_process"},
        "http_architecture_policy": "validated_native_architectures",
        "model_setup": {"separate_native_worker":true,"phases":["verify","fit_memory","benchmark","save_profile","explicit_use","warmup"],"default_goal":"maximum_memory_fit","full_window_speed_verified":false},
        "experimental_direct_experts": direct_experts,
        "context_cache": {"gpu_state_placements":["gpu","ram"],"gpu_state_precision":["f32","q4_64"],"ram_placement_architectures":["qwen3","qwen3moe"],"compact_architectures":["qwen3","qwen3moe"],"retains_all_initialized_tokens":true},
        "concurrency": {"active_maximum": 4, "default_active": 1, "bounded_fifo_queue": true, "continuous_batching": false},
        "moe_loading": {"owned_bounded_host_cache": true, "direct_io_with_reported_buffered_fallback": true, "bounded_gpu_expert_cache_for_qwen4exp": true, "lazy_ple_rows": true, "prefill_protects_decode_cache": true, "selected_experts_omitted": 0, "transfer_compute_overlap": false},
        "gpu_performance_verified": false,
        "state": "immutable_mapped_model_and_independent_sequences",
        "fallback": "auto_selection_only_no_runtime_or_external_fallback",
        "qwen_vulkan_budget_policy": "retain_every_selected_expert; explicit_counted_CPU_expert_execution_if_device_working_set_cannot_fit",
        "hardware_performance_claim": "none"
    });
    capabilities["experimental_prism_vulkan_build"] = cfg!(feature = "prism-vulkan").into();
    capabilities["experimental_prism_build"] = cfg!(feature = "experimental-prism").into();
    capabilities["experimental_minicpm5"] = serde_json::json!({"compiled":cfg!(feature="experimental-minicpm5"),"architecture":"minicpm5_moe","pretrained_model_parity_verified":false});
    capabilities["olmicro"] = serde_json::json!({"architecture":"olmicro","schema_version":1,"backends":["cpu"],"positional_encoding":"none","instruction_tuned":false,"chat":false,"raw_completion":true,"physical_gpu_performance_verified":false});
    capabilities["experimental_sparse_attention"] = serde_json::json!({"compiled":cfg!(feature="experimental-sparse-attention"),"architecture":"qwen4exp","opt_in":"NEXTORA_SPARSE_FLASH_ATTENTION=1","selection":"existing_QSA_cells","physical_gpu_performance_verified":false});
    capabilities["experimental_speculative"] = serde_json::json!({"compiled":cfg!(feature="experimental-speculative"),"command":"speculate","draft_source":"prompt_lookup","sampling":"greedy","http_enabled":false,"physical_gpu_performance_verified":false});
    capabilities["experimental_mtp"] = serde_json::json!({"compiled":cfg!(feature="experimental-mtp"),"command":"mtp-generate","draft_source":"trained_qwen35_nextn_block","target_architecture":"qwen35","backends":["cpu","hybrid"],"maximum_draft_tokens":32,"maximum_target_snapshots":1,"verification":"serial_with_recurrent_rollback_and_prefix_replay","sampling":"exact_greedy","http_enabled":false,"pretrained_model_parity_verified":false,"physical_gpu_performance_verified":false});
    capabilities["experimental_dspark"] = serde_json::json!({"compiled":cfg!(feature="experimental-dspark"),"command":"dspark-generate","draft_source":"Qwen3DSparkModel_vanilla","draft_backends":["cpu","resident_vulkan"],"target_architecture":"qwen3","target_backends":["cpu","hybrid","vulkan"],"target_verification":["serial_with_taps","bounded_block_with_taps"],"sampling":["exact_greedy","temperature_top_k_top_p_with_residual_correction"],"confidence_policy":["fixed_prefix","per_request_calibrated_latency_adaptive"],"http_enabled":false,"pretrained_target_pair_parity_verified":false,"physical_gpu_performance_verified":false});
    capabilities["experimental_inkling2"] = serde_json::json!({"compiled":cfg!(feature="experimental-inkling2"),"architecture":"inkling2_loop","backend":"cpu","execution":"native_text_fixed_loop_with_learned_messages","selected_experts_omitted":0,"sliding_kv":"bounded_ring_per_logical_visit","pretrained_model_parity_verified":false,"physical_gpu_performance_verified":false,"gguf_nvfp4_cpu_supported":true,"raw_safetensors_nvfp4_supported":false,"vision_supported":false});
    capabilities
}
