//! Typed selection of independently implemented execution paths.
use crate::{
    gguf::Gguf,
    model::{Config, Model, Sequence, Step},
    tokenizer::Tokenizer,
    vulkan::{KvPlacement, KvPrecision, DeviceOptions, GpuMatvecExecutor, GpuModel, GpuSequence},
};
use anyhow::{Context, Result, bail, ensure};
use clap::{Args, ValueEnum};
use serde::Serialize;
use std::{path::Path, sync::Arc};

#[path = "runtime_managed.rs"]
mod managed;
pub(crate) use managed::ManagedResources;

#[derive(Clone, Copy, Debug, Serialize, ValueEnum, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Backend {
    /// Selection policy, resolved to an execution backend before memory planning.
    Auto,
    Cpu,
    Vulkan,
    Hybrid,
}

#[derive(Args, Clone, Debug)]
pub struct BackendArgs {
    /// Explicit CPU execution (equivalent to --backend cpu).
    #[arg(long, conflicts_with = "backend")]
    pub cpu: bool,
    /// auto: compatible Vulkan or reported CPU selection; cpu: host; vulkan: GPU; hybrid: diagnostic.
    #[arg(long, value_enum)]
    pub backend: Option<Backend>,
    /// Vulkan physical-device index reported by engine doctor.
    #[arg(long)]
    pub device: Option<usize>,
    /// Permit a software Vulkan adapter for numerical testing only.
    #[arg(long)]
    pub allow_software_vulkan: bool,
    /// Quantize Vulkan activations to Q8 for packed integer dot products.
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub fast_math: bool,
    /// Direct cached expert buffers: omitted selects policy, false keeps packed copies.
    #[arg(long, action = clap::ArgAction::Set)]
    pub direct_experts: Option<bool>,
    /// Maximum ordinary Qwen3 MoE expert layers to keep resident in GPU memory.
    #[arg(long)]
    pub gpu_expert_bank_layers: Option<usize>,
    /// Context-cache storage; q4_64 retains all tokens with quantized K/V values.
    #[arg(long, value_enum, default_value = "f32")]
    pub kv_precision: KvPrecision,
    /// Keep attention history in GPU memory or system RAM read by Vulkan.
    #[arg(long, value_enum, default_value = "gpu")]
    pub kv_placement: KvPlacement,
    /// Optional context RAM ceiling in MiB; automatic reserves full history plus working buffers.
    #[arg(long)]
    pub kv_ram_mib: Option<usize>,
    /// Explicit cap for native Vulkan allocations; zero chooses a conservative device budget.
    #[arg(long, default_value_t = 0)]
    pub vram_mib: usize,
    /// Owned CPU expert-cache ceiling in MiB; omitted means automatic after OS/state reserves, zero disables.
    #[arg(long)]
    pub expert_ram_mib: Option<usize>,
    #[arg(long, default_value_t = 4096)]
    pub ram_margin_mib: usize,
    /// Fill the bounded owned expert working set before generation; never reads the entire PLE table.
    #[arg(long,default_value_t=true,action=clap::ArgAction::Set)]
    pub expert_warmup: bool,
    #[arg(skip = 1usize)]
    pub state_slots: usize,
}

impl BackendArgs {
    pub fn selected(&self) -> Result<Backend> {
        let backend = if self.cpu {
            Backend::Cpu
        } else {
            self.backend.ok_or_else(||anyhow::anyhow!("Select --backend auto, cpu, vulkan or hybrid (or --cpu). CPU fallback during hardware selection requires auto; explicit backends never silently change."))?
        };
        ensure!(
            backend != Backend::Cpu
                || (!self.allow_software_vulkan && self.device.is_none() && self.vram_mib == 0),
            "Vulkan options cannot be used with the CPU backend"
        );
        ensure!(
            !self.fast_math || matches!(backend, Backend::Auto | Backend::Vulkan),
            "fast math requires the Vulkan backend"
        );
        ensure!(self.direct_experts != Some(true) || matches!(backend, Backend::Auto | Backend::Vulkan), "direct expert access requires the Vulkan backend");
        ensure!(self.gpu_expert_bank_layers.unwrap_or(0) == 0 || matches!(backend, Backend::Auto | Backend::Vulkan), "GPU expert banks require the Vulkan backend");
        ensure!(!self.kv_precision.is_compact() || matches!(backend, Backend::Auto | Backend::Vulkan), "compact context memory requires the Vulkan backend");
        ensure!(self.kv_placement.is_gpu() || matches!(backend, Backend::Auto | Backend::Vulkan), "RAM context placement requires the Vulkan backend");
        ensure!(self.kv_placement.is_gpu() || self.state_slots == 1, "RAM context placement currently supports one request state slot");
        ensure!(self.kv_ram_mib.is_none() || self.kv_placement == KvPlacement::Ram, "a context RAM cap requires RAM context placement");
        ensure!(!self.kv_precision.is_compact() || self.state_slots == 1, "compact context memory currently supports one request state slot");
        Ok(backend)
    }
    pub fn device_options(&self) -> Result<DeviceOptions> {
        Ok(DeviceOptions {
            state_slots: self.state_slots,
            ram_expert_bank_budget_bytes: None,
            fast_math: self.fast_math,
            direct_experts: self.direct_experts,
            gpu_expert_bank_layers: self.gpu_expert_bank_layers,
            kv_precision: self.kv_precision,
            kv_placement: self.kv_placement,
            host_memory_budget_bytes: self.kv_ram_mib.map(|mib| mib.checked_mul(1024*1024).context("context RAM budget overflow")).transpose()?.unwrap_or(0),
            device_index: self.device,
            allow_software: self.allow_software_vulkan,
            memory_budget_bytes: self
                .vram_mib
                .checked_mul(1024 * 1024)
                .ok_or_else(|| anyhow::anyhow!("VRAM budget overflow"))?,
        })
    }

    fn resolve_for_architecture(&self, architecture: &str) -> Result<ResolvedBackend> {
        self.resolve_architecture_with_probe(architecture, crate::vulkan::select_device)
    }

    fn permits_cpu_selection(&self) -> bool {
        self.device.is_none() && self.vram_mib == 0 && !self.allow_software_vulkan
            && !self.fast_math && self.direct_experts != Some(true)
            && self.gpu_expert_bank_layers.unwrap_or(0) == 0
            && !self.kv_precision.is_compact() && self.kv_placement.is_gpu()
            && self.kv_ram_mib.is_none()
    }

    fn resolve_architecture_with_probe(&self, architecture: &str,
        probe: impl FnOnce(&DeviceOptions) -> Result<Option<usize>>) -> Result<ResolvedBackend> {
        ensure!(crate::supports_architecture(architecture),
            "unsupported or disabled architecture {architecture}; check the architecture feature flag (experimental-minicpm5 or experimental-inkling2)");
        let requested = self.selected()?;
        if architecture == "olmicro" {
            ensure!(matches!(requested, Backend::Auto | Backend::Cpu),
                "Olmicro currently supports native CPU execution only");
        }
        ensure!(requested != Backend::Hybrid || crate::architecture_backends(architecture).contains(&"hybrid"),
            "{architecture} has no verified hybrid execution path; use --backend cpu");
        if !crate::architecture_backends(architecture).contains(&"vulkan") {
            ensure!(requested != Backend::Vulkan,
                "{architecture} has no resident Vulkan graph; check architecture_backends for supported execution");
            if requested == Backend::Auto {
                ensure!(self.permits_cpu_selection(),
                    "{architecture} has no resident Vulkan graph; auto cannot discard explicit Vulkan settings");
                return Ok(ResolvedBackend {
                    selection: BackendSelection { requested, selected: Backend::Cpu, automatic: true,
                        reason: format!("{architecture} has no resident Vulkan graph; auto selected CPU before hardware discovery") },
                    device: self.device_options()?,
                });
            }
        }
        self.resolve_with_probe(probe)
    }

    /// Resolve the policy before any backend-dependent host memory reservation.
    /// Only adapter discovery can choose CPU. Device creation, shader compilation,
    /// model validation, allocation and execution errors are never retried on CPU.
    fn resolve_with_probe(
        &self,
        probe: impl FnOnce(&DeviceOptions) -> Result<Option<usize>>,
    ) -> Result<ResolvedBackend> {
        let requested = self.selected()?;
        let mut device = self.device_options()?;
        let (selected, reason) = if requested != Backend::Auto {
            (requested, "Explicit backend selection".to_owned())
        } else {
            // An adapter index, allocation cap or software-test permission is
            // deliberate GPU configuration. Never silently discard that intent.
            let cpu_allowed = self.permits_cpu_selection();
            match probe(&device) {
                Ok(Some(index)) => {
                    device.device_index = Some(index);
                    (
                        Backend::Vulkan,
                        format!("Compatible Vulkan adapter {index} selected by capabilities"),
                    )
                }
                Ok(None) if cpu_allowed => (
                    Backend::Cpu,
                    "No compatible hardware Vulkan adapter is available; auto selected CPU".into(),
                ),
                Ok(None) => bail!(
                    "auto found no compatible Vulkan adapter; explicit --device, --vram-mib, --allow-software-vulkan --fast-math or --kv-precision settings prevent CPU fallback"
                ),
                Err(error) if cpu_allowed => (
                    Backend::Cpu,
                    format!("Vulkan discovery unavailable; auto selected CPU: {error:#}"),
                ),
                Err(error) => {
                    return Err(error).context(
                        "auto cannot discard explicit Vulkan settings; CPU fallback is disabled",
                    );
                }
            }
        };
        Ok(ResolvedBackend {
            selection: BackendSelection {
                requested,
                selected,
                automatic: requested == Backend::Auto,
                reason,
            },
            device,
        })
    }
}

#[derive(Clone, Debug, Serialize)]
struct BackendSelection {
    requested: Backend,
    selected: Backend,
    automatic: bool,
    reason: String,
}

struct ResolvedBackend {
    selection: BackendSelection,
    device: DeviceOptions,
}

/// Hardware discovery remains useful on CPU-only hosts without a Vulkan loader.
/// Eligibility describes API limits, not successful model execution or speed.
pub fn hardware_report() -> serde_json::Value {
    use serde_json::json;
    let mut report = match crate::vulkan::discover() {
        Ok(mut report) => {
            report["vulkan_available"] = json!(true);
            report["vulkan_discovery_error"] = serde_json::Value::Null;
            report
        }
        Err(error) => json!({
            "engine": "forge-native-vulkan",
            "adapters": [],
            "vulkan_available": false,
            "vulkan_discovery_error": format!("{error:#}"),
            "software_allowed_by_default": false,
            "compute_submitted": false,
            "hardware_performance_verified": false
        }),
    };
    report["platform"] = json!(std::env::consts::OS);
    report["cpu_quant_kernels"] = json!({
        "Q4_K":crate::quant::dot_kernel(crate::quant::QuantType::Q4_K,2048),
        "Q6_K":crate::quant::dot_kernel(crate::quant::QuantType::Q6_K,2048),
        "selection":"runtime CPU/OS feature checks; scalar and AVX2 fallbacks retained"
    });
    report["cpu_available"] = json!(cfg!(any(target_os = "linux", target_os = "windows")));
    report["backend_policies"] = json!(["auto", "cpu", "vulkan", "hybrid"]);
    report
}

enum Execution {
    Cpu(Model),
    Vulkan(GpuModel),
    Hybrid {
        model: Model,
        executor: Arc<GpuMatvecExecutor>,
    },
}

pub struct RuntimeModel {
    execution: Execution,
    pub source: Arc<Gguf>,
    pub tokenizer: Tokenizer,
    backend: Backend,
    selection: BackendSelection,
    host_plan: crate::memory::HostMemoryPlan,
    warmup: serde_json::Value,
    load_timings_ms: serde_json::Value,
    // Declared last: weights, mappings and tokenizer are released before their
    // managed reservation. Sequence leases retain it independently when needed.
    managed: Option<Arc<managed::ManagedReservation>>,
}

pub enum RuntimeSequence {
    Cpu(Sequence),
    Vulkan(GpuSequence),
    Managed(ManagedSequence),
}

pub struct ManagedSequence {
    // The state must drop before the lease releases its promised slot/budget.
    state: Box<RuntimeSequence>,
    _lease: managed::ManagedSequenceLease,
}

impl RuntimeSequence {
    pub fn position(&self) -> usize {
        match self {
            Self::Cpu(s) => s.position(),
            Self::Vulkan(s) => s.position(),
            Self::Managed(s) => s.state.position(),
        }
    }
    pub fn reset(&mut self) -> Result<()> {
        match self {
            Self::Cpu(s) => {
                s.reset();
                Ok(())
            }
            Self::Vulkan(s) => s.reset(),
            Self::Managed(s) => s.state.reset(),
        }
    }
    fn inner_mut(&mut self) -> &mut RuntimeSequence {
        match self {
            Self::Managed(s) => s.state.inner_mut(),
            other => other,
        }
    }
}

pub(crate) enum LoadStep {
    Stage(&'static str, &'static str),
    Upload {
        message: &'static str,
        unit: &'static str,
        completed: usize,
        total: usize,
        bytes: u64,
    },
    Warmup {
        considered: usize,
        total: usize,
        ready: usize,
        bytes: usize,
    },
}

impl RuntimeModel {
    pub(crate) fn is_decision_model(&self) -> bool {
        match &self.execution {
            Execution::Cpu(model) | Execution::Hybrid { model, .. } => model.is_decision_model(),
            Execution::Vulkan(_) => false,
        }
    }

    pub(crate) fn decision_logits(&self, tokens: &[u32], cancelled: impl Fn() -> bool) -> Result<Vec<f32>> {
        // Full-question scratch is covered by the managed model reservation.
        // Hold a promised sequence slot for the entire evaluation even though
        // no persistent or reusable decode sequence is created.
        let _slot = self.managed.as_ref().map(|m| m.lease()).transpose()?;
        match &self.execution {
            Execution::Cpu(model) | Execution::Hybrid { model, .. } => model.decision_logits(tokens, cancelled),
            Execution::Vulkan(_) => bail!("native decision scoring has no resident Vulkan graph"),
        }
    }

    /// Geometry/RAM planning and physical budget discovery only; no Vulkan
    /// logical device, GPU allocation or inference is performed.
    pub fn fit_plan(path: &Path, context: usize, options: &BackendArgs) -> Result<serde_json::Value> {
        let source = Arc::new(Gguf::open(path)?);
        let checked = Model::load(Arc::clone(&source), context)?;
        ensure!(options.direct_experts != Some(true) || matches!(checked.config().architecture.as_str(), "qwen3" | "qwen3moe"), "direct expert access currently supports ordinary Qwen3 and Qwen3 MoE");
        let mut resolved = options.resolve_for_architecture(&checked.config().architecture)?;
        let backend = resolved.selection.selected;
        ensure!(options.kv_placement.is_gpu() || matches!(checked.config().architecture.as_str(),"qwen3"|"qwen3moe"),
            "RAM context placement currently supports ordinary Qwen3 and Qwen3 MoE");
        let mut host_plan = crate::memory::plan_with_kv(&source, context, options.state_slots,
            backend != Backend::Vulkan, options.expert_ram_mib, options.ram_margin_mib,
            options.kv_precision, options.kv_placement, options.kv_ram_mib)?;
        let (adapter, execution_plan) = if backend == Backend::Vulkan {
            host_plan.apply_vulkan_budget(&source, &mut resolved.device)?;
            (crate::vulkan::inspect_device(&resolved.device)?,
                GpuModel::fit_memory_report(checked.config(), &source, &resolved.device)?)
        } else if backend == Backend::Hybrid {
            (crate::vulkan::inspect_device(&resolved.device)?, serde_json::json!({
                "execution":"cpu_state_with_bounded_gpu_projection_cache",
                "full_context_gpu_state":false,"host_context_reserve_bytes":host_plan.state_reserve_bytes,
                "all_dense_weights_pinned":!matches!(checked.config().architecture.as_str(), "qwen35" | "minicpm5_moe"),
            }))
        } else { (serde_json::Value::Null, serde_json::Value::Null) };
        Ok(serde_json::json!({"engine":crate::ENGINE_ID,"backend_selection":resolved.selection,
            "config":checked.config(),"host_memory_plan":host_plan,"adapter":adapter,
            "execution_plan":execution_plan,"gpu_compute_submitted":false}))
    }
    /// Allocates/touches a disposable full-context state reserve. This is an
    /// allocation proof, distinct from processing a full prompt or model quality.
    pub fn probe_capacity(&self) -> Result<serde_json::Value> {
        ensure!(self.managed.is_none(), "managed model state is reserved by slot admission; standalone capacity probing is unavailable");
        match &self.execution {
            Execution::Vulkan(model) => model.probe_capacity(),
            Execution::Cpu(_) | Execution::Hybrid { .. } => {
                let bytes = usize::try_from(self.host_plan.state_reserve_bytes).context("host capacity probe exceeds address range")?;
                let mut allocation = Vec::<u8>::new();
                allocation.try_reserve_exact(bytes).context("allocate full host context reserve")?;
                allocation.resize(bytes, 0);
                // Volatile nonzero writes commit every page; reading calloc's
                // untouched zero pages would not establish physical RAM capacity.
                let mut checksum = 0u64;
                for offset in (0..bytes).step_by(4096) {
                    unsafe {
                        let byte = allocation.as_mut_ptr().add(offset);
                        std::ptr::write_volatile(byte, 1);
                        checksum += u64::from(std::ptr::read_volatile(byte));
                    }
                }
                let report = serde_json::json!({"capacity_proof":"host_geometry_reserve_allocated_and_touched",
                    "context_tokens":self.context(),"host_reserve_bytes":bytes,"touch_checksum":checksum,
                    "history_tokens_processed":0,"long_context_quality_verified":false});
                drop(allocation);
                Ok(report)
            }
        }
    }
    pub fn load(path: &Path, context: usize, options: &BackendArgs) -> Result<Self> {
        Self::load_with_progress(path, context, options, |_| {})
    }

    pub(crate) fn load_with_progress(
        path: &Path,
        context: usize,
        options: &BackendArgs,
        progress: impl Fn(LoadStep),
    ) -> Result<Self> {
        Self::load_cached(path, context, options, crate::host_kv::Format::F32, 0, false, progress)
    }

    pub(crate) fn load_cached(
        path: &Path,
        context: usize,
        options: &BackendArgs,
        host_kv: crate::host_kv::Format,
        recurrent_cache_bytes: usize,
        prompt_lookup: bool,
        progress: impl Fn(LoadStep),
    ) -> Result<Self> {
        ensure!(host_kv == crate::host_kv::Format::F32 || options.selected()? == Backend::Cpu,
            "--host-kv q8/q4/q3 requires explicit --backend cpu");
        // Reject invalid GGUF and unsupported tokenizer metadata before probing
        // drivers or allocating any Vulkan resources. This also prevents an
        // unnecessary hardware probe on CPU-only hosts with an invalid model.
        let load_start = std::time::Instant::now();
        progress(LoadStep::Stage(
            "mapping",
            "Reading GGUF headers and mapping model shards",
        ));
        let mut g = Gguf::open(path)?;
        let mapping_ms = load_start.elapsed().as_secs_f64() * 1000.0;
        ensure!(options.direct_experts != Some(true) || g.meta.get("general.architecture").and_then(|v| v.as_str()).is_some_and(|arch| matches!(arch, "qwen3" | "qwen3moe")), "direct expert access currently supports ordinary Qwen3 and Qwen3 MoE");
        ensure!(
            !options.fast_math || g.meta.get("general.architecture").and_then(|v| v.as_str()).is_some_and(|arch| matches!(arch, "qwen3" | "qwen3moe")),
            "fast math currently supports ordinary Qwen3 and Qwen3 MoE"
        );
        ensure!(options.kv_placement.is_gpu() || g.meta.get("general.architecture").and_then(|v|v.as_str()).is_some_and(|arch| matches!(arch,"qwen3"|"qwen3moe")), "RAM context placement currently supports ordinary Qwen3 and Qwen3 MoE");
        ensure!(!options.kv_precision.is_compact() || g.meta.get("general.architecture").and_then(|v| v.as_str()).is_some_and(|arch| matches!(arch, "qwen3" | "qwen3moe")), "compact context memory currently supports ordinary Qwen3 and Qwen3 MoE");
        let tokenizer_start = std::time::Instant::now();
        progress(LoadStep::Stage("tokenizer", "Building the tokenizer"));
        let tokenizer = Tokenizer::from_gguf(&g)?;
        let tokenizer_ms = tokenizer_start.elapsed().as_secs_f64() * 1000.0;
        let backend_start = std::time::Instant::now();
        progress(LoadStep::Stage(
            "detecting",
            "Selecting the execution backend",
        ));
        let mut resolved = options.resolve_for_architecture(g.meta.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("unknown"))?;
        let backend_selection_ms = backend_start.elapsed().as_secs_f64() * 1000.0;
        let backend = resolved.selection.selected;
        if resolved.selection.automatic {
            eprintln!("Nextora backend: {backend:?}. {}", resolved.selection.reason);
        }
        let routed_device_cache = backend != Backend::Vulkan
            || g.meta
                .get("general.architecture")
                .and_then(|v| v.as_str())
                .is_some_and(|arch| matches!(arch, "qwen3moe" | "qwen4exp"));
        let memory_plan_start = std::time::Instant::now();
        progress(LoadStep::Stage(
            "planning",
            "Planning RAM, expert storage and sequence state",
        ));
        if prompt_lookup {
            ensure!(g.meta.get("general.architecture").and_then(|v| v.as_str())
                .is_some_and(|a| matches!(a, "qwen3" | "qwen3moe")),
                "--prompt-lookup applies only to Qwen3 and Qwen3 MoE");
        }
        let mut host_plan = crate::memory::plan_host_cache(
            &g,
            context,
            options.state_slots,
            backend != Backend::Vulkan,
            if routed_device_cache {
                options.expert_ram_mib
            } else {
                Some(0)
            },
            options.ram_margin_mib,
            crate::memory::available_memory()?,
            options.kv_precision,
            options.kv_placement,
            options.kv_ram_mib,
            host_kv,
            recurrent_cache_bytes,
            // Target rows and device readback each use at most 4 MiB.
            if prompt_lookup { 2 * crate::speculative::SERVE_ROW_LIMIT } else { 0 },
        )?;
        if backend == Backend::Vulkan {
            host_plan.apply_vulkan_budget(&g, &mut resolved.device)?;
        }
        g.set_expert_cache_capacity(if routed_device_cache {
            host_plan.expert_cache_capacity_bytes
        } else {
            0
        })?;
        let memory_plan_ms = memory_plan_start.elapsed().as_secs_f64() * 1000.0;
        let source = Arc::new(g);
        let runtime_start = std::time::Instant::now();
        progress(LoadStep::Stage(
            "initializing",
            match backend {
                Backend::Vulkan => "Initializing Vulkan and uploading GPU weights",
                Backend::Hybrid => "Initializing the CPU model and GPU projection cache",
                _ => "Initializing the CPU model",
            },
        ));
        let uploaded = |message, unit, completed, total, bytes| {
            progress(LoadStep::Upload {
                message,
                unit,
                completed,
                total,
                bytes,
            });
        };
        let execution = match backend {
            Backend::Cpu => Execution::Cpu(Model::load(source.clone(), context)?),
            Backend::Vulkan => Execution::Vulkan(GpuModel::load_with_progress(
                source.clone(),
                context,
                resolved.device,
                &uploaded,
            )?),
            Backend::Hybrid => {
                let executor = Arc::new(GpuMatvecExecutor::new(resolved.device)?);
                let model = Model::load_with_executor(source.clone(), context, executor.clone())?;
                // Dense Qwen3.5 checkpoints can exceed VRAM; keep their matrix
                // cache bounded instead of pinning every tensor (including MTP).
                if !matches!(source.meta.get("general.architecture").and_then(|v| v.as_str()), Some("qwen35" | "minicpm5_moe")) {
                    executor.pin_dense_with_progress(&source, &uploaded)?;
                }
                Execution::Hybrid { model, executor }
            }
            Backend::Auto => {
                bail!("automatic backend policy was not resolved before model loading")
            }
        };
        let config_vocab_size = match &execution {
            Execution::Cpu(model) | Execution::Hybrid { model, .. } => model.config().vocab_size,
            Execution::Vulkan(model) => model.config().vocab_size,
        };
        ensure!(
            tokenizer.vocab_size() == config_vocab_size,
            "tokenizer vocabulary and model disagree"
        );
        let runtime_init_ms = runtime_start.elapsed().as_secs_f64() * 1000.0;
        // Warmup is potentially expensive: only perform it for an accepted
        // tokenizer/model pair. Expert warmup never changes model precision.
        let warmup_start = std::time::Instant::now();
        let (banked_layers, bank_ram) = match &execution {
            Execution::Vulkan(model) => model.expert_bank_usage(),
            _ => (0, 0),
        };
        let unused = host_plan.ram_expert_bank_budget_bytes.checked_sub(bank_ram)
            .context("RAM expert banks exceeded their planned partition")?;
        if unused > 0 {
            // Device load has already reduced its own hard RAM cap by this amount.
            host_plan.ram_expert_bank_budget_bytes = bank_ram;
            host_plan.vulkan_host_budget_bytes -= unused;
            host_plan.expert_cache_capacity_bytes += usize::try_from(unused)?;
            source.resize_expert_cache(host_plan.expert_cache_capacity_bytes)?;
        }
        let fused_inkling = source.meta.get("general.architecture").and_then(|v| v.as_str()) == Some("inkling2_loop");
        let warmup = if options.expert_warmup && fused_inkling {
            serde_json::json!({"enabled":false,"reason":"fused Inkling experts populate the bounded cache on demand"})
        } else if options.expert_warmup && routed_device_cache {
            progress(LoadStep::Stage("warming", "Preparing the expert cache"));
            serde_json::to_value(source.warm_expert_cache_from_layer(banked_layers, |total, report| {
                progress(LoadStep::Warmup {
                    considered: report.experts_considered,
                    total,
                    ready: report.experts_ready,
                    bytes: report.payload_bytes_loaded,
                });
            })?)?
        } else {
            serde_json::json!({"enabled":false})
        };
        let warmup_ms = warmup_start.elapsed().as_secs_f64() * 1000.0;
        let load_timings_ms = serde_json::json!({
            "gguf_mapping": mapping_ms,
            "tokenizer_construction": tokenizer_ms,
            "backend_selection": backend_selection_ms,
            "memory_planning": memory_plan_ms,
            "runtime_initialization": runtime_init_ms,
            "expert_warmup": warmup_ms,
            "total": load_start.elapsed().as_secs_f64() * 1000.0,
            "unit": "milliseconds",
        });
        Ok(Self {
            execution,
            source,
            tokenizer,
            backend,
            selection: resolved.selection,
            host_plan,
            warmup,
            load_timings_ms,
            managed: None,
        })
    }
    pub fn config(&self) -> &Config {
        match &self.execution {
            Execution::Cpu(m) | Execution::Hybrid { model: m, .. } => m.config(),
            Execution::Vulkan(m) => m.config(),
        }
    }
    pub fn context(&self) -> usize {
        self.config().context_length
    }
    pub fn vocab_size(&self) -> usize {
        self.config().vocab_size
    }
    pub fn backend(&self) -> Backend {
        self.backend
    }
    pub fn new_sequence(&self) -> Result<RuntimeSequence> {
        ensure!(!self.is_decision_model(),
            "decision classifiers use full-question scoring and cannot allocate reusable generation sequences");
        let lease = self.managed.as_ref().map(|reservation| reservation.lease()).transpose()?;
        let state = match &self.execution {
            Execution::Cpu(m) | Execution::Hybrid { model: m, .. } => {
                RuntimeSequence::Cpu(m.sequence_with_format(self.host_plan.host_kv_format))
            }
            Execution::Vulkan(m) => RuntimeSequence::Vulkan(m.new_sequence()?),
        };
        Ok(match lease {
            Some(lease) => RuntimeSequence::Managed(ManagedSequence { state: Box::new(state), _lease: lease }),
            None => state,
        })
    }
    pub fn step_into(
        &self,
        state: &mut RuntimeSequence,
        token: u32,
        output: &mut Step,
    ) -> Result<()> {
        match (&self.execution, state.inner_mut()) {
            (Execution::Cpu(m) | Execution::Hybrid { model: m, .. }, RuntimeSequence::Cpu(s)) => {
                m.step_into(s, token, output)
            }
            (Execution::Vulkan(m), RuntimeSequence::Vulkan(s)) => m.step_into(s, token, output),
            _ => bail!("sequence belongs to another execution backend"),
        }
    }
    /// The server may split a known prompt to check for client disconnects.
    /// Keep its output reusable at every completed chunk boundary.
    pub(crate) fn prefill_chunk_into(
        &self,
        state: &mut RuntimeSequence,
        tokens: &[u32],
        prompt_end: usize,
        output: &mut Step,
    ) -> Result<()> {
        match (&self.execution, state.inner_mut()) {
            (Execution::Cpu(model) | Execution::Hybrid { model, .. }, RuntimeSequence::Cpu(s)) => {
                model.prefill_into(s, tokens, output)
            }
            (Execution::Vulkan(model), RuntimeSequence::Vulkan(s)) => {
                model.prefill_chunk_into(s, tokens, prompt_end, output)
            }
            _ => bail!("sequence belongs to another execution backend"),
        }
    }
    pub fn prefill(&self, state: &mut RuntimeSequence, tokens: &[u32]) -> Result<Step> {
        match (&self.execution, state.inner_mut()) {
            (Execution::Cpu(m) | Execution::Hybrid { model: m, .. }, RuntimeSequence::Cpu(s)) => {
                m.prefill(s, tokens)
            }
            (Execution::Vulkan(m), RuntimeSequence::Vulkan(s)) => m.prefill(s, tokens),
            _ => bail!("sequence belongs to another execution backend"),
        }
    }
    pub(crate) fn mtp_target(&self) -> Result<&crate::qwen35::Qwen35> {
        ensure!(self.managed.is_none(), "managed residency does not reserve native MTP state");
        let model = match &self.execution {
            Execution::Cpu(model) | Execution::Hybrid { model, .. } => model,
            Execution::Vulkan(_) => bail!("native MTP currently supports CPU or hybrid execution"),
        };
        let target = model.qwen35_model().context("native MTP currently requires dense GGUF qwen35")?;
        target.mtp_ready()?;
        Ok(target)
    }
    pub(crate) fn speculative_verification_mode(&self) -> Result<&'static str> {
        ensure!(self.managed.is_none(), "managed residency currently supports ordinary generation; speculative state needs a separate reservation");
        ensure!(matches!(self.config().architecture.as_str(), "qwen3" | "qwen3moe"),
            "speculative verification supports ordinary Qwen3 and Qwen3 MoE");
        match &self.execution {
            Execution::Cpu(_) | Execution::Hybrid { .. } => Ok("serial_target_reference"),
            Execution::Vulkan(model) => model.speculative_verification_mode(),
        }
    }
    pub(crate) fn verify_tokens(&self, state: &mut RuntimeSequence, tokens: &[u32], outputs: &mut Vec<Step>) -> Result<()> {
        self.speculative_verification_mode()?;
        match (&self.execution, state.inner_mut()) {
            (Execution::Cpu(model) | Execution::Hybrid {model, ..}, RuntimeSequence::Cpu(sequence)) => model.verify_tokens(sequence,tokens,outputs),
            (Execution::Vulkan(model), RuntimeSequence::Vulkan(sequence)) => model.verify_tokens(sequence,tokens,outputs),
            _ => bail!("sequence belongs to another execution backend"),
        }
    }
    pub(crate) fn rewind_speculative(&self, state: &mut RuntimeSequence, position: usize) -> Result<()> {
        self.speculative_verification_mode()?;
        match (&self.execution, state.inner_mut()) {
            (Execution::Cpu(model) | Execution::Hybrid {model, ..}, RuntimeSequence::Cpu(sequence)) => model.rewind_speculative(sequence,position),
            (Execution::Vulkan(model), RuntimeSequence::Vulkan(sequence)) => model.rewind_speculative(sequence,position),
            _ => bail!("sequence belongs to another execution backend"),
        }
    }
    pub(crate) fn host_memory_plan(&self) -> &crate::memory::HostMemoryPlan { &self.host_plan }
    pub(crate) fn vulkan_device(&self) -> Option<Arc<crate::vulkan::Device>> {
        // An attached drafter would need its own manager reservation. Existing
        // standalone DSpark models remain unchanged and still expose the device.
        if self.managed.is_some() { return None; }
        match &self.execution {
            Execution::Vulkan(model) => model.shared_device().ok(),
            _ => None,
        }
    }
    pub(crate) fn target_tap_verification_mode(&self) -> Result<&'static str> {
        ensure!(self.managed.is_none(), "managed residency does not reserve speculative target taps");
        ensure!(self.config().architecture == "qwen3", "DSpark target taps require dense ordinary Qwen3");
        Ok(match &self.execution {
            Execution::Vulkan(_) => "vulkan_recorded_token_block_with_taps",
            Execution::Cpu(_) | Execution::Hybrid {..} => "serial_target_reference_with_taps",
        })
    }
    pub(crate) fn step_with_taps(&self, state: &mut RuntimeSequence, token: u32, layers: &[usize],
        project_output: bool, admit_experts: bool, output: &mut Step, taps: &mut Vec<f32>) -> Result<()> {
        self.target_tap_verification_mode()?;
        match (&self.execution,state.inner_mut()) {
            (Execution::Cpu(model) | Execution::Hybrid {model,..}, RuntimeSequence::Cpu(sequence)) =>
                model.step_with_taps(sequence,token,layers,project_output,admit_experts,output,taps),
            (Execution::Vulkan(model), RuntimeSequence::Vulkan(sequence)) =>
                model.step_with_taps(sequence,token,layers,project_output,output,taps),
            _ => bail!("sequence belongs to another execution backend"),
        }
    }
    pub(crate) fn verify_tokens_with_taps(
        &self, state: &mut RuntimeSequence, tokens: &[u32], layers: &[usize],
        outputs: &mut Vec<crate::model::TappedStep>,
    ) -> Result<()> {
        self.target_tap_verification_mode()?;
        match (&self.execution, state.inner_mut()) {
            (Execution::Cpu(model) | Execution::Hybrid {model,..}, RuntimeSequence::Cpu(sequence)) =>
                model.verify_tokens_with_taps(sequence,tokens,layers,outputs),
            (Execution::Vulkan(model), RuntimeSequence::Vulkan(sequence)) =>
                model.verify_tokens_with_taps(sequence,tokens,layers,outputs),
            _ => bail!("sequence belongs to another execution backend"),
        }
    }
    pub fn future_ram_reserve_bytes(&self) -> u64 {
        match &self.execution {
            Execution::Vulkan(model) => {
                let stats = model.memory_stats();
                if stats["kv_placement"] == "ram" || self.host_plan.ram_expert_bank_budget_bytes > 0 {
                    self.host_plan.vulkan_host_budget_bytes.saturating_sub(stats["host_live_allocation_bytes"].as_u64().unwrap_or(0))
                } else { 0 }
            },
            _ => 0,
        }
    }
    pub fn report(&self) -> serde_json::Value {
        let execution = match &self.execution {
            Execution::Cpu(_) => {
                serde_json::json!({"backend":"cpu","fallback":if self.selection.automatic {"auto_selection_cpu"} else {"none"}})
            }
            Execution::Vulkan(m) if self.managed.is_some() => {
                serde_json::json!({"backend":"vulkan","fallback":"none",
                    "adapter":m.adapter_info(),"memory":self.managed.as_ref().unwrap().report(),
                    "shared_device_statistics":"reported_once_by_managed_resources"})
            }
            Execution::Vulkan(m) => {
                serde_json::json!({"backend":"vulkan","fallback":"no_implicit_backend_or_external_runtime_fallback", "expert_budget_policy":"MoE execution retains all selected experts; bounded GPU caches and CPU expert executions are counted in memory statistics", "adapter":m.adapter_info(),"memory":m.memory_stats()})
            }
            Execution::Hybrid { executor, .. } => {
                serde_json::json!({"backend":"vulkan_hybrid","execution":"CPU model state and explicitly selected Vulkan/CPU projection policy","statistics":executor.stats()})
            }
        };
        let inkling = match &self.execution {
            Execution::Cpu(model) | Execution::Hybrid { model, .. } => model.inkling_config(),
            Execution::Vulkan(_) => None,
        };
        serde_json::json!({"engine":crate::ENGINE_ID,"version":crate::ENGINE_VERSION,"config":self.config(),
            "inkling2":inkling,
            "backend_selection":self.selection,
            "host_memory_plan":self.host_plan,"expert_warmup":self.warmup,
            "managed_reservation":self.managed.as_ref().map(|r|r.report()),
            "future_ram_reserve_bytes":self.future_ram_reserve_bytes(),
            "model_load_timings_ms":self.load_timings_ms,
            "execution":execution,"mapped_weight_bytes":self.source.mapped_bytes(),"shards":self.source.shard_paths(),
            "expert_cache":self.source.expert_cache_stats().map(|s|serde_json::to_value(s).unwrap_or_default()).unwrap_or_else(|e|serde_json::json!({"error":e.to_string()})),"kv_precision":execution["memory"]["kv_precision"].as_str()
                .map(str::to_owned).unwrap_or_else(|| self.host_plan.host_kv_format.name().to_ascii_uppercase())})
    }
}

pub fn greedy(logits: &[f32]) -> Result<u32> {
    ensure!(!logits.is_empty(), "empty or non-finite logits");
    let mut best_score = f32::NEG_INFINITY;
    let mut best = 0;
    for (id, &score) in logits.iter().enumerate() {
        ensure!(score.is_finite(), "empty or non-finite logits");
        if score > best_score {
            best = id;
            best_score = score;
        }
    }
    Ok(u32::try_from(best)?)
}

#[cfg(test)]
mod backend_selection_tests {
    use super::*;

    #[test]
    #[ignore = "requires explicit Vulkan execution"]
    fn software_vulkan_ram_bank_runtime_fit_and_load() {
        assert_eq!(std::env::var("NEXTORA_VULKAN_TEST").as_deref(), Ok("1"));
        // Isolate model-wide environment controls from concurrent tests.
        if std::env::var_os("NEXTORA_BANK_RUNTIME_TEST_CHILD").is_none() {
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--ignored", "--exact", "runtime::backend_selection_tests::software_vulkan_ram_bank_runtime_fit_and_load"])
                .env("NEXTORA_BANK_RUNTIME_TEST_CHILD", "1")
                .env("NEXTORA_RAM_EXPERT_BANK_LAYERS", "1")
                .env("NEXTORA_GPU_EXPERT_BANK_LAYERS", "0")
                .status().unwrap();
            assert!(result.success());
            return;
        }
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-qwen3moe.gguf");
        let mut options = args(Backend::Vulkan);
        options.allow_software_vulkan = true;
        options.state_slots = 2;
        options.expert_ram_mib = Some(1);
        options.expert_warmup = true;
        options.ram_margin_mib = 0;
        let fit = RuntimeModel::fit_plan(&path, 32, &options).unwrap();
        let planned = &fit["host_memory_plan"];
        let requested = planned["ram_expert_bank_budget_bytes"].as_u64().unwrap();
        assert!(requested > 0);
        assert_eq!(planned["vulkan_host_budget_bytes"].as_u64().unwrap(),
            planned["state_reserve_bytes"].as_u64().unwrap() + requested);
        let model = RuntimeModel::load(&path, 32, &options).unwrap();
        let Execution::Vulkan(gpu) = &model.execution else { panic!("expected Vulkan"); };
        let (layers, used) = gpu.expert_bank_usage();
        assert_eq!(layers, 1);
        assert!(used > 0 && used <= requested);
        assert_eq!(model.host_plan.ram_expert_bank_budget_bytes, used);
        assert_eq!(model.host_plan.vulkan_host_budget_bytes, model.host_plan.state_reserve_bytes + used);
        assert_eq!(model.host_plan.expert_cache_capacity_bytes as u64 + used,
            planned["expert_cache_capacity_bytes"].as_u64().unwrap() + requested);
        assert_eq!(gpu.memory_stats()["host_allocation_budget_bytes"], model.host_plan.vulkan_host_budget_bytes);
        assert_eq!(model.source.expert_cache_stats().unwrap().resident_entries, 0);
        let mut seq = model.new_sequence().unwrap();
        let logits = model.prefill(&mut seq, &[2, 3]).unwrap().logits;
        drop(seq);
        drop(model);
        options.expert_ram_mib = Some(0);
        let fallback = RuntimeModel::load(&path, 32, &options).unwrap();
        let Execution::Vulkan(gpu) = &fallback.execution else { panic!("expected Vulkan"); };
        assert_eq!(gpu.expert_bank_usage(), (0, 0));
        let mut seq = fallback.new_sequence().unwrap();
        assert_eq!(fallback.prefill(&mut seq, &[2, 3]).unwrap().logits, logits);
    }

    #[test]
    fn direct_expert_cli_preserves_automatic_and_explicit_modes() {
        use clap::Parser;
        #[derive(Parser)] struct Options { #[command(flatten)] backend: BackendArgs }
        let automatic=Options::parse_from(["nextora","--backend","auto"]).backend;
        assert_eq!(automatic.direct_experts,None);
        for (text,value) in [("true",true),("false",false)] {
            let requested=Options::parse_from(["nextora","--backend","vulkan","--direct-experts",text]).backend;
            assert_eq!(requested.direct_experts,Some(value));
            assert_eq!(requested.device_options().unwrap().direct_experts,Some(value));
        }
        let mut forced=args(Backend::Auto); forced.direct_experts=Some(true);
        assert!(forced.resolve_with_probe(|_|Ok(None)).is_err());
        forced.backend=Some(Backend::Cpu);assert!(forced.selected().is_err());
        forced.direct_experts=Some(false);assert!(forced.selected().is_ok());
    }

    fn args(backend: Backend) -> BackendArgs {
        BackendArgs {
            cpu: false,
            backend: Some(backend),
            device: None,
            allow_software_vulkan: false,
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
            state_slots: 1,
        }
    }

    #[test]
    fn auto_uses_compatible_adapter_and_pins_its_index() {
        let result = args(Backend::Auto)
            .resolve_with_probe(|options| {
                assert!(!options.allow_software);
                assert_eq!(options.device_index, None);
                Ok(Some(2))
            })
            .unwrap();
        assert_eq!(result.selection.requested, Backend::Auto);
        assert_eq!(result.selection.selected, Backend::Vulkan);
        assert_eq!(result.device.device_index, Some(2));
        assert!(result.selection.automatic);
    }

    #[test]
    fn auto_selects_cpu_when_no_compatible_adapter_exists() {
        let result = args(Backend::Auto)
            .resolve_with_probe(|_| Ok(None))
            .unwrap();
        assert_eq!(result.selection.selected, Backend::Cpu);
        assert!(result.selection.reason.contains("No compatible hardware"));
        assert!(result.selection.automatic);
    }

    #[test]
    fn auto_reports_loader_unavailability() {
        let result = args(Backend::Auto)
            .resolve_with_probe(|_| bail!("Vulkan loader is missing"))
            .unwrap();
        assert_eq!(result.selection.selected, Backend::Cpu);
        assert!(result.selection.reason.contains("Vulkan loader is missing"));
    }

    #[test]
    fn auto_never_discards_explicit_gpu_settings() {
        let mut explicit_device = args(Backend::Auto);
        explicit_device.device = Some(9);
        let mut explicit_budget = args(Backend::Auto);
        explicit_budget.vram_mib = 512;
        let mut explicit_software = args(Backend::Auto);
        explicit_software.allow_software_vulkan = true;
        let mut explicit_fast = args(Backend::Auto);
        explicit_fast.fast_math = true;
        let mut explicit_compact = args(Backend::Auto);
        explicit_compact.kv_precision = KvPrecision::Q4_64;
        for options in [explicit_device, explicit_budget, explicit_software, explicit_fast, explicit_compact] {
            assert!(options.resolve_with_probe(|_| Ok(None)).is_err());
            assert!(
                options
                    .resolve_with_probe(|_| bail!("invalid/unavailable GPU"))
                    .is_err()
            );
        }
    }

    #[test]
    fn explicit_backends_never_probe_for_an_automatic_fallback() {
        for backend in [Backend::Cpu, Backend::Vulkan, Backend::Hybrid] {
            let result = args(backend)
                .resolve_with_probe(|_| panic!("explicit backend must not run automatic selection"))
                .unwrap();
            assert_eq!(result.selection.requested, backend);
            assert_eq!(result.selection.selected, backend);
            assert!(!result.selection.automatic);
        }
    }

    #[test]
    fn inkling_backend_policy_is_explicitly_cpu_only() {
        let auto=args(Backend::Auto).resolve_architecture_with_probe("inkling2_loop", |_| panic!("Inkling must not probe GPU"));
        assert_eq!(auto.is_ok(),cfg!(feature="experimental-inkling2"));
        if let Ok(cpu)=auto { assert_eq!(cpu.selection.selected,Backend::Cpu); }
        for backend in [Backend::Vulkan,Backend::Hybrid] {
            assert!(args(backend).resolve_architecture_with_probe("inkling2_loop", |_| panic!("unsupported backend must not probe")).is_err());
        }
    }

    #[test]
    fn architecture_policy_resolves_before_discovery_without_discarding_gpu_intent() {
        let automatic = args(Backend::Auto);
        let cpu = automatic.resolve_architecture_with_probe("qwen35", |_| panic!("unsupported graph must not probe")).unwrap();
        assert_eq!(cpu.selection.selected, Backend::Cpu);
        assert!(cpu.selection.reason.contains("qwen35"));
        assert!(args(Backend::Vulkan).resolve_architecture_with_probe("qwen35", |_| panic!("must not probe")).is_err());
        assert!(automatic.resolve_architecture_with_probe("unknown", |_| panic!("must not probe")).is_err());
        let mini = automatic.resolve_architecture_with_probe("minicpm5_moe", |_| panic!("must not probe"));
        assert_eq!(mini.is_ok(), cfg!(feature = "experimental-minicpm5"));
        for change in 0..7 {
            let mut explicit = args(Backend::Auto);
            match change {
                0 => explicit.device = Some(0),
                1 => explicit.vram_mib = 1,
                2 => explicit.allow_software_vulkan = true,
                3 => explicit.fast_math = true,
                4 => explicit.direct_experts = Some(true),
                5 => explicit.kv_precision = KvPrecision::Q4_64,
                _ => explicit.kv_placement = KvPlacement::Ram,
            }
            assert!(explicit.resolve_architecture_with_probe("qwen35", |_| panic!("must not probe")).is_err());
        }
        assert_eq!(args(Backend::Hybrid).resolve_architecture_with_probe("qwen35", |_| panic!("explicit must not probe")).unwrap().selection.selected, Backend::Hybrid);
    }

    #[test]
    fn olmicro_is_explicitly_cpu_only_before_hardware_discovery() {
        let resolve = |backend| args(backend).resolve_architecture_with_probe("olmicro", |_| panic!("CPU-only architecture must not probe"));
        assert_eq!(resolve(Backend::Auto).unwrap().selection.selected, Backend::Cpu);
        assert_eq!(resolve(Backend::Cpu).unwrap().selection.selected, Backend::Cpu);
        assert!(resolve(Backend::Vulkan).is_err());
        assert!(resolve(Backend::Hybrid).is_err());
    }

    #[test]
    fn cpu_gpu_option_conflicts_and_missing_policy_still_fail() {
        let mut cpu = args(Backend::Cpu);
        cpu.device = Some(0);
        assert!(cpu.selected().is_err());
        for backend in [Backend::Cpu, Backend::Hybrid] {
            let mut fast = args(backend);
            fast.fast_math = true;
            assert!(fast.selected().is_err());
            fast.fast_math = false;
            fast.kv_precision = KvPrecision::Q4_64;
            assert!(fast.selected().is_err());
        }
        let mut omitted = args(Backend::Auto);
        omitted.backend = None;
        assert!(omitted.selected().is_err());
        omitted.cpu = true;
        assert_eq!(omitted.selected().unwrap(), Backend::Cpu);
    }

    #[test]
    fn overflowing_memory_option_fails_before_probe() {
        let mut options = args(Backend::Auto);
        options.vram_mib = usize::MAX;
        let error = options
            .resolve_with_probe(|_| panic!("invalid budget must not reach discovery"))
            .err()
            .unwrap();
        assert!(error.to_string().contains("VRAM budget overflow"));
    }
}
