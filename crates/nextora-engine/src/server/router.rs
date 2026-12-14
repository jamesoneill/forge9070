//! Immutable request routing and bounded, coalesced on-demand model loading.
//!
//! The registry owns loaded instances; a request lease pins one instance from
//! preparation through response completion. Cold loading never owns a generation
//! permit. ManagedResources owns aggregate memory admission and its reservations
//! live as long as the actual runtime resources, not just a catalogue entry.
use super::*;
use crate::runtime::{Backend, ManagedResources};
use serde::Deserialize;
use std::{collections::BTreeSet, fs::File};

const MAX_CONFIG_BYTES: usize = 1024 * 1024;
const MAX_BODY_BYTES: usize = 8 * 1024 * 1024;
const FAILURE_COOLDOWN: Duration = Duration::from_secs(5);
const POLL_INTERVAL: Duration = Duration::from_millis(25);

fn default_resident() -> usize {
    2
}
fn default_loading() -> usize {
    1
}
fn default_waiters() -> usize {
    32
}
fn default_idle() -> u64 {
    300
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelSpec {
    id: String,
    /// An individual CPU specialist can share a router with a Vulkan model.
    #[serde(default)]
    backend: Option<ModelBackend>,
    ctx: Option<usize>,
    max_tokens: Option<usize>,
    parallel: Option<usize>,
    #[serde(default)]
    pinned: bool,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum ModelBackend {
    Cpu,
    Vulkan,
}
impl ModelBackend {
    fn runtime(self) -> Backend {
        match self { Self::Cpu => Backend::Cpu, Self::Vulkan => Backend::Vulkan }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RouterConfig {
    version: u32,
    ram_budget_mib: usize,
    #[serde(default)]
    vram_budget_mib: usize,
    #[serde(default = "default_resident")]
    max_resident_models: usize,
    #[serde(default = "default_loading")]
    max_loading: usize,
    #[serde(default = "default_waiters")]
    max_waiters: usize,
    #[serde(default = "default_idle")]
    idle_timeout_secs: u64,
    #[serde(default)]
    aliases: BTreeMap<String, Vec<String>>,
    default_model: Option<String>,
    #[serde(default)]
    decision: Option<crate::routing::DecisionConfig>,
    models: Vec<ModelSpec>,
}

impl RouterConfig {
    fn validate(&self) -> Result<()> {
        ensure!(self.version == 1, "router config version must be 1");
        ensure!(
            (1..=16 * 1024 * 1024).contains(&self.ram_budget_mib),
            "router ram_budget_mib must be in 1..=16777216"
        );
        ensure!(
            self.vram_budget_mib <= 16 * 1024 * 1024,
            "router vram_budget_mib exceeds 16777216"
        );
        ensure!(
            (1..=1024).contains(&self.models.len()),
            "router requires 1..=1024 models"
        );
        ensure!(
            (1..=1024).contains(&self.max_resident_models),
            "max_resident_models must be in 1..=1024"
        );
        ensure!(
            self.max_loading == 1,
            "this router version requires max_loading=1"
        );
        ensure!(
            (1..=4096).contains(&self.max_waiters),
            "max_waiters must be in 1..=4096"
        );
        ensure!(
            self.idle_timeout_secs <= 31_536_000,
            "idle_timeout_secs must be at most one year; 0 disables idle expiry"
        );
        ensure!(
            self.aliases.len() <= 1024,
            "router supports at most 1024 aliases"
        );
        let mut ids = BTreeSet::new();
        for model in &self.models {
            ensure!(
                !model.id.is_empty() && model.id.len() <= 32768,
                "model must be an exact nonempty catalogue ID"
            );
            ensure!(
                ids.insert(model.id.clone()),
                "duplicate model ID {:?}",
                model.id
            );
            ensure!(
                model.ctx.is_none_or(|n| (2..=1_048_576).contains(&n)),
                "model context must be in 2..=1048576"
            );
            ensure!(
                model.max_tokens.is_none_or(|n| n > 0 && n < 1_048_576),
                "model max_tokens must be positive and below 1048576"
            );
            ensure!(
                model.parallel.is_none_or(|n| (1..=4).contains(&n)),
                "model parallel must be in 1..=4"
            );
        }
        ensure!(
            self.models.iter().filter(|m| m.pinned).count() <= self.max_resident_models,
            "pinned model count exceeds max_resident_models"
        );
        for (alias, candidates) in &self.aliases {
            ensure!(
                !alias.is_empty() && alias.len() <= 32768,
                "alias must be a nonempty model name"
            );
            ensure!(
                !candidates.is_empty() && candidates.len() <= self.models.len(),
                "alias {alias:?} must contain registered model IDs"
            );
            let mut unique = BTreeSet::new();
            for id in candidates {
                ensure!(
                    ids.contains(id),
                    "alias {alias:?} references unregistered model {id:?}"
                );
                ensure!(unique.insert(id), "alias {alias:?} repeats model {id:?}");
            }
        }
        ensure!(
            self.default_model
                .as_ref()
                .is_none_or(|id| ids.contains(id)),
            "default_model must be an exact registered model ID"
        );
        if let Some(decision) = &self.decision {
            decision.validate(&ids.iter().map(String::as_str).collect())?;
            ensure!(!self.aliases.contains_key(&decision.alias),
                "decision alias cannot also be a static alias");
        }
        Ok(())
    }
}

struct Descriptor {
    path: PathBuf,
    args: ServeArgs,
    pinned: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Unloaded,
    Loading,
    WaitingCapacity,
    Ready,
    Evicting,
    Failed,
}
impl Phase {
    fn name(self) -> &'static str {
        match self {
            Self::Unloaded => "unloaded",
            Self::Loading => "loading",
            Self::WaitingCapacity => "waiting_capacity",
            Self::Ready => "ready",
            Self::Evicting => "evicting",
            Self::Failed => "failed",
        }
    }
    fn loading(self) -> bool {
        matches!(self, Self::Loading | Self::WaitingCapacity)
    }
}

struct Entry {
    phase: Phase,
    model: Option<Arc<ServedModel>>,
    unload_pending: bool,
    active_leases: usize,
    waiters: usize,
    loads: u64,
    load_attempts: u64,
    coalesced_waiters: u64,
    last_used: Instant,
    last_error: Option<String>,
    retry_at: Option<Instant>,
    host_reservation_bytes: u64,
    device_reservation_bytes: u64,
    reservation_admitted: bool,
    progress: LoadProgress,
}
impl Entry {
    fn new() -> Self {
        Self {
            phase: Phase::Unloaded,
            model: None,
            unload_pending: false,
            active_leases: 0,
            waiters: 0,
            loads: 0,
            load_attempts: 0,
            coalesced_waiters: 0,
            last_used: Instant::now(),
            last_error: None,
            retry_at: None,
            host_reservation_bytes: 0,
            device_reservation_bytes: 0,
            reservation_admitted: false,
            progress: LoadProgress::default(),
        }
    }

    fn accepts_requests(&self) -> bool {
        self.phase == Phase::Ready && !self.unload_pending
    }

    fn busy_for_unload(&self) -> bool {
        self.phase.loading()
            || self.phase == Phase::Evicting
            || self.waiters > 0
            || self.active_leases > 0
            || self.model.as_ref().is_some_and(|m| Arc::strong_count(m) != 1)
    }
}

struct Waiting {
    ticket: u64,
    model: String,
    bytes: usize,
}
struct State {
    entries: BTreeMap<String, Entry>,
    waiting: VecDeque<Waiting>,
    waiter_bytes: usize,
    next_ticket: u64,
    loading: Option<String>,
    evictions: u64,
    abandoned_loads: u64,
    waiter_high_water: usize,
}
impl State {
    fn remove_waiter(&mut self, ticket: u64) {
        if let Some(index) = self.waiting.iter().position(|w| w.ticket == ticket) {
            let waiter = self.waiting.remove(index).expect("known waiter");
            self.waiter_bytes -= waiter.bytes;
            self.entries
                .get_mut(&waiter.model)
                .expect("immutable model entry")
                .waiters -= 1;
        }
    }
    fn resident_count(&self) -> usize {
        self.entries
            .values()
            .filter(|e| matches!(e.phase, Phase::Ready | Phase::Evicting))
            .count()
    }
}

#[derive(Debug)]
pub(super) struct RouterError {
    pub(super) status: u16,
    pub(super) message: String,
}
impl RouterError {
    pub(super) fn new(status: u16, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }
}
impl std::fmt::Display for RouterError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}
impl std::error::Error for RouterError {}
type Routed<T> = std::result::Result<T, RouterError>;

pub(super) struct Router {
    config: RouterConfig,
    directory: PathBuf,
    descriptors: BTreeMap<String, Descriptor>,
    resources: Arc<ManagedResources>,
    decision: Option<DecisionPolicy>,
    max_waiter_bytes: usize,
    state: Mutex<State>,
    changed: Condvar,
}

pub(super) struct DecisionPolicy {
    pub(super) config: crate::routing::DecisionConfig,
    pub(super) profile: crate::routing::LabelProfile,
}

/// Keep this lease alive until the request's preparation, queueing, generation,
/// and sequence cleanup have finished. Its model Arc also blocks eviction.
pub(super) struct RouterLease {
    pub(super) model: Arc<ServedModel>,
    pub(super) route: Value,
    router: Arc<Router>,
    id: String,
    counted: bool,
}
impl Drop for RouterLease {
    fn drop(&mut self) {
        let mut state = self.router.state.lock().unwrap();
        let entry = state
            .entries
            .get_mut(&self.id)
            .expect("immutable model entry");
        if self.counted {
            entry.active_leases -= 1;
        }
        entry.last_used = Instant::now();
        self.router.changed.notify_all();
    }
}

struct WaiterGuard {
    router: Arc<Router>,
    ticket: Option<u64>,
}
impl Drop for WaiterGuard {
    fn drop(&mut self) {
        if let Some(ticket) = self.ticket {
            self.router.state.lock().unwrap().remove_waiter(ticket);
            self.router.changed.notify_all();
        }
    }
}

fn resolve_choice(
    requested: &str,
    known: &BTreeMap<String, Descriptor>,
    aliases: &BTreeMap<String, Vec<String>>,
    default: Option<&str>,
    ready: impl Fn(&str) -> bool,
) -> Routed<(String, &'static str)> {
    resolve_names(
        requested,
        |id| known.contains_key(id),
        aliases,
        default,
        ready,
    )
}

fn resolve_names(
    requested: &str,
    known: impl Fn(&str) -> bool,
    aliases: &BTreeMap<String, Vec<String>>,
    default: Option<&str>,
    ready: impl Fn(&str) -> bool,
) -> Routed<(String, &'static str)> {
    if requested.is_empty() || requested.len() > 32768 {
        return Err(RouterError::new(
            400,
            "model must be a nonempty registered ID or configured alias",
        ));
    }
    // A real ID always wins, including an ID spelled 'auto'.
    if known(requested) {
        return Ok((requested.to_owned(), "explicit_model"));
    }
    if let Some(candidates) = aliases.get(requested) {
        if let Some(id) = candidates.iter().find(|id| ready(id)) {
            return Ok((id.clone(), "alias_ready_model"));
        }
        return Ok((candidates[0].clone(), "alias_configured_order"));
    }
    if requested == "auto" {
        if let Some(id) = default {
            return Ok((id.to_owned(), "configured_default"));
        }
    }
    Err(RouterError::new(
        404,
        format!("unknown registered model or alias {requested:?}"),
    ))
}

fn confined_path(directory: &Path, id: &str) -> Result<PathBuf> {
    let path = control::selected_path(directory, id)?;
    let source = crate::gguf::Gguf::open(&path)?;
    ensure!(matches!(source.meta.get("general.architecture")
        .and_then(crate::gguf::Value::as_str), Some("qwen3" | "qwen35")),
        "managed model routing supports dense qwen3 and qwen35 GGUF: {id}");
    for shard in source.shard_paths() {
        let actual = shard
            .canonicalize()
            .with_context(|| format!("resolve model shard {}", shard.display()))?;
        ensure!(
            actual.starts_with(directory) && actual.is_file(),
            "model shard is outside the configured catalogue directory"
        );
    }
    Ok(path)
}

fn eviction_eligible(
    phase: Phase,
    pinned: bool,
    leases: usize,
    waiters: usize,
    owners: usize,
) -> bool {
    phase == Phase::Ready && !pinned && leases == 0 && waiters == 0 && owners == 1
}

impl Router {
    pub(super) fn from_file(
        path: &Path,
        directory: &Path,
        effective: &ServeArgs,
    ) -> Result<Arc<Self>> {
        let mut bytes = Vec::new();
        File::open(path)
            .context("open router config")?
            .take((MAX_CONFIG_BYTES + 1) as u64)
            .read_to_end(&mut bytes)?;
        ensure!(
            bytes.len() <= MAX_CONFIG_BYTES,
            "router config exceeds 1 MiB"
        );
        let config: RouterConfig = serde_json::from_slice(&bytes).context("parse router config")?;
        config.validate()?;
        let directory = control::checked_directory(directory)?;
        ensure!(
            effective.backend.selected()? != Backend::Hybrid,
            "managed routing supports CPU or resident Vulkan, not Hybrid"
        );
        ensure!(
            !effective.backend.fast_math
                && effective.backend.direct_experts != Some(true)
                && effective.backend.kv_precision == crate::vulkan::KvPrecision::F32
                && effective.backend.kv_placement == crate::vulkan::KvPlacement::Gpu
                && effective.backend.kv_ram_mib.is_none(),
            "managed routing requires standard arithmetic and F32 GPU KV; fast math, forced direct experts, compact/RAM KV and kv_ram_mib require single-model mode"
        );
        let mut descriptors = BTreeMap::new();
        for spec in &config.models {
            let path = confined_path(&directory, &spec.id)?;
            let found = control::inspect_model(&directory, &path)?;
            ensure!(
                matches!(found.architecture.as_str(), "qwen3" | "qwen35"),
                "managed routing supports dense qwen3 and qwen35"
            );
            ensure!(
                found.id == spec.id,
                "model IDs must use their exact canonical catalogue spelling: {}",
                found.id
            );
            let mut args = effective.clone();
            if let Some(backend) = spec.backend {
                args.backend.cpu = false;
                args.backend.backend = Some(backend.runtime());
                if matches!(backend, ModelBackend::Cpu) {
                    args.backend.device = None;
                    args.backend.vram_mib = 0;
                    args.backend.allow_software_vulkan = false;
                }
            }
            ensure!(found.architecture != "qwen35"
                || !matches!(args.backend.selected()?, Backend::Vulkan),
                "qwen35 currently requires a CPU model entry in managed routing; resident Vulkan is unavailable");
            args.ctx = spec.ctx.unwrap_or(effective.ctx);
            args.max_tokens = spec
                .max_tokens
                .unwrap_or(effective.max_tokens.min(args.ctx.saturating_sub(1)));
            args.parallel = spec.parallel.unwrap_or(effective.parallel);
            args.backend.state_slots = args.parallel;
            ensure!(
                (2..=1_048_576).contains(&args.ctx),
                "invalid context for {:?}",
                spec.id
            );
            ensure!(
                args.max_tokens > 0 && args.max_tokens < args.ctx,
                "max_tokens must be positive and below context for {:?}",
                spec.id
            );
            ensure!(
                (1..=4).contains(&args.parallel),
                "parallel must be in 1..=4 for {:?}",
                spec.id
            );
            descriptors.insert(
                spec.id.clone(),
                Descriptor {
                    path,
                    args,
                    pinned: spec.pinned,
                },
            );
        }
        let mib = |n: usize| -> Result<u64> {
            u64::try_from(n)?
                .checked_mul(1024 * 1024)
                .context("router memory budget overflow")
        };
        let resources =
            ManagedResources::new(mib(config.ram_budget_mib)?, mib(config.vram_budget_mib)?)?;
        let decision = config.decision.as_ref().map(|policy| -> Result<DecisionPolicy> {
            let classifier = &descriptors[&policy.model];
            ensure!(classifier.args.backend.selected()? == Backend::Cpu,
                "native decision classifier must explicitly use backend cpu");
            ensure!(policy.max_input_tokens <= classifier.args.ctx,
                "decision token limit exceeds classifier context");
            let source = crate::gguf::Gguf::open(&classifier.path)?;
            ensure!(source.meta.get("qwen35.attention.causal")
                .is_some_and(|v| v.as_bool() == Some(false) || v.as_u64() == Some(0)),
                "decision model must have noncausal qwen35 metadata; generic chat/base models are not T-Decision classifiers");
            let relative = Path::new(&policy.label_profile);
            ensure!(relative.components().all(|c| matches!(c, std::path::Component::Normal(_))),
                "decision label profile must be a relative path inside models_dir");
            let path = directory.join(relative).canonicalize().context("resolve decision label profile")?;
            ensure!(path.starts_with(&directory) && path.is_file(),
                "decision label profile is outside models_dir");
            let mut bytes = Vec::new();
            File::open(path)?.take(512 * 1024 + 1).read_to_end(&mut bytes)?;
            ensure!(bytes.len() <= 512 * 1024, "decision label profile exceeds 512 KiB");
            let profile: crate::routing::LabelProfile = serde_json::from_slice(&bytes)
                .context("parse decision label profile")?;
            profile.validate()?;
            for target in policy.routes.iter().map(|r| &r.model).chain(std::iter::once(&policy.fallback)) {
                let target_source = crate::gguf::Gguf::open(&descriptors[target].path)?;
                ensure!(!target_source.meta.get("qwen35.attention.causal")
                    .is_some_and(|v| v.as_bool() == Some(false) || v.as_u64() == Some(0)),
                    "decision target must support causal generation: {target}");
            }
            Ok(DecisionPolicy { config: policy.clone(), profile })
        }).transpose()?;
        let max_waiter_bytes = config
            .max_waiters
            .checked_mul(MAX_BODY_BYTES)
            .context("router waiter byte budget overflow")?;
        let entries = descriptors
            .keys()
            .map(|id| (id.clone(), Entry::new()))
            .collect();
        Ok(Arc::new(Self {
            config,
            directory,
            descriptors,
            resources,
            decision,
            max_waiter_bytes,
            state: Mutex::new(State {
                entries,
                waiting: VecDeque::new(),
                waiter_bytes: 0,
                next_ticket: 1,
                loading: None,
                evictions: 0,
                abandoned_loads: 0,
                waiter_high_water: 0,
            }),
            changed: Condvar::new(),
        }))
    }

    pub(super) fn catalogue(&self) -> BTreeMap<String, PathBuf> {
        self.descriptors
            .iter()
            .map(|(id, descriptor)| (id.clone(), descriptor.path.clone()))
            .collect()
    }

    pub(super) fn decision_policy(&self, requested: &str) -> Option<&DecisionPolicy> {
        if self.descriptors.contains_key(requested) { return None; }
        self.decision.as_ref().filter(|p| p.config.alias == requested)
    }

    pub(super) fn ready(&self, id: &str) -> bool {
        self.state.lock().unwrap().entries.get(id).is_some_and(Entry::accepts_requests)
    }

    pub(super) fn acquire(
        self: &Arc<Self>,
        requested: &str,
        stream: &TcpStream,
        deadline: Instant,
        body_bytes: usize,
    ) -> Routed<RouterLease> {
        self.acquire_inner(requested, stream, deadline, body_bytes, true)
    }

    fn make_lease(
        self: &Arc<Self>,
        id: &str,
        requested: &str,
        reason: &str,
        cold_start: bool,
        started: Instant,
        counted: bool,
        model: Arc<ServedModel>,
    ) -> RouterLease {
        RouterLease {
            model,
            route: json!({"requested_model":requested,"selected_model":id,
            "reason":reason,"cold_start":cold_start,"wait_seconds":started.elapsed().as_secs_f64()}),
            router: Arc::clone(self),
            id: id.to_owned(),
            counted,
        }
    }

    fn acquire_inner(
        self: &Arc<Self>,
        requested: &str,
        stream: &TcpStream,
        deadline: Instant,
        body_bytes: usize,
        need_slot: bool,
    ) -> Routed<RouterLease> {
        if body_bytes > MAX_BODY_BYTES {
            return Err(RouterError::new(400, "request body exceeds 8 MiB"));
        }
        let started = Instant::now();
        if started >= deadline {
            return Err(RouterError::new(504, "router request deadline exceeded"));
        }
        if disconnected(stream) {
            return Err(RouterError::new(499, "client disconnected"));
        }
        let (id, reason, cold_start, ticket) = {
            let mut state = self.state.lock().unwrap();
            let (id, reason) = resolve_choice(
                requested,
                &self.descriptors,
                &self.config.aliases,
                self.config.default_model.as_deref(),
                |id| {
                    state
                        .entries
                        .get(id)
                        .is_some_and(Entry::accepts_requests)
                },
            )?;
            let descriptor = &self.descriptors[&id];
            let entry = state.entries.get_mut(&id).expect("known model");
            // Only stop new work. Clients already in the per-model queue
            // keep their tickets and complete through the loop below.
            if entry.unload_pending {
                return Err(RouterError::new(409, "model is draining for unload"));
            }
            let cold = entry.phase != Phase::Ready;
            if entry.phase == Phase::Ready
                && (!need_slot
                    || (entry.active_leases < descriptor.args.parallel && entry.waiters == 0))
            {
                if need_slot {
                    entry.active_leases += 1;
                }
                entry.last_used = Instant::now();
                let model = Arc::clone(entry.model.as_ref().expect("ready model"));
                drop(state);
                return Ok(self.make_lease(&id, requested, reason, cold, started, need_slot, model));
            }
            let bytes = state
                .waiter_bytes
                .checked_add(body_bytes)
                .ok_or_else(|| RouterError::new(429, "router waiting byte budget exceeded"))?;
            if state.waiting.len() >= self.config.max_waiters || bytes > self.max_waiter_bytes {
                return Err(RouterError::new(
                    429,
                    "router waiting request or byte budget exceeded",
                ));
            }
            let ticket = state.next_ticket;
            state.next_ticket = ticket
                .checked_add(1)
                .ok_or_else(|| RouterError::new(503, "router ticket space exhausted"))?;
            let entry = state.entries.get_mut(&id).unwrap();
            if entry.phase.loading() || (entry.phase != Phase::Ready && entry.waiters > 0) {
                entry.coalesced_waiters = entry.coalesced_waiters.saturating_add(1);
            }
            entry.waiters += 1;
            state.waiting.push_back(Waiting {
                ticket,
                model: id.clone(),
                bytes: body_bytes,
            });
            state.waiter_bytes = bytes;
            state.waiter_high_water = state.waiter_high_water.max(state.waiting.len());
            (id, reason, cold, ticket)
        };
        let mut waiter = WaiterGuard {
            router: Arc::clone(self),
            ticket: Some(ticket),
        };
        loop {
            if disconnected(stream) {
                return Err(RouterError::new(499, "client disconnected"));
            }
            if Instant::now() >= deadline {
                return Err(RouterError::new(
                    504,
                    "router load or per-model admission deadline exceeded",
                ));
            }
            let mut state = self.state.lock().unwrap();
            let first = state
                .waiting
                .iter()
                .find(|w| w.model == id)
                .is_some_and(|w| w.ticket == ticket);
            let entry = &state.entries[&id];
            if entry.phase == Phase::Ready
                && (!need_slot
                    || (first && entry.active_leases < self.descriptors[&id].args.parallel))
            {
                let model = Arc::clone(entry.model.as_ref().expect("ready model"));
                state.remove_waiter(ticket);
                waiter.ticket = None;
                let entry = state.entries.get_mut(&id).unwrap();
                if need_slot {
                    entry.active_leases += 1;
                }
                entry.last_used = Instant::now();
                drop(state);
                return Ok(self.make_lease(
                    &id, requested, reason, cold_start, started, need_slot, model,
                ));
            }
            if entry.phase == Phase::Failed && entry.retry_at.is_some_and(|at| Instant::now() < at)
            {
                let message = entry
                    .last_error
                    .clone()
                    .unwrap_or_else(|| "model load failed".into());
                drop(state);
                return Err(RouterError::new(
                    503,
                    format!("model {id:?} unavailable (brief retry cooldown): {message}"),
                ));
            }
            let next_cold = state
                .waiting
                .iter()
                .find(|w| {
                    let entry = &state.entries[&w.model];
                    entry.phase == Phase::Unloaded
                        || (entry.phase == Phase::Failed
                            && entry.retry_at.is_none_or(|at| Instant::now() >= at))
                })
                .map(|w| w.model.as_str());
            if state.loading.is_none() && next_cold == Some(id.as_str()) {
                state.loading = Some(id.clone());
                let entry = state.entries.get_mut(&id).unwrap();
                entry.phase = Phase::Loading;
                entry.retry_at = None;
                entry.load_attempts = entry.load_attempts.saturating_add(1);
                entry.progress.begin();
                drop(state);
                self.spawn_loader(id.clone());
                continue;
            }
            let _state = self.changed.wait_timeout(state, POLL_INTERVAL).unwrap().0;
        }
    }

    fn spawn_loader(self: &Arc<Self>, id: String) {
        let worker = Arc::clone(self);
        let target = id.clone();
        let spawned = std::thread::Builder::new()
            .name("nextora-router-load".into())
            .spawn(move || {
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    worker.load_worker(&target)
                }));
                match outcome {
                    Ok(Ok(())) => {}
                    Ok(Err(error)) => worker.fail_load(&target, format!("{error:#}")),
                    Err(_) => worker.fail_load(
                        &target,
                        "model loader panicked; partial resources were released".into(),
                    ),
                }
            });
        if let Err(error) = spawned {
            self.fail_load(
                &id,
                format!("could not start bounded model loader: {error}"),
            );
        }
    }

    fn fail_load(&self, id: &str, message: String) {
        let mut state = self.state.lock().unwrap();
        let entry = state.entries.get_mut(id).unwrap();
        entry.phase = Phase::Failed;
        entry.last_error = Some(message.clone());
        entry.retry_at = Some(Instant::now() + FAILURE_COOLDOWN);
        entry.host_reservation_bytes = 0;
        entry.device_reservation_bytes = 0;
        entry.reservation_admitted = false;
        entry.progress.finish("failed", message);
        state.loading = None;
        self.changed.notify_all();
    }

    fn load_worker(self: &Arc<Self>, id: &str) -> Result<()> {
        let descriptor = &self.descriptors[id];
        // Recheck confinement on every load. The managed plan then freezes its
        // mapped source; no catalogue entry retains a plan while cold.
        let path = confined_path(&self.directory, id)?;
        ensure!(
            path == descriptor.path,
            "catalogue identity changed while the router was running"
        );
        let plan =
            self.resources
                .preflight(&path, descriptor.args.ctx, &descriptor.args.backend)?;
        let limits = self.resources.report();
        let host_cap = limits["host_budget_bytes"]
            .as_u64()
            .context("managed host budget missing")?;
        let device_cap = limits["device_budget_bytes"]
            .as_u64()
            .context("managed device budget missing")?;
        ensure!(
            plan.host_reserve_bytes <= host_cap,
            "model planned RAM reservation of {} bytes exceeds router reservation budget {host_cap}",
            plan.host_reserve_bytes
        );
        ensure!(
            plan.device_reserve_bytes <= device_cap,
            "model requires {} device bytes, exceeding router hard budget {device_cap}",
            plan.device_reserve_bytes
        );
        {
            let mut state = self.state.lock().unwrap();
            let entry = state.entries.get_mut(id).unwrap();
            entry.host_reservation_bytes = plan.host_reserve_bytes;
            entry.device_reservation_bytes = plan.device_reserve_bytes;
        }
        loop {
            let fits = self.resources.can_admit(&plan)?;
            let mut state = self.state.lock().unwrap();
            if state.entries[id].waiters == 0 {
                let entry = state.entries.get_mut(id).unwrap();
                entry.phase = Phase::Unloaded;
                entry.host_reservation_bytes = 0;
                entry.device_reservation_bytes = 0;
                entry.reservation_admitted = false;
                entry.progress.finish(
                    "idle",
                    "Load abandoned before allocation: no waiting clients",
                );
                // Release the frozen source before making the bounded loader
                // slot available to a different request.
                drop(state);
                drop(plan);
                let mut state = self.state.lock().unwrap();
                state.loading = None;
                state.abandoned_loads = state.abandoned_loads.saturating_add(1);
                self.changed.notify_all();
                return Ok(());
            }
            if fits && state.resident_count() < self.config.max_resident_models {
                state.entries.get_mut(id).unwrap().phase = Phase::Loading;
                drop(state);
                break;
            }
            if let Some((victim, model)) = self.take_victim(&mut state, None) {
                drop(state);
                self.finish_eviction(victim, model);
                continue;
            }
            let entry = state.entries.get_mut(id).unwrap();
            entry.phase = Phase::WaitingCapacity;
            entry.progress.update(LoadStep::Stage(
                "waiting_capacity",
                "Waiting for an unleased model or memory reservation",
            ));
            let _state = self.changed.wait_timeout(state, POLL_INTERVAL).unwrap().0;
        }
        let model = self.resources.load(plan, |step| {
            // ManagedResources emits progress only after atomic admission.
            let mut state = self.state.lock().unwrap();
            let entry = state.entries.get_mut(id).unwrap();
            entry.reservation_admitted = true;
            entry.progress.update(step);
        })?;
        let loaded = ServedModel::from_runtime(
            id.to_owned(),
            model,
            descriptor.args.max_tokens,
            descriptor.args.parallel,
        )?;
        let mut state = self.state.lock().unwrap();
        let entry = state.entries.get_mut(id).unwrap();
        entry.model = Some(loaded);
        entry.phase = Phase::Ready;
        entry.loads = entry.loads.saturating_add(1);
        entry.last_error = None;
        entry.retry_at = None;
        entry.last_used = Instant::now();
        entry.progress.finish("ready", "Model ready");
        state.loading = None;
        self.changed.notify_all();
        Ok(())
    }

    fn take_victim(
        &self,
        state: &mut State,
        expired: Option<Duration>,
    ) -> Option<(String, Arc<ServedModel>)> {
        let victim = state
            .entries
            .iter()
            .filter(|(id, entry)| {
                let owners = entry.model.as_ref().map(Arc::strong_count).unwrap_or(0);
                !entry.unload_pending && eviction_eligible(
                    entry.phase,
                    self.descriptors[*id].pinned,
                    entry.active_leases,
                    entry.waiters,
                    owners,
                ) && expired.is_none_or(|ttl| entry.last_used.elapsed() >= ttl)
            })
            .min_by_key(|(_, entry)| entry.last_used)
            .map(|(id, _)| id.clone())?;
        let entry = state.entries.get_mut(&victim).unwrap();
        entry.phase = Phase::Evicting;
        Some((
            victim,
            entry.model.take().expect("eviction candidate owns a model"),
        ))
    }

    fn finish_eviction(&self, id: String, model: Arc<ServedModel>) {
        // Do not hold the registry lock while dropping GPU/sequence resources.
        model.idle.lock().unwrap().clear();
        drop(model);
        let mut state = self.state.lock().unwrap();
        let entry = state.entries.get_mut(&id).unwrap();
        entry.phase = Phase::Unloaded;
        entry.host_reservation_bytes = 0;
        entry.device_reservation_bytes = 0;
        entry.reservation_admitted = false;
        entry.progress.finish("idle", "Model unloaded");
        state.evictions = state.evictions.saturating_add(1);
        self.changed.notify_all();
    }

    pub(super) fn reap_idle(&self) {
        if self.config.idle_timeout_secs == 0 {
            return;
        }
        let ttl = Duration::from_secs(self.config.idle_timeout_secs);
        loop {
            let victim = self.take_victim(&mut self.state.lock().unwrap(), Some(ttl));
            let Some((id, model)) = victim else { break };
            self.finish_eviction(id, model);
        }
    }

    pub(super) fn preload(
        self: &Arc<Self>,
        id: &str,
        stream: &TcpStream,
        deadline: Instant,
    ) -> Routed<Value> {
        if !self.descriptors.contains_key(id) {
            return Err(RouterError::new(
                404,
                "preload requires an exact registered model ID",
            ));
        }
        let lease = self.acquire_inner(id, stream, deadline, 0, false)?;
        let route = lease.route.clone();
        drop(lease);
        Ok(json!({"model":id,"loaded":true,"route":route,"router":self.snapshot()}))
    }

    pub(super) fn unload(&self, id: &str, stream: &TcpStream, wait: Duration) -> Routed<Value> {
        // A single monotonic budget includes all wakeups. The socket check
        // runs outside the registry mutex. Polling also catches an Arc that
        // drops just after the last lease's notification.
        let deadline = Instant::now() + wait;
        let mut waiting = false;
        let model = loop {
            let cancelled = !wait.is_zero() && disconnected(stream);
            let mut state = self.state.lock().unwrap();
            // An abandoned loader marks its entry unloaded just before it
            // drops the mapped source and releases the shared loader slot.
            let loading = state.loading.as_deref() == Some(id);
            let Some(entry) = state.entries.get_mut(id) else {
                return Err(RouterError::new(
                    404,
                    "unload requires an exact registered model ID",
                ));
            };
            if entry.unload_pending && !waiting {
                return Err(RouterError::new(409, "model already has a pending unload"));
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if cancelled || (!wait.is_zero() && remaining.is_zero()) {
                entry.unload_pending = false;
                self.changed.notify_all();
                return Err(if cancelled {
                    RouterError::new(499, "client disconnected")
                } else {
                    RouterError::new(504, "model unload waiting deadline exceeded")
                });
            }
            if loading || entry.busy_for_unload() {
                if wait.is_zero() {
                    return Err(RouterError::new(
                        409,
                        "model has an active load, request, preparation or waiting client",
                    ));
                }
                waiting = true;
                entry.unload_pending = true;
                drop(self.changed.wait_timeout(state, remaining.min(POLL_INTERVAL)).unwrap());
                continue;
            }
            if let Some(model) = entry.model.take() {
                // An explicit administrative unload may override pinned retention.
                // For waiting calls keep new requests out through resource release.
                entry.unload_pending = !wait.is_zero();
                entry.phase = Phase::Evicting;
                break Some(model);
            } else {
                entry.unload_pending = false;
                entry.phase = Phase::Unloaded;
                entry.last_error = None;
                entry.retry_at = None;
                entry.progress.finish("idle", "Model unloaded");
                break None;
            }
        };
        if let Some(model) = model {
            self.finish_eviction(id.to_owned(), model);
            if !wait.is_zero() {
                self.state.lock().unwrap().entries.get_mut(id)
                    .expect("immutable model entry").unload_pending = false;
            }
        }
        self.changed.notify_all();
        Ok(json!({"model":id,"loaded":false,"router":self.snapshot()}))
    }

    pub(super) fn models(&self) -> Vec<Value> {
        let state = self.state.lock().unwrap();
        self.descriptors.iter().map(|(id, descriptor)| {
            let entry = &state.entries[id];
            json!({"id":id,"object":"model","created":0,"owned_by":"local",
                "loaded":entry.phase==Phase::Ready,"state":entry.phase.name(),"pinned":descriptor.pinned})
        }).collect()
    }

    pub(super) fn snapshot(&self) -> Value {
        let memory = self.resources.report();
        let state = self.state.lock().unwrap();
        let models = self.descriptors.iter().map(|(id, descriptor)| {
            let entry = &state.entries[id];
            json!({"id":id,"state":entry.phase.name(),"loads":entry.loads,
                "load_attempts":entry.load_attempts,"coalesced_waiters":entry.coalesced_waiters,
                "waiters":entry.waiters,"active_leases":entry.active_leases,
                "unload_pending":entry.unload_pending,
                "pinned":descriptor.pinned,"backend":descriptor.args.backend.selected().ok(),"ctx":descriptor.args.ctx,
                "max_tokens":descriptor.args.max_tokens,"parallel":descriptor.args.parallel,
                "host_reservation_bytes":if entry.reservation_admitted {entry.host_reservation_bytes} else {0},
                "device_reservation_bytes":if entry.reservation_admitted {entry.device_reservation_bytes} else {0},
                "planned_host_reservation_bytes":entry.host_reservation_bytes,
                "planned_device_reservation_bytes":entry.device_reservation_bytes,
                "last_error":entry.last_error,"retry_after_seconds":entry.retry_at.map(|at|at.saturating_duration_since(Instant::now()).as_secs_f64()),
                "idle_seconds":entry.last_used.elapsed().as_secs_f64(),
                "idle_sequences":entry.model.as_ref().map(|m|m.idle.lock().unwrap().len()).unwrap_or(0),
                "load_progress":entry.progress.snapshot()})
        }).collect::<Vec<_>>();
        json!({"schema":"nextora.router.v1","version":1,"default_model":self.config.default_model,
            "aliases":self.config.aliases,"resident_models":state.resident_count(),
            "decision":self.decision.as_ref().map(|p| json!({"alias":p.config.alias,
                "model":p.config.model,"routes":p.config.routes,"fallback":p.config.fallback,
                "max_input_tokens":p.config.max_input_tokens,"min_probability":p.config.min_probability,
                "min_margin":p.config.min_margin,"execution":"native_cpu_full_question_bidirectional_attention_causal_deltanet",
                "probability_scope":"relative_allowed_label_scores_not_task_success_guarantees"})),
            "loading":usize::from(state.loading.is_some()),"waiters":state.waiting.len(),
            "waiter_bytes":state.waiter_bytes,"waiter_high_water":state.waiter_high_water,
            "active_leases":state.entries.values().map(|e|e.active_leases).sum::<usize>(),
            "evictions":state.evictions,"abandoned_loads":state.abandoned_loads,
            "limits":{"max_resident_models":self.config.max_resident_models,"max_loading":1,
                "max_waiters":self.config.max_waiters,"max_waiter_bytes":self.max_waiter_bytes,
                "idle_timeout_secs":self.config.idle_timeout_secs},
            "memory":memory,"models":models,
            "routing_policy":"exact ID first; configured alias prefers a resident candidate, otherwise configured order",
            "load_policy":"one coalesced loader; no generation permit while loading; request leases pin model instances",
            "configuration":"immutable until service restart",
            "waiter_byte_scope":"buffered waiting request bodies; separate from managed model RAM reservations",
            "cancel_policy":"disconnect/deadline releases only that waiter; shared load continues for other clients; submitted compute is not preempted"})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> RouterConfig {
        serde_json::from_value(json!({"version":1,"ram_budget_mib":64,
            "models":[{"id":"a.gguf"},{"id":"b.gguf"}],
            "aliases":{"auto":["a.gguf","b.gguf"]}}))
        .unwrap()
    }

    #[test]
    fn router_config_is_strict_and_rejects_unbounded_or_ambiguous_entries() {
        config().validate().unwrap();
        for patch in [
            json!({"version":2}),
            json!({"max_loading":2}),
            json!({"ram_budget_mib":0}),
            json!({"max_waiters":0}),
            json!({"max_resident_models":0}),
            json!({"models":[{"id":"a.gguf"},{"id":"a.gguf"}]}),
            json!({"aliases":{"auto":["missing.gguf"]}}),
            json!({"aliases":{"auto":["a.gguf","a.gguf"]}}),
            json!({"default_model":"not-registered"}),
        ] {
            let mut value =
                json!({"version":1,"ram_budget_mib":64,"models":[{"id":"a.gguf"},{"id":"b.gguf"}]});
            for (key, value_patch) in patch.as_object().unwrap() {
                value[key] = value_patch.clone();
            }
            assert!(
                serde_json::from_value::<RouterConfig>(value)
                    .unwrap()
                    .validate()
                    .is_err()
            );
        }
        assert!(
            serde_json::from_value::<RouterConfig>(
                json!({"version":1,"ram_budget_mib":64,"models":[{"id":"a.gguf","unknown":true}]})
            )
            .is_err()
        );
    }

    #[test]
    fn router_exact_ids_win_aliases_and_ready_choice_is_deterministic() {
        let known = |id: &str| matches!(id, "a.gguf" | "b.gguf");
        let aliases = BTreeMap::from([
            ("a.gguf".into(), vec!["b.gguf".into()]),
            ("auto".into(), vec!["a.gguf".into(), "b.gguf".into()]),
        ]);
        assert_eq!(
            resolve_names("a.gguf", known, &aliases, None, |_| true).unwrap(),
            ("a.gguf".into(), "explicit_model")
        );
        assert_eq!(
            resolve_names("auto", known, &aliases, None, |id| id == "b.gguf")
                .unwrap()
                .0,
            "b.gguf"
        );
        assert_eq!(
            resolve_names("auto", known, &aliases, None, |_| true)
                .unwrap()
                .0,
            "a.gguf"
        );
        assert_eq!(
            resolve_names("auto", known, &aliases, None, |_| false)
                .unwrap()
                .0,
            "a.gguf"
        );
        assert_eq!(
            resolve_names("missing", known, &aliases, None, |_| true)
                .unwrap_err()
                .status,
            404
        );
    }

    #[test]
    fn router_default_only_resolves_explicit_auto() {
        let known = |id: &str| id == "a.gguf";
        let aliases = BTreeMap::new();
        assert_eq!(
            resolve_names("auto", known, &aliases, Some("a.gguf"), |_| false)
                .unwrap()
                .0,
            "a.gguf"
        );
        assert_eq!(
            resolve_names("", known, &aliases, Some("a.gguf"), |_| false)
                .unwrap_err()
                .status,
            400
        );
        assert_eq!(
            resolve_names("unknown", known, &aliases, Some("a.gguf"), |_| false)
                .unwrap_err()
                .status,
            404
        );
    }

    #[test]
    fn router_catalogue_rejects_native_moe_before_managed_loading() {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures")
            .canonicalize()
            .unwrap();
        assert!(confined_path(&fixtures, "tiny-qwen3.gguf").is_ok());
        let error = confined_path(&fixtures, "tiny-qwen3moe.gguf").unwrap_err();
        assert!(error.to_string().contains("dense qwen3"));
        assert!(confined_path(&fixtures, "../fixtures/tiny-qwen3.gguf").is_err());
        // The restriction belongs to the managed router, not the native engine.
        let source =
            Arc::new(crate::gguf::Gguf::open(&fixtures.join("tiny-qwen3moe.gguf")).unwrap());
        assert!(crate::model::Model::load(source, 8).is_ok());
    }

    #[test]
    fn router_waiter_removal_releases_exact_model_and_byte_credits_once() {
        let mut state = State {
            entries: BTreeMap::from([("a".into(), Entry::new()), ("b".into(), Entry::new())]),
            waiting: VecDeque::from([
                Waiting {
                    ticket: 1,
                    model: "a".into(),
                    bytes: 7,
                },
                Waiting {
                    ticket: 2,
                    model: "b".into(),
                    bytes: 11,
                },
            ]),
            waiter_bytes: 18,
            next_ticket: 3,
            loading: None,
            evictions: 0,
            abandoned_loads: 0,
            waiter_high_water: 2,
        };
        state.entries.get_mut("a").unwrap().waiters = 1;
        state.entries.get_mut("b").unwrap().waiters = 1;
        state.remove_waiter(1);
        state.remove_waiter(1);
        assert_eq!(state.waiter_bytes, 11);
        assert_eq!(state.entries["a"].waiters, 0);
        assert_eq!(state.entries["b"].waiters, 1);
        state.remove_waiter(2);
        assert_eq!(state.waiter_bytes, 0);
        assert!(state.waiting.is_empty());
    }

    #[test]
    fn router_unload_waits_for_existing_leases_and_releases_reservations() {
        use clap::Parser;
        #[derive(Parser)]
        struct Options {
            #[command(flatten)]
            args: ServeArgs,
        }
        const ID: &str = "tiny-qwen3.gguf";
        const LIMIT: Duration = Duration::from_secs(10);
        let args = Options::parse_from(["nextora", "--backend", "cpu", "--ctx", "32",
            "--ram-margin-mib", "0", "--expert-ram-mib", "0"]).args;
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
        let file = std::env::temp_dir().join(format!("nextora-unload-{}-{}.json",
            std::process::id(), SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()));
        let config = json!({"version":1,"ram_budget_mib":1024,
            "models":[{"id":ID,"parallel":1,"pinned":true}],"aliases":{"auto":[ID]}});
        File::create_new(&file).unwrap().write_all(config.to_string().as_bytes()).unwrap();
        let router = Router::from_file(&file, &fixtures, &args);
        std::fs::remove_file(file).unwrap();
        let router = router.unwrap();
        let socket_pair = || {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            (client, listener.accept().unwrap().0)
        };
        let wait_until = |predicate: fn(&Entry) -> bool| {
            let until = Instant::now() + LIMIT;
            while !predicate(&router.state.lock().unwrap().entries[ID]) {
                assert!(Instant::now() < until, "router state transition timed out");
                std::thread::sleep(Duration::from_millis(1));
            }
        };
        let (_client, socket) = socket_pair();
        let first = router.acquire(ID, &socket, Instant::now() + LIMIT, 0).unwrap();
        assert_eq!(router.unload("auto", &socket, LIMIT).unwrap_err().status, 404);
        assert_eq!(router.unload(ID, &socket, Duration::ZERO).unwrap_err().status, 409);
        assert_eq!(router.unload(ID, &socket, Duration::from_millis(5)).unwrap_err().status, 504);
        assert!(router.ready(ID));

        // A dropped management connection cancels only the unload.
        std::thread::scope(|scope| {
            let (cancel, admin) = socket_pair();
            let router = &router;
            let cancelled = scope.spawn(move || router.unload(ID, &admin, LIMIT));
            wait_until(|entry| entry.unload_pending);
            assert_eq!(router.unload(ID, &socket, LIMIT).unwrap_err().status, 409);
            drop(cancel);
            assert_eq!(cancelled.join().unwrap().unwrap_err().status, 499);
            assert!(router.ready(ID));
        });

        std::thread::scope(|scope| {
            let (_queued_client, queued) = socket_pair();
            let (_admin_client, admin) = socket_pair();
            let router = &router;
            let prior = scope.spawn(move || router.acquire(ID, &queued, Instant::now() + LIMIT, 8));
            wait_until(|entry| entry.waiters == 1);
            let unload = scope.spawn(move || router.unload(ID, &admin, LIMIT));
            wait_until(|entry| entry.unload_pending);
            assert!(!router.ready(ID));
            assert_eq!(router.preload(ID, &socket, Instant::now() + LIMIT).unwrap_err().status, 409);
            drop(first);
            let second = prior.join().unwrap().unwrap();
            assert!(!unload.is_finished());
            let preparing = Arc::clone(&second.model);
            drop(second);
            assert!(router.state.lock().unwrap().entries[ID].busy_for_unload());
            drop(preparing);
            let response = unload.join().unwrap().unwrap();
            assert_eq!(response["router"]["memory"]["host_reserved_bytes"], 0);
            assert_eq!(response["router"]["models"][0]["state"], "unloaded");
            assert_eq!(response["router"]["models"][0]["unload_pending"], false);
            assert_eq!(response["router"]["waiter_bytes"], 0);
            assert_eq!(response["router"]["evictions"], 1);
        });
        assert_eq!(router.unload(ID, &socket, LIMIT).unwrap()["router"]["evictions"], 1);
    }

    #[test]
    fn router_eviction_requires_unpinned_registry_only_ownership() {
        assert!(eviction_eligible(Phase::Ready, false, 0, 0, 1));
        assert!(!eviction_eligible(Phase::Ready, true, 0, 0, 1));
        assert!(!eviction_eligible(Phase::Ready, false, 1, 0, 1));
        assert!(!eviction_eligible(Phase::Ready, false, 0, 1, 1));
        assert!(!eviction_eligible(Phase::Ready, false, 0, 0, 2));
        assert!(!eviction_eligible(Phase::Loading, false, 0, 0, 1));
        assert!(!eviction_eligible(Phase::Evicting, false, 0, 0, 1));
    }
}
