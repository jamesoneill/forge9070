//! Immutable request routing and bounded, coalesced on-demand model loading.
//!
//! The registry owns loaded instances; a request lease pins one instance from
//! preparation through response completion. Cold loading never owns a generation
//! permit. ManagedResources owns aggregate memory admission and its reservations
//! live as long as the actual runtime resources, not just a catalogue entry.
use super::*;
use crate::runtime::{ManagedResources, validate_managed_model_policy};
use serde::Deserialize;
use std::{collections::BTreeSet, fs::File};

const MAX_CONFIG_BYTES: usize = 1024 * 1024;
const MAX_BODY_BYTES: usize = 8 * 1024 * 1024;
const MAX_WAITING_BODY_MIB: usize = 32 * 1024;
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
    ctx: Option<usize>,
    max_tokens: Option<usize>,
    parallel: Option<usize>,
    #[serde(default)]
    pinned: bool,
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
    max_waiting_body_mib: Option<usize>,
    #[serde(default = "default_idle")]
    idle_timeout_secs: u64,
    #[serde(default)]
    aliases: BTreeMap<String, Vec<String>>,
    default_model: Option<String>,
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
            self.max_waiting_body_mib
                .is_none_or(|n| (1..=MAX_WAITING_BODY_MIB).contains(&n)),
            "max_waiting_body_mib must be in 1..=32768 when specified"
        );
        self.waiting_body_budget()?;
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
        Ok(())
    }

    fn waiting_body_budget(&self) -> Result<usize> {
        match self.max_waiting_body_mib {
            Some(mib) => mib
                .checked_mul(1024 * 1024)
                .context("router waiting-body byte budget overflow"),
            None => self
                .max_waiters
                .checked_mul(MAX_BODY_BYTES)
                .context("router waiting-body byte budget overflow"),
        }
    }
}

struct Descriptor {
    path: PathBuf,
    architecture: String,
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

#[derive(Clone, Debug)]
pub(super) struct RouterError {
    pub(super) status: u16,
    pub(super) message: String,
}
impl RouterError {
    fn new(status: u16, message: impl Into<String>) -> Self {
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
    max_waiter_bytes: usize,
    state: Mutex<State>,
    changed: Condvar,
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

/// Only an explicitly supplied, protocol-validated output limit belongs here.
/// Omission retains the chosen model's own default. Prompt fit is checked later
/// with that model's real template and tokenizer, never with a byte heuristic.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct RouteRequirements {
    pub(super) max_output_tokens: Option<usize>,
}

#[derive(Clone, Debug)]
struct RouteCandidate {
    id: String,
    phase: Phase,
    ctx: usize,
    max_tokens: usize,
    parallel: usize,
    active_leases: usize,
    waiters: usize,
    retry_after: Option<Duration>,
    configured_index: usize,
    exclusion: Option<&'static str>,
}
impl RouteCandidate {
    fn available_slots(&self) -> usize {
        self.parallel.saturating_sub(self.active_leases)
    }

    fn can_admit_now(&self) -> bool {
        self.phase == Phase::Ready && self.available_slots() > 0 && self.waiters == 0
    }

    fn preference(&self) -> u8 {
        match self.phase {
            Phase::Ready if self.can_admit_now() => 0,
            Phase::Ready => 1,
            Phase::Loading | Phase::WaitingCapacity => 2,
            Phase::Unloaded | Phase::Failed => 3,
            Phase::Evicting => 4,
        }
    }
}

#[derive(Debug)]
struct RouteDecision {
    requested: String,
    alias: Option<String>,
    requirements: RouteRequirements,
    selected: Option<String>,
    reason: &'static str,
    candidates: Vec<RouteCandidate>,
    error: Option<RouterError>,
}
impl RouteDecision {
    fn choice(&self) -> Routed<(String, &'static str)> {
        self.selected
            .as_ref()
            .map(|id| (id.clone(), self.reason))
            .ok_or_else(|| self.error.clone().expect("unroutable decision has an error"))
    }

    fn preview(&self) -> Value {
        let candidates = self
            .candidates
            .iter()
            .enumerate()
            .map(|(index, candidate)| {
                json!({"model":candidate.id,"state":candidate.phase.name(),
                    "selected":self.selected.as_deref()==Some(candidate.id.as_str()),
                    "eligible":candidate.exclusion.is_none(),
                    "exclusion_reason":candidate.exclusion,
                    "rank":candidate.exclusion.is_none().then_some(index + 1),
                    "configured_index":candidate.configured_index,
                    "ctx":candidate.ctx,"max_tokens":candidate.max_tokens,
                    "parallel":candidate.parallel,"active_leases":candidate.active_leases,
                    "waiters":candidate.waiters,"available_slots":candidate.available_slots(),
                    "can_admit_now":candidate.can_admit_now() && candidate.exclusion.is_none(),
                    "retry_after_seconds":candidate.retry_after.map(|wait|wait.as_secs_f64())})
            })
            .collect::<Vec<_>>();
        json!({"schema":"nextora.router.route.v1","snapshot_only":true,
            "prompt_fit_checked":false,"reservation_performed":false,
            "requested_model":self.requested,"requested_output_tokens":self.requirements.max_output_tokens,
            "alias":self.alias,"selected_model":self.selected,"reason":self.reason,
            "routable":self.selected.is_some(),"candidates":candidates,
            "selection_error":self.error.as_ref().map(|error|json!({"status":error.status,"message":error.message})),
            "scope":"Selection snapshot only; loading, memory admission, template/tokenizer validation and global generation admission are performed by the actual request."})
    }
}

/// Pure selection over a bounded snapshot. It neither starts a loader nor
/// acquires a slot; the caller commits actual admission while holding the same
/// registry lock. Configuration order resolves ties within each availability
/// class, and queued clients prevent a newly arriving alias from barging.
fn resolve_names(
    requested: &str,
    snapshot: impl Fn(&str) -> Option<RouteCandidate>,
    aliases: &BTreeMap<String, Vec<String>>,
    default: Option<&str>,
    requirements: RouteRequirements,
) -> Routed<RouteDecision> {
    if requested.is_empty() || requested.len() > 32768 {
        return Err(RouterError::new(
            400,
            "model must be a nonempty registered ID or configured alias",
        ));
    }
    if requirements.max_output_tokens == Some(0) {
        return Err(RouterError::new(400, "output token limit must be positive"));
    }
    // A real ID always wins, including an ID spelled 'auto'.
    let (alias, direct_reason, mut candidates) = if let Some(candidate) = snapshot(requested) {
        (None, Some("explicit_model"), vec![candidate])
    } else if let Some(ids) = aliases.get(requested) {
        let candidates = ids
            .iter()
            .map(|id| {
                snapshot(id).ok_or_else(|| {
                    RouterError::new(500, "configured alias target is missing from the registry")
                })
            })
            .collect::<Routed<Vec<_>>>()?;
        (Some(requested.to_owned()), None, candidates)
    } else if requested == "auto" && default.is_some() {
        let candidate = snapshot(default.expect("checked default")).ok_or_else(|| {
            RouterError::new(500, "configured default is missing from the registry")
        })?;
        (None, Some("configured_default"), vec![candidate])
    } else {
        return Err(RouterError::new(
            404,
            format!("unknown registered model or alias {requested:?}"),
        ));
    };
    for (index, candidate) in candidates.iter_mut().enumerate() {
        candidate.configured_index = index;
        candidate.exclusion = if requirements
            .max_output_tokens
            .is_some_and(|limit| limit > candidate.max_tokens)
        {
            Some("output_limit_exceeded")
        } else if candidate.phase == Phase::Failed
            && candidate.retry_after.is_some_and(|wait| !wait.is_zero())
        {
            Some("retry_cooldown")
        } else {
            None
        };
    }
    candidates.sort_by_key(|candidate| {
        (
            candidate.exclusion.is_some(),
            if candidate.exclusion.is_none() {
                candidate.preference()
            } else {
                0
            },
            candidate.configured_index,
        )
    });
    let chosen = candidates.iter().find(|candidate| candidate.exclusion.is_none());
    let (selected, reason, error) = if let Some(candidate) = chosen {
        let reason = direct_reason.unwrap_or(match candidate.phase {
            Phase::Ready if candidate.can_admit_now() => "alias_ready_available",
            Phase::Ready => "alias_ready_busy",
            Phase::Loading | Phase::WaitingCapacity => "alias_loading_model",
            _ => "alias_configured_order",
        });
        (Some(candidate.id.clone()), reason, None)
    } else if candidates
        .iter()
        .any(|candidate| candidate.exclusion == Some("retry_cooldown"))
    {
        (
            None,
            "retry_cooldown",
            Some(RouterError::new(
                503,
                format!("no available destination for {requested:?}: compatible models are in a brief load retry cooldown"),
            )),
        )
    } else {
        (
            None,
            "output_limit_exceeded",
            Some(RouterError::new(
                400,
                format!("requested output token limit exceeds every configured destination limit for {requested:?}"),
            )),
        )
    };
    Ok(RouteDecision {
        requested: requested.to_owned(),
        alias,
        requirements,
        selected,
        reason,
        candidates,
        error,
    })
}

fn confined_path(directory: &Path, id: &str, options: &BackendArgs) -> Result<PathBuf> {
    let path = control::selected_path(directory, id)?;
    let source = crate::gguf::Gguf::open(&path)?;
    let architecture = source
        .meta
        .get("general.architecture")
        .and_then(crate::gguf::Value::as_str)
        .context("managed model has no general.architecture")?;
    // Reject unsupported managed policy from the header before ordinary model,
    // tokenizer or template construction during catalogue inspection.
    validate_managed_model_policy(architecture, options)
        .with_context(|| format!("managed routing policy for {id:?}"))?;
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
        let mut descriptors = BTreeMap::new();
        for spec in &config.models {
            let mut args = effective.clone();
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
            let path = confined_path(&directory, &spec.id, &args.backend)?;
            let found = control::inspect_model(&directory, &path)?;
            ensure!(
                found.id == spec.id,
                "model IDs must use their exact canonical catalogue spelling: {}",
                found.id
            );
            // Inspection reopens the source: recheck its observed architecture
            // against the same policy in case the catalogue file changed.
            validate_managed_model_policy(&found.architecture, &args.backend)
                .with_context(|| format!("managed routing policy for {:?}", spec.id))?;
            descriptors.insert(
                spec.id.clone(),
                Descriptor {
                    path,
                    architecture: found.architecture,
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
        let max_waiter_bytes = config.waiting_body_budget()?;
        let entries = descriptors
            .keys()
            .map(|id| (id.clone(), Entry::new()))
            .collect();
        Ok(Arc::new(Self {
            config,
            directory,
            descriptors,
            resources,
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

    pub(super) fn acquire(
        self: &Arc<Self>,
        requested: &str,
        requirements: RouteRequirements,
        stream: &TcpStream,
        deadline: Instant,
        body_bytes: usize,
    ) -> Routed<RouterLease> {
        self.acquire_inner(requested, requirements, stream, deadline, body_bytes, true)
    }

    fn decision(
        &self,
        requested: &str,
        requirements: RouteRequirements,
        state: &State,
    ) -> Routed<RouteDecision> {
        let now = Instant::now();
        resolve_names(
            requested,
            |id| {
                let descriptor = self.descriptors.get(id)?;
                let entry = &state.entries[id];
                Some(RouteCandidate {
                    id: id.to_owned(),
                    phase: entry.phase,
                    ctx: descriptor.args.ctx,
                    max_tokens: descriptor.args.max_tokens,
                    parallel: descriptor.args.parallel,
                    active_leases: entry.active_leases,
                    waiters: entry.waiters,
                    retry_after: entry.retry_at.map(|at| at.saturating_duration_since(now)),
                    configured_index: 0,
                    exclusion: None,
                })
            },
            &self.config.aliases,
            self.config.default_model.as_deref(),
            requirements,
        )
    }

    pub(super) fn preview(
        &self,
        requested: &str,
        requirements: RouteRequirements,
    ) -> Routed<Value> {
        // Read only the existing registry. Do not preflight files, acquire
        // resources, update counters, or start/await a model load.
        let state = self.state.lock().unwrap();
        Ok(self.decision(requested, requirements, &state)?.preview())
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
        requirements: RouteRequirements,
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
            let (id, reason) = self.decision(requested, requirements, &state)?.choice()?;
            let descriptor = &self.descriptors[&id];
            let entry = state.entries.get_mut(&id).expect("known model");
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
        let path = confined_path(&self.directory, id, &descriptor.args.backend)?;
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
                eviction_eligible(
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
        let lease = self.acquire_inner(
            id,
            RouteRequirements::default(),
            stream,
            deadline,
            0,
            false,
        )?;
        let route = lease.route.clone();
        drop(lease);
        Ok(json!({"model":id,"loaded":true,"route":route,"router":self.snapshot()}))
    }

    pub(super) fn unload(&self, id: &str) -> Routed<Value> {
        let model = {
            let mut state = self.state.lock().unwrap();
            let Some(entry) = state.entries.get_mut(id) else {
                return Err(RouterError::new(
                    404,
                    "unload requires an exact registered model ID",
                ));
            };
            if entry.phase.loading()
                || entry.phase == Phase::Evicting
                || entry.waiters > 0
                || entry.active_leases > 0
                || entry
                    .model
                    .as_ref()
                    .is_some_and(|m| Arc::strong_count(m) != 1)
            {
                return Err(RouterError::new(
                    409,
                    "model has an active load, request, preparation or waiting client",
                ));
            }
            if let Some(model) = entry.model.take() {
                // An explicit administrative unload may override pinned retention.
                entry.phase = Phase::Evicting;
                Some(model)
            } else {
                entry.phase = Phase::Unloaded;
                entry.last_error = None;
                entry.retry_at = None;
                entry.progress.finish("idle", "Model unloaded");
                None
            }
        };
        if let Some(model) = model {
            self.finish_eviction(id.to_owned(), model);
        }
        self.changed.notify_all();
        Ok(json!({"model":id,"loaded":false,"router":self.snapshot()}))
    }

    pub(super) fn models(&self) -> Vec<Value> {
        let state = self.state.lock().unwrap();
        self.descriptors.iter().map(|(id, descriptor)| {
            let entry = &state.entries[id];
            json!({"id":id,"object":"model","created":0,"owned_by":"local",
                "loaded":entry.phase==Phase::Ready,"state":entry.phase.name(),"pinned":descriptor.pinned,
                "architecture":descriptor.architecture,"context":descriptor.args.ctx,
                "max_tokens":descriptor.args.max_tokens,"parallel":descriptor.args.parallel})
        }).collect()
    }

    pub(super) fn snapshot(&self) -> Value {
        let memory = self.resources.report();
        let state = self.state.lock().unwrap();
        let models = self.descriptors.iter().map(|(id, descriptor)| {
            let entry = &state.entries[id];
            json!({"id":id,"state":entry.phase.name(),"loads":entry.loads,
                "architecture":descriptor.architecture,
                "load_attempts":entry.load_attempts,"coalesced_waiters":entry.coalesced_waiters,
                "waiters":entry.waiters,"active_leases":entry.active_leases,
                "pinned":descriptor.pinned,"ctx":descriptor.args.ctx,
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
            "loading":usize::from(state.loading.is_some()),"waiters":state.waiting.len(),
            "waiter_bytes":state.waiter_bytes,"waiter_high_water":state.waiter_high_water,
            "active_leases":state.entries.values().map(|e|e.active_leases).sum::<usize>(),
            "evictions":state.evictions,"abandoned_loads":state.abandoned_loads,
            "limits":{"max_resident_models":self.config.max_resident_models,"max_loading":1,
                "max_waiters":self.config.max_waiters,"max_waiter_bytes":self.max_waiter_bytes,
                "max_waiting_body_mib":self.max_waiter_bytes / (1024 * 1024),
                "idle_timeout_secs":self.config.idle_timeout_secs},
            "memory":memory,"models":models,
            "routing_policy":"exact ID first; explicit output limit and failure cooldown filter alias candidates; ready available, ready busy, loading, cold, then evicting; configuration order breaks ties",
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
            json!({"max_waiting_body_mib":0}),
            json!({"max_waiting_body_mib":32769}),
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

    fn candidate(id: &str, phase: Phase) -> RouteCandidate {
        RouteCandidate {
            id: id.to_owned(),
            phase,
            ctx: 4096,
            max_tokens: 128,
            parallel: 1,
            active_leases: 0,
            waiters: 0,
            retry_after: None,
            configured_index: 0,
            exclusion: None,
        }
    }

    fn choose(
        requested: &str,
        models: &[RouteCandidate],
        aliases: &BTreeMap<String, Vec<String>>,
        default: Option<&str>,
        max_output_tokens: Option<usize>,
    ) -> Routed<RouteDecision> {
        resolve_names(
            requested,
            |id| models.iter().find(|model| model.id == id).cloned(),
            aliases,
            default,
            RouteRequirements { max_output_tokens },
        )
    }

    fn pair_alias() -> BTreeMap<String, Vec<String>> {
        BTreeMap::from([("auto".into(), vec!["a.gguf".into(), "b.gguf".into()])])
    }

    #[test]
    fn router_waiting_body_limit_is_independent_and_defaults_to_count_bound() {
        let mut config = config();
        assert_eq!(config.waiting_body_budget().unwrap(), 32 * MAX_BODY_BYTES);
        config.max_waiting_body_mib = Some(3);
        config.validate().unwrap();
        assert_eq!(config.waiting_body_budget().unwrap(), 3 * 1024 * 1024);
        config.max_waiters = 4096;
        assert_eq!(config.waiting_body_budget().unwrap(), 3 * 1024 * 1024);
        config.max_waiting_body_mib = Some(usize::MAX);
        assert!(config.waiting_body_budget().is_err());
        config.max_waiting_body_mib = None;
        config.max_waiters = usize::MAX;
        assert!(config.waiting_body_budget().is_err());
    }

    #[test]
    fn router_exact_ids_win_aliases_and_ready_choice_is_deterministic() {
        let mut models = [
            candidate("a.gguf", Phase::Unloaded),
            candidate("b.gguf", Phase::Ready),
        ];
        let aliases = BTreeMap::from([
            ("a.gguf".into(), vec!["b.gguf".into()]),
            ("auto".into(), vec!["a.gguf".into(), "b.gguf".into()]),
        ]);
        assert_eq!(
            choose("a.gguf", &models, &aliases, None, None)
                .unwrap()
                .choice()
                .unwrap(),
            ("a.gguf".into(), "explicit_model")
        );
        assert_eq!(
            choose("auto", &models, &aliases, None, None)
                .unwrap()
                .choice()
                .unwrap(),
            ("b.gguf".into(), "alias_ready_available")
        );
        models[0].phase = Phase::Ready;
        assert_eq!(
            choose("auto", &models, &aliases, None, None)
                .unwrap()
                .choice()
                .unwrap()
                .0,
            "a.gguf"
        );
        for model in &mut models {
            model.phase = Phase::Unloaded;
        }
        assert_eq!(
            choose("auto", &models, &aliases, None, None)
                .unwrap()
                .choice()
                .unwrap()
                .0,
            "a.gguf"
        );
        assert_eq!(
            choose("missing", &models, &aliases, None, None)
                .unwrap_err()
                .status,
            404
        );
        let real_auto = [candidate("auto", Phase::Unloaded)];
        assert_eq!(
            choose("auto", &real_auto, &aliases, None, None)
                .unwrap()
                .choice()
                .unwrap(),
            ("auto".into(), "explicit_model")
        );
    }

    #[test]
    fn router_alias_prefers_available_slots_without_barging_past_waiters() {
        let mut models = [
            candidate("a.gguf", Phase::Ready),
            candidate("b.gguf", Phase::Ready),
        ];
        models[0].active_leases = 1;
        assert_eq!(
            choose("auto", &models, &pair_alias(), None, None)
                .unwrap()
                .choice()
                .unwrap()
                .0,
            "b.gguf"
        );
        models[0].active_leases = 0;
        models[0].waiters = 1;
        let decision = choose("auto", &models, &pair_alias(), None, None).unwrap();
        assert_eq!(decision.choice().unwrap().0, "b.gguf");
        let preview = decision.preview();
        assert_eq!(preview["candidates"][1]["available_slots"], 1);
        assert_eq!(preview["candidates"][1]["can_admit_now"], false);
        // Both are available again: preserve configuration order even when
        // their slot counts and observed load differ.
        models[0].waiters = 0;
        models[0].active_leases = 1;
        models[0].parallel = 2;
        assert_eq!(
            choose("auto", &models, &pair_alias(), None, None)
                .unwrap()
                .choice()
                .unwrap()
                .0,
            "a.gguf"
        );
        // An explicit ID never changes destination to borrow another slot.
        models[0].parallel = 1;
        assert_eq!(
            choose("a.gguf", &models, &pair_alias(), None, None)
                .unwrap()
                .choice()
                .unwrap(),
            ("a.gguf".into(), "explicit_model")
        );
    }

    #[test]
    fn router_alias_reuses_resident_then_loading_destinations_before_cold_models() {
        let mut models = [
            candidate("a.gguf", Phase::Ready),
            candidate("b.gguf", Phase::Loading),
        ];
        models[0].active_leases = 1;
        assert_eq!(
            choose("auto", &models, &pair_alias(), None, None)
                .unwrap()
                .choice()
                .unwrap(),
            ("a.gguf".into(), "alias_ready_busy")
        );
        models[0].phase = Phase::Unloaded;
        for phase in [Phase::Loading, Phase::WaitingCapacity] {
            models[1].phase = phase;
            assert_eq!(
                choose("auto", &models, &pair_alias(), None, None)
                    .unwrap()
                    .choice()
                    .unwrap(),
                ("b.gguf".into(), "alias_loading_model")
            );
        }
        models[0].phase = Phase::Evicting;
        models[1].phase = Phase::Unloaded;
        assert_eq!(
            choose("auto", &models, &pair_alias(), None, None)
                .unwrap()
                .choice()
                .unwrap()
                .0,
            "b.gguf"
        );
    }

    #[test]
    fn router_output_limits_filter_before_loading_and_omission_keeps_model_defaults() {
        let mut models = [
            candidate("a.gguf", Phase::Ready),
            candidate("b.gguf", Phase::Unloaded),
        ];
        models[0].max_tokens = 4;
        models[1].max_tokens = 8;
        let decision = choose("auto", &models, &pair_alias(), None, Some(6)).unwrap();
        assert_eq!(decision.choice().unwrap().0, "b.gguf");
        let preview = decision.preview();
        assert_eq!(preview["requested_output_tokens"], 6);
        assert_eq!(preview["candidates"][0]["rank"], 1);
        assert_eq!(preview["candidates"][0]["configured_index"], 1);
        assert_eq!(preview["candidates"][1]["exclusion_reason"], "output_limit_exceeded");
        assert!(preview["candidates"][1]["rank"].is_null());
        assert_eq!(
            choose("auto", &models, &pair_alias(), None, None)
                .unwrap()
                .choice()
                .unwrap()
                .0,
            "a.gguf"
        );
        let explicit = choose("a.gguf", &models, &pair_alias(), None, Some(6)).unwrap();
        assert_eq!(explicit.choice().unwrap_err().status, 400);
        assert!(explicit.preview()["selected_model"].is_null());
        assert_eq!(explicit.preview()["candidates"].as_array().unwrap().len(), 1);
        assert_eq!(
            choose("auto", &models, &BTreeMap::new(), Some("a.gguf"), Some(6))
                .unwrap()
                .choice()
                .unwrap_err()
                .status,
            400
        );
        assert_eq!(
            choose("auto", &models, &pair_alias(), None, Some(0))
                .unwrap_err()
                .status,
            400
        );
    }

    #[test]
    fn router_alias_skips_active_failure_cooldown_and_retries_after_expiry() {
        let mut models = [
            candidate("a.gguf", Phase::Failed),
            candidate("b.gguf", Phase::Unloaded),
        ];
        models[0].retry_after = Some(Duration::from_secs(3));
        let decision = choose("auto", &models, &pair_alias(), None, None).unwrap();
        assert_eq!(decision.choice().unwrap().0, "b.gguf");
        assert_eq!(decision.preview()["candidates"][1]["exclusion_reason"], "retry_cooldown");
        let explicit = choose("a.gguf", &models, &pair_alias(), None, None).unwrap();
        assert_eq!(explicit.choice().unwrap_err().status, 503);
        assert_eq!(explicit.preview()["candidates"].as_array().unwrap().len(), 1);
        models[1].phase = Phase::Failed;
        models[1].retry_after = Some(Duration::from_secs(1));
        let unavailable = choose("auto", &models, &pair_alias(), None, None).unwrap();
        assert_eq!(unavailable.choice().unwrap_err().status, 503);
        assert_eq!(unavailable.preview()["routable"], false);
        assert_eq!(unavailable.preview()["selection_error"]["status"], 503);
        models[0].retry_after = Some(Duration::ZERO);
        assert_eq!(
            choose("auto", &models, &pair_alias(), None, None)
                .unwrap()
                .choice()
                .unwrap()
                .0,
            "a.gguf"
        );
    }

    #[test]
    fn router_preview_explicitly_reports_selection_scope() {
        let models = [
            candidate("a.gguf", Phase::Unloaded),
            candidate("b.gguf", Phase::Loading),
        ];
        let preview = choose("auto", &models, &pair_alias(), None, Some(4))
            .unwrap()
            .preview();
        assert_eq!(preview["schema"], "nextora.router.route.v1");
        assert_eq!(preview["snapshot_only"], true);
        assert_eq!(preview["prompt_fit_checked"], false);
        assert_eq!(preview["reservation_performed"], false);
        assert_eq!(preview["alias"], "auto");
        assert_eq!(preview["selected_model"], "b.gguf");
        assert_eq!(preview["routable"], true);
        assert!(preview["selection_error"].is_null());
        assert_eq!(preview["candidates"].as_array().unwrap().len(), 2);
        assert_eq!(preview["candidates"][0]["can_admit_now"], false);
    }

    #[test]
    fn router_default_only_resolves_explicit_auto() {
        let models = [candidate("a.gguf", Phase::Unloaded)];
        let aliases = BTreeMap::new();
        assert_eq!(
            choose("auto", &models, &aliases, Some("a.gguf"), None)
                .unwrap()
                .choice()
                .unwrap(),
            ("a.gguf".into(), "configured_default")
        );
        assert_eq!(
            choose("", &models, &aliases, Some("a.gguf"), None)
                .unwrap_err()
                .status,
            400
        );
        assert_eq!(
            choose("unknown", &models, &aliases, Some("a.gguf"), None)
                .unwrap_err()
                .status,
            404
        );
    }

    #[test]
    fn router_checks_managed_policy_before_catalogue_model_inspection() {
        #[derive(clap::Parser)]
        struct PolicyArgs {
            #[command(flatten)]
            backend: BackendArgs,
        }
        let cpu = <PolicyArgs as clap::Parser>::try_parse_from([
            "router-policy-test", "--backend", "cpu",
        ]).unwrap().backend;
        let vulkan = <PolicyArgs as clap::Parser>::try_parse_from([
            "router-policy-test", "--backend", "vulkan",
        ]).unwrap().backend;
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures")
            .canonicalize()
            .unwrap();
        assert!(confined_path(&fixtures, "tiny-qwen3.gguf", &cpu).is_ok());
        assert!(confined_path(&fixtures, "tiny-qwen3.gguf", &vulkan).is_ok());
        assert!(confined_path(&fixtures, "tiny-qwen3moe.gguf", &cpu).is_ok());
        let rejected = confined_path(&fixtures, "tiny-qwen3moe.gguf", &vulkan).unwrap_err();
        assert!(format!("{rejected:#}").contains("requires CPU"));
        let mut forbidden_cache = cpu.clone();
        forbidden_cache.expert_ram_mib = Some(64);
        let rejected = confined_path(&fixtures, "tiny-qwen3.gguf", &forbidden_cache).unwrap_err();
        assert!(format!("{rejected:#}").contains("no owned expert cache"));
        assert!(confined_path(&fixtures, "../fixtures/tiny-qwen3.gguf", &cpu).is_err());
        // Native MoE remains valid; only its unsupported managed GPU policy
        // was rejected above, without performing ordinary model inspection.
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
