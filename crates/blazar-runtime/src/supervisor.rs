//! Instance supervisor: spawn llama-server children per model, keep them
//! healthy, evict on the idle ladder, respawn after crashes with a circuit
//! breaker, and shut everything down cleanly.
//!
//! Invariants: every spawned child has a named stop path (evict /
//! shutdown), teardown is idempotent, SIGTERM->grace->SIGKILL bounded, and
//! every state transition publishes an event.

use std::fmt::Write as _;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow};
use dashmap::DashMap;
use tokio::sync::Notify;

use blazar_core::profile::{self, ComponentArg, Endpoint, ProfileInput};
use blazar_core::store::Store;
use blazar_core::{BlazarDirs, Config, ConfigHandle, Hardware, ModelRow};

/// Borrow a store row's diffusion component set for `ProfileInput` (the
/// spawn sites own the Vec; the input borrows it).
fn component_args(components: &[blazar_core::store::ComponentFile]) -> Vec<ComponentArg<'_>> {
    components
        .iter()
        .map(|c| ComponentArg::new(&c.flag, &c.path))
        .collect()
}

use crate::events::{BlazarEvent, EventBus, InstanceState};

/// Resolve the draft-model file path for `model` under `spec_mode`: the
/// catalog's typed pair (eagle3/dflash/dspark) or the generic pair
/// (auto), materialized only when that draft is a pulled store row.
/// Modes that never use an external draft (off/mtp/ngram*) return None
/// without touching the store. Shared by serve `ensure`, the router
/// preset, and the CLI bench/tune lanes so every spawn path resolves
/// drafts identically - profile-compile still gates emission on the
/// engine manifest and hard-errors on stale (missing) files.
/// Shared pooled client for localhost control-plane calls (warm-peg
/// probes, session-bank save/restore): one connection pool for the
/// daemon's lifetime instead of a fresh client per call. Each call
/// site keeps its own per-request `.timeout()` as the bounding clock.
/// Test-facing alias so the kv module's unit tests can build the
/// same provider-configured client the dial helper uses (a bare
/// `reqwest::Client::new()` panics under rustls-no-provider).
#[cfg(test)]
pub(crate) fn test_local_http() -> &'static reqwest::Client {
    local_http()
}

fn local_http() -> &'static reqwest::Client {
    static CLIENT: std::sync::OnceLock<reqwest::Client> = std::sync::OnceLock::new();
    CLIENT.get_or_init(|| {
        blazar_core::tls::ensure_tls_provider();
        reqwest::Client::new()
    })
}

/// Cold-lane child dialing (warm-peg probes, session-bank save/restore):
/// TCP rides the shared loopback pool; unix builds an ephemeral
/// socket-pinned client - these calls run once per spawn or idle
/// transition, so there is no pool worth warming. The unix base's host
/// is a placeholder the connector ignores; only the path is dialed.
pub(crate) fn child_dial(endpoint: &blazar_core::Endpoint) -> (reqwest::Client, String) {
    match endpoint {
        blazar_core::Endpoint::Tcp { host, port } => {
            (local_http().clone(), format!("http://{host}:{port}"))
        }
        blazar_core::Endpoint::Unix { socket } => {
            (crate::uds::client(socket), "http://localhost".to_string())
        }
    }
}

/// The store row of a model's catalog draft, when that draft is pulled.
pub fn resolve_draft_row(
    store: &Store,
    model: &str,
    spec_mode: &str,
) -> Option<blazar_core::ModelRow> {
    let pair = blazar_core::catalog::pair_for_spec_mode(model, spec_mode)?;
    let (repo_part, file_part) = pair
        .draft_repo
        .split_once(':')
        .unwrap_or((&pair.draft_repo, ""));
    let draft_name = crate::hf::draft_aware_name(
        repo_part,
        match file_part {
            "" => None,
            file => Some(file),
        },
    );
    blazar_core::store::row_or_warn("models.draft_path", store.get_model(&draft_name)).flatten()
}

pub fn resolve_draft_path(store: &Store, model: &str, spec_mode: &str) -> Option<String> {
    resolve_draft_row(store, model, spec_mode).map(|r| r.path)
}

/// Which on-disk shape an engine lane can actually load as a speculative
/// draft: llama.cpp/mistral.rs consume GGUF draft files, sglang/mlx
/// consume HF safetensors dirs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftLane {
    Gguf,
    Safetensors,
}

#[must_use]
pub fn lane_for(kind: blazar_core::engine_kind::EngineKind) -> DraftLane {
    match kind {
        blazar_core::engine_kind::EngineKind::Sglang
        | blazar_core::engine_kind::EngineKind::Mlx => DraftLane::Safetensors,
        // Everything else - llama.cpp/mistral.rs LLM lanes plus the
        // non-LLM lanes (diffusion, audio, tts) that never speculate
        // and only need the match to be exhaustive - drafts as GGUF.
        _ => DraftLane::Gguf,
    }
}

/// Lane-aware draft resolution: the catalog pair resolved through the
/// store, classified against the spawning lane and the main model's own
/// path. `Paired` is the only shape a spawn may arm; the other variants
/// carry the teaching reason so callers degrade dense loudly instead of
/// handing the engine a draft it cannot load (or itself).
pub enum DraftPick {
    Paired(String),
    /// Draft row absent from the store (autopull may still fix this one).
    Unavailable,
    /// Draft exists but is the wrong on-disk shape for this lane.
    IncompatibleLane(String),
    /// Draft resolved to the main model's own file - a model cannot
    /// draft itself.
    SelfPaired(String),
}

/// Which setting put the projector on the GPU for a refused spawn - the
/// lever the refusal names for taking it back off.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjectorLever {
    /// The mmproj policy attached it; `skip` holds it back.
    Policy,
    /// An explicit `-mm` / `--mmproj` token in the model's extra args.
    Explicit,
}

/// What a `MODEL_TOO_LARGE` refusal itemizes: the bytes the floor is made
/// of, the budget it exceeded, and which levers apply to it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RefusedFloor<'a> {
    pub name: &'a str,
    /// The floor the gate charged - the number the verdict quotes.
    pub floor: u64,
    /// Model weights inside the floor.
    pub weights: u64,
    /// Projector bytes inside the floor (0 when it was held back).
    pub projector: u64,
    pub projector_lever: Option<ProjectorLever>,
    /// Draft weights inside the floor (0 when none rode).
    pub draft: u64,
    /// sglang spec verify reserve inside the floor.
    pub reserve: u64,
    /// Host offload the floor was already reduced by.
    pub host_offload: u64,
    /// The floor covers both PD-disagg roles.
    pub pair_charged: bool,
    /// The spawn shards across this many cards.
    pub spanning_ranks: Option<u32>,
    /// RPC workers extend the budget the floor was judged against.
    pub rpc_fleet: bool,
    /// The budget the verdict compared against: the largest card, or the
    /// summed pool for a sharded / fleet spawn.
    pub budget: u64,
}

pub fn pick_draft(
    store: &Store,
    model: &str,
    spec_mode: &str,
    lane: DraftLane,
    main_path: Option<&str>,
) -> DraftPick {
    let Some(path) = resolve_draft_path(store, model, spec_mode) else {
        return DraftPick::Unavailable;
    };
    if main_path.is_some_and(|mp| mp == path) {
        return DraftPick::SelfPaired(path);
    }
    let is_gguf = |p: &str| {
        p.rsplit_once('.')
            .is_some_and(|(_, ext)| ext.eq_ignore_ascii_case("gguf"))
    };
    let compatible = match lane {
        DraftLane::Gguf => is_gguf(&path),
        DraftLane::Safetensors => !is_gguf(&path),
    };
    if compatible {
        DraftPick::Paired(path)
    } else {
        DraftPick::IncompatibleLane(path)
    }
}

/// One warn, the teaching text mirroring compile's wording, so a lane
/// that cannot use its catalog draft degrades dense visibly instead of
/// arming a doomed pair every spawn.
fn warn_draft_skip(model: &str, pick: &DraftPick, lane: DraftLane) {
    match pick {
        DraftPick::IncompatibleLane(path) => {
            if lane == DraftLane::Safetensors {
                tracing::warn!(
                    target: "blazar::supervisor",
                    "spec draft {path} is a GGUF file; sglang EAGLE drafts must be HF \
                     safetensors dirs - spawning dense (pull the draft as a safetensors \
                     row to enable the pair)"
                );
            } else {
                tracing::warn!(
                    target: "blazar::supervisor",
                    "spec draft {path} is not a GGUF file; {lane:?} drafts load as GGUF \
                     files - spawning dense (pull the draft as a GGUF row to enable the pair)"
                );
            }
        }
        DraftPick::SelfPaired(_) => {
            tracing::warn!(
                target: "blazar::supervisor",
                "catalog draft for {model} resolved to the main model file itself - a \
                 model cannot draft itself; spawning dense (pull the paired draft to \
                 enable speculation)"
            );
        }
        _ => {}
    }
}

/// Spec engagement for sglang admission: which draft dir (if any) the
/// spawn will charge and whether speculative decoding engages at all.
/// Mirrors `push_sglang_speculative` precedence - the knob lane
/// (`spec_algorithm`) owns the spawn, else the resolved catalog pair;
/// a GGUF path degrades to dense with a compile-side warning, so
/// admission charges nothing for it either. Flag gates match compile:
/// without the engine's spec flags the spawn runs dense.
fn sglang_engaged_draft<'a>(
    tun: &'a blazar_core::config::SglangTuning,
    catalog_draft: Option<&'a str>,
    spec_flag: bool,
    draft_flag: bool,
) -> (Option<&'a str>, bool) {
    let is_gguf = |p: &str| {
        p.rsplit_once('.')
            .is_some_and(|(_, ext)| ext.eq_ignore_ascii_case("gguf"))
    };
    match tun.spec_algorithm.as_deref() {
        // Draft-free self-speculation: engages with just the algorithm
        // flag, no draft weights to charge.
        Some("ngram") => (None, spec_flag),
        Some("dflash") => {
            // Both engine flags gate the draft: without either one
            // compile degrades dense and the draft never loads.
            let draft = tun
                .spec_draft_path
                .as_deref()
                .filter(|p| !p.is_empty() && !is_gguf(p) && spec_flag && draft_flag);
            (draft, draft.is_some())
        }
        // Unknown spellings warn+dense at compile (config validation
        // rejects them at load) - nothing extra charges here.
        Some(_) => (None, false),
        None => {
            let draft = catalog_draft.filter(|p| !is_gguf(p) && spec_flag && draft_flag);
            (draft, draft.is_some())
        }
    }
}

/// Spec-mode resolution order for a spawn: a queued per-request override
/// (`options.spec` / `X-Blazar-Spec`, consume-once) beats the model
/// overlay, which beats the global config. Pure so the tiering is
/// pinnable without a live supervisor.
#[must_use]
pub fn resolve_spec_mode(queued: Option<String>, overlay: Option<String>, config: &str) -> String {
    queued.or(overlay).unwrap_or_else(|| config.to_string())
}

/// Extract a whole-number field from a receipt's `spec_params` JSON.
/// `None` covers absent keys, non-numeric shapes and malformed JSON -
/// callers treat that as "no parity evidence" rather than failure.
fn spec_params_number(spec_params: &str, key: &str) -> Option<i64> {
    serde_json::from_str::<serde_json::Value>(spec_params)
        .ok()?
        .get(key)?
        .as_i64()
}

/// Race-provenance fingerprint: the engine row's stored manifest,
/// identical to what the manual `tune --race` lane records so receipts
/// from both paths aggregate under one hardware identity.
fn race_hw_for(engine_row: &blazar_core::store::EngineRow) -> Option<String> {
    blazar_core::store::EvidenceAxes::hw_fingerprint_from_manifest(&engine_row.manifest)
}

/// Outcome summary of one model's scheduled race pass, feeding the
/// [`BlazarEvent::AutotuneRace`] event and the info log line.
struct RacePassSummary {
    arms: u32,
    parity_failures: u32,
    best_mode: Option<String>,
    best_gain_pct: Option<i64>,
}

/// Evidence consult for `spec = "auto"`: the best MEASURED spec mode
/// from `blazar tune <model> --spec-race` receipts, gated on what this
/// engine advertises and whether the catalog's draft pair is actually
/// available (`draft_available` for the draft-simple arm,
/// `dflash_available` for the typed draft-dflash arm - spawn-side
/// compile refuses a dflash without its catalog pair, so a receipt
/// for an unpairable model must never win here either). Returns the
/// override spelling - a winning `draft` receipt maps to `"auto"`
/// (the profile planner owns pair engagement) - plus the measured
/// ratio over dense. `None` keeps the heuristic auto chain (planner
/// decides per spawn). Receipts never override explicit pins: callers
/// consult only when the tier chain resolved to "auto". Pure so the
/// gating is pinnable without a live supervisor/store.
#[must_use]
pub fn best_measured_spec_mode(
    receipts: &[blazar_core::store::SpecReceiptRow],
    advertised: &[String],
    draft_available: bool,
    dflash_available: bool,
) -> Option<(&'static str, f64)> {
    let mut best: Option<(&'static str, f64, i64)> = None;
    for r in receipts {
        // Dense is the baseline, not a candidate; below 1.05 the race
        // itself would not have adopted the mode.
        if r.mode == "dense" || r.ratio < 1.05 {
            continue;
        }
        // An untuned ngram receipt raced engine-default knobs - a
        // noisy default arm clearing 1.05 is not adoption-grade
        // evidence (the tuned ngram sizes are the whole point of the
        // mode). draft/dflash arms always carry their deliberate
        // configuration (a chosen pair / engine's flash decoder), so
        // the gate reads ngram only. Pre-v19 rows default tuned=false
        // - every historical ngram race ran defaults.
        if r.mode == "ngram" && !r.tuned {
            continue;
        }
        // Parity gate (scheduled races): spec modes must reproduce the
        // dense baseline's greedy outputs on fixed probes before their
        // throughput counts. Receipts from the manual CLI race carry no
        // parity keys - they stay eligible so historical evidence keeps
        // its meaning. A partial failure (pass < total) is exactly the
        // silent-degradation case the gate exists to refuse.
        if let (Some(p), Some(t)) = (
            r.spec_params
                .as_deref()
                .and_then(|s| spec_params_number(s, "parity_pass")),
            r.spec_params
                .as_deref()
                .and_then(|s| spec_params_number(s, "parity_total")),
        ) && p < t
        {
            continue;
        }
        let eligible = match r.mode.as_str() {
            "ngram" => advertised.iter().any(|s| s == "ngram-simple"),
            // Typed-pair modes are only adoption-grade when the spawn
            // path can actually serve them: compile hard-errors a
            // dflash without its catalog pair (and the draft arm
            // without a pulled draft), so eligibility mirrors that
            // truth instead of trusting the race to have gated it.
            "dflash" => dflash_available && advertised.iter().any(|s| s == "draft-dflash"),
            "draft" => draft_available && advertised.iter().any(|s| s == "draft-simple"),
            _ => false,
        };
        if !eligible {
            continue;
        }
        let mode: &'static str = match r.mode.as_str() {
            "ngram" => "ngram",
            "dflash" => "dflash",
            _ => "auto", // draft: engage via the profile planner
        };
        // Argmax with a recency tie-break on identical stored ratios
        // (abs-diff, not ==, so clippy's float_cmp stays honest).
        let better = best.is_none_or(|(_, br, bt)| {
            let ratio_gain = r.ratio - br;
            ratio_gain > f64::EPSILON || (ratio_gain.abs() <= f64::EPSILON && r.measured_at > bt)
        });
        if better {
            best = Some((mode, r.ratio, r.measured_at));
        }
    }
    best.map(|(mode, ratio, _)| (mode, ratio))
}

/// Neutral decode rate (tok/s) assumed by [`route_cost`] when a model
/// has no measured throughput yet: a small-model-ish floor that keeps
/// cost ORDERING sane instead of making unmeasured models look
/// infinitely slow (or infinitely fast).
pub const NEUTRAL_DECODE_RATE: f64 = 50.0;

/// Prefill processes tokens in parallel batches while decode is
/// autoregressive; ~4x is the planning constant used to convert a
/// decode-rate hint into a prefill-rate estimate.
const PREFILL_SPEEDUP: f64 = 4.0;

/// A2 joint routing/KV cost estimate in seconds (lower = better
/// candidate): queued-wait + starved-slot penalty + uncached prefill +
/// decode, blending the model's measured decode rate and prompt-cache
/// hit with the live admission snapshot the caller took. Pure on
/// purpose - callers snapshot `queue_depth`/`headroom` at decision
/// time, never re-derived here, so the tiering is pinnable.
#[allow(
    clippy::cast_precision_loss,
    clippy::similar_names,
    reason = "token counts fit f64 exactly; queue_wait vs starved naming mirrors the concepts"
)]
#[must_use]
pub fn route_cost(
    rate: Option<f64>,
    cache: Option<f64>,
    queue_depth: u64,
    headroom: u32,
    prompt_tokens: u64,
    expected_output: u64,
) -> f64 {
    let rate = rate.unwrap_or(NEUTRAL_DECODE_RATE).max(1.0);
    // Each queued admission ahead of this one is ~half a decode second
    // of expected wait on a local box; a starved slot pool (zero
    // headroom under demand) adds a respawn-shaped penalty.
    let queue_wait = f64::from(u32::try_from(queue_depth).unwrap_or(u32::MAX)) * 0.5;
    let starved = if headroom == 0 && queue_depth > 0 {
        1.0
    } else {
        0.0
    };
    let cached = cache.unwrap_or(0.0).clamp(0.0, 1.0);
    let prefill = prompt_tokens as f64 * (1.0 - cached) / (rate * PREFILL_SPEEDUP);
    let decode = expected_output as f64 / rate;
    queue_wait + starved + prefill + decode
}

/// Instance key for the single router-mode child (never a model name:
/// underscore prefix is invalid in HF repo names).
pub const ROUTER_KEY: &str = "_router";

/// Instance key for the single openaihost lane child. The host runtime
/// (litert-lm serve) is registry-wide - one serve process serves every
/// `.litertlm` bundle - so per-model spawns collapse onto this shared
/// child (same single-child pattern as router mode). Underscore prefix
/// keeps it out of the model namespace.
pub const OPENAIHOST_KEY: &str = "_openaihost";

/// Hard cap on `replicas` per model (B1). Beyond this, capacity fights
/// the point of replication; users wanting more can raise
/// `max_loaded_models` and stack models.
pub const MAX_REPLICAS: u32 = 8;

/// Prompt-prefix identity for cache-aware replica routing (B1/F8):
/// `sys` = shared-prefix class (head of the system prompt), `convo` =
/// conversation identity (system + first user turn head). Identical
/// `convo` sticks to its warm replica; a *new* conversation whose `sys`
/// class matches a live replica coalesces onto it (shared system-prompt
/// KV reuse) instead of growing a cold child.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefixKey {
    pub sys: u64,
    pub convo: u64,
}

/// Recent `sys` classes remembered per replica key (F8 overlap routing).
const SYS_RING_CAP: usize = 8;
/// Bound on the prefix->replica affinity table (B1): one entry per
/// distinct prompt prefix; eviction keeps it from growing unbounded.
const PREFIX_AFFINITY_CAP: usize = 512;
/// LC1: minimum A->B transitions before B is considered a confident
/// preload target.
const PRELOAD_MIN_TRANSITIONS: u64 = 3;
/// LC1: cap on the transition table (arbitrary-evict on overflow).
const TRANSITIONS_CAP: usize = 1024;
/// LC1: cooldown after a failed speculative spawn of a model.
const PRELOAD_BACKOFF: Duration = Duration::from_mins(5);
/// F1: idle-to-RAM warm read granularity - large enough to amortize
/// syscall overhead, small enough to yield between chunks on slow disks.
const RAM_WARM_CHUNK_BYTES: usize = 4 * 1024 * 1024;
/// Whole-bank save-sweep budget: each per-slot save is individually
/// bounded at 2 s, but an `-np 32` child must not hold daemon shutdown
/// for a minute of worst-case timeouts - the sweep stops issuing saves
/// once this budget is spent.
const BANK_SAVE_TOTAL_BUDGET: std::time::Duration = std::time::Duration::from_secs(8);
/// F3 lead-in before the child's self-sleep: the reaper sweeps the
/// session bank this many seconds EARLIER than
/// `--sleep-idle-seconds`, because llama-server drops slot KV at sleep
/// and an evict-time save is empty (live-repro'd 2026-11-03). Sized
/// above the 10 s reaper tick plus the [`BANK_SAVE_TOTAL_BUDGET`] so
/// the bank lands strictly before the sleep, not racing it.
const BANK_LEADIN_SECS: u64 = 30;

/// Host-pressure controller thresholds (MiB): arm DEGRADED at 2 GiB,
/// escalate to eviction-grade PRESSURE at 1 GiB, relieve only above
/// 3 GiB (hysteresis - a box bouncing across one threshold must not
/// flap admissions). Documented constants, not config knobs - the
/// values encode "a spawn still fits at 3 GiB; nothing should load
/// into a 1 GiB box". Receipts before knobs.
const HOST_PRESSURE_DEGRADED_MIB: u64 = 2_048;
const HOST_PRESSURE_CRITICAL_MIB: u64 = 1_024;
const HOST_PRESSURE_RELIEVED_MIB: u64 = 3_072;
/// Host pressure pauses admissions only while Blazar's own ledger hold
/// is at least this big - an externally starved box with no Blazar
/// footprint keeps the pre-ledger behavior (floor-only refusals), and
/// tiny test fixtures never trip the gate.
const HOST_PRESSURE_ACTIONABLE_MIB: u64 = 256;
/// F12: `keep_alive: -1` cap - 100 years, far enough to be forever in
/// practice without risking `Instant` overflow arithmetic.
const KEEP_ALIVE_FOREVER: Duration = Duration::from_hours(876_600);
/// LC4: reaper ticks (10s each) of sustained concurrent load before a
/// slots bump is adopted.
const SLOTS_STREAK_TICKS: u32 = 6;
/// D1 burst fast-path: saturated ticks needed when the latched window
/// peak attests `>= 2x` the effective slots. A 2x overcommitment peak is
/// demand-attested (every queued arrival climbed through each level), so
/// 2 ticks (20 s) prove what the 6-tick path re-proves for 60 s - bursts
/// shorter than the standard window still earn their reshape instead of
/// queueing to death first (docs/research/2026-10-29-slot-reprovisioning-spike.md, D1).
const SLOTS_FAST_STREAK_TICKS: u32 = 2;
/// D1 anti-flap: minimum dwell between two fast-path adoptions on the
/// same model (burst-quiet-burst sawtooth loads). The standard 6-tick
/// path stays available inside the cooldown, so eligibility is never
/// lost - only the shortcut is rate-limited.
const SLOTS_FAST_COOLDOWN: Duration = Duration::from_secs(300);
/// D3 starvation bound for the reshape drain: parking new admissions
/// longer than this costs more tail latency than the reshape can
/// recover, so the gate reopens (complete-and-cutover) and the reshape
/// lands at the next natural quiesce instead (slot reprovisioning spike, D3).
const SLOTS_DRAIN_BOUND: Duration = Duration::from_secs(90);
/// D2 pinned-teach episode dedup: while a manual-`slots` pin keeps a
/// lane out of adaptation, sustained pressure re-teaches at most this
/// often (the streak threshold already filters blips; this stops a
/// 24/7-saturated pin from logging every 60 s).
const SLOTS_PINNED_TEACH_DEDUP: Duration = Duration::from_secs(600);
/// D5 decode-scaling awareness: adoption is suppressed when the
/// measured aggregate decode of the loaded class fails to reach this
/// multiple of the solo rate. `S = loaded_rate x loaded_conc /
/// solo_rate`; `S < 1.25` on a GPU-bound model means extra slots buy
/// queue relief at best while paying a reshape transition - the lane
/// is taught instead of reshaped (slot reprovisioning spike,
/// section 4 finding 1 + D5, 2026-10-30).
const DECODE_SCALE_ADOPT_MIN: f64 = 1.25;
/// D5 evidence freshness: the scaling ratio is only consulted when
/// BOTH class EWMAs (solo + loaded) were sampled within this window.
/// Stale evidence stands the gate down - a model that has not been
/// observed in both regimes recently adapts as before.
const DECODE_FRESH_WINDOW: Duration = Duration::from_secs(600);
/// D5 teach episode dedup (same rationale as
/// [`SLOTS_PINNED_TEACH_DEDUP`]): a decode-bound lane under sustained
/// load re-teaches at most this often.
const DECODE_BOUND_TEACH_DEDUP: Duration = Duration::from_secs(600);
/// Reshape-defer teach dedup: a lane whose respawn keeps refusing the
/// post-evict free share explains itself at most this often while the
/// queue retries silently (the retry is arithmetic on a cached census,
/// not a dial).
const RESHAPE_DEFER_DEDUP: Duration = Duration::from_secs(600);
/// Prewarm cutover: attempts to take sole ownership of the warm child's
/// Arc before the re-key. Transient holders (a gauge snapshot
/// mid-iteration) clear in microseconds; each attempt is spaced by
/// [`PREWARM_UNWRAP_BACKOFF`] so a microsecond holder never costs a
/// whole reaper tick.
const PREWARM_UNWRAP_ATTEMPTS: usize = 3;
const PREWARM_UNWRAP_BACKOFF: Duration = Duration::from_millis(100);
/// LC4: max in-memory slots bump (`tune --slots` for higher). Raised
/// 4 -> 8 on 2026-09-12: the np8 shape measured +19% system t/s and a
/// 5.4x concurrency TTFT-p99 win over np4 under 8-stream load
/// (scaling flag-space study, flagprobe 2026-09-12). Raised 8 -> 16 on
/// 2026-10-06: the flagship concurrency ladder proved the cap was the
/// binding constraint under 16-stream sustained load (adoption could
/// never reach the demanded shape), and the reshape re-spends the same
/// total-ctx budget across slots, so the ceiling is scheduling policy,
/// not a VRAM guard (the profile walk still caps what the card hosts).
const SLOTS_ADOPT_CAP: u32 = 16;
/// Quiet reaper ticks before an adoption decays back to the natural
/// shape (30 x 10s = 5 min of zero pressure and zero in-flight). The
/// asymmetry vs [`SLOTS_STREAK_TICKS`] is deliberate anti-flap hysteresis:
/// scaling up must be eager (demand is now), scaling down must be lazy
/// (the cost of waiting is only per-stream latency, never queueing).
const SLOTS_DECAY_TICKS: u32 = 30;
/// B2 spec governor: consecutive 60 s telemetry windows of collapse
/// (queue saturation OR draft acceptance < [`SPEC_GOV_ACCEPT_FLOOR`])
/// before speculation is parked for a model.
const SPEC_GOV_OFF_STREAK: u32 = 2;
/// B2 spec governor: consecutive quiet windows before a parked model
/// regains speculation. Asymmetric hysteresis on purpose (same shape as
/// the SLOTS_* pair): parking must be eager (live queues are bleeding
/// now), restoring must be lazy (the cost of waiting is only missed
/// speedups, never queueing).
const SPEC_GOV_RECOVER_STREAK: u32 = 10;
/// B2 spec governor: acceptance rate below this counts as collapsed
/// (draft overhead is pure waste when almost nothing is accepted).
const SPEC_GOV_ACCEPT_FLOOR: f64 = 0.15;
/// B2 spec governor: restore-hold ladder, indexed by re-parks within
/// one episode (a park that follows a restore of the same model). The
/// first park of an episode keeps the baseline
/// [`SPEC_GOV_RECOVER_STREAK`] quiet windows; the second park must
/// outlast 30, the third 120, later ones 480. A dense child reports no
/// spec counters, so its silence alone is not evidence speculation
/// would help - each restore that collapses again must buy stronger
/// evidence, or a thinking-shaped workload (ngram acceptance near zero
/// while reasoning, dense silence while parked) flip-flops the model
/// between child shapes forever, every edge a respawn. A watching
/// streak of [`SPEC_GOV_RECOVER_STREAK`] healthy windows clears the
/// ladder: a restored child that proved sustained speculation health
/// closed the episode.
const SPEC_GOV_HOLD_LADDER: [u32; 3] = [30, 120, 480];
/// D1 ubatch governor: consecutive saturated windows before prefill
/// shaping escalates one tier.
const UBATCH_GOV_SAT_STREAK: u32 = 2;
/// D1 ubatch governor: consecutive quiet windows before an escalated
/// model steps back down (asymmetric hysteresis, same shape as the
/// `SPEC_GOV_*` pair: escalating relieves a live queue, de-escalating
/// only frees a compute buffer nobody is waiting on).
const UBATCH_GOV_RECOVER_STREAK: u32 = 10;
/// D1 ubatch governor: escalation ladder for the micro-batch ceiling
/// (`--ubatch-size`). Capped at 2048: the next rung would grow the
/// compute buffer linearly and can OOM small cards mid-burst.
const UBATCH_GOV_TIERS: [u32; 2] = [1024, 2048];

/// Model name behind an instance key: `"qwen#2"` -> `"qwen"`. Plain keys
/// (no `#`) pass through unchanged, so `replicas = 1` stays
/// byte-identical with the pre-replica world.
/// A trailing `@vision` marker (projector-carrying respawn of a
/// text-only instance, see `ensure_vision`) and an on-demand `+lora`
/// variant marker (see `spawn_instance`) are stripped too, so every
/// consumer sees the plain model name. Public: the gateway's evict
/// fallback compares live instance names by this same grammar.
#[must_use]
pub fn model_of_key(key: &str) -> &str {
    let key = key.split('@').next().unwrap_or(key);
    let key = match key.split_once('#') {
        Some((model, _)) => model,
        None => key,
    };
    match key.split_once('+') {
        Some((model, _)) => model,
        None => key,
    }
}

/// Is this a supervised PD-disagg topology key (`{model}#pd-pre`,
/// `{model}#pd-dec`, `{model}#pd-router`)? The three children form ONE
/// serving unit: evicting any role breaks the pair while the survivors
/// keep holding VRAM, so admission never treats them as individual
/// eviction candidates - the pair owns its lifecycle through
/// `ensure_pd`'s symmetric teardown, user stop and the idle ladder.
#[must_use]
pub fn is_pd_family_key(key: &str) -> bool {
    key.ends_with("#pd-pre") || key.ends_with("#pd-dec") || key.ends_with("#pd-router")
}

/// Parallelism a spawn will actually use: the `-np`/`--parallel` the
/// child was spawned with, falling back to the configured slot count.
/// Shared by the live instance counter and the pre-serve restore gate
/// so both sides of a checkpoint agree on the same number.
fn argv_slots(argv: &[String], fallback: u32) -> u32 {
    argv.windows(2)
        .find(|w| w[0] == "-np" || w[0] == "--parallel")
        .and_then(|w| w[1].parse::<u32>().ok())
        .unwrap_or(fallback)
        .max(1)
}

/// The context budget a live child divides across its slots (`--ctx-size`
/// / `-c` in its argv): the number an adopted shape re-spends, so it
/// also bounds how many slots that shape may carry.
fn argv_ctx(argv: &[String]) -> Option<u32> {
    argv.windows(2)
        .find(|w| w[0] == "--ctx-size" || w[0] == "-c")
        .and_then(|w| w[1].parse::<u32>().ok())
        .filter(|ctx| *ctx > 0)
}

/// Most slots an adopted shape of this child may carry: the absolute
/// adoption cap, or what the child's context budget leaves every slot
/// once divided (never below the planner's own autofit floor). Live
/// receipt 2026-11-28: a 16k ctx split 8 ways leaves 2k per stream, so
/// a 7.5k-token prompt would no longer fit any one slot.
fn adopt_cap(argv: &[String]) -> u32 {
    argv_ctx(argv).map_or(SLOTS_ADOPT_CAP, |ctx| {
        (ctx / blazar_core::profile::AUTOFIT_CTX_FLOOR).clamp(1, SLOTS_ADOPT_CAP)
    })
}

/// VRAM the planner charges the slots a growth adds: the per-token
/// compute term `auto_slots_capacity` budgets, applied to the per-slot
/// ctx. The KV pool itself is re-spent, not added. 0 when the child's
/// argv carries no context flag (nothing to size the growth by).
fn growth_mib(argv: &[String], from: u32, to: u32) -> u64 {
    let Some(ctx) = argv_ctx(argv) else {
        return 0;
    };
    let per_slot = u64::from(ctx / to.max(1));
    blazar_core::Hardware::mib(
        u64::from(to.saturating_sub(from))
            * per_slot
            * blazar_core::profile::UNIFIED_COMPUTE_PER_TOKEN_BYTES,
    )
}

/// Free VRAM of the roomiest discrete card in a census (MiB) - the card
/// a respawn lands on. `None` when no card reports a reading.
fn roomiest_free_mib(hw: &blazar_core::Hardware) -> Option<u64> {
    let discrete: Vec<&blazar_core::GpuInfo> =
        hw.gpus.iter().filter(|g| !g.is_integrated()).collect();
    let cards: Vec<&blazar_core::GpuInfo> = if discrete.is_empty() {
        hw.gpus.iter().collect()
    } else {
        discrete
    };
    cards
        .iter()
        .map(|g| g.free_mib)
        .max()
        .filter(|free| *free > 0)
}

/// Instance display name: like [`model_of_key`] but KEEPS the `+lora`
/// marker so `ps` distinguishes an adapted child from the dense one.
/// `@vision` and `#N` stay hidden - those are the same weights serving
/// the same traffic, while a `LoRA` variant is a genuinely different
/// instance users must be able to tell apart.
fn display_name_of_key(key: &str) -> &str {
    let key = key.split('@').next().unwrap_or(key);
    match key.split_once('#') {
        Some((model, _)) => model,
        None => key,
    }
}

/// Adapter stem from a `model+lora` instance key (`None` for dense,
/// vision, and plain replica keys). Strips in the same order as
/// [`model_of_key`] (`@` first, then `#N`, then `+`).
fn lora_suffix_of_key(key: &str) -> Option<&str> {
    let key = key.split('@').next().unwrap_or(key);
    let key = key.split_once('#').map_or(key, |(k, _)| k);
    key.split_once('+')
        .and_then(|(_, stem)| (!stem.is_empty()).then_some(stem))
}

/// Owned model metadata for either storage lane, lendable as the
/// compiler's borrowed `ModelMeta` (no self-referential struct).
pub enum MetaBox {
    Gguf(Box<blazar_core::GgufMeta>),
    Hf(blazar_core::HfMeta),
}

impl MetaBox {
    #[must_use]
    pub fn borrow_meta(&self) -> blazar_core::ModelMeta<'_> {
        match self {
            MetaBox::Gguf(g) => blazar_core::ModelMeta::Gguf(g),
            MetaBox::Hf(h) => blazar_core::ModelMeta::Hf(h),
        }
    }
}

/// Read the row's metadata in the on-disk shape, cross-checked against
/// what the ACTIVE engine kind can consume. Wrong-lane pairs (a
/// safetensors directory on the llama.cpp lane, a GGUF file on the
/// sglang lane) return a TEACHING error naming the remedy - the raw
/// io-error they used to surface ("Is a directory") told the user
/// nothing. mistral.rs consumes both shapes, so its read follows the
/// disk. Errors name the reader so the caller's skip/teach message
/// says WHICH metadata was missing. Public so the gateway's explain
/// card can state the same admission verdict a spawn would hit.
pub fn read_model_meta(
    path: &str,
    kind: blazar_core::engine_kind::EngineKind,
) -> Result<MetaBox, String> {
    use blazar_core::engine_kind::EngineKind as K;
    let is_dir = std::path::Path::new(path).is_dir();
    match (kind, is_dir) {
        (K::LlamaCpp, true) => Err(format!(
            "safetensors model {path} is not servable by the llama.cpp engine \
             - run: blazar engine install --kind sglang (or --kind mistralrs), \
             then blazar engine use <tag> and restart the daemon"
        )),
        (K::Sglang, false) => Err(format!(
            "sglang serves safetensors models; {path} is GGUF \
             - run: blazar engine install --kind mistralrs, \
             or blazar engine use <llamacpp-tag> for the GGUF lane"
        )),
        // sdcpp rows are diffusion component sets: the DiT GGUF carries
        // no text-model metadata by design, and compile_sdcpp compiles
        // from the component set (VAE/TE paths + file sizes), never from
        // GgufMeta. A default meta keeps the shared ProfileInput shape
        // without pretending the DiT is a text model.
        (K::SdCpp, false) => Ok(MetaBox::Gguf(Box::default())),
        (K::SdCpp, true) => Err(format!(
            "sdcpp serves GGUF DiT files from a component set; {path} is a \
             directory - re-pull the model so the DiT lands as a file"
        )),
        (_, true) => blazar_core::read_hf_config(std::path::Path::new(path))
            .and_then(|meta| {
                // CLIP/SigLIP repos are image-embedding models, not chat
                // lanes; letting them through would hand sglang/mistral.rs
                // a vision-tower checkpoint it can only fail on confusingly
                // (verified live: sglang crashes on SiglipModel weights).
                // Each teaching names its own candle lane's pull command.
                let refusal = match meta.architecture.as_str() {
                    "CLIPModel" => Some(format!(
                        "{path}: CLIP image-embedding model - no chat engine serves it; \
                         embed images via POST /v1/embeddings with image_url input \
                         (blazar pull openai/clip-vit-base-patch32 --revision refs/pr/15)"
                    )),
                    "SiglipModel" => Some(format!(
                        "{path}: SigLIP image-embedding model - no chat engine serves it; \
                         embed images via POST /v1/embeddings with image_url input \
                         (blazar pull google/siglip-base-patch16-224)"
                    )),
                    _ => None,
                };
                match refusal {
                    Some(err) => Err(blazar_core::CoreError::Config(err)),
                    None => Ok(meta),
                }
            })
            .map(MetaBox::Hf)
            .map_err(|e| format!("hf config: {e}")),
        (_, false) => blazar_core::read_metadata_file(std::path::Path::new(path))
            .map(|m| MetaBox::Gguf(Box::new(m)))
            .map_err(|e| {
                // Diffusion/model-component GGUFs (image-repo DiT /
                // encoder / VAE splits) carry no general.architecture -
                // the raw parse error teaches nothing. Same guard
                // pattern as the wrong-lane shape guards above.
                if e.to_string().contains("missing general.architecture") {
                    format!(
                        "{path}: GGUF has no architecture metadata - diffusion/model-component \
                         file (image-repo DiT/encoder/VAE split), not a text model; text engines \
                         cannot serve it. The sdcpp lane serves diffusion component sets (DiT + \
                         VAE + text encoder): blazar engine install --kind sdcpp, then re-pull \
                         the model to fetch the set (blazar pull <repo>:QUANT)"
                    )
                } else {
                    format!("gguf metadata: {e}")
                }
            }),
    }
}

/// Pure core of the store-aware mismatch remedy: given the installed
/// lanes, the engine that just refused the model, and the model's
/// format, name a concrete `engine use` target when one exists.
/// Returns `None` when only the generic install advice applies.
fn remedy_suffix(
    installed: &[(String, blazar_core::engine_kind::EngineKind)],
    current: blazar_core::engine_kind::EngineKind,
    safetensors: bool,
) -> Option<String> {
    use blazar_core::engine_kind::EngineKind as K;
    let serving: &[K] = if safetensors {
        &[K::Sglang, K::MistralRs]
    } else {
        &[K::LlamaCpp, K::MistralRs]
    };
    let (tag, _) = installed
        .iter()
        .find(|(_, k)| *k != current && serving.contains(k))?;
    Some(format!(
        " - but {tag} is already installed: blazar engine use {tag} \
         (then restart the daemon), or let routing pick per model: \
         blazar config set engine_routing.mode auto"
    ))
}

/// Upgrade the static format-mismatch teaching (`read_model_meta`) with
/// the store's actual lanes so a user who HAS sglang installed is told
/// to `engine use` it, not to install it. Other error classes pass
/// through untouched. Public so the gateway's explain card can wrap the
/// same admission teaching a spawn would surface.
pub fn store_aware_remedy(
    store: &blazar_core::store::Store,
    current: blazar_core::engine_kind::EngineKind,
    path: &str,
    err: String,
) -> String {
    let mismatch = err.contains("not servable") || err.contains("sglang serves");
    if !mismatch {
        return err;
    }
    let Ok(rows) = store.list_engines() else {
        return err;
    };
    let installed: Vec<(String, blazar_core::engine_kind::EngineKind)> =
        rows.into_iter().map(|r| (r.tag, r.kind)).collect();
    match remedy_suffix(&installed, current, std::path::Path::new(path).is_dir()) {
        Some(suffix) => format!("{err}{suffix}"),
        None => err,
    }
}

/// Not-found payload with the flat-name teaching line for ollama
/// `model:tag` input (reached only when BOTH forms missed, so the
/// swapped spelling is a suggestion, never a promise).
fn not_found_name(name: &str) -> String {
    if name.contains(':') {
        format!(
            "{name} - blazar names are flat; `{}` would be its flat form (see `blazar list`)",
            name.replace(':', "-")
        )
    } else {
        name.to_string()
    }
}

/// Detached banked-session restore POST (the ~1s HTTP half of the old
/// serial `bank_restore`): runs AFTER Ready publishes so fresh chats
/// never wait for it; continuation requests land while it streams and
/// the engine queues behind the restore slot. Identity was already
/// Split an instance key into (model, replica index). `None` for plain
/// model keys and malformed suffixes. A `@vision` suffix after the
/// replica index is tolerated so `evict_model`-style filters match.
fn split_replica(key: &str) -> Option<(&str, u32)> {
    let key = key.split('@').next().unwrap_or(key);
    let (model, idx) = key.split_once('#')?;
    let idx = idx.parse::<u32>().ok()?;
    Some((model, idx))
}

use crate::engine_impl::{ChildHandle, Engine};

/// Child surface a warm-peg should probe, derived from the spawn argv.
/// Generative children answer /v1/chat/completions; llama.cpp spawns
/// built for embeddings (`--embeddings`) reject chat BY DESIGN (their
/// context is not a generation context), so the peg asks the surface
/// the child actually serves. Live-proven 2026-10-09: bge-small-en
/// answers /v1/embeddings only, bge-reranker-v2-m3 answers /rerank
/// (plus /v1/embeddings), and the laya classifier - whose pooling head
/// makes /v1/embeddings 400 - answers llama-server's native
/// /v1/systemone.
#[derive(Debug, PartialEq, Eq)]
enum WarmPegSurface {
    Chat,
    Rerank,
    /// /v1/embeddings first; a classifier whose pooling rejects the
    /// OAI embeddings shape falls through to /v1/systemone.
    EmbeddingsThenSystemone,
}

fn warm_peg_surface(argv: &[String]) -> WarmPegSurface {
    if argv.iter().any(|a| a == "--reranking") {
        WarmPegSurface::Rerank
    } else if argv.iter().any(|a| a == "--embeddings") {
        WarmPegSurface::EmbeddingsThenSystemone
    } else {
        WarmPegSurface::Chat
    }
}

/// The model id the CHILD serves - what goes in a probe body's `model`
/// field. `mlx_lm` resolves unrecognized names through the HF hub at
/// REQUEST time (live-proven: a bare `qwen2.5-0.5b-instruct-4bit` body
/// field made it fetch huggingface.co/api/models/<name> -> 401 -> every
/// chat 404s), so the peg echoes the exact id the spawn argv passed:
/// sglang's `--served-model-name`, else mlx's `--model`. llama.cpp
/// children (`-m <gguf>`, no served-name flag) accept the flat name -
/// no echo needed.
fn warm_peg_served_model(argv: &[String]) -> Option<String> {
    argv.windows(2)
        .find_map(|w| (w[0] == "--served-model-name" || w[0] == "--model").then(|| w[1].clone()))
}

/// Dial the warm-peg probe until the child answers or the bind budget
/// runs out. A connect refusal on a TCP endpoint is a pending bind, not
/// a dead child (late-binding engines answer seconds after spawn) - see
/// [`warm_peg_child`] for the wave-D receipt behind that read.
async fn warm_peg_probe_until_bound(
    client: &reqwest::Client,
    url: &str,
    body: &serde_json::Value,
    auth: Option<&str>,
    model: &str,
    pending_bind: bool,
) -> Option<reqwest::Response> {
    let started = std::time::Instant::now();
    let bind_deadline = std::time::Duration::from_secs(60);
    loop {
        let mut probe = client
            .post(url)
            .json(body)
            .timeout(std::time::Duration::from_secs(90));
        if let Some(secret) = auth {
            probe = probe.bearer_auth(secret);
        }
        match probe.send().await {
            Ok(r) => return Some(r),
            // Connect-class only: an unbound port. Everything else
            // (timeout past a healthy queue, DNS, TLS) keeps the
            // warn-and-continue contract. Unix endpoints are excluded:
            // their children bind the socket before spawn returns, so a
            // refused UDS dial is a dead child, not a pending bind
            // (pinned by unit__warm_peg_sglang__unix_endpoint_noop_fast).
            Err(e) if pending_bind && e.is_connect() && started.elapsed() < bind_deadline => {
                tracing::debug!(
                    target: "blazar::warmpeg",
                    model,
                    "child not bound yet ({e}) - redialing"
                );
                tokio::time::sleep(std::time::Duration::from_millis(500)).await;
            }
            Err(e) => {
                tracing::warn!(
                    target: "blazar::warmpeg",
                    model,
                    "warm-peg single probe failed: {e:#} - leaving warmup to the first request"
                );
                return None;
            }
        }
    }
}

/// Post-spawn warm-peg for JIT-class engines (sglang): the child's
/// /health flips 200 BEFORE residual warmup drains - the first user
/// request then eats a ~30s queue (measured live: first post-boot TTFT
/// 29.9s vs 0.04s warm) and the first concurrent batch pays another
/// shape-JIT penalty (first bs=4 burst 4.4s vs 0.13s on a warm engine).
/// One tiny single completion drains the queue; `concurrency` tiny
/// concurrent completions peg the bs=N batch shapes (triton JIT /
/// graph capture). Runs INSIDE spawn, before Ready publishes, so the
/// cost lands where it belongs instead of on a random first request.
/// Warn-and-continue: a failed peg never fails an otherwise healthy
/// child - the next request pays the JIT instead.
// One linear healthcheck ladder per argv shape; splitting it would
// scatter the warn-and-continue contract this fn exists to keep whole.
#[allow(clippy::too_many_lines)]
async fn warm_peg_child(
    model: &str,
    argv: &[String],
    endpoint: &blazar_core::Endpoint,
    auth: Option<&str>,
    concurrency: usize,
) {
    // Unix-endpoint warm-peg is a no-op where UDS transport does not
    // exist: config validation already rejects unix child_transport
    // there, so no live child can ever answer - return before any
    // dial machinery touches the network with a bogus localhost base.
    #[cfg(not(unix))]
    if matches!(endpoint, blazar_core::Endpoint::Unix { .. }) {
        tracing::debug!(
            target: "blazar::warmpeg",
            model,
            "unix endpoint warm-peg skipped - no UDS transport on this platform"
        );
        return;
    }
    // llama.cpp children serve the same REST surface on either
    // transport; sglang spawns never carry unix endpoints (its engine
    // guard rejects them), so dialing here is always well-formed.
    let (client, base) = child_dial(endpoint);
    // Probe under the id the child actually serves (see
    // warm_peg_served_model) and against the surface this spawn's
    // class serves. Non-generative children have no decode batch
    // shapes to peg - one probe of their surface is the whole peg.
    let served = warm_peg_served_model(argv);
    let body_model = served.as_deref().unwrap_or(model);
    let surface = warm_peg_surface(argv);
    if surface != WarmPegSurface::Chat {
        warm_peg_surface_probe(model, body_model, &client, &base, auth, surface).await;
        return;
    }
    let url = format!("{base}/v1/chat/completions");
    // Greedy probe on purpose: the peg's job is decode/graph warmup, not
    // sampling coverage. Speculative lanes route non-greedy sampling through
    // spec-verify kernels that JIT-compile on first use (sglang NGRAM ->
    // flashinfer top_k_renorm_probs; broken toolchain on the 0.5.21 bundle
    // kills the child), while greedy decode never touches that path.
    let body = serde_json::json!({
        "model": body_model,
        "messages": [{ "role": "user", "content": "Reply with: OK" }],
        "max_tokens": 4,
        "temperature": 0.0,
        "stream": false,
    });
    // Single probe first: drains the residual warmup queue (up to ~30s
    // on a cold venv+torch boot; generous bound so a slow-but-healthy
    // child is still pegged, not abandoned).
    // Late-binding children (mlx-class: several seconds between process
    // start and first listen) REFUSE the early dial. Treating that as a
    // failed peg publishes Ready before the child answers, and the first
    // in-band request then respawns a second child into VRAM the first
    // one still occupies (live receipt: wave-D mlx spawn churn). A
    // connect refusal is instead evidence the bind is still pending:
    // keep dialing against a short deadline so Ready means "answers".
    // Unix-endpoint children bind their socket before spawn returns, so
    // a refused UDS dial is a dead child, not a pending bind - only TCP
    // endpoints (the late-bind class; pinned by the wave-D mlx receipt)
    // earn the redial window. unit__warm_peg_sglang__unix_endpoint_noop_fast
    // pins the fast-fail contract for UDS.
    #[cfg(unix)]
    let pending_bind = !matches!(endpoint, blazar_core::Endpoint::Unix { .. });
    #[cfg(not(unix))]
    let pending_bind = true;
    // Wall clock for the peg spans the redial wait - a late bind IS the
    // peg's elapsed work, so the timing stats below read total effort.
    let started = std::time::Instant::now();
    let Some(resp) =
        warm_peg_probe_until_bound(&client, &url, &body, auth, model, pending_bind).await
    else {
        return;
    };
    if !resp.status().is_success() {
        tracing::warn!(
            target: "blazar::warmpeg",
            model,
            "warm-peg single probe HTTP {} - leaving warmup to the first request",
            resp.status()
        );
        return;
    }
    let single_s = started.elapsed().as_secs_f32();
    // Concurrent peg: N in-flight completions at once so the bs=N
    // decode/prefill shapes are captured together. JoinSet keeps the
    // probes genuinely parallel (sequential awaits would serialize and
    // peg only bs=1 again).
    let mut set = tokio::task::JoinSet::new();
    for _ in 0..concurrency.max(1) {
        let mut req = client
            .post(&url)
            .json(&body)
            .timeout(std::time::Duration::from_mins(1));
        if let Some(secret) = auth {
            req = req.bearer_auth(secret);
        }
        set.spawn(async move { req.send().await.is_ok_and(|r| r.status().is_success()) });
    }
    let mut failed = 0usize;
    while let Some(res) = set.join_next().await {
        if !res.unwrap_or(false) {
            failed += 1;
        }
    }
    if failed > 0 {
        tracing::warn!(
            target: "blazar::warmpeg",
            model,
            "warm-peg: {failed}/{} concurrent probes failed - first concurrent batch may still pay shape JIT",
            concurrency.max(1)
        );
    } else {
        tracing::info!(
            target: "blazar::warmpeg",
            model,
            concurrency = concurrency.max(1),
            "spawn warm-peg done in {:.1}s (single {single_s:.1}s + concurrent burst) - first request arrives warm",
            started.elapsed().as_secs_f32()
        );
    }
}

/// One bounded probe against the surface a non-generative child
/// serves (embeddings / rerank / systemone), in ladder order until the
/// first 2xx. Same contract as the chat peg: warn-and-continue - a
/// failed probe never fails an otherwise healthy child.
async fn warm_peg_surface_probe(
    model: &str,
    body_model: &str,
    client: &reqwest::Client,
    base: &str,
    auth: Option<&str>,
    surface: WarmPegSurface,
) {
    let ladder: Vec<(&str, serde_json::Value)> = match surface {
        WarmPegSurface::Rerank => vec![(
            "/rerank",
            serde_json::json!({ "model": body_model, "query": "warm", "documents": ["warm", "peg"] }),
        )],
        WarmPegSurface::EmbeddingsThenSystemone => vec![
            (
                "/v1/embeddings",
                serde_json::json!({ "model": body_model, "input": "warm" }),
            ),
            // Classifier fallback (pooling head absent -> embeddings 400):
            // llama-server's native decision surface, minimal choice body.
            (
                "/v1/systemone",
                serde_json::json!({
                    "model": body_model,
                    "state": "warm",
                    "questions": { "q1": {
                        "type": "choice",
                        "instructions": "warm peg",
                        "criteria": { "a": "a", "b": "b" },
                    } },
                }),
            ),
        ],
        // The chat surface is pegged by the single+burst flow above;
        // this helper is never handed a Chat plan.
        WarmPegSurface::Chat => return,
    };
    let mut last_status: Option<u16> = None;
    for (path, body) in &ladder {
        let mut req = client
            .post(format!("{base}{path}"))
            .json(body)
            .timeout(std::time::Duration::from_secs(90));
        if let Some(secret) = auth {
            req = req.bearer_auth(secret);
        }
        match req.send().await {
            Ok(resp) if resp.status().is_success() => {
                tracing::info!(
                    target: "blazar::warmpeg",
                    model,
                    surface = path,
                    "warm-peg ok - child surface answered; no decode shapes to peg on this class"
                );
                return;
            }
            Ok(resp) => last_status = Some(resp.status().as_u16()),
            // Transport failure: the child is unreachable/dying - the
            // chat peg would have warned the same way. Stop the ladder.
            Err(e) => {
                tracing::warn!(
                    target: "blazar::warmpeg",
                    model,
                    "warm-peg surface probe {path} failed: {e:#} - leaving warmup to the first request"
                );
                return;
            }
        }
    }
    tracing::warn!(
        target: "blazar::warmpeg",
        model,
        "warm-peg surface probes exhausted (last HTTP {}) - leaving warmup to the first request",
        last_status.map_or("n/a".to_string(), |s| s.to_string())
    );
}

/// Typed failures the gateway maps onto HTTP statuses.
#[derive(Debug, thiserror::Error)]
pub enum SupervisionError {
    #[error("no such model: {0} (try `blazar pull`)")]
    ModelNotFound(String),
    #[error("{0}")]
    UnsupportedModel(String),
    #[error("engine crashed while loading or serving {0}")]
    EngineCrashed(String),
    #[error("model {0} did not become healthy in time")]
    ModelLoadTimeout(String),
    #[error("circuit open for {0}: engine restarted >3 times in 60s; run `blazar ps --reset`")]
    CircuitOpen(String),
    #[error("all slots busy: capacity reached and nothing idle to evict")]
    AllSlotsBusy,
    /// The incoming admission floor exceeds every candidate card even on
    /// an empty box - no eviction or queue wait can ever change the
    /// verdict, so the caller must refuse fast with numbers instead of
    /// parking the request behind the bounded `all_slots_busy` queue.
    #[error("{0}")]
    ModelTooLarge(String),
    /// Spawn-time memory floor (J3): the box cannot host this load
    /// without thrashing swap. Distinct from `ModelTooLarge` (a floor no
    /// card could ever meet) - here freeing co-resident engines WOULD
    /// change the verdict, so the message names those levers. Maps to
    /// HTTP 507: the resource is exhausted, not "busy".
    #[error("{0}")]
    InsufficientMemory(String),
    /// F1 fleet preflight refusal: an rpc worker named in the effective
    /// `rpc_servers` did not answer, so the spawn was refused BEFORE any
    /// child existed. Infrastructure-down, not an internal bug - the
    /// gateway renders this as 503 `RPC_ENDPOINT_UNREACHABLE`.
    #[error("{0}")]
    RpcEndpointsUnreachable(String),
    #[error(transparent)]
    Internal(#[from] anyhow::Error),
}

impl SupervisionError {
    /// Typed clone for the load-dedup cache. Exhaustive by design: a
    /// new variant must pick its waiter-clone story here at compile
    /// time. `Internal` cannot clone its `anyhow` chain, so the message
    /// round-trips through Display (context links lost - acceptable for
    /// the classless 500 lane, the message is what surfaces).
    #[must_use]
    fn clone_err(&self) -> Self {
        match self {
            Self::ModelNotFound(m) => Self::ModelNotFound(m.clone()),
            Self::UnsupportedModel(m) => Self::UnsupportedModel(m.clone()),
            Self::EngineCrashed(m) => Self::EngineCrashed(m.clone()),
            Self::ModelLoadTimeout(m) => Self::ModelLoadTimeout(m.clone()),
            Self::CircuitOpen(m) => Self::CircuitOpen(m.clone()),
            Self::AllSlotsBusy => Self::AllSlotsBusy,
            Self::ModelTooLarge(m) => Self::ModelTooLarge(m.clone()),
            Self::InsufficientMemory(m) => Self::InsufficientMemory(m.clone()),
            Self::RpcEndpointsUnreachable(m) => Self::RpcEndpointsUnreachable(m.clone()),
            Self::Internal(e) => Self::Internal(anyhow!("{e}")),
        }
    }

    /// Convert an `Engine::spawn` anyhow failure into the typed lane:
    /// the rpc preflight marker maps to
    /// [`Self::RpcEndpointsUnreachable`] (503-class), everything else
    /// stays `Internal`.
    #[must_use]
    pub fn spawn_failure(e: &anyhow::Error) -> Self {
        match e.downcast_ref::<crate::engine_impl::RpcEndpointsUnreachable>() {
            Some(marker) => Self::RpcEndpointsUnreachable(marker.to_string()),
            None => Self::Internal(anyhow!("{e}")),
        }
    }
}

/// Admission-loop verdict when a spawn is blocked (see
/// [`Supervisor::blocked_action`]).
#[derive(Debug, PartialEq, Eq)]
enum BlockedAction {
    Evict(String),
    Refuse,
}

/// RAII release for a per-device spawn reservation: dropping subtracts
/// the reserved bytes back out of the ledger. Every failure path between
/// `reserve_device` and the instance insert releases through this Drop
/// alone - a reservation can never outlive its spawn.
struct DeviceReservation {
    device: String,
    bytes: u64,
    map: std::sync::Arc<std::sync::Mutex<std::collections::HashMap<String, u64>>>,
}

impl Drop for DeviceReservation {
    fn drop(&mut self) {
        let mut map = self.map.lock().expect("reservation ledger lock");
        if let Some(v) = map.get_mut(&self.device) {
            *v = v.saturating_sub(self.bytes);
            if *v == 0 {
                map.remove(&self.device);
            }
        }
    }
}

/// RAII release for a host-RAM spawn reservation. Host memory is ONE
/// pool (no per-device map): a single `AtomicU64` counter the guard
/// adds to and this Drop subtracts from, saturating under races.
/// Lifetime spans guard->insert for mmap lanes (the resident
/// reclaimable charge takes over the moment the instance joins the
/// map) and guard->settle for python-runtime lanes (their resident
/// charge stays zero - the kernel accounts their anonymous pages - so
/// the reservation is the only hold covering the staging window).
struct HostReservation {
    bytes: u64,
    pool: std::sync::Arc<std::sync::atomic::AtomicU64>,
}

impl Drop for HostReservation {
    fn drop(&mut self) {
        let mut cur = self.pool.load(std::sync::atomic::Ordering::SeqCst);
        loop {
            let next = cur.saturating_sub(self.bytes);
            match self.pool.compare_exchange_weak(
                cur,
                next,
                std::sync::atomic::Ordering::SeqCst,
                std::sync::atomic::Ordering::SeqCst,
            ) {
                Ok(_) => return,
                Err(actual) => cur = actual,
            }
        }
    }
}

/// RAII release of a burst's slot claim: dropping hands the granted
/// slots back to the ledger. A claim spans exactly one burst of rounds
/// (or one search stage), so every exit path - completion, deadline,
/// error, a dropped future - releases through this Drop alone, and a
/// claim can never outlive the rounds it reserved for.
#[derive(Debug)]
pub struct BurstClaim {
    model: String,
    slots: u32,
    ledger: std::sync::Arc<DashMap<String, u32>>,
}

impl BurstClaim {
    /// Slots granted beyond the request's own seat.
    #[must_use]
    pub fn slots(&self) -> u32 {
        self.slots
    }
}

impl Drop for BurstClaim {
    fn drop(&mut self) {
        if self.slots == 0 {
            return;
        }
        if let Some(mut held) = self.ledger.get_mut(&self.model) {
            let left = held.value().saturating_sub(self.slots);
            *held.value_mut() = left;
            if left == 0 {
                drop(held);
                self.ledger.remove(&self.model);
            }
        }
    }
}

#[derive(Debug)]
pub struct Instance {
    pub name: String,
    /// Store tag of the engine build THIS child runs from - the daemon
    /// global row under manual routing, the routed adapter's row under
    /// auto/pin. `ps` and the `engine rm` live-children guard key off
    /// it: an engine must not be deleted while a child serves from it.
    pub engine_tag: String,
    /// Kind of the engine THIS child was spawned through - under
    /// `[engine_routing]` auto/pin a routed adapter can differ from the
    /// daemon-global active row; the gateway keys per-child protocol
    /// quirks off this (never off the global kind).
    pub kind: blazar_core::engine_kind::EngineKind,
    pub endpoint: Endpoint,
    /// Shared interior state: mutated by ensure/reaper under this lock.
    pub state: std::sync::RwLock<InstanceState>,
    pub last_used: std::sync::RwLock<Instant>,
    pub in_flight: AtomicI64,
    /// F3: KV-dirty marker, set when a request completes (`end_request`),
    /// cleared by the reaper's bank-before-sleep sweep. llama-server
    /// drops slot KV when it self-sleeps (`--sleep-idle-seconds`), so a
    /// bank written at evict time is empty (live-repro'd 2026-11-03:
    /// sleeping children answer saves with `n_saved:0`); the checkpoint
    /// must be swept BEFORE the child sleeps, and only when a request
    /// since the last sweep could have changed the KV.
    pub bank_dirty: AtomicBool,
    /// W2: consecutive failed save sweeps for this instance. A sweep
    /// that fails re-arms `bank_dirty` by design, but a child whose
    /// slot state is broken (observed 2026-11-29: suspend-damaged
    /// llama-server slot) fails FOREVER - the reaper would dial it
    /// every ~10 s for the child's whole life. The streak counts up
    /// to the surrender threshold; `mark_bank_dirty` (new traffic)
    /// resets both, and eviction replaces the instance outright.
    pub bank_save_streak: AtomicU32,
    /// True once the streak hit the threshold: the sweep gate stops
    /// dialing this child until new traffic re-arms the bank.
    pub bank_save_surrendered: AtomicBool,
    /// Client-requested pin window (ollama `keep_alive`): `Some(t)` keeps
    /// the instance exempt from idle evict AND idle sleep until `t`
    /// (F12). `-1` maps to a far-future cap; `0` clears and the explicit
    /// evict-after-response path owns teardown.
    pub keep_until: std::sync::RwLock<Option<Instant>>,
    pub started_at: Instant,
    pub argv: Vec<String>,
    pub model: ModelRow,
    pub profile_ctx: u32,
    /// How `profile_ctx`/`kv_est_bytes` must be read on this lane
    /// (compiled window vs engine-runtime-managed ceiling) - carried so
    /// `ps` observers never read a runtime-managed lane as "unknown".
    pub capacity: blazar_core::profile::CapacityStatus,
    /// Resolved offload label from the compiled profile ("full" | "cpu" |
    /// "partial" | "auto") - what `ps` shows so silent CPU fallback is
    /// never silent.
    pub gpu: String,
    /// Display label of the placement card (`full@<card>` in `ps`) -
    /// the census description when one exists. Pure presentation: the
    /// card-scoped co-residency planner and the per-device VRAM ledger
    /// match on [`Instance::device_id`] (the census backend id), never
    /// on this label - two cards can share a description, ids cannot.
    pub device: Option<String>,
    /// Census backend id (`GpuInfo.name`, e.g. `CUDA0`) of the card this
    /// child was placed on: the auto-pick's id, the single manual
    /// `devices` pin, or the lone card of a single-GPU box. `None` for
    /// CPU spawns, tensor splits, multi-card manual pins, or unknown
    /// placement (those fall back to the aggregate admission belt).
    pub device_id: Option<String>,
    /// Post-quantization KV-cache estimate from the compiled profile -
    /// feeds the co-residency planner (A15).
    pub kv_est_bytes: Option<u64>,
    /// Profile-compile warnings (unified-KV fit, slot auto, gpu-offload
    /// rationale...) - kept on the instance so `ps` and the run path can
    /// surface them; the daemon tracing loop stays for logs.
    pub warnings: Vec<String>,
    /// Spec mode that drove this spawn (queued request override, model
    /// overlay, or global config - whatever `resolve_spec_mode` picked)
    /// plus the draft model's file name when one rode along. `ps`
    /// surfaces both; the gateway's per-request spec override compares
    /// against `spec_mode` to decide whether a restart is warranted.
    /// Router children serve many models with per-section drafts - no
    /// single mode - so they carry an empty string.
    pub spec_mode: String,
    pub draft: Option<String>,
    /// Measured card free-VRAM delta from the spawn settle report - the
    /// footprint the child ACTUALLY took (weights + context + compute +
    /// KV working set). 0 = not settled yet. The bytes admission prefers
    /// this over the weights sum: on 2026-09-11 a 9B VL spawn measured
    /// 7302 MiB against 5417 weights, and a weights-only admission let a
    /// 0.5B sibling (~977 MiB actual) join it into an `NVRM NO_MEMORY`
    /// storm. Relaxed ordering: telemetry-grade hint, not a lock.
    /// Arc-wrapped so the detached settle task can outlive the map entry
    /// without pinning the whole Instance - the prewarm cutover re-keys
    /// the Arc out of the map, and any long-lived holder would starve
    /// that re-key.
    pub settled_mib: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// Measured host RSS of the child's process group at settle (MiB,
    /// 0 = not settled yet) - the reclaimable-share input to the host
    /// ledger's charge for mmap-lane residents (`min(rss, weights)`)
    /// and the reconciliation number for python lanes. Arc-wrapped for
    /// the same reason as `settled_mib`: the detached settle task
    /// writes without pinning the Instance.
    pub host_rss_mib: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// Per-child bearer secret (child `--api-key` hardening). Lifecycle
    /// = child lifecycle; `None` on UDS children (filesystem perms
    /// already gate the socket) and on engines lacking `--api-key`.
    pub auth: Option<String>,
    /// Whether this child was spawned WITH the multimodal projector
    /// (`-mm`/`--mmproj` in the compiled argv). Under the default Lazy
    /// policy text-only spawns skip the projector (measured: 875 MiB
    /// file, ~3.9 s cold TTFT, 1126 MiB VRAM) and `ensure_vision`
    /// respawns projector-carrying on the first image request. Derived
    /// from the argv the compiler actually emitted - never assumed.
    pub projector: bool,
    child: tokio::sync::Mutex<ChildHandle>,
    pid: u32,
}

/// Measured prompt-cache hit rate, shared between the gateway poller
/// (writer) and profile compiles (reader). Fixed-point milli-units so
/// the read path is a single atomic load - no lock on the spawn hot path.
#[derive(Debug)]
pub struct CacheHint {
    rate_milli: std::sync::atomic::AtomicU32,
}

/// Per-model decode throughput (A2): EWMA of observed completion tokens
/// per wall-second, blended at gateway completion time. Unlike the
/// windowed poller hints there is no global fallback - rates from
/// different model sizes never mix.
#[derive(Debug)]
pub struct ThroughputHint {
    rate_milli: std::sync::atomic::AtomicU32,
}

impl Default for ThroughputHint {
    fn default() -> Self {
        // MAX = "never measured": `get()` yields None until a completion
        // has been observed (mirrors CacheHint).
        Self {
            rate_milli: std::sync::atomic::AtomicU32::new(u32::MAX),
        }
    }
}

/// Per-model windowed rates (C1/G3): prompt-cache hit + speculative
/// acceptance for ONE model, both `None` until that model's children
/// have reported the relevant counters. Replicas of the same model
/// share one entry - same weights, same KV economics.
#[derive(Debug, Default)]
pub struct ModelHints {
    pub cache: CacheHint,
    pub accept: CacheHint,
    pub decode: ThroughputHint,
    pub scaling: DecodeScalingHint,
}

/// One traffic class of the D5 decode-scaling sampler: per-stream
/// decode rate EWMA plus the concurrency each sample was measured at.
/// `samples == 0` = never measured (`None` semantics), matching the
/// atomic hints above.
#[derive(Debug, Default)]
struct DecodeClassState {
    samples: u64,
    rate: f64,
    conc: f64,
    last_seen: Option<std::time::Instant>,
}

impl DecodeClassState {
    /// Blend one observation (0.7 history / 0.3 sample - the house EWMA
    /// shape). Concurrency blends alongside rate so the scaling ratio
    /// reflects the TYPICAL measured depth, not the latest burst.
    fn blend(&mut self, rate: f64, conc: f64) {
        if self.samples == 0 {
            self.rate = rate;
            self.conc = conc;
        } else {
            self.rate = self.rate * 0.7 + rate * 0.3;
            self.conc = self.conc * 0.7 + conc * 0.3;
        }
        self.samples += 1;
        self.last_seen = Some(std::time::Instant::now());
    }
}

/// D5 decode-scaling sampler: solo (`in_flight == 0` at note time -
/// the finishing request was the only live stream) vs loaded traffic.
/// Feeds the adoption gate's scaling ratio; mutex-guarded because the
/// state is multi-field and the write path (one note per completion)
/// is far from hot.
#[derive(Debug, Default)]
pub struct DecodeScalingHint {
    solo: std::sync::Mutex<DecodeClassState>,
    loaded: std::sync::Mutex<DecodeClassState>,
}

/// One row of [`Supervisor::model_hint_snapshot`]: the model plus its
/// windowed cache-hit, spec-acceptance, and decode-throughput hints.
pub type ModelHintRow = (String, Option<f64>, Option<f64>, Option<f64>);

/// Auto-pick one GPU: most free VRAM among DISCRETE cards; integrated
/// cards are considered only when no discrete card exists (their "free"
/// is shared system RAM - bandwidth-starved for serving). Returns the
/// index of the pick plus whether a higher-free integrated card was
/// skipped (caller logs the teaching note). `None` = nothing to pick.
fn pick_gpu(gpus: &[blazar_core::GpuInfo]) -> Option<(usize, bool)> {
    if gpus.is_empty() {
        return None;
    }
    let (top_free, _) = gpus
        .iter()
        .enumerate()
        .max_by_key(|(_, g)| g.free_mib)
        .expect("non-empty gpu slice has a max");
    match gpus
        .iter()
        .enumerate()
        .filter(|(_, g)| !g.is_integrated())
        .max_by_key(|(_, g)| g.free_mib)
    {
        Some((idx, _)) => Some((idx, gpus[top_free].is_integrated())),
        // Integrated-only box: serve anyway (laptop iGPU is still a GPU).
        None => Some((top_free, false)),
    }
}

/// The accelerator rows of an engine's own `--list-devices` census. The
/// CPU entry the census lists is not a placement candidate.
fn accelerator_rows(devices: &[crate::engine::manifest::DeviceDesc]) -> Vec<blazar_core::GpuInfo> {
    devices
        .iter()
        .filter(|d| !d.name.eq_ignore_ascii_case("cpu"))
        .map(|d| blazar_core::GpuInfo {
            name: d.name.clone(),
            description: d.description.clone(),
            total_mib: d.total_mib,
            free_mib: d.free_mib,
        })
        .collect()
}

/// Whether an engine's device census is the llama.cpp `OpenVINO` build's.
/// That build lists EVERY `OpenVINO` device as `OPENVINO<n>` - the CPU
/// included, with the host RAM as its memory - and takes its device only
/// from `GGML_OPENVINO_DEVICE`. Its rows name that variable's values: a
/// `--device` token for any row but the selected one aborts the spawn.
fn takes_device_from_env(devices: &[crate::engine::manifest::DeviceDesc]) -> bool {
    !devices.is_empty() && devices.iter().all(|d| d.name.starts_with("OPENVINO"))
}

/// sdcpp twin of [`pick_gpu`]: choose the card from the ENGINE's own
/// device census (registration-time `--list-devices`) and return its
/// `--backend` token plus the display description. `None` (empty census,
/// CPU-only) leaves the profile on the blanket offload posture.
fn pick_sd_backend_device(
    devices: &[crate::engine::manifest::DeviceDesc],
) -> Option<(String, String)> {
    let gpus = accelerator_rows(devices);
    let (idx, _) = pick_gpu(&gpus)?;
    Some((gpus[idx].name.clone(), gpus[idx].description.clone()))
}

/// Last-resort auto tensor-split planning (#28c): when weights+KV exceed
/// the best single discrete card's MEASURED free VRAM but fit the
/// discrete cards COMBINED, return a `--tensor-split` ratio string
/// proportional to each card's free VRAM. `None` = no split (fits the
/// best card, fewer than two discrete cards, or not fixable by
/// splitting). Integrated cards never join the pool (shared-RAM
/// bandwidth fiction). Callers gate on every manual pin being unset -
/// this fn is placement math, not policy.
fn plan_auto_tensor_split(
    gpus: &[blazar_core::GpuInfo],
    weights_mib: u64,
    kv_mib: u64,
) -> Option<String> {
    let discrete: Vec<&blazar_core::GpuInfo> = gpus.iter().filter(|g| !g.is_integrated()).collect();
    if discrete.len() < 2 {
        return None; // splitting needs at least two discrete cards
    }
    let need = weights_mib.saturating_add(kv_mib);
    let best_free = discrete.iter().map(|g| g.free_mib).max()?;
    if need <= best_free {
        return None; // fits the best card: single-card placement wins
    }
    let combined: u64 = discrete.iter().map(|g| g.free_mib).sum();
    if need > combined {
        return None; // beyond splitting: the CPU-spill lane teaches instead
    }
    // Ratios relative to the smallest free card (llama.cpp takes relative
    // weights): 8188 + 3996 free -> "2,1". Clamped >=1 so a nearly-full
    // card still receives layers (upstream needs every listed device).
    let min_free = discrete.iter().map(|g| g.free_mib).min()?.max(1);
    Some(
        discrete
            .iter()
            .map(|g| (g.free_mib / min_free).clamp(1, 9999).to_string())
            .collect::<Vec<_>>()
            .join(","),
    )
}

/// Reachable remote-VRAM pool for one spawn's fit verdicts. Device
/// TOTALS (not free) feed the admission denominator - remote
/// residents (other clients sharing the worker) are invisible from
/// here, and the upstream engine re-judges placement against live
/// free memory at load time, owning that failure window. `skipped`
/// carries endpoint-prefixed reasons for warn logs; the spawn-time
/// TCP preflight owns the loud refusal for a fleet the child cannot
/// actually join.
#[derive(Debug, Default)]
struct RpcFleetPool {
    budget_bytes: u64,
    free_bytes: u64,
    reachable_workers: usize,
    skipped: Vec<String>,
}

/// Query every endpoint CONCURRENTLY (one dead worker costs one
/// connect timeout, not N) and aggregate the devices that answered
/// over the same wire client `blazar rpc status` uses.
async fn query_rpc_fleet_pool(endpoints: &[String]) -> RpcFleetPool {
    let answered = futures::future::join_all(
        endpoints
            .iter()
            .map(|ep| async move { crate::rpc_fleet::query_worker(ep).await }),
    )
    .await;
    let mut pool = RpcFleetPool::default();
    for result in answered {
        match result {
            Ok(info) => {
                pool.reachable_workers += 1;
                for dev in &info.devices {
                    pool.budget_bytes = pool.budget_bytes.saturating_add(dev.total_bytes);
                    pool.free_bytes = pool.free_bytes.saturating_add(dev.free_bytes);
                }
            }
            Err(why) => pool.skipped.push(why),
        }
    }
    pool
}

/// Demand-shard plan for the sglang lane: tensor-parallel rank count the
/// supervisor may emit when weights+KV exceed every single card but fit
/// the cards per-rank. Input is the per-card capacity list the caller
/// judged relevant (admission feeds census budgets - an empty-box
/// verdict; the spawn plan feeds MEASURED free - a right-now verdict).
/// Returns the rank count (all cards) only when the per-rank share fits
/// the SMALLEST card: NCCL shards evenly, so the bottleneck rank decides.
pub(crate) fn plan_auto_tp(cards: &[u64], need_bytes: u64) -> Option<u32> {
    if cards.len() < 2 {
        return None; // sharding needs at least two cards
    }
    let best = cards.iter().copied().max()?;
    if need_bytes <= best {
        return None; // fits one card whole: single-rank placement wins
    }
    let ranks = u32::try_from(cards.len()).ok()?;
    let per_rank = need_bytes.div_ceil(u64::from(ranks));
    let bottleneck = cards.iter().copied().min()?;
    (per_rank <= bottleneck).then_some(ranks)
}

/// Per-spawn child env for SHARDING spawns. Strategy, in order:
///
/// 1. Vulkan pinning - llamacpp-lane spans whose census names all parse
///    as `Vulkan<N>` (the llamacpp build enumerates GPUs via Vulkan):
///    emit `GGML_VK_VISIBLE_DEVICES` naming the plan's cards. The env
///    FILTERS AND RENUMBERS the child's device ids (verified against
///    ggml: child `GGML_VK_VISIBLE_DEVICES=1` shows the survivor
///    relabeled `Vulkan0`), so it is only safe while the spawn argv is
///    device-id-free - auto-spanning argv is ratio-only
///    (`--tensor-split` ratios, `--tp-size`), which the caller asserts
///    via `argv_device_free`. An identity index set emits nothing (the
///    unfiltered child already sees exactly those cards).
/// 2. CUDA/ROCm pinning - the atomic `CUDA_DEVICE_ORDER=PCI_BUS_ID` +
///    `CUDA_VISIBLE_DEVICES` pair over a fresh nvidia-smi probe (HIP
///    honors the same vars).
/// 3. Any doubt - non-spanning spawn, unparseable census, probe short
///    of ranks, argv carrying device ids - yields an EMPTY env:
///    fail-open to the engine's own self-sorting rather than pinning
///    ranks to guessed indices.
fn spanning_spawn_env(
    ranks: Option<u32>,
    census_names: &[String],
    lane_allows_vk: bool,
    argv_device_free: bool,
) -> Vec<(String, String)> {
    let probed = crate::probe::nvidia_smi_gpus().len();
    spanning_env_from_census(
        ranks,
        probed,
        census_names,
        lane_allows_vk,
        argv_device_free,
    )
}

/// Strict `Vulkan<N>` census-name parse: the token before the colon is
/// the child's own backend id (llamacpp `--list-devices` output), so no
/// vendor lists are needed to know the index space.
fn parse_vk_id(census_name: &str) -> Option<u32> {
    let id = census_name.split(':').next()?.trim();
    let digits = id.strip_prefix("Vulkan")?;
    digits.parse().ok()
}

/// Pure core of [`spanning_spawn_env`] - decided only by the planned
/// rank count, the probed NVIDIA card count, the census names, and the
/// lane/argv gates, so the pin contract is unit-testable on any box.
fn spanning_env_from_census(
    ranks: Option<u32>,
    probed_nvidia: usize,
    census_names: &[String],
    lane_allows_vk: bool,
    argv_device_free: bool,
) -> Vec<(String, String)> {
    let Some(n) = ranks.filter(|n| *n >= 2) else {
        return Vec::new();
    };
    // Vulkan census wins for llamacpp spans: those children enumerate
    // via Vulkan, and CUDA env vars provably do not touch that
    // enumeration - the CUDA pair would silently pin nothing.
    if lane_allows_vk && argv_device_free {
        let vk_ids: Option<Vec<u32>> = census_names.iter().map(|nm| parse_vk_id(nm)).collect();
        if let Some(ids) = vk_ids
            && ids.len() == n as usize
        {
            if ids.iter().copied().eq(0..n) {
                // Identity: the unfiltered child sees exactly the
                // plan's cards - no env needed.
                tracing::info!(
                    ranks = n,
                    "spanning spawn: Vulkan census is the full plan (no pin needed)"
                );
                return Vec::new();
            }
            tracing::info!(
                ranks = n,
                devices = ids.iter().map(u32::to_string).collect::<Vec<_>>().join(","),
                "spanning spawn pinned to Vulkan cards (census indices)"
            );
            return vec![(
                "GGML_VK_VISIBLE_DEVICES".to_string(),
                ids.iter().map(u32::to_string).collect::<Vec<_>>().join(","),
            )];
        }
    }
    spanning_env_from_probe(Some(n), probed_nvidia)
}

/// Pure CUDA-pair core - decided only by the planned rank count and the
/// probed NVIDIA card count, so the pin contract is unit-testable on
/// any box.
fn spanning_env_from_probe(ranks: Option<u32>, probed_nvidia: usize) -> Vec<(String, String)> {
    let Some(n) = ranks.filter(|n| *n >= 2) else {
        return Vec::new();
    };
    if probed_nvidia < n as usize {
        tracing::warn!(
            ranks = n,
            probed = probed_nvidia,
            "spanning spawn left unpinned: nvidia-smi census short of ranks \
             (non-NVIDIA or mixed cards keep the engine's self-sorting)"
        );
        return Vec::new();
    }
    let indices: Vec<String> = (0..n).map(|i| i.to_string()).collect();
    tracing::info!(
        ranks = n,
        "spanning spawn pinned to NVIDIA cards in PCI bus order"
    );
    vec![
        ("CUDA_DEVICE_ORDER".to_string(), "PCI_BUS_ID".to_string()),
        ("CUDA_VISIBLE_DEVICES".to_string(), indices.join(",")),
    ]
}

/// Demand-shard plan for the mistral.rs lane: unlike sglang's even TP
/// ([`plan_auto_tp`]), mistral.rs distributes MODEL LAYERS across cards
/// itself when `--device-layers` is omitted, and an uneven split is
/// legal - a 12 GiB model on 16 GiB + 4 GiB cards serves (9 + 3 layers
/// or any mix). The spanning criterion is therefore the SUMMED pool:
/// fire only when the load exceeds the best single card yet fits the
/// cards combined. Rank count is cosmetic here (nothing is emitted);
/// it only feeds admission's summed-pool judgment and env pinning.
pub(crate) fn plan_mistralrs_sum_span(cards: &[u64], need_bytes: u64) -> Option<u32> {
    if cards.len() < 2 {
        return None;
    }
    let best = cards.iter().copied().max()?;
    let sum: u64 = cards.iter().sum();
    let ranks = u32::try_from(cards.len()).ok()?;
    (need_bytes > best && need_bytes <= sum).then_some(ranks)
}

/// Post-spawn settle report (#28a): compare the picked card's free VRAM
/// before spawn vs after the child came healthy, returning
/// (card name, measured take in MiB, card-used percentage). `device`
/// names the picked card; `None` falls back to the max-free card of the
/// AFTER snapshot (manual-pin boxes have no pick to attribute to).
fn settle_report(
    pre: &blazar_core::Hardware,
    post: &blazar_core::Hardware,
    device: Option<&str>,
) -> Option<(String, u64, u64)> {
    // Only a card present in BOTH snapshots carries a delta. One the
    // baseline never named has no "before" reading, and a zero delta
    // would read as a child that holds no VRAM.
    let baseline_free_of = |card: &blazar_core::GpuInfo| {
        pre.gpus
            .iter()
            .find(|g| g.name == card.name)
            .map(|g| g.free_mib)
    };
    let matched: Vec<&blazar_core::GpuInfo> = post
        .gpus
        .iter()
        .filter(|g| baseline_free_of(g).is_some())
        .collect();
    // A named pick must be among them (a card that vanished from the
    // census reports garbage, not zero). Without a pick, report the card
    // whose free VRAM dropped the most - the card the spawn plausibly
    // landed on.
    let card = match device {
        Some(name) => matched.into_iter().find(|g| g.name == name)?,
        None => matched
            .into_iter()
            .max_by_key(|g| baseline_free_of(g).unwrap_or(0).saturating_sub(g.free_mib))?,
    };
    let pre_free = baseline_free_of(card)?;
    let taken = pre_free.saturating_sub(card.free_mib);
    let used_pct = ((card.total_mib.saturating_sub(card.free_mib)) * 100)
        .checked_div(card.total_mib)
        .unwrap_or(0);
    Some((card.name.clone(), taken, used_pct))
}

/// Per-card co-residency pressure (A15, card-scoped): would the candidate
/// (weights + f16 KV) plus everything already resident on the TARGET card
/// exceed 95% of that card? Instances whose placement is unknown (spawned
/// pre-device-recording, or manual multi-card splits) count
/// conservatively against the target. CPU/partial splits live elsewhere
/// and never count.
#[allow(clippy::type_complexity)]
fn card_pressure_exceeds(
    target: Option<&str>,
    gpus: &[blazar_core::GpuInfo],
    residents: &[(Option<String>, u64, u64, bool)], // (device, weights, kv, gpu_resident)
    candidate_bytes: u64,
    candidate_kv: u64,
) -> Option<bool> {
    if gpus.is_empty() {
        return None;
    }
    // The target card's VRAM - fall back to the summed pool only when
    // the placement is unknown (None), matching pre-scoping behavior.
    let vram = blazar_core::Hardware::bytes(match target {
        Some(name) => gpus.iter().find(|g| g.name == name)?.total_mib,
        None => gpus.iter().map(|g| g.total_mib).sum(),
    });
    let mut resident = candidate_bytes.saturating_add(candidate_kv);
    for (device, weights, kv, gpu_resident) in residents {
        if !gpu_resident {
            continue;
        }
        let same_or_unknown = match (&device, target) {
            (Some(d), Some(t)) => d == t,
            // Unknown placement (or no target scope): count conservatively.
            (None, _) | (Some(_), None) => true,
        };
        if same_or_unknown {
            resident = resident.saturating_add(*weights).saturating_add(*kv);
        }
    }
    Some(resident > vram / 100 * 95)
}

impl Default for CacheHint {
    fn default() -> Self {
        // MAX = "never measured": `get()` yields None until the poller
        // has observed a full window.
        Self {
            rate_milli: std::sync::atomic::AtomicU32::new(u32::MAX),
        }
    }
}

impl CacheHint {
    /// Record the current window's hit rate (0.0..=1.0).
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "clamped to [0, 1000] before the cast; rounding is the point"
    )]
    pub fn set(&self, rate: f64) {
        let clamped = rate.clamp(0.0, 1.0);
        let milli = (clamped * 1000.0).round();
        let milli = u32::try_from(milli.min(f64::from(u32::MAX)) as u64).unwrap_or(0);
        self.rate_milli.store(milli, Ordering::Relaxed);
    }
    /// Latest hit rate; None until the poller has seen a full window.
    #[must_use]
    pub fn get(&self) -> Option<f64> {
        match self.rate_milli.load(Ordering::Relaxed) {
            u32::MAX => None,
            m => Some(f64::from(m) / 1000.0),
        }
    }
}

impl ThroughputHint {
    /// Record the blended decode rate (tokens per second).
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped to [0, 1e6] before the cast; a million tok/s exceeds any local engine"
    )]
    pub fn set(&self, tokens_per_s: f64) {
        let clamped = tokens_per_s.clamp(0.0, 1_000_000.0);
        let milli = (clamped * 1000.0).round();
        let milli = u32::try_from(milli.min(f64::from(u32::MAX)) as u64).unwrap_or(0);
        self.rate_milli.store(milli, Ordering::Relaxed);
    }
    /// Latest decode rate; `None` until a completion has been observed.
    #[must_use]
    pub fn get(&self) -> Option<f64> {
        match self.rate_milli.load(Ordering::Relaxed) {
            u32::MAX => None,
            m => Some(f64::from(m) / 1000.0),
        }
    }
}

impl Supervisor {
    /// Poller write side (C1): record one model's windowed rates. Either
    /// may be `None` - that counter was absent this window (e.g. spec
    /// acceptance on a dense child), which leaves the last measured
    /// value untouched rather than zeroing it.
    pub fn set_model_hints(&self, model: &str, cache: Option<f64>, accept: Option<f64>) {
        let hints = self.model_hints.entry(model.to_string()).or_default();
        if let Some(rate) = cache {
            hints.cache.set(rate);
        }
        if let Some(rate) = accept {
            hints.accept.set(rate);
        }
    }

    /// Spawn read side (C1): the model's own measured prompt-cache hit
    /// rate, falling back to the merged global when this model has no
    /// measured window yet (identical steering on single-model boxes).
    #[must_use]
    pub fn cache_hint_for(&self, model: &str) -> Option<f64> {
        self.model_hints
            .get(model)
            .and_then(|h| h.cache.get())
            .or_else(|| self.cache_hint.get())
    }

    /// Speculative acceptance for one model (G3 per-model split);
    /// `None` when that model has never reported spec counters.
    #[must_use]
    pub fn accept_hint_for(&self, model: &str) -> Option<f64> {
        self.model_hints.get(model).and_then(|h| h.accept.get())
    }

    /// Gateway write side (A2): blend one observed completion into the
    /// model's decode-rate EWMA (0.7 history / 0.3 sample - same shape
    /// as the poller hints). Wall time is measured from child-send
    /// start so admission-queue wait never pollutes the rate; zero-token
    /// and non-finite observations are dropped, not recorded as zeroes.
    ///
    /// D5: `concurrent_others` is the PEAK number of OTHER streams that
    /// overlapped this request (see `proxy::others_peak` - the gateway
    /// brackets hold the in-flight guard at both anchors, so it computes
    /// `max(entry, note) - 1` per request). `0` = the request ran truly
    /// alone at both anchors -> solo class (conc 1.0); `n > 0` -> loaded
    /// class at depth `n + 1` (the noter itself). This kills the
    /// tail-of-burst misroute where the last request of an N-deep burst
    /// noted alone and dragged the solo rate down.
    pub fn note_model_throughput(
        &self,
        model: &str,
        eval_count: u64,
        wall_s: f64,
        concurrent_others: i64,
    ) {
        if eval_count == 0 || !(wall_s.is_finite() && wall_s > 0.0) {
            return;
        }
        #[allow(clippy::cast_precision_loss, reason = "token counts fit f64 exactly")]
        let sample = eval_count as f64 / wall_s;
        let prev = self
            .model_hints
            .get(model)
            .and_then(|h| h.decode.get())
            .map_or(sample, |prev| prev * 0.7 + sample * 0.3);
        let hints = self.model_hints.entry(model.to_string()).or_default();
        hints.decode.set(prev);
        // Stream counts fit f64 exactly (single-digit concurrency); the
        // i32 hop keeps the cast precision-clean per clippy.
        let (class, conc) = if concurrent_others <= 0 {
            (&hints.scaling.solo, 1.0)
        } else {
            (
                &hints.scaling.loaded,
                f64::from(i32::try_from(concurrent_others).unwrap_or(i32::MAX)) + 1.0,
            )
        };
        if let Ok(mut state) = class.lock() {
            state.blend(sample, conc);
        }
    }

    /// Live-stream count for a model across ALL its instance keys
    /// (replica/warm grammars included) - the D5 note-side input. At
    /// the buffered note sites the in-flight guard is still held, so
    /// the count INCLUDES the noting request; callers derive the
    /// other-stream count via `proxy::others_peak` before routing.
    #[must_use]
    pub fn model_live_streams(&self, model: &str) -> i64 {
        self.instances
            .iter()
            .filter(|e| model_of_key(e.key()) == model)
            .map(|e| e.value().in_flight.load(Ordering::SeqCst))
            .sum()
    }

    /// D5 read side: the model's decode scaling ratio - estimated
    /// aggregate multiple `loaded_rate x loaded_conc / solo_rate`.
    /// `Some` only when BOTH classes have fresh samples (inside
    /// `DECODE_FRESH_WINDOW`); stale or half-empty samplers yield
    /// `None` and the gate stands down (no suppression without
    /// evidence, mirroring the hint `None` discipline).
    #[must_use]
    pub fn decode_scaling_ratio(&self, model: &str) -> Option<f64> {
        let hints = self.model_hints.get(model)?;
        let solo = hints.scaling.solo.lock().ok()?;
        let loaded = hints.scaling.loaded.lock().ok()?;
        let fresh = |s: &DecodeClassState| {
            s.last_seen
                .is_some_and(|t| t.elapsed() < DECODE_FRESH_WINDOW)
        };
        if solo.samples == 0 || loaded.samples == 0 || !fresh(&solo) || !fresh(&loaded) {
            return None;
        }
        (solo.rate > 0.0).then(|| loaded.rate * loaded.conc / solo.rate)
    }

    /// D5 log/event detail: `(solo_tps, loaded_tps, loaded_conc)` for a
    /// model that already passed [`Self::decode_scaling_ratio`]. Returns
    /// zeros on lock poisoning - the values are telemetry, never control
    /// flow (the ratio call above already gated the decision).
    #[must_use]
    pub fn decode_scaling_detail(&self, model: &str) -> (f64, f64, f64) {
        let Some(hints) = self.model_hints.get(model) else {
            return (0.0, 0.0, 0.0);
        };
        let (solo, loaded) = (
            hints.scaling.solo.lock().ok(),
            hints.scaling.loaded.lock().ok(),
        );
        match (solo, loaded) {
            (Some(s), Some(l)) => (s.rate, l.rate, l.conc),
            _ => (0.0, 0.0, 0.0),
        }
    }

    /// A2 read side: the model's measured decode rate. Deliberately no
    /// cross-model fallback - a 0.5b rate must never size a 9b estimate.
    #[must_use]
    pub fn decode_rate_for(&self, model: &str) -> Option<f64> {
        self.model_hints.get(model).and_then(|h| h.decode.get())
    }

    /// Labeled /metrics snapshot: `(model, cache, accept, decode)` sorted
    /// by model for a stable exposition.
    #[must_use]
    pub fn model_hint_snapshot(&self) -> Vec<ModelHintRow> {
        let mut rows: Vec<ModelHintRow> = self
            .model_hints
            .iter()
            .map(|e| {
                (
                    e.key().clone(),
                    e.value().cache.get(),
                    e.value().accept.get(),
                    e.value().decode.get(),
                )
            })
            .collect();
        rows.sort_by(|a, b| a.0.cmp(&b.0));
        rows
    }

    /// B2 spawn read side: the spec-mode default tier for one model -
    /// the governor's parked override where present, else the config
    /// default. Wired into `resolve_spec_mode` as the LAST tier, so a
    /// per-request pin and an overlay pin always shadow the governor.
    #[must_use]
    pub fn governed_spec_default(&self, name: &str) -> String {
        self.spec_override
            .get(name)
            .map_or_else(|| self.cfg().spec.clone(), |v| v.value().clone())
    }

    /// B2 spec governor: one 60 s telemetry window for `model`.
    /// `accept` is that model's windowed draft-acceptance rate, `None`
    /// when its child reported no spec counters (dense, or an engine
    /// without the counters - then only saturation can fire). Called by
    /// the gateway poller after `set_model_hints`. No-op unless
    /// `spec_auto_manage` is on; the router child and user-pinned
    /// models are exempt.
    pub fn spec_governor_window(&self, model: &str, accept: Option<f64>) {
        if !self.cfg().spec_auto_manage || model == ROUTER_KEY {
            return;
        }
        let overlay = self.cfg().overlay_for(model);
        if overlay.spec.is_some() || self.cfg().spec == "off" {
            // A user pin (or a dense global config) shadows the governor
            // permanently - clear any stale state so the gauge never
            // reports a model it cannot act on. The pin is an operator
            // action: the hold ladder starts a fresh episode after it.
            self.spec_gov.remove(model);
            self.spec_re_parks.remove(model);
            self.spec_override.remove(model);
            return;
        }
        let parked = self.spec_override.get(model).is_some();
        let saturated = self.spec_model_saturated(model);
        if !parked {
            // Watching path: two collapse signals, either alone enough -
            // queue saturation (speculation overhead is feeding the
            // queue) or an acceptance floor breach (draft overhead is
            // pure waste at these rates).
            let accept_collapsed = accept.is_some_and(|a| a < SPEC_GOV_ACCEPT_FLOOR);
            if !(saturated || accept_collapsed) {
                // Healthy window while watching. A model that never
                // collapsed stays stateless - only an existing watch
                // entry accrues the good streak (a restored child that
                // proves sustained speculation health closes the
                // episode and resets the hold ladder). The off-streak
                // still breaks on any healthy window, exactly as
                // before.
                let episode_closes = match self.spec_gov.get_mut(model) {
                    Some(mut s) => {
                        s.off_streak = 0;
                        s.good_windows += 1;
                        s.good_windows >= SPEC_GOV_RECOVER_STREAK
                    }
                    None => false,
                };
                if episode_closes {
                    self.spec_gov.remove(model);
                    self.spec_re_parks.remove(model);
                }
                return;
            }
            let fired = {
                let mut s = self.spec_gov.entry(model.to_string()).or_default();
                s.off_streak += 1;
                s.good_windows = 0;
                s.off_streak >= SPEC_GOV_OFF_STREAK
            };
            if fired {
                let reason = if saturated {
                    "saturation"
                } else {
                    "acceptance"
                };
                self.spec_gov.remove(model);
                let mut re_parks = self.spec_re_parks.entry(model.to_string()).or_insert(0);
                *re_parks.value_mut() += 1;
                self.spec_override.insert(model.to_string(), "off".into());
                self.queue_spec_reshape(model);
                tracing::warn!(
                    model = %model,
                    reason,
                    "spec governor: speculation parked after a collapse streak - respawning dense (a long quiet streak restores it)"
                );
                self.bus.publish(BlazarEvent::SpecGovernorOff {
                    model: model.to_string(),
                    reason: reason.to_string(),
                });
            }
            return;
        }
        // Parked path: restore only after a sustained fully-quiet streak
        // (asymmetric hysteresis - see SPEC_GOV_RECOVER_STREAK), and
        // only after outlasting the episode's restore hold
        // (`spec_restore_hold` - a re-parked model must earn stronger
        // evidence than its first restore did). A dense child reports
        // no spec counters; `None` acceptance counts as quiet on that
        // axis.
        let quiet = !saturated && accept.is_none_or(|a| a >= SPEC_GOV_ACCEPT_FLOOR);
        if !quiet {
            self.spec_gov.remove(model);
            return;
        }
        let hold = self.spec_restore_hold(model);
        let recovered = {
            let mut s = self.spec_gov.entry(model.to_string()).or_default();
            s.recover_streak += 1;
            s.recover_streak >= SPEC_GOV_RECOVER_STREAK && s.recover_streak >= hold
        };
        if recovered {
            // Keep a reset watch entry after restore: the recovered
            // child must still prove sustained health (good streak over
            // the baseline window count) before the episode's re-park
            // count is forgiven; a collapse in the meantime counts
            // toward the next park from this same entry.
            {
                let mut s = self.spec_gov.entry(model.to_string()).or_default();
                s.off_streak = 0;
                s.good_windows = 0;
                s.recover_streak = 0;
            }
            self.spec_override.remove(model);
            self.queue_spec_reshape(model);
            tracing::info!(
                model = %model,
                "spec governor: quiet streak satisfied - speculation restored"
            );
            self.bus.publish(BlazarEvent::SpecGovernorRecovered {
                model: model.to_string(),
            });
        }
    }

    /// Quiet windows a parked model must outlast before speculation is
    /// restored again. The first park of an episode keeps the baseline
    /// [`SPEC_GOV_RECOVER_STREAK`]; every re-park escalates through
    /// [`SPEC_GOV_HOLD_LADDER`] (capped at its last rung), so a model
    /// whose restores keep collapsing into the next park settles into
    /// stable dense serving instead of flip-flopping child shapes.
    fn spec_restore_hold(&self, model: &str) -> u32 {
        match self.spec_re_parks.get(model).map(|v| *v.value()) {
            None | Some(0 | 1) => SPEC_GOV_RECOVER_STREAK,
            Some(n) => {
                SPEC_GOV_HOLD_LADDER[usize::min((n - 2) as usize, SPEC_GOV_HOLD_LADDER.len() - 1)]
            }
        }
    }

    /// Per-model saturation, derived entirely from supervisor state so
    /// the gateway's global queue depth can never flip another model's
    /// governor: admission pressure on this model (the same gauge the
    /// adaptive-slot reaper reads) or a live replica over its slot
    /// count. Mirrors the `adaptive_slots_tick` definition exactly.
    fn spec_model_saturated(&self, model: &str) -> bool {
        if self.slot_pressure.get(model).is_some_and(|v| *v > 0) {
            return true;
        }
        for e in &self.instances {
            if model_of_key(e.key()) != model {
                continue;
            }
            let i = e.value();
            if !matches!(*i.state.read().expect("state lock"), InstanceState::Ready) {
                continue;
            }
            let resolved = i
                .argv
                .windows(2)
                .find(|w| w[0] == "-np" || w[0] == "--parallel")
                .and_then(|w| w[1].parse::<u32>().ok())
                .unwrap_or(self.cfg().slots);
            let effective = self
                .adopted_slots
                .get(model)
                .map_or(resolved, |v| *v.value());
            if effective > 0 && i.in_flight.load(Ordering::SeqCst) > i64::from(effective) {
                return true;
            }
        }
        false
    }

    /// Free decode slots for `model` right now: the widest headroom
    /// (effective slots - in-flight) across its Ready replicas. 0 when
    /// every replica is full (or none is up). The best-of-N fan-out
    /// guard reads this so extra candidates never queue behind live
    /// traffic - same definition `spec_model_saturated` walks, exposed
    /// as a number instead of a boolean. The slots adaptive bursts
    /// hold are already taken out of it.
    #[must_use]
    pub fn slot_headroom(&self, model: &str) -> u32 {
        self.unclaimed_slot_headroom(model)
            .saturating_sub(self.held_burst_slots(model))
    }

    /// The widest replica headroom before burst claims are counted.
    /// Only [`Self::claim_burst_slots`] reads it, under its entry lock,
    /// so each claim is sized against what the earlier claims left.
    fn unclaimed_slot_headroom(&self, model: &str) -> u32 {
        let mut best = 0u32;
        for e in &self.instances {
            if model_of_key(e.key()) != model {
                continue;
            }
            let i = e.value();
            if !matches!(*i.state.read().expect("state lock"), InstanceState::Ready) {
                continue;
            }
            let resolved = i
                .argv
                .windows(2)
                .find(|w| w[0] == "-np" || w[0] == "--parallel")
                .and_then(|w| w[1].parse::<u32>().ok())
                .unwrap_or(self.cfg().slots);
            let effective = self
                .adopted_slots
                .get(model)
                .map_or(resolved, |v| *v.value());
            if effective == 0 {
                continue;
            }
            let free = i64::from(effective) - i.in_flight.load(Ordering::SeqCst);
            best = best.max(u32::try_from(free.max(0)).unwrap_or(0));
        }
        best
    }

    /// Slots adaptive bursts hold for `model` (base or replica
    /// spelling) right now.
    #[must_use]
    pub fn held_burst_slots(&self, model: &str) -> u32 {
        self.burst_claims
            .get(model_of_key(model))
            .map_or(0, |held| *held)
    }

    /// Reserve up to `extra` decode slots for one burst of `model`,
    /// atomically against every other burst. The entry lock is taken
    /// first and the free slots are counted under it, so two bursts
    /// reading the same free slots cannot both be granted them: the
    /// second sees the first's claim. A burst's own request already
    /// holds one seat, so `extra` is what it needs BEYOND that seat,
    /// and the returned guard reports what was granted - possibly
    /// nothing, when the model is full, has no live replica, or asks
    /// for nothing. Dropping the guard releases the claim.
    pub fn claim_burst_slots(&self, model: &str, extra: u32) -> BurstClaim {
        let base = model_of_key(model).to_string();
        let ledger = std::sync::Arc::clone(&self.burst_claims);
        let slots = if extra == 0 {
            0
        } else {
            let mut held = ledger.entry(base.clone()).or_insert(0);
            let free = self.unclaimed_slot_headroom(&base);
            let granted = extra.min(free.saturating_sub(*held));
            *held.value_mut() += granted;
            if *held.value() == 0 {
                drop(held);
                ledger.remove(&base);
            }
            granted
        };
        BurstClaim {
            model: base,
            slots,
            ledger,
        }
    }

    /// Queue a dense/spec restore respawn for every live replica of the
    /// model via the existing reshape machinery (drain waits for
    /// in-flight streams; the KV bank carries conversations across the
    /// reshape). The queue is model-keyed, so a multi-replica model
    /// reshapes one replica per drain cycle - replicas > 1 is opt-in
    /// and rare on single-box deployments.
    fn queue_spec_reshape(&self, model: &str) {
        for e in &self.instances {
            let key = e.key();
            if model_of_key(key) == model {
                self.reshape_queue.insert(model.to_string(), key.clone());
            }
        }
    }

    /// Labeled /metrics snapshot for the governor: `(model, parked)`
    /// sorted by model. A model appears while it has streak state
    /// (watching) or an active override (parked).
    #[must_use]
    pub fn spec_governor_snapshot(&self) -> Vec<(String, bool)> {
        let mut parked: Vec<String> = self.spec_override.iter().map(|e| e.key().clone()).collect();
        parked.sort();
        let mut watching: Vec<String> = self
            .spec_gov
            .iter()
            .map(|e| e.key().clone())
            .filter(|m| !parked.contains(m))
            .collect();
        watching.sort();
        let mut rows: Vec<(String, bool)> = watching
            .into_iter()
            .map(|m| (m, false))
            .chain(parked.into_iter().map(|m| (m, true)))
            .collect();
        rows.sort_by(|a, b| a.0.cmp(&b.0));
        rows
    }

    /// D1 spawn read side: the shaped micro-batch tier for one model,
    /// `None` when the engine default should stand. Injected into the
    /// spawn's `TuningOverrides` ONLY where the user left everything
    /// unset (no `--ubatch-size` pin, no tuning override), so a config
    /// pin always shadows the governor.
    #[must_use]
    pub fn governed_ubatch(&self, name: &str) -> Option<u32> {
        self.ubatch_override.get(name).map(|v| *v.value())
    }

    /// D1 ubatch governor: one 60 s telemetry window for `model`.
    /// Saturated windows climb a two-rung ladder (`--ubatch-size` 1024
    /// then 2048 - bigger prefill micro-batches drain a saturated queue
    /// faster at the cost of a larger compute buffer); a sustained quiet
    /// streak steps back down. Called by the gateway poller after
    /// `spec_governor_window`. No-op unless `ubatch_auto` is on; the
    /// router child and models with a config `ubatch_size` pin are
    /// exempt. Reshapes ride the same drain-safe queue the spec
    /// governor uses.
    pub fn ubatch_governor_window(&self, model: &str) {
        if !self.cfg().ubatch_auto || model == ROUTER_KEY {
            return;
        }
        if self.cfg().ubatch_size != 0 {
            // A user pin shadows the governor permanently - clear any
            // stale state so the gauge never reports a model it cannot
            // act on.
            self.ubatch_gov.remove(model);
            self.ubatch_override.remove(model);
            return;
        }
        let current = self.governed_ubatch(model).unwrap_or(0);
        let saturated = self.spec_model_saturated(model);
        if saturated {
            let fired = {
                let mut s = self.ubatch_gov.entry(model.to_string()).or_default();
                s.quiet_streak = 0;
                s.sat_streak += 1;
                s.sat_streak >= UBATCH_GOV_SAT_STREAK
            };
            if fired {
                if let Some(&tier) = UBATCH_GOV_TIERS.iter().find(|&&t| t > current) {
                    self.ubatch_gov.remove(model);
                    self.ubatch_override.insert(model.to_string(), tier);
                    self.queue_spec_reshape(model);
                    tracing::warn!(
                        model = %model,
                        tier,
                        "ubatch governor: saturation streak - reshaping with a larger prefill micro-batch ceiling"
                    );
                } else {
                    // Already at the top rung: hold there, streak spent.
                    self.ubatch_gov.remove(model);
                }
            }
            return;
        }
        self.ubatch_gov
            .entry(model.to_string())
            .or_default()
            .sat_streak = 0;
        if current == 0 {
            self.ubatch_gov.remove(model);
            return;
        }
        let recovered = {
            let mut s = self.ubatch_gov.entry(model.to_string()).or_default();
            s.quiet_streak += 1;
            s.quiet_streak >= UBATCH_GOV_RECOVER_STREAK
        };
        if recovered {
            // Step DOWN one rung (2048 -> 1024 -> auto), never straight
            // to auto: the model earned the escalation by real
            // saturation, and a quiet window under a shaped child is
            // exactly the state that produced it.
            let lower = UBATCH_GOV_TIERS.iter().rev().find(|&&t| t < current);
            self.ubatch_gov.remove(model);
            match lower {
                Some(&tier) => {
                    self.ubatch_override.insert(model.to_string(), tier);
                }
                None => {
                    self.ubatch_override.remove(model);
                }
            }
            self.queue_spec_reshape(model);
            tracing::info!(
                model = %model,
                "ubatch governor: quiet streak satisfied - stepping the prefill micro-batch ceiling down"
            );
        }
    }

    /// D1 gauge rows: per-model shaped tier (0 = engine default).
    #[must_use]
    pub fn ubatch_governor_snapshot(&self) -> Vec<(String, u32)> {
        let mut rows: Vec<(String, u32)> = self
            .ubatch_override
            .iter()
            .map(|e| (e.key().clone(), *e.value()))
            .collect();
        rows.sort_by(|a, b| a.0.cmp(&b.0));
        rows
    }
}

/// B2 spec governor streak bookkeeping per model (which side of the
/// state machine the streak belongs on depends on the override).
/// `good_windows` counts consecutive healthy windows while watching, so
/// a restored child can prove sustained speculation health and reset
/// the re-park hold ladder.
#[derive(Debug, Default)]
struct SpecGovState {
    off_streak: u32,
    recover_streak: u32,
    good_windows: u32,
}

/// D1 ubatch governor streak bookkeeping per model.
#[derive(Debug, Default)]
struct UbatchGovState {
    sat_streak: u32,
    quiet_streak: u32,
}

/// Slot shape parsed from an engine child's argv (`-np` / `--parallel`).
/// One parse shared by the adaptive tick, `slot_cap`, and the `ps` rows -
/// the child's own flag is the source of truth for the live shape.
///
/// Fit-gate for merging ANNOUNCED fleet workers into a spawn's `--rpc`
/// argv. Pure on purpose: unit-pinnable without a live fleet.
///
/// * static list configured -> always merge (operator intent wins);
/// * resident + incoming exceed the local budget -> merge (this is the
///   sharding case the fleet exists for);
/// * otherwise -> local-only spawn (LAN hops would only add latency).
///
/// A CPU-only gateway reports budget 0, so any model merges whenever
/// workers are announced - exactly the wifi-GPU-borrowing mode.
fn fleet_merge_wanted(
    static_rpc_nonempty: bool,
    resident_bytes: u64,
    incoming_bytes: u64,
    local_budget_bytes: u64,
) -> bool {
    if static_rpc_nonempty {
        return true;
    }
    resident_bytes.saturating_add(incoming_bytes) > local_budget_bytes
}

fn argv_np(argv: &[String]) -> Option<u32> {
    argv.windows(2)
        .find(|w| w[0] == "-np" || w[0] == "--parallel")
        .and_then(|w| w[1].parse::<u32>().ok())
}

/// (projector, draft) file bytes a child's argv actually carries - the
/// charges the accuracy join mirrors. Projector: `-mm`/`--mmproj`
/// (llama lanes). Draft: `--spec-draft-model` (llama) or
/// `--speculative-draft-model-path` (sglang). A held-back file is not
/// in the argv, so it charges 0 - exactly the gate's rule: charge what
/// loads, not what exists on disk. Size comes from the file system at
/// ps time; a vanished or unreadable file charges 0 and the row still
/// reports the argv fact (the file DID ride).
fn argv_riding_bytes(argv: &[String]) -> (u64, u64) {
    let file_after = |flag: &str| {
        argv.windows(2)
            .find(|w| w[0] == flag)
            .and_then(|w| std::fs::metadata(&w[1]).ok())
            .map_or(0, |m| m.len())
    };
    let projector = ["-mm", "--mmproj"].into_iter().map(file_after).sum();
    let draft = ["--spec-draft-model", "--speculative-draft-model-path"]
        .into_iter()
        .map(file_after)
        .sum();
    (projector, draft)
}

/// The speculation posture a live child's argv actually engages - the
/// answer to "what is this child doing RIGHT NOW" when the configured
/// mode says `auto` and only the spawn knows what auto chose. llama
/// lanes carry `--spec-type` (`ngram-*` self-drafts, `draft-mtp*`
/// embedded heads, everything else rides an external draft file via
/// `--spec-draft-model`); sglang carries `--speculative-algorithm`
/// with `--speculative-draft-model-path` for external drafts. No spec
/// flag at all means the child decodes dense - that is a posture, not
/// an absence of information.
fn argv_spec_posture(argv: &[String]) -> String {
    let flag_value = |flag: &str| argv.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone());
    if let Some(kind) = flag_value("--spec-type") {
        if kind.starts_with("ngram") {
            return "n-gram".into();
        }
        if kind.starts_with("draft-mtp") {
            return "mtp".into();
        }
        if argv.windows(2).any(|w| w[0] == "--spec-draft-model") {
            return "draft".into();
        }
        return kind;
    }
    if argv
        .windows(2)
        .any(|w| w[0] == "--speculative-draft-model-path")
    {
        return "draft".into();
    }
    if let Some(alg) = flag_value("--speculative-algorithm") {
        if alg.eq_ignore_ascii_case("ngram") {
            return "n-gram".into();
        }
        return alg.to_lowercase();
    }
    "dense".into()
}

/// Value of a two-element flag (`--flag N`) in a child argv.
fn argv_flag_u32(argv: &[String], flag: &str) -> Option<u32> {
    argv.windows(2)
        .find(|w| w[0] == flag)
        .and_then(|w| w[1].parse::<u32>().ok())
}

/// Largest prompt, in tokens, one request may hand a child compiled with
/// `argv`. A child with per-slot KV buffers bounds every request by
/// `per_slot_ctx` (its ctx split over `-np`). A `--kv-unified` child
/// keeps ONE buffer for all sequences, so a single prompt may use the
/// whole pool (`--ctx-size`) unless `--kv-unified-per-slot` caps it
/// (measured live on llama.cpp b12606: one 40k-token prompt is refused
/// against a 32768 pool, two concurrent 20k prompts are both served).
fn prompt_ctx_for(argv: &[String], per_slot_ctx: u32) -> u32 {
    if !argv.iter().any(|a| a == "--kv-unified") {
        return per_slot_ctx;
    }
    let pool = argv_flag_u32(argv, "--ctx-size").or_else(|| argv_flag_u32(argv, "-c"));
    argv_flag_u32(argv, "--kv-unified-per-slot")
        .or(pool)
        .filter(|n| *n > 0)
        .unwrap_or(per_slot_ctx)
}

/// Row for `blazar ps` / `/api/ps`.
#[derive(Debug, Clone, serde::Serialize)]
pub struct PsRow {
    pub name: String,
    /// Store tag of the engine build serving this row - feeds `ps` and
    /// the `engine rm` live-children guard.
    pub engine: String,
    /// Replica index when the model runs multi-instance (`model#N`,
    /// B1); `None` for plain single-instance models.
    pub replica: Option<u32>,
    pub state: &'static str,
    pub endpoint: String,
    pub idle_secs: u64,
    pub in_flight: i64,
    pub ctx: u32,
    /// Capacity semantics of `ctx` on this row: `None` = compiled
    /// window (default reading), `Some("runtime-managed")` = the lane's
    /// engine owns memory admission and `ctx` is the model's trained
    /// ceiling used as a fit bound. Emitted additively so compiled
    /// lanes' JSON stays byte-identical.
    pub capacity: Option<&'static str>,
    /// Slot shape of the spawned child, parsed from its own argv
    /// (`-np`/`--parallel`) - the same source of truth the adaptive
    /// tick reads. `None` when the argv carries no slot flag (router
    /// fronts, fabricated rows); observers (`ps`, the bench reshape
    /// lane) treat it as unknown rather than guessing.
    pub slots: Option<u32>,
    /// Admission ceiling the gates actually enforce for this model
    /// (`slot_cap`: adopted shape > child `-np` > `config.slots` > 4).
    /// Complements `slots`: mid-reshape they intentionally differ
    /// (adopted raised, child not yet respawned), and slot-less
    /// engines (mistral.rs argv has no `-np`) still surface the
    /// configured ceiling here. `None` for the router front, which no
    /// per-model gate caps.
    pub slots_configured: Option<u32>,
    /// Which authority owns the shape on this row - the provenance a
    /// `slots` vs `slots_configured` divergence begs for:
    /// `"adapted"` (D1 adoption recorded - includes the delegated
    /// pin+`adaptive_override` lane), `"pinned"` (manual `slots`
    /// override), `"auto"` (profile-resolved at spawn, recorded in the
    /// child argv), `"engine"` (slot-less engine owns admission).
    /// `None` for the router front. Mirrors `slot_cap` precedence so
    /// the label never disagrees with the number it explains.
    pub slots_source: Option<&'static str>,
    /// Offload label ("full" | "cpu" | "partial" | "auto") - surfaces
    /// silent CPU fallback, ollama's most-common complaint.
    pub gpu: String,
    /// Card the instance was placed on (auto-pick or `devices` config);
    /// `None` for router mode / unknown placement. `ps` renders it as
    /// `full@<card>`.
    pub device: Option<String>,
    /// Census backend id of the placement card (e.g. `CUDA0`) - the key
    /// the per-device VRAM ledger accounts by. `None` for CPU instances
    /// and card-spanning (tensor-split) placements.
    pub device_id: Option<String>,
    /// Profile-compile warnings for this instance (see Instance.warnings).
    pub warnings: Vec<String>,
    /// Effective spec mode of this spawn + draft file name (see
    /// `Instance.spec_mode`). Display label; router rows carry "".
    pub spec_mode: String,
    pub draft: Option<String>,
    pub pid: u32,
    /// Model bytes on disk (0 in router mode - the front child serves
    /// many models and owns no single size).
    pub bytes: i64,
    /// Projector bytes the child's argv actually carries (0 = held back
    /// or none). The accuracy join charges what rides, not what exists
    /// on disk - same rule as the admission gate.
    pub projector_bytes: u64,
    /// Draft weights the child's argv actually carries (0 = spawned
    /// dense). Kept separate from `draft`, which is a display label;
    /// this is the byte charge for the join.
    pub draft_bytes: u64,
    /// Speculation posture the child's argv engages right now
    /// ("n-gram" | "mtp" | "draft" | "dense" | the raw spec type) -
    /// what `auto` resolved to on this box, as spawned. Distinct from
    /// `spec_mode`, which is the configured request. Router rows carry
    /// "dense" (the front child owns no speculation of its own).
    pub spec_effective: String,
    /// Prefix heat (computed under the INSTANCE key so replica rows
    /// carry their own warmth).
    pub heat: u64,
    /// Remaining ollama `keep_alive` pin window (F12); `None` when the
    /// instance follows the default idle policy. `ps` surfaces it as the
    /// countdown behind `expires_at`.
    pub keep_alive_secs: Option<u64>,
    /// Measured host RSS of the child's process group at settle (MiB,
    /// 0 = not settled) - host-ledger visibility alongside the VRAM
    /// numbers.
    pub host_rss_mib: u64,
    /// This resident's host-ledger charge in bytes (mmap lanes: the
    /// reclaimable file-backed share; python lanes: 0 - anonymous
    /// pages are kernel-accounted). What the spawn guard subtracts
    /// from `MemAvailable` for this instance.
    pub host_charge_bytes: u64,
}

/// `/api/ps` join payload for `blazar_effective_config`: what the last
/// post-spawn effective-config verification actually saw for a model.
/// The gateway joins it onto ps rows; absence means this daemon never
/// verified a spawn of that model - unknown, never guessed.
#[derive(Debug, Clone, serde::Serialize)]
pub struct EffectiveCfgSnapshot {
    /// Introspection surface the verification read (`/props`,
    /// `/server_info`, `/v1/models`, or `engine introspection` for
    /// lanes without a certified surface).
    pub surface: String,
    /// Warn-only findings from planned-vs-observed reconciliation;
    /// empty = verified clean.
    pub findings: Vec<String>,
    /// Wall time of the verification (unix secs) so observers can
    /// judge staleness against respawn cycles.
    pub verified_at: i64,
}

/// Throttle/dedup state for the measured-pressure feedback loop.
#[derive(Default)]
struct MeasuredTick {
    /// Last hardware re-probe (probes spawn `--list-devices`; >=60s apart).
    last_probe: Option<Instant>,
    /// card name -> last pressure-teach instant (10-minute dedup).
    warned_cards: std::collections::HashMap<String, Instant>,
}

/// Drain phase of a queued reshape (D3). `Parking` holds new admissions
/// so in-flight can only fall; `Cutover` - tripped once parking exceeds
/// [`SLOTS_DRAIN_BOUND`] - reopens them, and the reshape then waits for a
/// natural quiesce instead of starving waiters under sustained load.
/// A NEW adoption (a larger target) re-arms the parking budget.
#[derive(Debug, Clone, Copy)]
enum ReshapeDrain {
    Parking(std::time::Instant),
    Cutover,
}

/// Outcome of a successful config reload pass (`Supervisor::reload_config_now`).
#[derive(Debug, Clone)]
pub struct ConfigReloadOutcome {
    /// False when the file fingerprint matched the last applied
    /// generation (double-fire debounce - nothing was swapped).
    pub applied: bool,
    /// Bind-time/construction-derived knobs NOT applied; a restart
    /// is needed for these (`Config::cold_only_diff` is the list).
    pub cold_only: Vec<String>,
    /// The `preload` list changed - the caller should run
    /// `preload_listed` in the background to warm new entries.
    pub preload_changed: bool,
    /// The `[[keys]]` set changed. Unlike bind-time knobs, keys are
    /// hot-swappable: the caller must push the new set into the live
    /// `KeysLimiter` so auth reflects the file immediately (the limiter
    /// is gateway-owned; the supervisor only reports the diff).
    pub keys_changed: bool,
}

pub struct Supervisor {
    pub dirs: BlazarDirs,
    /// Total evictions (ladder + capacity) for the metrics gauge.
    pub evictions: std::sync::atomic::AtomicU64,
    /// Wall-clock milliseconds lost to host suspend (or a forward wall
    /// clock step) across daemon lifetime, as seen at heartbeat
    /// boundaries: the wall delta minus the monotonic delta. Monotonic
    /// deadlines ride through a suspend fairly, but without this pair
    /// of counters a frozen-with-host daemon is indistinguishable from
    /// a wedged one - the 2026-11-29 "7.2h wedge" was exactly that
    /// (host S3 sleep mid-request; the typed 502 shipped at wake).
    pub host_suspend_ms_total: std::sync::atomic::AtomicU64,
    /// Number of suspend/step occurrences detected (companion gauge to
    /// `host_suspend_ms_total`).
    pub host_suspend_events_total: std::sync::atomic::AtomicU64,
    /// Total failed slot saves across all instances and the daemon's
    /// lifetime (per-slot failures summed per sweep). Companion to the
    /// per-instance surrender state: the gauge answers "how unhealthy
    /// has banking been", `bank_save_stuck` answers "is it stuck now".
    pub bank_save_failures_total: std::sync::atomic::AtomicU64,
    /// Measured prompt-cache hit rate (gateway poller writes, profile
    /// compiles read - drives the adaptive `--cache-ram` clamp, A16).
    pub cache_hint: std::sync::Arc<CacheHint>,
    /// Speculative-decoding acceptance rate (accepted / drafted tokens,
    /// 0.0..=1.0, EWMA'd by the gateway poller). `None` until a
    /// spec-decoding child has reported counters - drives the
    /// `blazar_spec_accept_rate` gauge (G3).
    pub spec_accept: std::sync::Arc<CacheHint>,
    /// Per-model split of the two hints above (C1): the gateway poller
    /// writes windowed rates keyed by the engine-reported model name;
    /// spawns read their own model's rate first and fall back to the
    /// merged globals (single-model boxes steer identically).
    model_hints: DashMap<String, ModelHints>,
    /// B2 spec governor: models whose speculation the governor parked
    /// ("off"). Consumed as the default spec tier at spawn - per-request
    /// and overlay pins always shadow it. Daemon-lifetime memory, like
    /// `adopted_slots`.
    spec_override: DashMap<String, String>,
    /// D1 ubatch governor: per-model shaped tier (`--ubatch-size`
    /// value). Absent = engine default (tier "auto").
    ubatch_override: DashMap<String, u32>,
    /// B2 spec governor: window streaks per model (park-side or
    /// recover-side depending on the override above).
    spec_gov: DashMap<String, SpecGovState>,
    /// B2 spec governor: parks-per-episode per model (a park that
    /// follows a restore of the same model). Indexes the
    /// [`SPEC_GOV_HOLD_LADDER`] restore hold; cleared by a sustained
    /// healthy watching streak. Daemon-lifetime memory like
    /// `spec_override`.
    spec_re_parks: DashMap<String, u32>,
    ubatch_gov: DashMap<String, UbatchGovState>,
    /// Post-spawn effective-config verification snapshot per model
    /// (surface + findings + time): written at the `effective::probe`
    /// call site on every successful spawn, read by the /api/ps
    /// handler join. Daemon-lifetime memory like `spec_override` -
    /// one entry per distinct model ever served, refreshed on
    /// respawn.
    effective_cfg: DashMap<String, EffectiveCfgSnapshot>,
    /// J2 self-healing: distinct models whose spawn ULTIMATELY failed
    /// since the last successful spawn. Cleared on every success; drives
    /// the crash-loop engine rollback (probe-gated, see
    /// `note_engine_failure`).
    engine_failures: std::sync::Mutex<std::collections::HashSet<String>>,
    /// Capability-lane pins (capability lanes): model name -> engine tag
    /// of the lane that rescued it after the mainstream lane rejected
    /// the model's architecture. Daemon-lifetime memory only - never
    /// written into the user's config behind their back (an explicit
    /// `model_overrides.<model>.engine` pin always wins over this map).
    capability_pins: std::sync::Mutex<std::collections::HashMap<String, String>>,
    /// Architectures currently being installed from the curated registry.
    /// Shared with detached build tasks so concurrent model requests cannot
    /// queue duplicate compiles for the same architecture.
    auto_installing_arches: Arc<DashMap<String, ()>>,
    /// Failed auto-builds are cooled down per architecture to prevent every
    /// subsequent request from launching the same known-broken compile.
    auto_install_failures: Arc<DashMap<String, Instant>>,
    /// Only one registry-triggered source build runs at a time. Each build
    /// is also capped to four compiler jobs by `EngineManager`.
    auto_install_semaphore: Arc<tokio::sync::Semaphore>,
    pub config: ConfigHandle,
    /// (`mtime_ms`, size) of the config file at the last APPLIED reload.
    /// Shared by the watcher and the manual endpoint so a file saved
    /// once never swaps twice; parse failures leave it untouched so a
    /// retry after fixing the file still applies.
    config_fingerprint: std::sync::Mutex<Option<(u64, u64)>>,

    pub bus: EventBus,
    pub hardware: Hardware,
    pub engine: Arc<dyn Engine>,
    /// Shared cross-engine KV daemon lane (`[kv.lmcache]`): lazy child
    /// ensured before any LMcache-flagged engine spawn, idle-reaped
    /// when the last consumer instance leaves, torn down on daemon
    /// shutdown. Engine infrastructure like the children map - owned
    /// here, not by the gateway.
    pub(crate) lmcache: std::sync::Arc<crate::lmcache::LmcacheRuntime>,
    instances: DashMap<String, Arc<Instance>>,
    /// Automatic fleet membership: workers announced via
    /// `blazar rpc worker --join` (gateway `/api/fleet/*` routes write
    /// here). Spawn planning merges their endpoints into `--rpc`.
    pub(crate) fleet: crate::fleet::FleetRegistry,
    /// F1: names with an evict currently in flight. A spawn that wins the
    /// race against a slow terminate must NOT insert under the name being
    /// torn down - the evict's cleanup would delete the fresh instance
    /// (untracked child, `SIGKILL`ed mid-request by `kill_on_drop`) and shred
    /// its pidfile/apikey. Spins retry after the evict completes.
    /// In-flight evictions (F1). tokio Mutex: the RAII mark lives
    /// across the whole async evict (bank save + terminate grace can
    /// run ~12s worst-case) - a std Mutex held across those awaits
    /// pins every worker that touches the set (spawn deferral check,
    /// idle ladder) and panics cascade on poisoning.
    evicting: tokio::sync::Mutex<std::collections::HashSet<String>>,
    /// In-flight spawns: waiters subscribe to the Notify for completion.
    loading: DashMap<String, Arc<Notify>>,
    /// Completed load results for waiters. The error rides behind an
    /// Arc so its VARIANT survives the cache hop: stringifying here
    /// would make every waiter's clone come back `Internal` (500) even
    /// when the loader refused admission with a typed 400-class teach.
    load_results: DashMap<String, Result<EngineRef, Arc<SupervisionError>>>,
    /// Crash-restart timestamps per model (circuit breaker). Recorded
    /// ONLY for spawns that consume an unclean-death mark - a user
    /// stop->run churn is a cold start, not a crash restart.
    restarts: DashMap<String, Vec<Instant>>,
    /// Models whose child died UNCLEANLY (non-zero exit) and whose next
    /// successful spawn therefore counts as a crash restart. Set by
    /// `reap_dead_children`, consumed by the spawn success path,
    /// cleared by a clean evict (user stop / idle / capacity).
    unclean_dead: DashMap<String, ()>,
    /// Lanes under crash triage: a child transport failed while the
    /// instance still read `Ready`. The first caller settles the lane;
    /// every other caller of the key waits on the same mark instead of
    /// being handed the endpoint under suspicion.
    triage: DashMap<String, Arc<LaneTriage>>,
    /// Requests mid-`ensure_routed` (entry-incremented, Drop-decremented
    /// guard). The detached bank-restore defers while this is > 0: the
    /// triggering request is otherwise invisible to an in-flight poll
    /// (`begin_request` counts prenatally until the instance exists).
    /// One-shot ctx override for the NEXT spawn of a model (per-request
    /// `options.num_ctx` - complaint #13). Consumed on use.
    pending_ctx: DashMap<String, u32>,
    /// One-shot spec-mode override for the NEXT spawn of a model
    /// (per-request `options.spec` / `X-Blazar-Spec`, e.g. the REPL's
    /// `--no-draft`). Consumed on use; re-queued by every carrying
    /// request, so a REPL session keeps its shape across evictions.
    pending_spec: DashMap<String, String>,
    /// Prefix heat per model: (hits, last-hit instant); decayed on read.
    heat: std::sync::Mutex<std::collections::HashMap<String, (u64, Instant)>>,
    /// Prompt-prefix -> replica-key affinity (B1): hashes of
    /// (system + first user turn) pin a conversation to one warm-cache
    /// replica. Bounded, best-effort - a miss just re-routes.
    prefix_affinity: DashMap<u64, String>,
    /// Per-replica ring of recently served `sys` prefix classes (F8).
    sys_rings: DashMap<String, std::collections::VecDeque<u64>>,
    /// Model->model transition counts (LC1 predictive pre-loading):
    /// increments when a successful request for B follows one for A.
    transitions: DashMap<(String, String), u64>,
    /// Most recently served model (LC1 transition edge source).
    last_requested: std::sync::Mutex<Option<String>>,
    /// Models whose speculative preload failed recently (LC1 backoff).
    preload_failures: DashMap<String, Instant>,
    /// Models live from a predictive preload that have not served yet
    /// (LC1 negative feedback). Cleared on the first serve - the
    /// prediction came true. An eviction with the entry still set
    /// falsified the prediction and decays the transitions that
    /// spawned it (`decay_transitions_to`), so a stale pattern stops
    /// resurrecting an unwanted resident every reaper tick. Keyed by
    /// model name, bounded by the store's model count - no cap needed.
    preload_awaiting_use: DashMap<String, ()>,
    /// Weights files being re-paged into the OS cache right now (F1
    /// single-flight: one warm per path, later requests are no-ops).
    /// `Arc` so the detached warm task can retire its own guard.
    ram_warming: Arc<DashMap<String, ()>>,
    /// Consecutive reaper ticks with concurrent in-flight load on a
    /// single-slot model (LC4 adaptive slots).
    busy_streak: DashMap<String, u32>,
    /// Models whose queued reshape is in its drain phase right now.
    /// The admission gate parks new requests while the model holds the
    /// [`ReshapeDrain::Parking`] mark, so in-flight can only fall - a
    /// sustained-load stream set reaches zero in one max-stream duration
    /// instead of never. [`ReshapeDrain::Cutover`] is the D3 starvation
    /// bound: after [`SLOTS_DRAIN_BOUND`] of parking the gate reopens
    /// and the reshape waits for the next natural quiesce.
    reshape_draining: DashMap<String, ReshapeDrain>,
    /// D2 pinned teach: consecutive saturated ticks on a model excluded
    /// from adaptation ONLY by a manual `slots` pin (the pin is policy -
    /// the teach makes the silent queueing floor visible instead of
    /// adapting around it).
    pinned_streak: DashMap<String, u32>,
    /// D2 teach episode dedup: last [`BlazarEvent::SlotsPinnedPressure`]
    /// emit per model (see [`SLOTS_PINNED_TEACH_DEDUP`]).
    pinned_warned_at: DashMap<String, std::time::Instant>,
    /// D5 teach episode dedup: last [`BlazarEvent::SlotsDecodeBound`]
    /// emit per model (see [`DECODE_BOUND_TEACH_DEDUP`]).
    decode_bound_warned_at: DashMap<String, std::time::Instant>,
    /// Consecutive fully-quiet ticks per instance key (no admission
    /// pressure, zero in-flight) feeding the adoption decay rule.
    idle_streak: DashMap<String, u32>,
    /// In-memory slots bumps adopted by LC4 (restart resets; `tune
    /// --slots` is the permanent path).
    adopted_slots: DashMap<String, u32>,
    /// The slot shape the last burst earned per model, with the moment
    /// it was adopted: a spawn inside the quiet-decay window starts
    /// there instead of re-earning it stream by stream.
    burst_shape: DashMap<String, (u32, std::time::Instant)>,
    /// Per-model moment of the last "growth refused for want of VRAM"
    /// teach, so a full card explains itself once per window.
    growth_bound_warned_at: DashMap<String, std::time::Instant>,
    /// Per-model moment of the last "reshape deferred - the respawn
    /// would refuse the post-evict free share" teach. The queue stays
    /// armed and retries silently each tick; the explain is once per
    /// window.
    reshape_deferred_warned_at: DashMap<String, std::time::Instant>,
    /// LC4 respawn queue: model -> instance key adopted this pass. The
    /// reaper drain respawns each entry once its streams drain
    /// (in-flight = 0), so a slot-heavy reshape never kills live
    /// streams; under 24/7 saturation it defers to the natural
    /// idle-evict respawn instead.
    reshape_queue: DashMap<String, String>,
    /// Wakes the reaper between ticks when the last live stream of a
    /// model with a queued reshape ends, so the drain runs at quiesce
    /// instead of waiting for the next tick.
    reshape_nudge: Notify,
    /// Admission-pressure events per model since the last reaper tick:
    /// every gateway request that hit `AllSlotsBusy` and queued (the
    /// demand signal for adaptive slots - engine `in_flight` can never
    /// exceed the slot count because admission caps it, so queue-wait
    /// is the only reachable saturation indicator; live-proven
    /// 2026-09-12 when a 6-stream load left `in_flight` pinned at slots).
    slot_pressure: DashMap<String, u32>,
    /// When [`Self::note_slot_pressure`] last fired per model, paired
    /// with the max gauge level latched since the last consumption: the
    /// demand latch keeps an admission-capped child reading as saturated
    /// across the gauge's sub-second dips, and the latched max sizes the
    /// adoption step to the PEAK demand of the streak window instead of
    /// whatever level the 10s tick happened to sample (see the
    /// saturation predicate in [`Self::adaptive_slots_tick`]).
    slot_pressure_seen: DashMap<String, (std::time::Instant, u32)>,
    /// D1 burst fast-path cooldown: when the fast path last adopted per
    /// model. Presence inside [`SLOTS_FAST_COOLDOWN`] demotes the model
    /// back to the standard [`SLOTS_STREAK_TICKS`] streak - a fresh burst
    /// right after an adoption usually means the reshape has not landed
    /// yet, not that the new shape is already insufficient. Cleared when
    /// the adoption decays away (full quiet reset).
    fast_adopted_at: DashMap<String, std::time::Instant>,
    /// In-flight requests admitted while the instance did not exist yet
    /// (the cold-spawn window). `begin_request` counts here when the
    /// map lookup misses; the spawn registration folds the total onto
    /// the live instance so ps()/drain logic see one counter from then
    /// on. Without it the admission gate under-counts exactly during
    /// spawn - every early request's begin was a silent no-op and the
    /// next arrivals over-admitted onto the busy child (live-repro'd by
    /// `e2e__tool_wins_admission_over_earlier_queued_interactive`,
    /// 2026-09-29). Base-model keyed (replica suffixes canonicalized).
    prenatal_load: DashMap<String, i64>,
    /// Deterministic isolation holders (F4): base-model keys whose
    /// exclusive temp-0+seeded request is mid-flight. Every other
    /// admission for that model parks until the holder's guard drops.
    exclusive_holders: DashMap<String, ()>,
    /// Per-device VRAM reservation ledger: census card id -> bytes held
    /// by spawns between placement and instance insert (the settle-lag
    /// window). A std Mutex is correct here - taken only for short map
    /// edits on the spawn path, never held across an await. RAII
    /// [`DeviceReservation`] releases; admission reads it through
    /// `device_load_bytes`.
    device_reservations: std::sync::Arc<std::sync::Mutex<std::collections::HashMap<String, u64>>>,
    /// Host-RAM reservation pool (a single sum - host memory has no
    /// cards): bytes held by in-flight spawns between the guard and
    /// their insert (mmap lanes) or settle (python lanes) handoff.
    /// RAII [`HostReservation`] releases; the guard reads the sum
    /// through `host_committed_bytes`.
    host_reservations: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// Host pressure state machine (0 normal / 1 degraded / 2
    /// pressure), driven by the reaper tick against live `MemAvailable`
    /// with hysteresis - see `host_pressure_tick`. Admissions pause in
    /// the armed states (see the spawn guard).
    host_pressure: std::sync::atomic::AtomicU8,
    /// Decode slots adaptive bursts hold beyond their requests' own
    /// seats, per base model (replica suffixes canonicalized). A
    /// request counts as ONE in-flight unit however many rounds its
    /// recovery runs, so a sampling burst is invisible to
    /// `slot_headroom` - and to every other request sizing a burst
    /// against the same free slots. [`Self::claim_burst_slots`] grants
    /// a claim atomically and the RAII [`BurstClaim`] releases it;
    /// `slot_headroom` subtracts the live claims so every reader sees
    /// one capacity. Nothing else is touched: neither `in_flight`
    /// (the reaper's saturation predicate reads it) nor the admission
    /// gauge, which would read a burst as queued demand.
    burst_claims: std::sync::Arc<DashMap<String, u32>>,
    /// Harness pin of the host pressure label, `test-util` builds
    /// only: integration tests need an admission verdict that does not
    /// follow the build box's free RAM. `u8::MAX` means no pin.
    #[cfg(feature = "test-util")]
    host_pressure_pin: std::sync::atomic::AtomicU8,
    /// Test injection point for the host probes (cfg(test) only): the
    /// live box's real `MemAvailable` is not steerable from a unit test.
    #[cfg(test)]
    test_mem_available_mib: Option<u64>,
    /// Session pins (R3): sessions that recently carried
    /// `x-blazar-session` per model. The idle ladder and capacity
    /// pressure consult this before evicting; force stop releases.
    pub sessions: crate::sessionreg::SessionRegistry,
    /// Measured-pressure feedback loop: throttle state for the reaper
    /// tick's hardware re-probe + per-card teach dedup (warn once per
    /// card per 10 minutes, probe at most once per minute).
    measured: std::sync::Mutex<MeasuredTick>,
    /// Live-census TTL cache: back-to-back spawns (cold-start burst,
    /// preload, pressure tick within seconds) each paid the ~0.2-0.26 s
    /// `--list-devices` subprocess - measured on the cold path (2026-09-11
    /// forensics). Cached for [`CENSUS_TTL`]; invalidated on spawn
    /// failure so the pre-spawn guard never trusts a census that
    /// predates a failed boot.
    census_cache: std::sync::Mutex<Option<(Instant, Hardware)>>,
    /// Autotune advise cadence: when the last `autotune = "advise"` scan
    /// ran (the reaper tick re-scans at most once per
    /// [`AUTOTUNE_ADVISE_INTERVAL`]). `None` = never.
    autotune_advise_at: std::sync::Mutex<Option<Instant>>,
    /// Autotune schedule cadence: when the last `autotune = "scheduled"`
    /// race pass started (`None` = never). Races run real engine
    /// children for minutes, so the reaper consults this before
    /// detaching a pass - and the pass itself re-checks freshness per
    /// model so a long pass never re-races what a concurrent manual
    /// `tune --race` just measured.
    autotune_schedule_at: std::sync::Mutex<Option<Instant>>,
    /// Single-flight guard for the scheduled race pass: the reaper tick
    /// is periodic but one pass can outlive several ticks (multi-model,
    /// multi-arm). Held from pass start to pass end, including panics
    /// (Drop releases).
    autotune_race_busy: AtomicBool,
    // Test knobs (prod defaults from config).
    /// User-set health-gate budget (`model_load_timeout_secs`), `None` =
    /// unset. Resolved PER KIND at the health gate - see
    /// [`Supervisor::resolved_load_timeout`].
    pub load_timeout_secs: Option<u64>,
    pub shutdown_grace: Duration,
    pub reaper_interval: Duration,
    pub circuit_window: Duration,
    pub max_restarts: usize,
}

#[derive(Debug, Clone)]
pub struct EngineRef {
    pub name: String,
    /// Instance-map key for this lane (`model`, replica `model#N`, or
    /// projector lane `model@vision`) - the exact address a crash-window
    /// respawn must re-`ensure` (`model` alone can resolve to a sibling
    /// replica or a different routed engine under auto-routing).
    pub key: String,
    /// Per-child serving kind (see `Instance::kind`) - the gateway's
    /// authoritative answer to "which engine owns this child" under
    /// routing.
    pub kind: blazar_core::engine_kind::EngineKind,
    pub endpoint: Endpoint,
    /// Per-child bearer secret, stamped on every gateway call to this
    /// child (`proxy::child_auth` is the single choke point). Never
    /// serialized into `ps`/API output.
    pub auth: Option<String>,
    /// Path of the model row this child serves. `mlx_lm` reports the FULL
    /// path as its served model id (no `--served-model-name` flag exists -
    /// probe-verified), so the gateway's body stamp for the mlx lane
    /// reads it from here.
    pub model_path: String,
}

/// Minted child-auth bundle from [`Supervisor::mint_child_auth`].
struct ChildAuth {
    /// argv fragment appended to the spawn command.
    argv: Vec<String>,
    /// The secret itself (Instance/EngineRef cargo).
    secret: String,
    /// Keyfile removed at teardown (None when argv carries the secret).
    keyfile: Option<std::path::PathBuf>,
}

impl Supervisor {
    /// Current config generation (snapshot-once: callers hold the
    /// returned `Arc` for the whole operation, so a concurrent hot
    /// reload can never tear a read).
    pub fn cfg(&self) -> std::sync::Arc<Config> {
        self.config.cfg()
    }

    /// Test/builder escape hatch: mutate the live config in place
    /// (wraps the handle's swap - readers see the mutation atomically).
    pub fn mut_config(&self, f: impl FnOnce(&mut Config)) {
        let mut next = (*self.cfg()).clone();
        f(&mut next);
        let _ = self.config.swap(next); // swapped-out generation intentionally dropped
    }

    /// Load, validate, and hot-swap the config file. Shared by the
    /// watcher task and the manual reload endpoint. A file that fails
    /// parse/validation NEVER touches the running generation: the old
    /// config keeps serving and the failure is reported (and evented)
    /// for the operator to fix.
    pub fn reload_config_now(&self) -> Result<ConfigReloadOutcome, String> {
        use std::time::UNIX_EPOCH;
        let path = self.dirs.config_file();
        let (mtime_ms, size) = match std::fs::metadata(&path) {
            Ok(meta) => {
                let mtime = meta
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX));
                (mtime, meta.len())
            }
            Err(e) => {
                let reason = format!("config file {}: {e}", path.display());
                let _ = self
                    .bus
                    .publish(crate::events::BlazarEvent::ConfigReloadFailed {
                        reason: reason.clone(),
                    });
                return Err(reason);
            }
        };
        let mut fingerprint = self
            .config_fingerprint
            .lock()
            .expect("config fingerprint lock");
        if *fingerprint == Some((mtime_ms, size)) {
            return Ok(ConfigReloadOutcome {
                applied: false,
                cold_only: Vec::new(),
                preload_changed: false,
                keys_changed: false,
            });
        }
        let next = match Config::load(&self.dirs) {
            Ok(cfg) => cfg,
            Err(e) => {
                let reason = format!("reload rejected - keeping the running config: {e}");
                let _ = self
                    .bus
                    .publish(crate::events::BlazarEvent::ConfigReloadFailed {
                        reason: reason.clone(),
                    });
                return Err(reason);
            }
        };
        let old = self.cfg();
        let cold_only = Config::cold_only_diff(&old, &next);
        let preload_changed = old.preload != next.preload;
        let keys_changed = old.keys != next.keys;
        let _ = self.config.swap(next); // swapped-out generation intentionally dropped
        *fingerprint = Some((mtime_ms, size));
        drop(fingerprint);
        let _ = self
            .bus
            .publish(crate::events::BlazarEvent::ConfigReloaded {
                cold_only: cold_only.clone(),
            });
        Ok(ConfigReloadOutcome {
            applied: true,
            cold_only,
            preload_changed,
            keys_changed,
        })
    }

    /// Current (`mtime_ms`, size) stamp of the config file, or `None`
    /// when it does not exist. The hot-reload watcher polls this to
    /// attempt one reload per file change - a missing file is never
    /// reloaded because `Config::load` would rewrite it with defaults.
    #[must_use]
    pub fn config_file_stamp(&self) -> Option<(u64, u64)> {
        use std::time::UNIX_EPOCH;
        let meta = std::fs::metadata(self.dirs.config_file()).ok()?;
        let mtime = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX));
        Some((mtime, meta.len()))
    }

    /// Health-gate budget for a spawning child when the user leaves
    /// `model_load_timeout_secs` unset. Fits precompiled loaders
    /// (llamacpp/mistralrs) on a warm page cache.
    const DEFAULT_MODEL_LOAD_TIMEOUT_SECS: u64 = 180;

    /// Unset-budget override for the sglang lane: a first-ever spawn JITs
    /// every triton kernel into a cold scoped cache, which legitimately
    /// runs past the generic 180 s (measured cold >180 s vs warm ~60-90 s
    /// on the same box). Killing at 180 s discarded real progress each
    /// attempt, so the lane could never bootstrap.
    const SGLANG_MODEL_LOAD_TIMEOUT_SECS: u64 = 600;

    /// Effective health-gate budget for a lane: the user's explicit
    /// `model_load_timeout_secs` always wins; otherwise the per-kind
    /// default above.
    fn resolved_load_timeout(
        user: Option<u64>,
        kind: blazar_core::engine_kind::EngineKind,
    ) -> Duration {
        let fallback = match kind {
            blazar_core::engine_kind::EngineKind::Sglang => Self::SGLANG_MODEL_LOAD_TIMEOUT_SECS,
            _ => Self::DEFAULT_MODEL_LOAD_TIMEOUT_SECS,
        };
        Duration::from_secs(user.unwrap_or(fallback))
    }

    #[allow(clippy::duration_suboptimal_units)] // plain second counts
    pub fn new(
        dirs: BlazarDirs,
        config: Config,
        bus: EventBus,
        hardware: Hardware,
        engine: Arc<dyn Engine>,
    ) -> Self {
        // Reap child sockets orphaned by an unclean previous exit
        // BEFORE any spawn reuses their deterministic per-name paths.
        crate::uds::sweep_stale(&dirs.run_dir());
        Self {
            evictions: std::sync::atomic::AtomicU64::new(0),
            host_suspend_ms_total: std::sync::atomic::AtomicU64::new(0),
            host_suspend_events_total: std::sync::atomic::AtomicU64::new(0),
            bank_save_failures_total: std::sync::atomic::AtomicU64::new(0),
            cache_hint: std::sync::Arc::new(CacheHint::default()),
            spec_accept: std::sync::Arc::new(CacheHint::default()),
            model_hints: DashMap::new(),
            spec_override: DashMap::new(),
            ubatch_override: DashMap::new(),
            spec_re_parks: DashMap::new(),
            spec_gov: DashMap::new(),
            ubatch_gov: DashMap::new(),
            effective_cfg: DashMap::new(),
            engine_failures: std::sync::Mutex::new(std::collections::HashSet::new()),
            capability_pins: std::sync::Mutex::new(std::collections::HashMap::new()),
            auto_installing_arches: Arc::new(DashMap::new()),
            auto_install_failures: Arc::new(DashMap::new()),
            auto_install_semaphore: Arc::new(tokio::sync::Semaphore::new(1)),
            measured: std::sync::Mutex::new(MeasuredTick::default()),
            census_cache: std::sync::Mutex::new(None),
            autotune_advise_at: std::sync::Mutex::new(None),
            autotune_schedule_at: std::sync::Mutex::new(None),
            autotune_race_busy: AtomicBool::new(false),
            load_timeout_secs: config.model_load_timeout_secs,
            shutdown_grace: Duration::from_secs(10),
            reaper_interval: Duration::from_secs(10),
            circuit_window: Duration::from_secs(60),
            max_restarts: 3,
            dirs,
            config: ConfigHandle::new(config),
            config_fingerprint: std::sync::Mutex::new(None),
            bus,
            hardware,
            engine,
            lmcache: std::sync::Arc::new(crate::lmcache::LmcacheRuntime::new()),
            instances: DashMap::new(),
            evicting: tokio::sync::Mutex::new(std::collections::HashSet::new()),
            fleet: crate::fleet::FleetRegistry::default(),
            loading: DashMap::new(),
            load_results: DashMap::new(),
            restarts: DashMap::new(),
            unclean_dead: DashMap::new(),
            triage: DashMap::new(),
            pending_ctx: DashMap::new(),
            pending_spec: DashMap::new(),
            heat: std::sync::Mutex::new(std::collections::HashMap::new()),
            prefix_affinity: DashMap::new(),
            sys_rings: DashMap::new(),
            transitions: DashMap::new(),
            last_requested: std::sync::Mutex::new(None),
            preload_failures: DashMap::new(),
            preload_awaiting_use: DashMap::new(),
            ram_warming: Arc::new(DashMap::new()),
            busy_streak: DashMap::new(),
            reshape_draining: DashMap::new(),
            pinned_streak: DashMap::new(),
            pinned_warned_at: DashMap::new(),
            decode_bound_warned_at: DashMap::new(),
            idle_streak: DashMap::new(),
            adopted_slots: DashMap::new(),
            burst_shape: DashMap::new(),
            growth_bound_warned_at: DashMap::new(),
            reshape_deferred_warned_at: DashMap::new(),
            reshape_queue: DashMap::new(),
            reshape_nudge: Notify::new(),
            slot_pressure: DashMap::new(),
            slot_pressure_seen: DashMap::new(),
            fast_adopted_at: DashMap::new(),
            exclusive_holders: DashMap::new(),
            prenatal_load: DashMap::new(),
            device_reservations: std::sync::Arc::new(std::sync::Mutex::new(
                std::collections::HashMap::new(),
            )),
            host_reservations: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
            host_pressure: std::sync::atomic::AtomicU8::new(0),
            burst_claims: std::sync::Arc::new(DashMap::new()),
            #[cfg(feature = "test-util")]
            host_pressure_pin: std::sync::atomic::AtomicU8::new(u8::MAX),
            #[cfg(test)]
            test_mem_available_mib: None,
            sessions: crate::sessionreg::SessionRegistry::new(),
        }
    }

    /// Hard instance-count cap: explicit `max_loaded_models` wins as a
    /// pure count; CPU-only boxes pin 1 (page cache is shared, but the
    /// evictor's heat model does not reason about it). `None` on GPU
    /// boxes in auto mode - the bytes admission below governs there.
    #[must_use]
    pub fn instance_cap(&self) -> Option<usize> {
        if self.cfg().max_loaded_models > 0 {
            return Some(self.cfg().max_loaded_models as usize);
        }
        if !self.hardware.has_gpu() {
            return Some(1);
        }
        None
    }

    /// Bytes admission active exactly when the count cap is not: GPU box,
    /// auto mode. Heterogeneous-friendly: what matters is the SUM of
    /// resident weights vs the VRAM budget, not VRAM divided by the
    /// largest model (a 0.5B + 9B pair co-resides where the old
    /// floor-division formula said capacity 1).
    #[must_use]
    pub fn bytes_admission_active(&self) -> bool {
        self.cfg().max_loaded_models == 0 && self.hardware.has_gpu()
    }

    /// Sum of resident instance footprints for the bytes admission:
    /// the MEASURED settle delta once known (weights, context, compute
    /// and KV working set), floored at the weights sum while the settle
    /// probe has not run yet. CPU-placed children never count (their
    /// pages live in system RAM, guarded by the J3 `MemAvailable`
    /// floor); each replica mmaps its own copy, so GPU-resident VRAM
    /// sums.
    #[must_use]
    pub fn resident_bytes(&self) -> u64 {
        use std::sync::atomic::Ordering;
        self.instances
            .iter()
            .filter(|e| e.value().gpu != "cpu")
            .map(|e| {
                let measured =
                    blazar_core::Hardware::bytes(e.value().settled_mib.load(Ordering::Relaxed));
                let weights = u64::try_from(e.value().model.bytes.max(0)).unwrap_or(u64::MAX);
                measured.max(weights)
            })
            .sum()
    }

    /// Total-VRAM planning budget for the bytes admission. Planning, not
    /// guarding: the fresh free-VRAM probe (spawn guard J3 / preload
    /// preflight) still owns refuse-vs-warn at spawn time.
    #[must_use]
    pub fn vram_budget_bytes(&self) -> u64 {
        blazar_core::Hardware::bytes(self.hardware.total_vram_mib())
    }

    /// Resident + reserved bytes against ONE card (census id keyed) -
    /// the per-device admission arithmetic. Instances with unknown
    /// placement never count here; the aggregate belt catches them.
    fn device_load_bytes(&self, device: &str) -> u64 {
        use std::sync::atomic::Ordering;
        let resident: u64 = self
            .instances
            .iter()
            .filter(|e| e.value().gpu != "cpu" && e.value().device_id.as_deref() == Some(device))
            .map(|e| {
                let measured =
                    blazar_core::Hardware::bytes(e.value().settled_mib.load(Ordering::Relaxed));
                let weights = u64::try_from(e.value().model.bytes.max(0)).unwrap_or(u64::MAX);
                measured.max(weights)
            })
            .sum();
        let reserved = self
            .device_reservations
            .lock()
            .expect("reservation ledger lock")
            .get(device)
            .copied()
            .unwrap_or(0);
        resident.saturating_add(reserved)
    }

    /// Census capacity of one card; `None` when the id is unknown to the
    /// boot snapshot (probed placements can appear transiently).
    fn device_budget_bytes(&self, device: &str) -> Option<u64> {
        self.hardware
            .gpus
            .iter()
            .find(|g| g.name == device)
            .map(|g| blazar_core::Hardware::bytes(g.total_mib))
    }

    /// Post-reservation admission invariant for the picked card: the
    /// device load already carries this spawn's reservation, so the
    /// incoming floor must NOT be added again - that double-count
    /// evicted coexisting residents a placement actually fits (seen
    /// live: a 6.6 GiB floor evicting a 0.7 GiB neighbor on a
    /// 7.6 GiB card that held both). Unknown device budget = fail-open;
    /// the spawn-time free-VRAM guard owns the honest refuse.
    fn reservation_fits_device(&self, device: &str) -> bool {
        match self.device_budget_bytes(device) {
            Some(budget) => self.device_load_bytes(device) <= budget,
            None => true,
        }
    }

    /// GPU-resident bytes with no known card (tensor splits, multi-card
    /// manual pins, placements from before the id was recorded) - the
    /// population the aggregate budget belt still guards.
    fn unplaced_gpu_bytes(&self) -> u64 {
        use std::sync::atomic::Ordering;
        self.instances
            .iter()
            .filter(|e| e.value().gpu != "cpu" && e.value().device_id.is_none())
            .map(|e| {
                let measured =
                    blazar_core::Hardware::bytes(e.value().settled_mib.load(Ordering::Relaxed));
                let weights = u64::try_from(e.value().model.bytes.max(0)).unwrap_or(u64::MAX);
                measured.max(weights)
            })
            .sum()
    }

    /// Hold `bytes` against a card for the pick->insert window. The
    /// returned guard releases on drop; insert converts the reservation
    /// into a counted resident.
    fn reserve_device(&self, device: &str, bytes: u64) -> DeviceReservation {
        let mut map = self
            .device_reservations
            .lock()
            .expect("reservation ledger lock");
        let entry = map.entry(device.to_string()).or_insert(0);
        *entry = entry.saturating_add(bytes);
        drop(map);
        DeviceReservation {
            device: device.to_string(),
            bytes,
            map: std::sync::Arc::clone(&self.device_reservations),
        }
    }

    /// Hold `bytes` against the host pool for the guard->insert (mmap
    /// lanes) or guard->settle (python lanes) window. The returned
    /// guard releases on drop; the handoff converts the reservation
    /// into the resident charge.
    fn reserve_host(&self, bytes: u64) -> HostReservation {
        self.host_reservations
            .fetch_add(bytes, std::sync::atomic::Ordering::SeqCst);
        HostReservation {
            bytes,
            pool: std::sync::Arc::clone(&self.host_reservations),
        }
    }

    /// Bytes held by in-flight spawns against host RAM right now.
    #[must_use]
    pub fn host_reserved_bytes(&self) -> u64 {
        self.host_reservations
            .load(std::sync::atomic::Ordering::SeqCst)
    }

    /// The host-RAM reclaimable charge of one resident: what the spawn
    /// guard subtracts from `MemAvailable` for this instance. Mmap lanes
    /// charge their file-backed share (settled: `min(measured RSS,
    /// weights)` - RSS beyond the file is anonymous and the kernel
    /// already excludes it; unsettled: the half-weights streaming
    /// estimate the floor itself uses). Python lanes charge zero -
    /// their resident pages are anonymous and kernel-accounted (a
    /// blanket RSS/PSS subtraction would double-count and over-refuse).
    #[must_use]
    pub fn instance_host_charge_bytes(inst: &Instance) -> u64 {
        match blazar_core::profile::host_mem_lane(inst.kind) {
            blazar_core::profile::HostMemLane::MmapStreaming => {
                let weights = u64::try_from(inst.model.bytes.max(0)).unwrap_or(u64::MAX);
                let rss = blazar_core::Hardware::bytes(
                    inst.host_rss_mib.load(std::sync::atomic::Ordering::Relaxed),
                );
                if rss > 0 {
                    rss.min(weights)
                } else {
                    weights / 2
                }
            }
            blazar_core::profile::HostMemLane::PythonRuntime => 0,
        }
    }

    /// Total host-RAM commitment the guard enforces against: every
    /// resident's reclaimable charge plus the in-flight reservation
    /// pool. Zero residents and zero in-flight spawns = 0 = the guard
    /// behaves exactly as before the ledger existed.
    #[must_use]
    pub fn host_committed_bytes(&self) -> u64 {
        let resident: u64 = self
            .instances
            .iter()
            .map(|e| Self::instance_host_charge_bytes(e.value()))
            .sum();
        resident.saturating_add(self.host_reserved_bytes())
    }

    /// Current host pressure label for observers (ps / capacity /
    /// gateway cards). A harness pin (`test-util` builds) stands in
    /// for the live state.
    #[must_use]
    pub fn host_pressure_label(&self) -> &'static str {
        #[cfg(feature = "test-util")]
        if let Some(level) = self.pinned_host_pressure() {
            return Self::host_pressure_name(level);
        }
        Self::host_pressure_name(self.host_pressure.load(std::sync::atomic::Ordering::SeqCst))
    }

    const fn host_pressure_name(level: u8) -> &'static str {
        match level {
            0 => "normal",
            1 => "degraded",
            _ => "pressure",
        }
    }

    /// Hold the host pressure label at `level` (0 normal / 1 degraded
    /// / 2 pressure), or follow the live state again on `None`.
    #[cfg(feature = "test-util")]
    pub fn pin_host_pressure(&self, level: Option<u8>) {
        self.host_pressure_pin.store(
            level.unwrap_or(u8::MAX),
            std::sync::atomic::Ordering::SeqCst,
        );
    }

    #[cfg(feature = "test-util")]
    fn pinned_host_pressure(&self) -> Option<u8> {
        match self
            .host_pressure_pin
            .load(std::sync::atomic::Ordering::SeqCst)
        {
            u8::MAX => None,
            level => Some(level),
        }
    }

    /// Live `MemAvailable` through the test-injection shim: unit tests
    /// steer the box's RAM reality, everything else probes the host.
    /// `self` is read only under test - one call shape across builds.
    #[cfg_attr(not(test), allow(clippy::unused_self))]
    fn live_mem_available_mib(&self) -> Option<u64> {
        #[cfg(test)]
        if let Some(v) = self.test_mem_available_mib {
            return Some(v);
        }
        crate::probe::mem_available_mib()
    }

    /// The refusal text for a host-floor failure - one fn so the
    /// message the user sees and the message the tests pin can never
    /// drift apart. Names every number the decision used, ledger
    /// committed included. Keeps the `MemAvailable` token external
    /// validators match on.
    fn host_refusal_teaching(
        name: &str,
        model_mib: u64,
        avail_mib: u64,
        committed_mib: u64,
        need_mib: u64,
        offload_mib: u64,
    ) -> String {
        format!(
            "insufficient memory to load {name:?}: MemAvailable {avail_mib} MiB - {committed_mib} \
             MiB held by resident/in-flight loads = {effective} MiB effective, below the {need_mib} \
             MiB floor (model {model_mib} MiB + {offload_mib} MiB host offload). The planner \
             already trims a pinned offload to what live RAM can carry - reaching this refusal \
             means even that relief left no headroom. Stop co-resident engines (blazar ps / \
             ollama stop) or free RAM; disable this guard with spawn_mem_guard = false. This \
             per-spawn host check precedes VRAM admission, so a starved box can refuse here \
             before any pair-fit verdict (multi-role spawns: freeing RAM reaches the numbers)",
            effective = avail_mib.saturating_sub(committed_mib),
        )
    }

    /// J3 refusal text for a paged-experts spawn: the pinned store is
    /// the memory that actually has to exist (upstream page-locks ALL
    /// routed experts in host RAM), so the floor is named for it. K
    /// does not shrink this number - only the quant, the rollback, or
    /// freed RAM do - and the text says so instead of pointing at the
    /// resident-K knob.
    fn paged_host_refusal_teaching(
        name: &str,
        model_mib: u64,
        avail_mib: u64,
        committed_mib: u64,
        need_mib: u64,
        expert_mib: u64,
    ) -> String {
        format!(
            "insufficient memory to load {name:?}: MemAvailable {avail_mib} MiB - {committed} \
             MiB held by resident/in-flight loads = {effective} MiB effective, below the \
             {need_mib} MiB floor (model {model_mib} MiB + a {expert_mib} MiB page-locked \
             expert store - upstream pins ALL routed experts in host RAM regardless of the \
             resident K). Use a smaller quant, free RAM (blazar ps / ollama stop), or roll the \
             model back to the dense plan with paged_experts = false; disable this guard with \
             spawn_mem_guard = false. This per-spawn host check precedes VRAM admission, so a \
             starved box refuses here before any pair-fit verdict",
            effective = avail_mib.saturating_sub(committed_mib),
            committed = committed_mib,
        )
    }

    /// Capacity-eviction victim: the coldest evictable instance - zero
    /// in-flight, not the incoming key, and not pinned (overlay
    /// `pin = true`, A13). Ordering: session-pinned models LAST (R3 -
    /// demoted, never excluded, so pressure can still land on them when
    /// nothing else is free), then prefix heat, then longest idle.
    /// `None` = nothing evictable (caller surfaces `AllSlotsBusy`).
    fn victim_key(&self, key: &str) -> Option<String> {
        let ttl = self.session_ttl();
        self.instances
            .iter()
            .filter(|e| {
                e.in_flight.load(Ordering::SeqCst) <= 0
                    && e.key() != key
                    && // PD pair members are one serving unit - never
                       // half-evict a live topology (live receipt
                       // 2026-11-14: role spawns evicted their own
                       // sibling in a ~26-30s ping-pong loop on an 8 GiB
                       // card until nothing but the pair ever ran).
                       !is_pd_family_key(e.key())
                    && !self
                        .cfg()
                        .overlay_for(model_of_key(e.key()))
                        .pin
                        .unwrap_or(false)
            })
            .min_by_key(|e| {
                (
                    self.sessions.pins(model_of_key(e.key()), ttl).live,
                    self.heat_of(e.key()),
                    *e.last_used.read().expect("idle lock"),
                )
            })
            .map(|e| e.key().clone())
    }

    /// Pair-level admission charge for a PD-disagg role spawn: the pair
    /// is the admission unit, so the FIRST role spawn carries BOTH
    /// floors - a pair too heavy for the card must be classified
    /// physically impossible right here, not admitted role-by-role
    /// (each role passes its solo floor check, then the blocked second
    /// spawn evicted its own sibling in a ~26-30s loop; live receipt
    /// 2026-11-14, 2x bf16 1.7B + two CUDA contexts vs an 8 GiB card).
    /// A resident sibling's bytes already sit in `resident_bytes`, so
    /// the charge stays solo and fitting pairs admit exactly as before.
    /// A mid-load sibling (loading map, not yet in `instances`)
    /// double-charges: conservative in the refuse direction only.
    /// Returns the charged floor and whether the pair charge applied
    /// (the refusal teaching names the pair).
    fn pd_pair_admission_charge(&self, key: &str, name: &str, role_floor: u64) -> (u64, bool) {
        if !key.ends_with("#pd-pre") && !key.ends_with("#pd-dec") {
            return (role_floor, false);
        }
        let sibling = if key.ends_with("#pd-dec") {
            format!("{name}#pd-pre")
        } else {
            format!("{name}#pd-dec")
        };
        if self.instances.contains_key(&sibling) {
            (role_floor, false)
        } else {
            (role_floor.saturating_mul(2), true)
        }
    }

    /// What the admission loop does when blocked: evict the coldest
    /// victim, or refuse. Captive loads (the semantic-cache embed
    /// model) always refuse - a cache probe must never decide which
    /// generation models stay resident.
    fn blocked_action(&self, key: &str, captive: bool) -> BlockedAction {
        if captive {
            return BlockedAction::Refuse;
        }
        match self.victim_key(key) {
            Some(v) => BlockedAction::Evict(v),
            None => BlockedAction::Refuse,
        }
    }

    /// Admission arithmetic for an incoming spawn: instance cap, or the
    /// per-card VRAM ledger exceeded (an empty GPU box always admits one
    /// model - the J3 spawn guard owns refusal for loads that cannot fit
    /// at all). Per-device: candidates are the manual `devices` pins, or
    /// every discrete card in auto mode; the spawn fits when ANY
    /// candidate card holds resident + reserved + floor within its OWN
    /// census budget - the old aggregate-pool admission let two models
    /// each fit "the summed VRAM" while colliding on one physical card.
    /// Tensor splits and unknown placements carry no card id, so the
    /// legacy aggregate belt still applies whenever they are resident.
    /// Candidate cards for an incoming spawn's per-card admission: manual
    /// `devices` pins scope it exactly; otherwise every discrete card
    /// (integrated shared-RAM cards only when nothing discrete exists).
    /// Shared by the busy check and the physical-fit check so the two can
    /// never disagree about which cards were judged. Owned strings: the
    /// manual-pin branch must materialize its own list (spawn path only,
    /// a card or two - the clone is nothing).
    fn admission_candidates(&self, name: &str) -> Vec<String> {
        let manual = self.cfg().effective_devices(name).to_vec();
        if !manual.is_empty() {
            return manual;
        }
        let discrete: Vec<String> = self
            .hardware
            .gpus
            .iter()
            .filter(|g| !g.is_integrated())
            .map(|g| g.name.clone())
            .collect();
        if discrete.is_empty() {
            self.hardware.gpus.iter().map(|g| g.name.clone()).collect()
        } else {
            discrete
        }
    }

    /// Physical-fit verdict for an incoming floor: `Some(best)` when the
    /// floor exceeds EVERY known candidate card on an EMPTY box - waiting
    /// or evicting can never change that, so the caller refuses with the
    /// numbers instead of queueing a request that can only time out.
    /// `None` = some card could hold it empty (busy is then a resident
    /// problem, honestly queueable), or a card is unjudgeable (fail open;
    /// the spawn-time probe owns that refuse).
    fn largest_card_budget(&self, name: &str, incoming_bytes: u64) -> Option<u64> {
        let mut best: Option<u64> = None;
        for card in self.admission_candidates(name) {
            let budget = self.device_budget_bytes(&card)?;
            if incoming_bytes <= budget {
                return None;
            }
            best = Some(best.map_or(budget, |b| b.max(budget)));
        }
        best
    }

    /// Refuse-fast verdict for a blocked spawn: `Some(cap)` when no
    /// arrangement of the box can EVER hold this floor - waiting or
    /// evicting cannot change it, so the caller refuses with numbers
    /// instead of queueing a request that can only time out. Sharded
    /// spawns AND rpc-fleet spawns judge the summed pool (local
    /// candidates + reachable remote totals): neither lands on a
    /// single card, so the largest-card question would mis-teach.
    /// `None` = queueable pressure, or a pool that cannot be judged
    /// (fail open; the spawn-time probe owns that refuse).
    fn impossible_floor(
        &self,
        name: &str,
        incoming_bytes: u64,
        spanning: bool,
        rpc_budget_bytes: u64,
    ) -> Option<u64> {
        if !spanning && rpc_budget_bytes == 0 {
            return self.largest_card_budget(name, incoming_bytes);
        }
        let combined: Option<u64> = self
            .admission_candidates(name)
            .iter()
            .map(|c| self.device_budget_bytes(c))
            .try_fold(0u64, |acc, b| b.map(|v| acc.saturating_add(v)))
            .map(|local| local.saturating_add(rpc_budget_bytes))
            .filter(|sum| *sum > 0);
        combined.filter(|sum| incoming_bytes > *sum)
    }

    /// The device budgets the admission gate judges a spawn of `name`
    /// against on an empty box: the largest admissible card (a
    /// single-card spawn) and the summed admissible pool (a sharded
    /// spawn). Read-only; the explaining surfaces feed them to
    /// [`blazar_core::profile::preview_device_admission`] so a predicted
    /// refusal names the denominator the spawn returns.
    #[must_use]
    pub fn admission_budgets(&self, name: &str) -> blazar_core::profile::DeviceBudgets {
        let mut budgets = blazar_core::profile::DeviceBudgets::default();
        for card in self.admission_candidates(name) {
            // A candidate the boot census does not know: fail open
            // exactly like `largest_card_budget` and `impossible_floor`.
            let Some(budget) = self.device_budget_bytes(&card) else {
                return blazar_core::profile::DeviceBudgets::default();
            };
            budgets.largest = Some(budgets.largest.map_or(budget, |b| b.max(budget)));
            budgets.pool = Some(budgets.pool.map_or(budget, |p| p.saturating_add(budget)));
            budgets.cards += 1;
        }
        budgets.largest = budgets.largest.filter(|b| *b > 0);
        budgets.pool = budgets.pool.filter(|p| *p > 0);
        budgets
    }

    /// Human-readable `MODEL_TOO_LARGE` text. The first sentence stays the
    /// stable prefix surfaces pin on (floor, denominator, "can never
    /// change this"); what follows is the floor's itemization and only
    /// the levers that move it. Live receipt 2026-11-27: "admission floor
    /// 12.7 GiB ... lower the ctx/slots" refused a 5.2 GiB model - more
    /// than half the floor was a 5.5 GiB draft the text never named, and
    /// ctx/slots are not part of the floor at all. The gateway's
    /// admission preview quotes the same text, so a predicted refusal
    /// reads exactly like the one the spawn returns.
    // One cohesive teaching, assembled start to finish: hence the
    // length allowance.
    #[allow(clippy::too_many_lines)]
    #[must_use]
    pub fn model_too_large_teaching(refused: &RefusedFloor<'_>) -> String {
        #[allow(clippy::cast_precision_loss)] // display-only GiB rounding
        let gib = |b: u64| b as f64 / (1024.0 * 1024.0 * 1024.0);
        let RefusedFloor {
            name,
            floor,
            weights,
            projector,
            projector_lever,
            draft,
            reserve,
            host_offload,
            pair_charged,
            spanning_ranks,
            rpc_fleet,
            budget,
        } = *refused;
        #[allow(clippy::cast_precision_loss)] // display-only GB rounding
        let offload_note = if host_offload > 0 {
            format!(" after {:.1} GB host offload", host_offload as f64 / 1e9)
        } else {
            String::new()
        };
        let pair_note = if pair_charged {
            " (prefill+decode pair - both roles resident)"
        } else {
            ""
        };
        let denominator = if spanning_ranks.is_some() || rpc_fleet {
            format!(
                "every GPU budget combined ({:.1} GiB{})",
                gib(budget),
                if rpc_fleet {
                    " incl. the rpc fleet"
                } else {
                    ""
                }
            )
        } else {
            format!("every GPU budget (largest card {:.1} GiB)", gib(budget))
        };
        let per_rank_note = spanning_ranks
            .map(|n| {
                #[allow(clippy::cast_precision_loss)]
                let per_rank = gib(floor / u64::from(n));
                format!(" even sharded across {n} cards ({per_rank:.1} GiB per rank)")
            })
            .unwrap_or_default();
        // Adaptive units per term: a sub-GiB count reads exactly in MiB
        // (the unit `blazar list` and the census print), so no term is
        // rounded into a number other than the one it names. The
        // standing charges come from the floor's own constants.
        let mib = |b: u64| b / (1024 * 1024);
        let size = |b: u64| {
            if b >= 1024 * 1024 * 1024 {
                format!("{:.1} GiB", gib(b))
            } else {
                format!("{} MiB", mib(b))
            }
        };
        let mut terms = vec![format!("weights {}", size(weights))];
        if projector > 0 {
            terms.push(format!("projector {}", size(projector)));
        }
        if draft > 0 {
            terms.push(format!("speculative draft {}", size(draft)));
        }
        terms.push(format!(
            "KV floor {} MiB",
            mib(blazar_core::profile::KV_UNIFIED_VRAM_FLOOR_BYTES)
        ));
        terms.push(format!(
            "spawn overhead {} MiB",
            mib(blazar_core::profile::spawn_overhead_bytes())
        ));
        let mut breakdown = format!("Floor = {}", terms.join(" + "));
        if reserve > 0 {
            let _ = write!(breakdown, " + {} spec verify reserve", size(reserve));
        }
        if host_offload > 0 {
            #[allow(clippy::cast_precision_loss)]
            let _ = write!(
                breakdown,
                " - {:.1} GB host offload",
                host_offload as f64 / 1e9
            );
        }
        if pair_charged {
            breakdown.push_str(", x2 (prefill + decode roles)");
        }
        breakdown.push('.');
        let mut levers = Vec::new();
        if draft > 0 {
            levers.push(format!(
                "drop the {} speculative draft with spec = \"off\" (or \"auto\", which holds it \
                 back on a card this small)",
                size(draft)
            ));
        }
        match projector_lever {
            Some(ProjectorLever::Policy) => levers.push(format!(
                "hold the {} projector back with model_overrides.\"{name}\".mmproj = \"skip\" \
                 (text-only spawn; vision requests respawn with it)",
                size(projector)
            )),
            Some(ProjectorLever::Explicit) => levers.push(format!(
                "drop the explicit -mm projector arg ({})",
                size(projector)
            )),
            None => {}
        }
        levers.push("use a smaller quant (`blazar fit`)".to_string());
        levers.push(if rpc_fleet {
            "serve on a larger card or add rpc workers".to_string()
        } else {
            "serve on a larger card".to_string()
        });
        if pair_charged {
            levers.push("drop sglang.disagg_pair for a single instance".to_string());
        }
        format!(
            "{name}: admission floor {:.1} GiB{offload_note}{pair_note} exceeds \
             {denominator}{per_rank_note} even with the box empty - waiting for a slot can \
             never change this. {breakdown} Levers that move this floor: {}.",
            gib(floor),
            levers.join("; ")
        )
    }

    /// `spanning` = the spawn will SHARD across cards (sglang manual
    /// `tp_size > 1`, a plannable auto TP, or an llamacpp tensor split):
    /// per-card fit is then the wrong question (no single card ever holds
    /// the whole floor), so only the aggregate belt may block it. An
    /// `rpc_budget_bytes > 0` fleet spawn is the same shape - the child
    /// places across local+remote devices - so it judges the summed
    /// local+remote pool too.
    /// Whether the admission loop must run the refuse-fast
    /// (physically-impossible) verdict before deciding anything else.
    /// `blocked` = resident pressure says wait-or-evict; `pair_charged`
    /// = this spawn is the first role of a PD pair whose floor already
    /// covers BOTH roles. The pair is admitted as ONE unit, so its
    /// verdict runs even on an empty box, where the single-model
    /// exemption inside `admission_blocked` would otherwise wave the
    /// first role through and surface the unit misfit later as a
    /// role-2 queueing refusal (live receipt 2026-11-14).
    fn admission_probe_required(blocked: bool, pair_charged: bool) -> bool {
        blocked || pair_charged
    }

    fn admission_blocked(
        &self,
        name: &str,
        incoming_bytes: u64,
        spanning: bool,
        rpc_budget_bytes: u64,
    ) -> bool {
        if self
            .instance_cap()
            .is_some_and(|cap| self.instances.len() >= cap)
        {
            return true;
        }
        if !self.bytes_admission_active() || self.instances.is_empty() {
            return false;
        }
        let fleet_budget = self.vram_budget_bytes().saturating_add(rpc_budget_bytes);
        if spanning {
            // Sharded spawn: judge the summed pool only - mirroring the
            // candidates-empty formula (per-card admission would refuse
            // a load the shard plan can actually place).
            return self.resident_bytes().saturating_add(incoming_bytes) > fleet_budget;
        }
        if rpc_budget_bytes > 0 {
            // RPC-fleet spawn: upstream distributes the child across
            // local+remote devices by its own free-memory ordering, so
            // the per-card question is as wrong as it is for sharding -
            // judge the summed pool instead. Local residents count
            // against it; remote residents are invisible (documented
            // crudeness, conservative in the local direction).
            return self.resident_bytes().saturating_add(incoming_bytes) > fleet_budget;
        }
        let candidates = self.admission_candidates(name);
        if candidates.is_empty() {
            return self.resident_bytes().saturating_add(incoming_bytes) > fleet_budget;
        }
        // A card missing from the census cannot be judged - fail open on
        // it (J3 owns the honest spawn-time refusal), never strand the
        // spawn on an unprobeable id.
        let any_card_fits = candidates.iter().any(|c| {
            self.device_budget_bytes(c).is_some_and(|budget| {
                self.device_load_bytes(c).saturating_add(incoming_bytes) <= budget
            })
        }) || candidates
            .iter()
            .any(|c| self.device_budget_bytes(c).is_none());
        let aggregate_exceeded = self.unplaced_gpu_bytes() > 0
            && self.resident_bytes().saturating_add(incoming_bytes) > fleet_budget;
        !any_card_fits || aggregate_exceeded
    }

    /// Last-resort auto tensor-split decision (#28c): fire only when
    /// EVERY manual pin is unset (`tensor_split` / `devices` /
    /// non-default `main_gpu`) and the measured pool says weights+KV
    /// fit ONLY when spread. RPC exclusion: split ratios map
    /// POSITIONALLY onto the
    /// child's device order and remote RPC devices register BEFORE
    /// local cards (live-verified at engine b11429) - local-only
    /// ratios would land on the wrong devices, so with `rpc_servers`
    /// configured the upstream engine's own free-memory distribution
    /// owns placement and Blazar emits no ratios at all.
    fn auto_split_plan(
        &self,
        name: &str,
        model_bytes_mib: u64,
        candidate_kv_mib: u64,
        hw: &blazar_core::Hardware,
        rpc_configured: bool,
    ) -> Option<String> {
        let split_pinned = !self.cfg().effective_tensor_split(name).is_empty()
            || !self.cfg().effective_devices(name).is_empty()
            || self.cfg().main_gpu != blazar_core::Config::default().main_gpu;
        if split_pinned || rpc_configured || !self.hardware.has_gpu() {
            return None;
        }
        plan_auto_tensor_split(&hw.gpus, model_bytes_mib, candidate_kv_mib)
    }

    /// Session-pin window (R3); zero = feature off.
    fn session_ttl(&self) -> Duration {
        Duration::from_secs(self.cfg().session_keep_secs)
    }

    /// Co-residency check (A15): would the candidate (weights + f16 KV)
    /// join the already-resident models within 95% of VRAM? Only counts
    /// GPU-resident instances (cpu/"partial" splits live elsewhere).
    fn coresidency_needs_kv_quant(
        &self,
        target: Option<&str>,
        candidate_bytes: u64,
        candidate_kv: Option<u64>,
    ) -> bool {
        if !self.hardware.has_gpu() {
            return false;
        }
        let Some(candidate_kv) = candidate_kv else {
            return false; // no geometry: never guess (H7)
        };
        // Card-scoped: LC2 picks ONE card per spawn, so pressure must be
        // computed against that card only - a summed-all-GPUs denominator
        // fires late (or never) on mixed iGPU+dGPU boxes. Residents key
        // on the census backend id (`device_id`): the display label two
        // cards can share would under-count pressure silently.
        let residents: Vec<(Option<String>, u64, u64, bool)> = self
            .instances
            .iter()
            .map(|inst| {
                let weights = u64::try_from(inst.model.bytes.max(0)).unwrap_or(u64::MAX);
                (
                    inst.device_id.clone(),
                    weights,
                    inst.kv_est_bytes.unwrap_or(0),
                    !matches!(inst.gpu.as_str(), "cpu" | "partial"),
                )
            })
            .collect();
        card_pressure_exceeds(
            target,
            &self.hardware.gpus,
            &residents,
            candidate_bytes,
            candidate_kv,
        )
        .unwrap_or(false)
    }

    /// Automatic fleet membership: record a worker join. `worker_id`
    /// None = caller wants a derived id (hostname + first endpoint's
    /// port - stable across worker restarts on the same box). Returns
    /// the id plus the minted session credential for the ack. Errors
    /// are teaching strings for the 4xx response, never panics.
    pub fn fleet_join(
        &self,
        worker_id: Option<String>,
        endpoints: Vec<String>,
        hostname: Option<String>,
        devices: Vec<crate::rpc_fleet::RpcDeviceMemory>,
    ) -> Result<(String, String), String> {
        let hostname = hostname.unwrap_or_else(|| "unknown".to_string());
        let id = worker_id.unwrap_or_else(|| {
            let port = endpoints
                .first()
                .and_then(|ep| ep.rsplit_once(':'))
                .map_or_else(|| "worker".to_string(), |(_, p)| p.to_string());
            let host = hostname
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '-' {
                        c
                    } else {
                        '-'
                    }
                })
                .collect::<String>();
            format!("{host}-{port}")
        });
        self.fleet
            .join(
                &id,
                endpoints,
                &hostname,
                devices,
                std::time::Instant::now(),
                &self.bus,
            )
            .map_err(|e| e.to_string())
            .map(|worker_token| (id, worker_token))
    }

    /// Automatic fleet membership: does this presentation match the
    /// worker's scoped session credential? (Gateway heartbeat/leave
    /// auth falls back to it when the master token path refused.)
    #[must_use]
    pub fn fleet_worker_token_matches(&self, worker_id: &str, presented: &str) -> bool {
        self.fleet.worker_token_matches(worker_id, presented)
    }

    /// Automatic fleet membership: refresh liveness (and the device
    /// self-report) for a joined worker.
    pub fn fleet_heartbeat(
        &self,
        worker_id: &str,
        devices: Vec<crate::rpc_fleet::RpcDeviceMemory>,
    ) -> Result<(), String> {
        self.fleet
            .heartbeat(worker_id, devices, std::time::Instant::now())
            .map_err(|e| e.to_string())
    }

    /// Automatic fleet membership: explicit departure. Returns false
    /// when the id was unknown (idempotent leave is fine either way -
    /// the worker may have expired a beat earlier).
    pub fn fleet_leave(&self, worker_id: &str) -> bool {
        self.fleet.leave(worker_id, &self.bus).is_some()
    }

    /// Automatic fleet membership: pruned worker list for
    /// `/api/fleet/workers`. Empty when `fleet_enabled` is off.
    #[must_use]
    pub fn fleet_workers(&self) -> Vec<crate::fleet::FleetWorkerView> {
        if !self.cfg().fleet_enabled {
            return Vec::new();
        }
        self.fleet.workers(
            std::time::Instant::now(),
            std::time::Duration::from_secs(self.cfg().fleet_ttl_secs),
            &self.bus,
        )
    }

    /// Children resident in the instance map as [`EngineRef`]s
    /// (endpoint + child auth) - the cache-hint poller's and metrics
    /// merger's fetch list. Both transports serve the same REST
    /// surface; TCP-only engines (mistralrs/sdcpp/sglang) never carry
    /// unix endpoints, so no engine-kind filter is needed here.
    #[must_use]
    pub fn live_http_endpoints(&self) -> Vec<EngineRef> {
        self.instances
            .iter()
            .map(|i| self.engine_ref(i.key(), i.value()))
            .collect()
    }

    /// Resolved offload label ("full" | "cpu" | "partial" | "auto") of
    /// the resident instance serving `model`, by display name - the
    /// lane-class truth the gateway's reasoning-default policy reads to
    /// decide whether native thinking is affordable on this hardware
    /// (full-resident decode serves a think trace at native speed;
    /// offloaded lanes pay the host-bandwidth multiple). `None` when the
    /// model is not resident. Replica/variant keys normalize the same
    /// way `ps` renders them.
    #[must_use]
    pub fn resident_gpu_label(&self, model: &str) -> Option<String> {
        self.instances
            .iter()
            .find(|e| display_name_of_key(e.value().name.as_str()) == model)
            .map(|e| e.value().gpu.clone())
    }

    /// Ensure a model is loaded and ready; returns its endpoint. Waits on
    /// a concurrent load instead of double-spawning.
    pub async fn ensure(&self, name: &str) -> Result<EngineRef, SupervisionError> {
        self.ensure_routed(name, None).await
    }

    /// `ensure` with prompt-prefix routing (B1): chat handlers hash
    /// (system + first user turn); identical conversations stick to the
    /// same warm-cache replica instead of round-robining cold children.
    /// `prefix = None` = no affinity, plain load-balance.
    pub async fn ensure_routed(
        &self,
        name: &str,
        prefix: Option<PrefixKey>,
    ) -> Result<EngineRef, SupervisionError> {
        self.ensure_routed_opts(name, prefix, false, false).await
    }

    /// Captive variant for side loads (semantic-cache embed model):
    /// routes exactly like [`Self::ensure_routed`], but the underlying
    /// spawn refuses under admission pressure instead of evicting
    /// residents.
    pub async fn ensure_routed_captive(&self, name: &str) -> Result<EngineRef, SupervisionError> {
        self.ensure_routed_opts(name, None, true, false).await
    }

    /// Bring up BOTH roles of an `SGLang` prefill/decode disaggregated
    /// pair for `name` and return `(decode, prefill)` engine refs. The
    /// DECODE child spawns first: it is the slow loader (weight load +
    /// KV pool), and the wire contract passes bootstrap coordinates
    /// per REQUEST (`bootstrap_host`/`bootstrap_room` on the generate
    /// input), so the decode child never dials the prefill bootstrap
    /// server at load time. Spawning prefill first would let the idle
    /// reaper recycle it (~60 s) while decode is still loading - the
    /// pair would never be co-resident. If the prefill side cannot
    /// hold admission, the just-spawned decode child is evicted again:
    /// a lone role child serves nothing and would only pin VRAM.
    /// Every dispatch re-ensures both keys, which doubles as the
    /// pair's keepalive between requests. Role assignment itself
    /// happens in [`Self::spawn_instance_forced`] via the `#pd-pre` /
    /// `#pd-dec` key suffixes.
    pub async fn ensure_pd(
        &self,
        name: &str,
    ) -> Result<(EngineRef, EngineRef, EngineRef), SupervisionError> {
        let decode = self
            .ensure_key_opts(&format!("{name}#pd-dec"), false)
            .await?;
        let prefill = match self.ensure_key_opts(&format!("{name}#pd-pre"), false).await {
            Ok(prefill) => prefill,
            Err(e) => {
                let _ = self.evict(&format!("{name}#pd-dec")).await;
                return Err(e);
            }
        };
        // The reference router completes the topology: it owns room
        // allocation through the prefill bootstrap server, which the
        // gateway cannot replicate over plain HTTP forwarding (live
        // receipt 2026-11-12: gateway-invented rooms abort at the
        // mooncake handshake). Router last: it dials both children.
        match self.ensure_pd_router(name, &prefill, &decode).await {
            Ok(router) => Ok((decode, prefill, router)),
            Err(e) => {
                let _ = self.evict(&format!("{name}#pd-pre")).await;
                let _ = self.evict(&format!("{name}#pd-dec")).await;
                Err(e)
            }
        }
    }

    /// Wait for a freshly spawned PD router child to answer `GET /health`,
    /// racing the probe against early child death so a bad flag surface
    /// fails fast with the child's exit status instead of a hang.
    async fn wait_pd_router_healthy(
        name: &str,
        child: &mut ChildHandle,
        health_url: &str,
    ) -> Result<(), SupervisionError> {
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(2))
            .build()
            .map_err(|e| {
                SupervisionError::Internal(anyhow::anyhow!("router health client: {e}"))
            })?;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(90);
        loop {
            if let Ok(Some(status)) = child.try_status() {
                return Err(SupervisionError::Internal(anyhow::anyhow!(
                    "PD router for {name} died at spawn ({status}): {}",
                    child.tail_joined()
                )));
            }
            if let Ok(resp) = client.get(health_url).send().await
                && resp.status().is_success()
            {
                return Ok(());
            }
            if std::time::Instant::now() >= deadline {
                let _ = child.kill().await;
                return Err(SupervisionError::Internal(anyhow::anyhow!(
                    "PD router for {name} never answered {health_url} within 90s: {}",
                    child.tail_joined()
                )));
            }
            tokio::time::sleep(std::time::Duration::from_millis(500)).await;
        }
    }

    /// Synthetic store row for the PD router child: `ps` and teardown key
    /// off the instance map, not this row, so only name/path matter.
    fn pd_router_model_row(key: &str, router_bin: &std::path::Path) -> blazar_core::ModelRow {
        blazar_core::ModelRow {
            name: key.to_string(),
            repo: String::new(),
            quant: String::new(),
            path: router_bin.display().to_string(),
            bytes: 0,
            sha256: None,
            mmproj_path: None,
            components: vec![],
            shards: 1,
            arch: None,
            params: None,
            ctx_train: None,
            pulled_at: 0,
            last_used_at: 0,

            license: None,
        }
    }

    /// Spawn (or reuse) the `sglang-router` child that fronts the PD
    /// pair for `name`. The router is NOT a model server: no weights,
    /// no KV, a few hundred MiB of RAM - so it bypasses the engine
    /// adapter and the profile/admission pipeline entirely and gets a
    /// direct child spawn mirroring the fleet `_router` precedent. It
    /// is re-ensured on every dispatch (keepalive, same as the pair)
    /// and torn down first when the pair goes.
    #[allow(clippy::too_many_lines)] // mirrors the spawn_instance_forced precedent
    async fn ensure_pd_router(
        &self,
        name: &str,
        prefill: &EngineRef,
        decode: &EngineRef,
    ) -> Result<EngineRef, SupervisionError> {
        let key = format!("{name}#pd-router");
        if let Some(entry) = self.instances.get(&key)
            && *entry.value().state.read().expect("state lock") == InstanceState::Ready
        {
            return Ok(self.engine_ref(&key, entry.value()));
        }

        // sglang-router speaks HTTP on a TCP port; the pair children it
        // dials must be TCP-reachable too.
        let (Endpoint::Tcp { port: pre_port, .. }, Endpoint::Tcp { port: dec_port, .. }) =
            (&prefill.endpoint, &decode.endpoint)
        else {
            return Err(SupervisionError::Internal(anyhow::anyhow!(
                "PD router needs TCP pair children (unix-socket children are not \
                 dialable by sglang-router); switch child_transport to tcp"
            )));
        };
        let router_port = std::net::TcpListener::bind(("127.0.0.1", 0))
            .and_then(|l| l.local_addr())
            .map_err(|e| {
                SupervisionError::Internal(anyhow::anyhow!("router port pick for {name}: {e}"))
            })
            .map(|a| a.port())?;
        let endpoint = Endpoint::Tcp {
            host: "127.0.0.1".to_string(),
            port: router_port,
        };

        // Router binary rides the pair's lane venv.
        let engine_tag = self
            .instances
            .get(&decode.key)
            .map(|e| e.engine_tag.clone())
            .ok_or_else(|| {
                SupervisionError::Internal(anyhow::anyhow!(
                    "pair instance {} vanished before router spawn",
                    decode.key
                ))
            })?;
        let router_bin = self
            .dirs
            .engines_dir()
            .join(&engine_tag)
            .join("venv/bin/sglang-router");
        if !router_bin.exists() {
            return Err(SupervisionError::Internal(anyhow::anyhow!(
                "sglang-router is not installed in the {engine_tag} lane venv - the PD \
                 pair needs it for room coordination. Install with: uv pip install \
                 --python <lane venv>/bin/python sglang-router (then blazar engine \
                 restart or a daemon restart reloads the lane)"
            )));
        }

        let prefill_url = format!("http://127.0.0.1:{pre_port}");
        let decode_url = format!("http://127.0.0.1:{dec_port}");
        let argv = vec![
            "launch".to_string(),
            "--host".to_string(),
            "127.0.0.1".to_string(),
            "--port".to_string(),
            router_port.to_string(),
            "--pd-disaggregation".to_string(),
            "--prefill".to_string(),
            prefill_url,
            "--decode".to_string(),
            decode_url,
            "--log-level".to_string(),
            "info".to_string(),
        ];
        let child = tokio::process::Command::new(&router_bin)
            .args(&argv)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .map_err(|e| {
                SupervisionError::Internal(anyhow::anyhow!("spawn {}: {e}", router_bin.display()))
            })?;
        let pid = child.id().ok_or_else(|| {
            SupervisionError::Internal(anyhow::anyhow!("router child for {name}: no pid"))
        })?;
        if pid <= 1 {
            return Err(SupervisionError::Internal(anyhow::anyhow!(
                "router child for {name}: not a safe process-group id ({pid})"
            )));
        }
        let mut child = ChildHandle::new(endpoint.clone(), child);
        let health_url = format!("http://127.0.0.1:{router_port}/health");
        Self::wait_pd_router_healthy(name, &mut child, &health_url).await?;

        let inst = Arc::new(Instance {
            name: key.clone(),
            engine_tag,
            kind: blazar_core::engine_kind::EngineKind::Sglang,
            endpoint: endpoint.clone(),
            state: std::sync::RwLock::new(InstanceState::Ready),
            last_used: std::sync::RwLock::new(std::time::Instant::now()),
            in_flight: std::sync::atomic::AtomicI64::new(0),
            keep_until: std::sync::RwLock::new(None),
            bank_dirty: std::sync::atomic::AtomicBool::new(false),
            bank_save_streak: AtomicU32::new(0),
            bank_save_surrendered: std::sync::atomic::AtomicBool::new(false),
            started_at: std::time::Instant::now(),
            projector: false,
            argv: argv.clone(),
            model: Self::pd_router_model_row(&key, &router_bin),
            profile_ctx: 0,
            capacity: blazar_core::profile::CapacityStatus::Compiled,
            gpu: "pd-router".to_string(),
            device: None,
            device_id: None,
            kv_est_bytes: None,
            warnings: vec![],
            spec_mode: String::new(),
            draft: None,
            settled_mib: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            host_rss_mib: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            auth: None,
            child: tokio::sync::Mutex::new(child),
            pid,
        });
        if let Some(dir) = self.dirs.run_dir().to_str() {
            let _ = std::fs::write(
                std::path::Path::new(dir).join(format!("{key}.pid")),
                pid.to_string(),
            );
        }
        self.instances.insert(key.clone(), inst.clone());
        if self.unclean_dead.remove(&key).is_some() {
            self.record_restart(&key);
        }
        self.bus.publish(BlazarEvent::InstanceStateChanged {
            name: key.clone(),
            state: InstanceState::Ready,
        });
        Ok(self.engine_ref(&key, &inst))
    }

    /// `ensure` for GENERATION surfaces (chat, completions, responses,
    /// anthropic, ollama chat/generate): identical to
    /// [`Self::ensure_routed`] except a `model+adapter` request on the
    /// llama.cpp lane ALSO rides the base child - the engine selects
    /// adapters per request through its `lora` body field, so one dense
    /// child (all store rows spawn-attached) serves base and every
    /// variant without a second weights load. Embeddings/rerank surfaces
    /// must NOT use this entry: llama.cpp tokenization-side tasks bypass
    /// the completion schema, so those lanes keep the dedicated variant
    /// child (`ensure_routed`).
    pub async fn ensure_generation(
        &self,
        name: &str,
        prefix: Option<PrefixKey>,
    ) -> Result<EngineRef, SupervisionError> {
        self.ensure_routed_opts(name, prefix, false, true).await
    }

    async fn ensure_routed_opts(
        &self,
        name: &str,
        prefix: Option<PrefixKey>,
        captive: bool,
        generation: bool,
    ) -> Result<EngineRef, SupervisionError> {
        // ollama API clients send `model:tag`; blazar rows are flat.
        // Same rule as the CLI boundary (`Store::resolve_model_name`),
        // colon-gated so the per-request hot path pays nothing for
        // canonical names: the store opens only when a ':' is present.
        let resolved;
        let name = if name.contains(':') {
            let store =
                Store::open(&self.dirs).map_err(|e| SupervisionError::Internal(anyhow!("{e}")))?;
            resolved = store.resolve_model_name(name);
            resolved.as_str()
        } else {
            name
        };
        // Router mode: every model name resolves to the ONE router child
        // (upstream autoloads the model on request, LRU-evicts at
        // models-max). Unknown names still fail fast against the store.
        if self.cfg().router && name != ROUTER_KEY {
            // `model+adapter` variants spawn a per-model child; the
            // router child can't do that (it owns no per-model argv).
            // Reject with the working alternative instead of letting the
            // child 404 on a name it was never taught.
            if blazar_core::catalog::split_lora_suffix(name).1.is_some() {
                return Err(SupervisionError::ModelNotFound(format!(
                    "router mode serves adapters dynamically at /v1/adapters; \
                     `{name}` needs a per-model variant child - disable \
                     `router` in config.toml or attach the adapter \
                     always-on with `blazar lora add`"
                )));
            }
            let store =
                Store::open(&self.dirs).map_err(|e| SupervisionError::Internal(anyhow!("{e}")))?;
            let row = store
                .get_model(name)
                .map_err(|e| SupervisionError::Internal(anyhow!("{e}")))?;
            // LiteRT bundles cannot ride the llamacpp router child -
            // its GGUF loader rejects the format outright (bad magic
            // "LITE"), and the router preset already skips them at
            // build time. Serve them on their native openaihost lane
            // via the normal per-model path below (the capability-lane
            // exception): the collapse arm there redirects to the ONE
            // shared venv child that actually serves the bundle.
            // Unknown names keep the router path (the child teaches).
            if !row.as_ref().is_some_and(ModelRow::is_litert_bundle) {
                return Box::pin(self.ensure_routed(ROUTER_KEY, None)).await;
            }
        }

        // SGLang LoRA variants ride the BASE child: the engine selects
        // adapters per request through its native `base:adapter` model
        // syntax, so a dedicated variant child would re-load the full
        // base weights into VRAM a second time - and the legacy `+stem`
        // body stamp selected NO adapter there (the child answered with
        // base weights). llamacpp rides too, but ONLY from generation
        // surfaces (per-request `lora` selection lives in the completion
        // schema; embeddings/rerank tasks never see it) - those lanes
        // keep the dedicated variant child via plain `ensure_routed`
        // (`--lora-file` is baked into spawn argv). mistralrs keeps the
        // dedicated variant child on every surface. Aliasing BEFORE
        // replica-key derivation shares one instance, one warm KV cache,
        // and one loading-coalescing slot across base and variant
        // traffic.
        let aliased_base;
        let name = match blazar_core::catalog::split_lora_suffix(name) {
            (base, Some(stem)) => {
                // `||` short-circuits: the llamacpp probe (store + roster
                // reads) only runs for generation surfaces.
                aliased_base = if self.sglang_variant_rides_base(base, stem).await?
                    || (generation && self.llamacpp_variant_rides_base(base, stem).await?)
                {
                    base.to_string()
                } else {
                    name.to_string()
                };
                aliased_base.as_str()
            }
            _ => name,
        };

        let mut key = self.replica_key(name, prefix);
        let mut result = self.ensure_key_opts(&key, captive).await;
        // A spilled request can land on a replica that cannot start (card
        // full, crash loop). That must not fail a request the live first
        // child can serve, so a later copy's failure retries on the base.
        if let Err(error) = &result
            && let Some(base) = Self::base_replica_key(&key)
            && Self::replica_may_fall_back(error)
            && self.instances.contains_key(&base)
        {
            tracing::warn!(
                replica = %key,
                error = %error,
                "replica could not serve - falling back to the base replica"
            );
            key = base;
            result = self.ensure_key_opts(&key, captive).await;
        }
        // Best-effort affinity record: pin this prefix to the replica
        // that served it, so the next turn hits its warm cache.
        if let Some(pk) = prefix
            && result.is_ok()
        {
            self.note_prefix_affinity(&pk, &key);
            // F8: remember the sys class this replica has warm.
            let mut ring = self.sys_rings.entry(key).or_default();
            if ring.len() >= SYS_RING_CAP {
                ring.pop_front();
            }
            if !ring.contains(&pk.sys) {
                ring.push_back(pk.sys);
            }
        }
        // LC1 predictive pre-loading: record the A->B edge on every
        // successful serve (router pseudo-model excluded - it has no
        // model identity of its own).
        if name != ROUTER_KEY && result.is_ok() {
            self.note_transition(name);
        }
        result
    }

    /// `ensure` for requests that carry images - the mmproj lazy-attach
    /// path. Policy (same resolution as the profile compiler's rule 19):
    /// `attach` -> plain `ensure_routed` (projector already on the
    /// spawn); `skip` -> loud teaching error (vision is OFF by config,
    /// never a silent 404); `lazy` -> serve any live projector sibling
    /// of the same base model, else spawn the projector variant under a
    /// `@vision` key: projector-less live siblings of the same base are
    /// evicted first (the projector costs ~1.1 GiB measured VRAM -
    /// keeping both children of one model is double-loading), then the
    /// KV bank carries the conversation across the respawn.
    pub async fn ensure_vision(
        &self,
        name: &str,
        prefix: Option<PrefixKey>,
    ) -> Result<EngineRef, SupervisionError> {
        if self.cfg().router && name != ROUTER_KEY {
            // router child is forced-attach (preset loop) - plain path
            return Box::pin(self.ensure_routed(name, prefix)).await;
        }
        // Intrinsic-vision lanes: safetensors towers (sglang /
        // mistral.rs VLM directories) ship the vision stack inside the
        // checkpoint, so the base child already serves images - no
        // @vision variant, no projector respawn. Only consulted when
        // no explicit mmproj is attached; projector models keep the
        // full lazy-attach machinery below.
        if Self::vision_is_intrinsic(&self.dirs, name) {
            return Box::pin(self.ensure_routed(name, prefix)).await;
        }
        let policy =
            profile::mmproj_policy_effective(&self.cfg(), name, &self.cfg().overlay_for(name));
        match policy {
            blazar_core::config::MmprojPolicy::Attach => {
                Box::pin(self.ensure_routed(name, prefix)).await
            }
            blazar_core::config::MmprojPolicy::Skip => Err(SupervisionError::Internal(anyhow!(
                "vision disabled: mmproj = skip spawns {name} text-only - set \
                 mmproj = true (or \"lazy\") to serve images"
            ))),
            blazar_core::config::MmprojPolicy::Lazy => {
                // (a) a live projector sibling of this base model serves
                // immediately (sticky @vision replica from an earlier
                // vision request)
                let mut serve: Option<Arc<Instance>> = None;
                let mut serve_key = String::new();
                let mut text_sibs: Vec<String> = Vec::new();
                for entry in &self.instances {
                    if model_of_key(entry.key()) != name {
                        continue;
                    }
                    let inst = entry.value();
                    let state = inst.state.read().unwrap();
                    if matches!(*state, InstanceState::Ready | InstanceState::Sleeping) {
                        if inst.projector {
                            serve = Some(Arc::clone(inst));
                            serve_key = entry.key().clone();
                        } else {
                            text_sibs.push(entry.key().clone());
                        }
                    }
                }
                if let Some(inst) = serve {
                    return Ok(self.engine_ref(&serve_key, &inst));
                }
                // (b) respawn WITH projector: drop the text-only sibling
                // first (VRAM honesty - never two children of one model)
                for k in &text_sibs {
                    tracing::warn!(
                        target: "blazar::supervisor",
                        "mmproj lazy: vision request for {name} - respawning \
                         text-only instance {k} with the projector (KV bank \
                         carries the conversation)"
                    );
                    if let Err(e) = self.evict(k).await {
                        tracing::warn!(
                            target: "blazar::supervisor",
                            error = %e,
                            "pre-vision evict failed for {k}"
                        );
                    }
                }
                let vision_key = format!("{}@vision", self.replica_key(name, prefix));
                Box::pin(self.ensure_key(&vision_key)).await
            }
        }
    }

    /// `true` when the model row has no attached projector but its
    /// checkpoint directory carries an intrinsic vision tower
    /// (safetensors VLM). Used by [`Self::ensure_vision`] to route such
    /// models through the plain spawn path - the base child already
    /// serves images. Store-open or row-lookup failures read as
    /// `false`: the mmproj policy path below then delivers its own
    /// teaching instead of a silent wrong-lane spawn.
    fn vision_is_intrinsic(dirs: &blazar_core::dirs::BlazarDirs, name: &str) -> bool {
        let Ok(store) = Store::open(dirs) else {
            return false;
        };
        match store.get_model(name) {
            Ok(Some(row)) => {
                row.mmproj_path.is_none() && blazar_core::hfmeta::lane_vision_capable(&row.path)
            }
            _ => false,
        }
    }

    /// Should this `model+adapter` request ride the sglang base child?    /// `Ok(true)` = alias to the base lane. The adapter stem is
    /// validated with the SAME resolver the spawn uses, so missing,
    /// ambiguous, and absent-on-disk rows teach byte-identically to the
    /// variant-child lane. A resident base child spawned before any
    /// adapter was attached (no `--enable-lora` in its argv) cannot
    /// serve variants - it is evicted first and the ensure that follows
    /// respawns with every row adapter attached (same respawn contract
    /// as the lazy-projector path; the KV bank carries the
    /// conversation). `Ok(false)` = any other engine, or a routing pick
    /// that cannot be resolved here: keep the legacy dedicated variant
    /// child, byte-identical behavior.
    async fn sglang_variant_rides_base(
        &self,
        base: &str,
        stem: &str,
    ) -> Result<bool, SupervisionError> {
        use blazar_core::engine_kind::EngineKind;
        let store =
            Store::open(&self.dirs).map_err(|e| SupervisionError::Internal(anyhow!("{e}")))?;
        let Ok(Some(row)) = store.get_model(base) else {
            // Unknown base: the spawn path delivers the resolver's own
            // teaching (candidates list) - do not shadow it here.
            return Ok(false);
        };
        let overlay = self.cfg().overlay_for(base);
        match self.resolve_routed_engine(&store, &overlay, &row) {
            Ok(Some((engine, _))) if engine.kind() == EngineKind::Sglang => {}
            // Non-sglang lane, global-engine mode, or a bad pin the
            // spawn will teach about: legacy variant-child behavior.
            _ => return Ok(false),
        }
        let rows = store
            .list_loras(Some(base))
            .map_err(|e| SupervisionError::Internal(anyhow!("{e}")))?;
        Self::resolve_lora_lane(&rows, base, Some(stem))?;
        // Collect first, evict after: the dashmap shard read-ref must
        // never live across the await points in `evict`.
        let stale: Vec<String> = self
            .instances
            .iter()
            .filter(|entry| {
                let inst = entry.value();
                model_of_key(entry.key()) == base
                    && inst.kind == EngineKind::Sglang
                    && !inst.argv.windows(2).any(|w| w[0] == "--enable-lora")
            })
            .map(|entry| entry.key().clone())
            .collect();
        for key in &stale {
            tracing::info!(
                model = base,
                "lora variant +{stem} requested - respawning adapter-less instance \
                 {key} to attach adapters (one child serves base and variants)"
            );
            self.evict(key).await.map_err(|e| {
                SupervisionError::Internal(anyhow!("pre-lora evict failed for {key}: {e}"))
            })?;
        }
        Ok(true)
    }

    /// Adapter paths baked into a llama.cpp spawn argv, in flag order
    /// (`--lora PATH`, `--lora-scaled PATH:SCALE` - single colon-joined
    /// token per blazar's own profile compiler). This order IS the
    /// engine's adapter-id namespace: `POST /lora-adapters` and the
    /// per-request `lora` body field address adapters by argv index.
    fn llamacpp_argv_lora_paths(argv: &[String]) -> Vec<String> {
        let mut paths = Vec::new();
        let mut i = 0;
        while i + 1 < argv.len() {
            match argv[i].as_str() {
                "--lora" => {
                    paths.push(argv[i + 1].clone());
                    i += 2;
                }
                "--lora-scaled" => {
                    let raw = argv[i + 1].as_str();
                    // `PATH:SCALE` - split on the LAST colon so Windows
                    // drive-letter paths never lose their prefix.
                    let path = match raw.rsplit_once(':') {
                        Some((p, scale)) if scale.parse::<f64>().is_ok() => p,
                        _ => raw,
                    };
                    paths.push(path.to_string());
                    i += 2;
                }
                _ => i += 1,
            }
        }
        paths
    }

    /// Compact one-line summary of a child's spawn-loaded adapter set for
    /// teaching messages: `"[0:anonymizer.gguf, 1:style.gguf +1 more]"`
    /// (path basenames, first three, never a wall of absolute paths).
    fn llamacpp_loaded_set_brief(loaded: &[(String, i64)]) -> String {
        let mut parts: Vec<String> = loaded
            .iter()
            .take(3)
            .map(|(p, id)| {
                let base = std::path::Path::new(p)
                    .file_name()
                    .map_or_else(|| p.clone(), |n| n.to_string_lossy().into_owned());
                format!("{id}:{base}")
            })
            .collect();
        if loaded.len() > 3 {
            parts.push(format!("+{} more", loaded.len() - 3));
        }
        format!("[{}]", parts.join(", "))
    }

    /// Post-spawn wire-contract probe for adapter-bearing llama.cpp
    /// children: GET /lora-adapters and verify the entries carry the
    /// fields the `LoRA` lanes of `blazar` read (`id`, `scale`, and a file
    /// key - `path` on b11982+, `name` on older builds) and that the child
    /// lists one adapter per spawn-loaded `--lora` path. Upstream field
    /// renames would otherwise surface far from the cause as a permanent
    /// "not loaded on the resident" teaching (live-caught 2026-10-29:
    /// b11982 renamed `name` -> `path`); this warn names the drift on the
    /// spawn that produced it. Best-effort observability only - a child
    /// that answers oddly is REPORTED, never failed or blocked.
    async fn llamacpp_lora_contract_probe(
        endpoint: &Endpoint,
        auth: Option<&str>,
        argv: &[String],
    ) {
        let expected = Self::llamacpp_argv_lora_paths(argv);
        let (client, base) = child_dial(endpoint);
        let mut get = client
            .get(format!("{base}/lora-adapters"))
            .timeout(std::time::Duration::from_secs(10));
        if let Some(secret) = auth {
            get = get.bearer_auth(secret);
        }
        let resp = match get.send().await {
            Ok(r) => r,
            Err(e) => {
                tracing::warn!(
                    target: "blazar::lora",
                    "lora contract probe: GET /lora-adapters failed on the fresh child: {e}"
                );
                return;
            }
        };
        if !resp.status().is_success() {
            tracing::warn!(
                target: "blazar::lora",
                "lora contract probe: GET /lora-adapters answered {} on the fresh child",
                resp.status()
            );
            return;
        }
        let body: serde_json::Value = match resp.json().await {
            Ok(v) => v,
            Err(e) => {
                tracing::warn!(
                    target: "blazar::lora",
                    "lora contract probe: /lora-adapters body unreadable: {e}"
                );
                return;
            }
        };
        let Some(entries) = body.as_array() else {
            tracing::warn!(
                target: "blazar::lora",
                "lora contract probe: /lora-adapters returned a non-array body - contract drift? keys: {:?}",
                body.as_object().map(|o| o.keys().collect::<Vec<_>>())
            );
            return;
        };
        for e in entries {
            let file_ok = e
                .get("path")
                .or_else(|| e.get("name"))
                .is_some_and(serde_json::Value::is_string);
            let shape_ok = e.get("id").is_some_and(serde_json::Value::is_i64)
                && e.get("scale").is_some_and(|v| v.is_f64() || v.is_i64())
                && file_ok;
            if !shape_ok {
                tracing::warn!(
                    target: "blazar::lora",
                    "lora contract probe: /lora-adapters entry lacks the expected fields \
                     (id: int, scale: number, path|name: string) - contract drift? entry: {e}"
                );
                return;
            }
        }
        if entries.len() != expected.len() {
            tracing::warn!(
                target: "blazar::lora",
                "lora contract probe: child lists {} adapter(s) for {} spawn-loaded --lora \
                 path(s) - possible attach shortfall; GET entries: {}",
                entries.len(),
                expected.len(),
                Self::llamacpp_loaded_set_brief(
                    &entries
                        .iter()
                        .filter_map(|e| {
                            Some((
                                e.get("path")
                                    .or_else(|| e.get("name"))?
                                    .as_str()?
                                    .to_string(),
                                e.get("id")?.as_i64()?,
                            ))
                        })
                        .collect::<Vec<_>>()
                )
            );
        }
    }

    /// llama.cpp mirror of [`Self::sglang_variant_rides_base`] for
    /// generation surfaces: the engine applies `LoRA` adapters PER REQUEST
    /// (body field `lora: [{id, scale}]`, cache-aware per slot), so a
    /// dense child with every store row spawn-attached serves both base
    /// and `base+stem` traffic - the dedicated variant child would
    /// re-load the full base weights a second time. Residents whose
    /// argv adapter set drifted from the store rows (adapter-less dense
    /// child, a legacy dedicated variant child, rows added/removed
    /// after spawn) are evicted so the respawn re-attaches the current
    /// set. `Ok(false)` = non-llamacpp lane or unresolvable routing:
    /// keep the legacy dedicated variant child.
    async fn llamacpp_variant_rides_base(
        &self,
        base: &str,
        stem: &str,
    ) -> Result<bool, SupervisionError> {
        use blazar_core::engine_kind::EngineKind;
        let store =
            Store::open(&self.dirs).map_err(|e| SupervisionError::Internal(anyhow!("{e}")))?;
        let Ok(Some(row)) = store.get_model(base) else {
            // Unknown base: the spawn path delivers the resolver's own
            // teaching (candidates list) - do not shadow it here.
            return Ok(false);
        };
        let overlay = self.cfg().overlay_for(base);
        // `Ok(None)` folds three cases - empty roster, manual mode, and
        // auto picking the already-active lane (for a GGUF model on the
        // default llamacpp daemon that is llamacpp itself, the single
        // most common production shape). Only a routed llamacpp pick,
        // or an active llamacpp engine with its lane row installed,
        // rides; everything else keeps the legacy variant child.
        let routed_llamacpp = match self.resolve_routed_engine(&store, &overlay, &row) {
            Ok(Some((engine, _))) => engine.kind() == EngineKind::LlamaCpp,
            Ok(None) => {
                self.engine.kind() == EngineKind::LlamaCpp
                    && store
                        .list_engines()
                        .is_ok_and(|rows| rows.iter().any(|e| e.kind == EngineKind::LlamaCpp))
            }
            // A bad pin or an unserved format: the spawn will teach
            // about it - legacy variant-child behavior.
            Err(_) => false,
        };
        if !routed_llamacpp {
            return Ok(false);
        }
        let rows = store
            .list_loras(Some(base))
            .map_err(|e| SupervisionError::Internal(anyhow!("{e}")))?;
        Self::resolve_lora_lane(&rows, base, Some(stem))?;
        // Consolidate: every llama.cpp resident of this base whose argv
        // adapter set does not match the CURRENT store rows gets evicted
        // (collect first - the dashmap shard read-ref must never live
        // across `evict`'s await points). The respawn attaches all rows,
        // and the gateway's per-request stamp selects the stem on it.
        let want: std::collections::BTreeSet<String> =
            rows.iter().map(|l| l.path.clone()).collect();
        let stale: Vec<String> = self
            .instances
            .iter()
            .filter(|entry| {
                let inst = entry.value();
                model_of_key(entry.key()) == base
                    && inst.kind == EngineKind::LlamaCpp
                    && Self::llamacpp_argv_lora_paths(&inst.argv)
                        .into_iter()
                        .collect::<std::collections::BTreeSet<String>>()
                        != want
            })
            .map(|entry| entry.key().clone())
            .collect();
        for key in &stale {
            tracing::info!(
                model = base,
                "lora variant +{stem} requested - respawning drifted-adapter instance \
                 {key} to attach the current store rows (one child serves base and \
                 variants)"
            );
            self.evict(key).await.map_err(|e| {
                SupervisionError::Internal(anyhow!("pre-lora evict failed for {key}: {e}"))
            })?;
        }
        Ok(true)
    }

    /// Hot-attach (or detach) a `LoRA` adapter on a *resident* base child
    /// without a respawn. sglang exposes admin endpoints
    /// `/load_lora_adapter` / `/unload_lora_adapter` (probe-verified in
    /// 0.5.21); llama.cpp reconciles scales over the spawn-loaded set via
    /// GET + POST `/lora-adapters` (adapter FILES themselves load only at
    /// spawn). The verdict string is user-facing (CLI prints it).
    /// Other lanes, missing residents, and adapter-less spawns defer to
    /// the next spawn; store rows are the source of truth and every
    /// spawn already attaches all of them.
    #[allow(clippy::too_many_lines)]
    pub async fn lora_hot_attach(
        &self,
        model: &str,
        attach: bool,
        lora_name: &str,
        lora_path: &str,
    ) -> Result<String, String> {
        use blazar_core::engine_kind::EngineKind;
        let mut target: Option<(blazar_core::Endpoint, Option<String>, String)> = None;
        // llama.cpp lane capture: (endpoint, auth, key, argv) - the
        // reconcile below needs the spawn argv to know which adapter
        // files the child actually loaded.
        let mut llama_target: Option<(blazar_core::Endpoint, Option<String>, String, Vec<String>)> =
            None;
        let mut deferred = String::from(
            "model not resident - the next spawn attaches the store row automatically",
        );
        for entry in &self.instances {
            if model_of_key(entry.key()) != model {
                continue;
            }
            let inst = entry.value();
            if inst.kind == EngineKind::LlamaCpp {
                if llama_target.is_none() {
                    llama_target = Some((
                        inst.endpoint.clone(),
                        inst.auth.clone(),
                        entry.key().clone(),
                        inst.argv.clone(),
                    ));
                }
                continue;
            }
            if inst.kind != EngineKind::Sglang {
                deferred = format!(
                    "resident {} child bakes adapters into its spawn argv - the next \
                     respawn attaches the store row",
                    inst.kind.as_str()
                );
                continue;
            }
            if !inst.argv.windows(2).any(|w| w[0] == "--enable-lora") {
                deferred = format!(
                    "resident child {key} predates adapters (no --enable-lora) - \
                     `blazar stop {model}` then re-request attaches them now",
                    key = entry.key()
                );
                continue;
            }
            target = Some((
                inst.endpoint.clone(),
                inst.auth.clone(),
                entry.key().clone(),
            ));
            break;
        }
        // llama.cpp lane: adapter FILES load only at spawn, but POST
        // /lora-adapters reconciles scales over the loaded set by argv
        // index (ids absent from the body deactivate to 0.0). GET first
        // to map each loaded path to its engine id, then POST every
        // store row that is loaded, at its row scale - the dense-spawn
        // posture, without a respawn.
        if target.is_none()
            && let Some((endpoint, auth, key, argv)) = llama_target
        {
            let loaded = Self::llamacpp_argv_lora_paths(&argv);
            if loaded.is_empty() {
                return Ok(format!(
                    "resident llamacpp child {key} was spawned without adapters - \
                     `blazar stop {model}` then re-request attaches the store rows now"
                ));
            }
            let (client, base) = child_dial(&endpoint);
            let mut get = client
                .get(format!("{base}/lora-adapters"))
                .timeout(std::time::Duration::from_secs(30));
            if let Some(secret) = &auth {
                get = get.bearer_auth(secret);
            }
            let resp = get
                .send()
                .await
                .map_err(|e| format!("child GET /lora-adapters failed: {e}"))?;
            if !resp.status().is_success() {
                return Err(format!(
                    "child GET /lora-adapters answered {}: {}",
                    resp.status(),
                    resp.text().await.unwrap_or_default()
                ));
            }
            let ids: Vec<(String, i64)> = resp
                .json::<serde_json::Value>()
                .await
                .map_err(|e| format!("child /lora-adapters body unreadable: {e}"))?
                .as_array()
                .map(|entries| {
                    entries
                        .iter()
                        .filter_map(|e| {
                            // b11982+ keys the file as "path" (older
                            // builds said "name"); accept both.
                            let loaded = e
                                .get("path")
                                .or_else(|| e.get("name"))
                                .and_then(serde_json::Value::as_str)?;
                            Some((loaded.to_string(), e.get("id")?.as_i64()?))
                        })
                        .collect()
                })
                .unwrap_or_default();
            let rows = Store::open(&self.dirs)
                .map_err(|e| format!("store unavailable: {e}"))?
                .list_loras(Some(model))
                .map_err(|e| format!("store lora rows unreadable: {e}"))?;
            let request_path = std::path::Path::new(lora_path);
            let requested_loaded = loaded.iter().any(|p| {
                p == lora_path
                    || std::path::Path::new(p)
                        .file_name()
                        .is_some_and(|n| n == request_path.file_name().unwrap_or_default())
                    // callers that omit the path still match by stem
                    || (lora_path.is_empty()
                        && std::path::Path::new(p)
                            .file_stem()
                            .is_some_and(|s| s == lora_name))
            });
            if attach && !requested_loaded {
                return Ok(format!(
                    "resident llamacpp child {key} cannot hot-load new adapter files - \
                     llama.cpp bakes them into the spawn; `blazar stop {model}` then \
                     re-request attaches the row now (resident loaded set: {})",
                    Self::llamacpp_loaded_set_brief(&ids)
                ));
            }
            if !attach && !requested_loaded {
                return Ok(format!(
                    "adapter {lora_name} not loaded on resident {key} - nothing to detach \
                     (resident loaded set: {})",
                    Self::llamacpp_loaded_set_brief(&ids)
                ));
            }
            let reconcile: Vec<serde_json::Value> = rows
                .iter()
                .filter_map(|row| {
                    let id = ids
                        .iter()
                        .find(|(p, _)| p == &row.path)
                        .map(|(_, id)| *id)?;
                    Some(serde_json::json!({"id": id, "scale": row.scale}))
                })
                .collect();
            let mut post = client
                .post(format!("{base}/lora-adapters"))
                .json(&reconcile)
                .timeout(std::time::Duration::from_secs(120));
            if let Some(secret) = &auth {
                post = post.bearer_auth(secret);
            }
            let resp = post
                .send()
                .await
                .map_err(|e| format!("child POST /lora-adapters failed: {e}"))?;
            let status = resp.status();
            let body: serde_json::Value = resp.json().await.unwrap_or(serde_json::Value::Null);
            if !status.is_success() {
                let detail = body
                    .get("message")
                    .or_else(|| body.get("error"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("no detail");
                return Err(format!(
                    "child POST /lora-adapters answered {status}: {detail}"
                ));
            }
            return Ok(format!(
                "hot: adapter {lora_name} {} resident {key} (scale reconcile over the \
                 spawn-loaded set)",
                if attach { "live on" } else { "detached from" }
            ));
        }
        let Some((endpoint, auth, key)) = target else {
            return Ok(deferred);
        };
        let (client, base) = child_dial(&endpoint);
        let (path, payload) = if attach {
            (
                "/load_lora_adapter",
                serde_json::json!({"lora_name": lora_name, "lora_path": lora_path}),
            )
        } else {
            (
                "/unload_lora_adapter",
                serde_json::json!({"lora_name": lora_name}),
            )
        };
        let mut req = client
            .post(format!("{base}{path}"))
            .json(&payload)
            .timeout(std::time::Duration::from_secs(120));
        if let Some(secret) = &auth {
            req = req.bearer_auth(secret);
        }
        let resp = req
            .send()
            .await
            .map_err(|e| format!("child {path} request failed: {e}"))?;
        let status = resp.status();
        let body: serde_json::Value = resp.json().await.unwrap_or(serde_json::Value::Null);
        if status.is_success() {
            Ok(format!(
                "hot: adapter {lora_name} {} resident {key}",
                if attach { "live on" } else { "detached from" }
            ))
        } else {
            let detail = body
                .get("message")
                .or_else(|| body.get("error"))
                .and_then(|v| v.as_str())
                .unwrap_or("no detail");
            Err(format!("child {path} answered {status}: {detail}"))
        }
    }

    /// LC1: bump the (prev, current) transition count. Bounded table;
    /// overflow arbitrarily evicts one entry (a dropped edge just means
    /// a missed preload opportunity, never a wrong spawn).
    /// Best-effort affinity record: pin this conversation to the replica
    /// that served it so the next turn hits its warm KV cache. At cap an
    /// arbitrary entry is evicted; the victim key is bound to an owned
    /// value BEFORE `remove` because an if-let binding would keep the
    /// iterator's shard read-lock alive through the body, and the write
    /// to that same shard self-deadlocks (dashmap shards lock per-shard).
    fn note_prefix_affinity(&self, pk: &PrefixKey, key: &str) {
        if !self.prefix_affinity.contains_key(&pk.convo) {
            if self.prefix_affinity.len() >= PREFIX_AFFINITY_CAP {
                let oldest = self.prefix_affinity.iter().next().map(|e| *e.key());
                if let Some(oldest) = oldest {
                    self.prefix_affinity.remove(&oldest);
                }
            }
            self.prefix_affinity.insert(pk.convo, key.to_string());
        }
    }

    fn note_transition(&self, name: &str) {
        // A serve is the prediction coming true: a resident that was a
        // predictive preload must not be treated as unused at evict.
        self.preload_awaiting_use.remove(name);
        let prev = {
            let mut last = self.last_requested.lock().unwrap();
            let prev = last.clone();
            *last = Some(name.to_string());
            prev
        };
        let Some(prev) = prev else { return };
        if prev == name {
            return;
        }
        let edge = (prev, name.to_string());
        if !self.transitions.contains_key(&edge) && self.transitions.len() >= TRANSITIONS_CAP {
            // Bind the victim BEFORE `remove`: an if-let binding keeps the
            // iterator's shard read-lock alive through the body, and a
            // write to the same shard self-deadlocks (dashmap shards).
            let victim = self.transitions.iter().next().map(|e| e.key().clone());
            if let Some(k) = victim {
                self.transitions.remove(&k);
            }
        }
        *self.transitions.entry(edge).or_insert(0) += 1;
    }

    /// LC1 negative feedback: halve every (prev -> model) transition
    /// count, dropping edges that fall to zero. Called only when a
    /// predictively-preloaded model reaches eviction without a single
    /// serve - the prediction was falsified, so the graph must learn.
    /// Halving (not clearing) lets a genuinely alternating workflow
    /// re-earn its preload on the next serve while a dead pattern fades
    /// out over a couple of idle ladders instead of resurrecting the
    /// model on every reaper tick.
    fn decay_transitions_to(&self, model: &str) {
        let mut decayed = 0usize;
        self.transitions.retain(|edge, count| {
            if edge.1 != model {
                return true;
            }
            decayed += 1;
            *count /= 2;
            *count > 0
        });
        tracing::info!(
            model,
            edges = decayed,
            "predictive preload unused: transitions decayed"
        );
    }

    /// Pick the instance key for a request: `"model"` when
    /// `replicas <= 1` (byte-identical legacy), else `"model#N"`.
    /// Order: prefix affinity -> new-conversation grows a fresh replica
    /// (own KV cache) -> anonymous traffic reuses an idle live replica,
    /// else grows while all live are busy -> least-loaded existing anyway
    /// (join its queue).
    fn replica_key(&self, name: &str, prefix: Option<PrefixKey>) -> String {
        if name == ROUTER_KEY {
            return name.to_string();
        }
        let replicas = self
            .cfg()
            .overlay_for(name)
            .replicas
            .unwrap_or(1)
            .clamp(1, MAX_REPLICAS);
        if replicas <= 1 {
            return name.to_string();
        }
        // (a) Sticky prefix: same conversation -> same warm cache.
        if let Some(pk) = prefix
            && let Some(hit) = self.prefix_affinity.get(&pk.convo)
        {
            let key = hit.value().clone();
            drop(hit);
            if let Some(inst) = self.instances.get(&key) {
                let state = *inst.state.read().expect("state lock");
                if matches!(state, InstanceState::Ready | InstanceState::Sleeping) {
                    return key;
                }
            }
        }
        // (b) Scan live replicas: least-loaded + highest replica index.
        // F8: while scanning, also score replicas that recently served the
        // same `sys` prefix class - a new conversation sharing the system
        // prompt coalesces onto the replica that already holds that KV.
        let mut best: Option<(String, i64)> = None;
        let mut scored: Option<(String, i64)> = None;
        let mut max_idx: u32 = 0;
        for e in &self.instances {
            let Some((model, idx)) = split_replica(e.key()) else {
                continue;
            };
            if model != name {
                continue;
            }
            max_idx = max_idx.max(idx);
            let state = *e.value().state.read().expect("state lock");
            if !matches!(state, InstanceState::Ready | InstanceState::Sleeping) {
                continue;
            }
            let load = e.value().in_flight.load(Ordering::SeqCst);
            if best.as_ref().is_none_or(|b| load < b.1) {
                best = Some((e.key().clone(), load));
            }
            if let Some(pk) = prefix
                && self
                    .sys_rings
                    .get(e.key())
                    .is_some_and(|ring| ring.contains(&pk.sys))
                && scored.as_ref().is_none_or(|sc| load < sc.1)
            {
                scored = Some((e.key().clone(), load));
            }
        }
        // (a2) Cache-aware coalesce: same system-prompt class, new
        // conversation -> the replica holding that prefix absorbs it
        // instead of growing a cold child - also when its slots are busy:
        // queueing on the warm holder beat spilling to a cold sibling in
        // both regimes measured live on 2026-11-24 (an 8-deep burst: 0.84 s
        // vs 1.9 s wall; a 24-deep burst: 1.51 s vs 2.58 s) because the
        // sibling pays the model load plus an uncached prefill and then
        // shares the same GPU.
        if let Some((key, _)) = scored {
            return key;
        }
        match (best, prefix.is_some()) {
            // A NEW conversation (prefix present, unpinned): give it its
            // own cold cache rather than polluting another replica's -
            // grow first, fall back to least-loaded at capacity.
            (Some(best), true) => {
                if max_idx < replicas {
                    return format!("{name}#{}", max_idx + 1);
                }
                return best.0;
            }
            // Anonymous traffic: an IDLE live replica absorbs it -
            // sequential single-user traffic never spawns a second child.
            (Some((key, load)), false) if load <= 0 => return key,
            // Anonymous + every live replica busy: scale out first so
            // distinct requests get their own KV cache instead of
            // queueing behind a warm one.
            (Some((key, _)), false) => {
                if max_idx < replicas {
                    return format!("{name}#{}", max_idx + 1);
                }
                return key; // at capacity: join the least-loaded queue
            }
            // (c) No live replica: scale out until `replicas` children.
            (None, _) => {
                if max_idx < replicas {
                    return format!("{name}#{}", max_idx + 1);
                }
            }
        }
        // (d) All slots exist but none ready (loading/error): join the
        // least-loaded one's queue rather than fail.
        let mut least: Option<(String, i64)> = None;
        for e in &self.instances {
            let Some((model, _)) = split_replica(e.key()) else {
                continue;
            };
            if model != name {
                continue;
            }
            let load = e.value().in_flight.load(Ordering::SeqCst);
            if least.as_ref().is_none_or(|b| load < b.1) {
                least = Some((e.key().clone(), load));
            }
        }
        least.map_or_else(|| format!("{name}#1"), |(key, _)| key)
    }

    /// The first copy of a replicated model (`m#2` and later -> `m#1`);
    /// `None` for the base copy itself and for unreplicated keys, which
    /// have nothing to fall back to.
    fn base_replica_key(key: &str) -> Option<String> {
        let (model, idx) = split_replica(key)?;
        (idx >= 2).then(|| format!("{model}#1"))
    }

    /// Errors a spilled request can retry on the base replica. Identity
    /// errors (model unknown, unsupported, fleet unreachable) would fail
    /// there too, so they surface unchanged.
    fn replica_may_fall_back(error: &SupervisionError) -> bool {
        !matches!(
            error,
            SupervisionError::ModelNotFound(_)
                | SupervisionError::UnsupportedModel(_)
                | SupervisionError::RpcEndpointsUnreachable(_)
        )
    }

    /// Load/wait core, keyed by INSTANCE key (model or model#N).
    ///
    /// Public for the gateway's crash-window respawn: when a forwarded
    /// request fails at the transport layer (child died mid-request),
    /// `proxy` re-ensures this exact lane detached and retries the
    /// forward once against the fresh child. Callers inside a request
    /// future MUST detach (`tokio::spawn` + await) - see the
    /// `ensure_detached` contract in `crate::proxy`.
    pub async fn ensure_key(&self, key: &str) -> Result<EngineRef, SupervisionError> {
        self.ensure_key_opts(key, false).await
    }

    /// Captive ensure: a load that must never evict resident models to
    /// make room for itself. Under admission pressure the spawn refuses
    /// (`AllSlotsBusy`) instead of selecting a victim - callers treat
    /// that as "side load skipped", not a hard failure. The fast paths
    /// (resident instance, in-flight load join) are identical to
    /// [`Self::ensure_key`].
    pub async fn ensure_key_captive(&self, key: &str) -> Result<EngineRef, SupervisionError> {
        self.ensure_key_opts(key, true).await
    }

    /// Hold a caller while the lane it asks for is under triage, so the
    /// fast path cannot hand out the endpoint that is being settled.
    async fn wait_for_triage(&self, key: &str) {
        let settling = self.triage.get(key).map(|live| live.clone());
        if let Some(settling) = settling {
            settling.join().await;
        }
    }

    /// Settle a lane whose child transport just failed and hand back a
    /// lane that is known good to retry on.
    ///
    /// A transport failure is the FIRST evidence of a crash: it lands
    /// while the child is still listed `Ready`, usually before the
    /// process has exited. Re-ensuring the key in that window hands the
    /// retry the same dead endpoint - 171 instant 502s were measured in
    /// one such window, one per concurrent request. So the first caller
    /// triages the lane and every concurrent caller joins that triage:
    ///
    /// * the child exited - it is reaped here and the key respawns;
    /// * the child lives but its endpoint refuses connections - it is
    ///   evicted and the key respawns, counted toward the circuit
    ///   breaker like any other unclean death;
    /// * the endpoint still accepts - the failure was transient and the
    ///   retry runs on the same lane, which keeps its other streams.
    ///
    /// `failed_endpoint` names the instance the caller actually talked
    /// to: a lane that a fresh replica already replaced is left alone.
    /// Callers inside a request future MUST detach - see
    /// [`Self::ensure_key`].
    pub async fn revive_lane(
        &self,
        key: &str,
        failed_endpoint: &Endpoint,
    ) -> Result<EngineRef, SupervisionError> {
        let suspect = match self.instances.get(key) {
            Some(live)
                if live.endpoint == *failed_endpoint
                    && matches!(
                        *live.state.read().expect("state lock"),
                        InstanceState::Ready | InstanceState::Sleeping
                    ) =>
            {
                Some(live.clone())
            }
            _ => None,
        };
        let Some(suspect) = suspect else {
            return self.ensure_key(key).await;
        };
        // The election is synchronous: the entry guard never crosses an
        // await, it dies with this expression.
        let election = match self.triage.entry(key.to_string()) {
            dashmap::mapref::entry::Entry::Vacant(vacant) => {
                let started = Arc::new(LaneTriage::new());
                vacant.insert(started.clone());
                Ok(started)
            }
            dashmap::mapref::entry::Entry::Occupied(occupied) => Err(occupied.get().clone()),
        };
        let triage = match election {
            Err(settling) => {
                settling.join().await;
                return self.ensure_key(key).await;
            }
            Ok(triage) => triage,
        };
        let guard = TriageGuard {
            sup: self,
            key,
            triage,
        };
        let began = Instant::now();
        let verdict = settle_lane(&suspect, began, settle_budget(self.shutdown_grace)).await;
        match verdict {
            LaneVerdict::Exited(status) => self.reap_exited(&suspect, status),
            LaneVerdict::Unresponsive => {
                tracing::warn!(
                    model = %suspect.name,
                    settle = ?began.elapsed(),
                    "lane stopped accepting requests while its child was still running; evicting it before the respawn"
                );
                if self
                    .instances
                    .get(key)
                    .is_some_and(|live| Arc::ptr_eq(&live, &suspect))
                {
                    if let Err(e) = self.evict(key).await {
                        tracing::warn!(model = %suspect.name, "evict of the unresponsive lane failed: {e:#}");
                    }
                    // A clean evict clears the crash history, but this
                    // death was not clean: the respawn counts toward the
                    // breaker.
                    self.unclean_dead.insert(suspect.name.clone(), ());
                }
            }
            LaneVerdict::Serving => {
                tracing::info!(
                    model = %suspect.name,
                    "lane accepted a connection after a transport failure; retrying on it"
                );
            }
            LaneVerdict::Gone => {}
        }
        // The mark must be gone before the respawn, or the respawn waits
        // on its own triage.
        drop(guard);
        self.ensure_key(key).await
    }

    async fn ensure_key_opts(
        &self,
        key: &str,
        captive: bool,
    ) -> Result<EngineRef, SupervisionError> {
        self.wait_for_triage(key).await;
        // Fast path: running (or sleeping - the child wakes on traffic).
        if let Some(inst) = self.instances.get(key) {
            let snapshot = (
                *inst.state.read().expect("state lock"),
                inst.last_used.read().expect("idle lock").elapsed(),
            );
            if matches!(snapshot.0, InstanceState::Ready | InstanceState::Sleeping) {
                let was_sleeping = snapshot.0 == InstanceState::Sleeping;
                let live = inst.clone();
                drop(inst);
                *live.last_used.write().expect("idle lock") = Instant::now();
                if was_sleeping {
                    *live.state.write().expect("state lock") = InstanceState::Ready;
                    self.bus.publish(BlazarEvent::InstanceStateChanged {
                        name: key.to_string(),
                        state: InstanceState::Ready,
                    });
                }
                return Ok(self.engine_ref(key, &live));
            }
        }

        // Circuit breaker.
        if let Some(ts) = self.restarts.get(key) {
            let recent = ts
                .iter()
                .filter(|t| t.elapsed() < self.circuit_window)
                .count();
            if recent > self.max_restarts {
                return Err(SupervisionError::CircuitOpen(key.to_string()));
            }
        }

        // Join an in-flight load.
        if let Some(existing) = self.loading.get(key).map(|l| l.clone()) {
            drop(existing);
            let notify = self.loading.get(key).map(|l| l.clone());
            if let Some(n) = notify {
                let notified = n.notified();
                // Re-check results after registering interest.
                if let Some(res) = self.load_results.get(key) {
                    return clone_load_result(res.value(), key);
                }
                notified.await;
                if let Some(res) = self.load_results.get(key) {
                    return clone_load_result(res.value(), key);
                }
                // Loader finished between checks.
                if let Some(inst) = self.instances.get(key) {
                    return Ok(self.engine_ref(key, inst.value()));
                }
                return Err(SupervisionError::Internal(anyhow!(
                    "load of {key} vanished without result"
                )));
            }
        }

        // We are the loader.
        let notify = Arc::new(Notify::new());
        self.loading.insert(key.to_string(), notify.clone());
        // Cancellation safety: if THIS loader future is dropped before the
        // completion protocol below runs (the caller went away), parked
        // waiters would sleep forever on a Notify that never fires -
        // live-repro'd wedge (client timeout during cold spawn wedged every
        // later generate). The gateway detaches its loads, so this guard is
        // defense in depth for any other caller that can be dropped.
        let mut abort = LoadAbort {
            sup: self,
            key,
            notify: notify.clone(),
            armed: true,
        };
        let result = if self.cfg().router && key == ROUTER_KEY {
            self.spawn_router_instance().await
        } else if key == OPENAIHOST_KEY {
            self.spawn_openaihost_instance().await
        } else if captive {
            self.spawn_instance_captive(key).await
        } else {
            self.spawn_instance(key).await
        };
        // Waiters get a cloneable copy; the loader returns the typed error
        // itself (callers match on ModelLoadTimeout / CircuitOpen / ...).
        self.load_results
            .insert(key.to_string(), map_result(&result));
        notify.notify_waiters();
        // Give waiters a moment to drain, then clear loading state.
        tokio::time::sleep(Duration::from_millis(50)).await;
        self.loading.remove(key);
        self.load_results.remove(key);
        abort.armed = false;
        result
    }
}

/// Loader-protocol cancellation guard for [`Supervisor::ensure_key`]:
/// a loader dropped mid-spawn must wake parked waiters with a loud
/// error and clear the loading slot, never strand the Notify.
/// One-shot advisory: an NVIDIA box running a Vulkan llama.cpp engine
/// with NO CUDA engine installed is leaving ~18% first-token latency on
/// the table (live-measured, BENCHMARK.md 2026-09-11). Upstream ships no
/// Linux CUDA prebuilts, so the auto-overlay cannot fix this until the
/// overlay repo publishes - the in-tree build can, today. Once per
/// process; the dethrone guard in `register_engine_with_vendor` keeps an
/// installed CUDA engine from being silently replaced later.
fn advise_cuda_build(store: &Store, active: &blazar_core::store::EngineRow) {
    static ADVISED: AtomicBool = AtomicBool::new(false);
    if ADVISED.load(Ordering::Relaxed) {
        return;
    }
    if crate::engine::system_vendor_hint() != crate::engine::manifest::Vendor::Nvidia {
        return;
    }
    if active.kind != blazar_core::engine_kind::EngineKind::LlamaCpp
        || crate::engine::is_cuda_engine(&active.tag, &active.asset)
    {
        return;
    }
    let has_cuda = store.list_engines().is_ok_and(|rows| {
        rows.iter().any(|e| {
            e.kind == blazar_core::engine_kind::EngineKind::LlamaCpp
                && crate::engine::is_cuda_engine(&e.tag, &e.asset)
        })
    });
    if has_cuda {
        return; // CUDA installed but not active: a deliberate `engine use`
    }
    ADVISED.store(true, Ordering::Relaxed);
    tracing::warn!(
        "NVIDIA GPU with a Vulkan-only llama.cpp engine active - CUDA is ~18% faster on \
         first token here; build it once with: blazar engine build cuda"
    );
}

struct LoadAbort<'a> {
    sup: &'a Supervisor,
    key: &'a str,
    notify: Arc<Notify>,
    armed: bool,
}

impl Drop for LoadAbort<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        self.sup.load_results.insert(
            self.key.to_string(),
            Err(Arc::new(SupervisionError::Internal(anyhow!(
                "load cancelled before completion (loader dropped mid-spawn)"
            )))),
        );
        self.notify.notify_waiters();
        self.sup.loading.remove(self.key);
        self.sup.load_results.remove(self.key);
    }
}

/// A lane whose child transport failed while it still read `Ready`, under
/// triage by the caller that reported the failure first. Every later
/// caller of the key waits on the same mark.
struct LaneTriage {
    settled: Notify,
    done: AtomicBool,
}

impl LaneTriage {
    fn new() -> Self {
        Self {
            settled: Notify::new(),
            done: AtomicBool::new(false),
        }
    }

    async fn join(&self) {
        loop {
            let settled = self.settled.notified();
            tokio::pin!(settled);
            // Register before re-reading `done`: the settle can land
            // between the two without being missed.
            settled.as_mut().enable();
            if self.done.load(Ordering::Acquire) {
                return;
            }
            settled.await;
        }
    }
}

/// Ends a triage when its leader returns or is cancelled, and wakes every
/// joiner. The cleanup is synchronous, so the mark can never outlive the
/// leader's future.
struct TriageGuard<'a> {
    sup: &'a Supervisor,
    key: &'a str,
    triage: Arc<LaneTriage>,
}

impl Drop for TriageGuard<'_> {
    fn drop(&mut self) {
        self.sup
            .triage
            .remove_if(self.key, |_, live| Arc::ptr_eq(live, &self.triage));
        self.triage.done.store(true, Ordering::Release);
        self.triage.settled.notify_waiters();
    }
}

/// What the triage leader learned about a lane whose transport failed.
enum LaneVerdict {
    /// The child process exited while it was still listed `Ready`.
    Exited(std::process::ExitStatus),
    /// The child is alive but its endpoint no longer accepts connections.
    Unresponsive,
    /// The endpoint still accepts connections: the failure was transient.
    Serving,
    /// The lane was replaced or evicted by someone else while settling.
    Gone,
}

/// How long a failing child was observed to take from its first transport
/// failure to its exit (measured on a swapping host). The kernel keeps
/// completing handshakes on a listen socket until the process is gone, so
/// a listener that accepts before this point proves nothing yet.
const EXIT_SETTLE_FLOOR: Duration = Duration::from_millis(250);

/// How long the triage leader gives a failing child to exit. Derived from
/// the shutdown grace (a child that has not exited by then is treated as
/// hung and evicted) and clamped to a band that starts at the measured
/// exit floor. The budget is only spent in full on a hung child: an exit
/// ends the triage the moment it lands, a live listener [`EXIT_SETTLE_FLOOR`].
fn settle_budget(shutdown_grace: Duration) -> Duration {
    (shutdown_grace / 4).clamp(EXIT_SETTLE_FLOOR, Duration::from_secs(2))
}

/// One connection attempt against the lane's endpoint within `budget`.
async fn endpoint_accepts(endpoint: &Endpoint, budget: Duration) -> bool {
    match endpoint {
        Endpoint::Tcp { host, port } => tokio::time::timeout(
            budget,
            tokio::net::TcpStream::connect((host.as_str(), *port)),
        )
        .await
        .is_ok_and(|connected| connected.is_ok()),
        Endpoint::Unix { socket } => {
            #[cfg(unix)]
            {
                tokio::time::timeout(budget, tokio::net::UnixStream::connect(socket))
                    .await
                    .is_ok_and(|connected| connected.is_ok())
            }
            #[cfg(not(unix))]
            {
                let _ = (socket, budget);
                false
            }
        }
    }
}

/// Settle one suspect lane: poll its child for the exit and probe its
/// listener until the child exits, the listener proves it outlived the
/// exit floor, or the budget runs out on a listener that refuses.
async fn settle_lane(suspect: &Instance, began: Instant, budget: Duration) -> LaneVerdict {
    let floor = EXIT_SETTLE_FLOOR.min(budget);
    loop {
        let exited = {
            let mut child = suspect.child.lock().await;
            if !matches!(
                *suspect.state.read().expect("state lock"),
                InstanceState::Ready | InstanceState::Sleeping
            ) {
                return LaneVerdict::Gone;
            }
            // A poll error is not evidence of an exit: keep settling.
            child.try_status().ok().flatten()
        };
        if let Some(status) = exited {
            return LaneVerdict::Exited(status);
        }
        let accepts = endpoint_accepts(&suspect.endpoint, Duration::from_millis(500)).await;
        let elapsed = began.elapsed();
        if elapsed >= floor && accepts {
            return LaneVerdict::Serving;
        }
        if elapsed >= budget && !accepts {
            return LaneVerdict::Unresponsive;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
}

/// Routed (engine, tag) pick for a model row: `Ok(None)` = serve with the
/// global active engine.
type RoutedPick = Result<Option<(Arc<dyn Engine>, String)>, String>;

impl Supervisor {
    #[allow(clippy::unused_self)] // symmetrical with future instance methods
    fn engine_ref(&self, key: &str, inst: &Instance) -> EngineRef {
        EngineRef {
            name: inst.name.clone(),
            key: key.to_string(),
            kind: inst.kind,
            endpoint: inst.endpoint.clone(),
            auth: inst.auth.clone(),
            model_path: inst.model.path.clone(),
        }
    }

    /// Mint a per-child auth secret (child `--api-key` hardening).
    /// `--api-key-file` is the only private lane: the secret lives in a
    /// 0600 run-dir file, never on the child's `/proc` cmdline. An
    /// argv-only engine gets NO mint - `/proc/<pid>/cmdline` is
    /// world-readable, so `--api-key <secret>` guards nothing while
    /// exposing the secret to every local process. Engines with
    /// neither flag warn-skip (same contract as every other
    /// manifest-gated emission) instead of breaking the spawn.
    fn mint_child_auth(
        &self,
        key: &str,
        endpoint: &Endpoint,
        manifest: &crate::engine::manifest::Manifest,
        kind: blazar_core::engine_kind::EngineKind,
    ) -> Result<Option<ChildAuth>, SupervisionError> {
        let enabled = match self.cfg().child_auth {
            Some(v) => v,
            // Auto: TCP children are reachable by any local process;
            // UDS sockets already enforce filesystem permissions.
            None => matches!(endpoint, Endpoint::Tcp { .. }),
        };
        if !enabled {
            return Ok(None);
        }
        if !manifest.flags.contains("--api-key-file") && !manifest.flags.contains("--api-key") {
            // The remedy belongs to the CHILD's engine (a routed spawn may
            // differ from the daemon's global lane), hence the explicit
            // `kind` parameter.
            let remedy = match kind {
                blazar_core::engine_kind::EngineKind::MistralRs => {
                    "; run: blazar engine install --kind mistralrs"
                }
                blazar_core::engine_kind::EngineKind::SdCpp => {
                    "; sd-server ships no auth flag upstream - the child is loopback-only"
                }
                blazar_core::engine_kind::EngineKind::OpenAiHost => {
                    "; litert-lm ships no auth flag - the child is loopback-only"
                }
                _ => "; run: blazar engine update",
            };
            tracing::warn!(
                model = key,
                "child_auth: engine {} lacks --api-key/--api-key-file; child stays \
                 unauthenticated{remedy}",
                manifest.tag
            );
            return Ok(None);
        }
        if !manifest.flags.contains("--api-key-file") {
            // Only the argv flag exists. /proc/<pid>/cmdline is
            // world-readable on stock Linux, so `--api-key <secret>`
            // guards nothing while leaking the mint to every local
            // process. Refuse the pretend lane - the boundary stays
            // 127.0.0.1 + a random port, identical to engines with no
            // auth flag surface. A future engine update gaining
            // --api-key-file flips this to the keyfile lane with no
            // blazar-side change.
            tracing::info!(
                model = key,
                "child_auth: engine {} offers only --api-key (world-readable via /proc \
                 cmdline) - no mint; child boundary stays loopback + random port",
                manifest.tag
            );
            return Ok(None);
        }
        // Keyfile lane: entropy failure is a hard error, never a
        // silently weaker key.
        let mut raw = [0u8; 24];
        getrandom::fill(&mut raw)
            .map_err(|e| SupervisionError::Internal(anyhow!("child_auth entropy: {e}")))?;
        let mut secret = String::with_capacity(4 + raw.len() * 2);
        secret.push_str("plm_");
        for b in &raw {
            let _ = write!(secret, "{b:02x}");
        }
        let path = self.dirs.run_dir().join(format!("{key}.apikey"));
        std::fs::write(&path, &secret)
            .map_err(|e| SupervisionError::Internal(anyhow!("write {}: {e}", path.display())))?;
        // Owner-only bits are a unix concept; elsewhere the file keeps the
        // ACL it inherited from the run directory.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if let Err(e) = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))
            {
                tracing::warn!(target: "blazar::supervisor", error = %e, "apikey chmod 0600 failed");
            }
        }
        Ok(Some(ChildAuth {
            argv: vec!["--api-key-file".into(), path.display().to_string()],
            secret,
            keyfile: Some(path),
        }))
    }

    /// Router-mode spawn: ONE child, no `-m`, `--models-preset` INI
    /// generated from every loadable store model. Models whose GGUF
    /// metadata or manifest-gated profile fail to compile are SKIPPED
    /// with a warning - one bad model must not take the router down.
    #[allow(clippy::too_many_lines)]
    async fn spawn_router_instance(&self) -> Result<EngineRef, SupervisionError> {
        let store =
            Store::open(&self.dirs).map_err(|e| SupervisionError::Internal(anyhow!("{e}")))?;
        let models = store
            .list_models()
            .map_err(|e| SupervisionError::Internal(anyhow!("{e}")))?;
        let manifest = self.engine.capabilities();
        if !manifest.flags.contains("--models-preset") {
            // --models-preset is a llama-server router feature; no mistral.rs
            // or sglang build grows it, so the remedy forks on kind: a stale
            // llamacpp can update into it, anything else must switch lanes.
            let detail = if self.engine.kind() == blazar_core::engine_kind::EngineKind::LlamaCpp {
                format!(
                    "router mode: engine {} lacks --models-preset; run: blazar engine update",
                    manifest.tag
                )
            } else {
                format!(
                    "router mode is llama-server-only; engine {} is {} - switch with \
                     `blazar engine use <llamacpp-tag>` (see `blazar engine list`)",
                    manifest.tag,
                    self.engine.kind()
                )
            };
            return Err(SupervisionError::Internal(anyhow!("{detail}")));
        }
        self.dirs
            .ensure()
            .map_err(|e| SupervisionError::Internal(anyhow::anyhow!("runtime dirs ensure: {e}")))?;
        let data_dir_str = self.dirs.data_dir.to_string_lossy().into_owned();

        let input_cfg = self.cfg();
        let mut sections: Vec<(String, Vec<String>)> = Vec::new();
        let mut global: Vec<String> = Vec::new();
        for m in &models {
            let gguf = match blazar_core::read_metadata_file(std::path::Path::new(&m.path)) {
                Ok(g) => g,
                Err(e) => {
                    tracing::warn!(model = %m.name, "router preset skips model (gguf metadata): {e}");
                    continue;
                }
            };
            let overlay = self.cfg().overlay_for(&m.name);
            let loras: Vec<(String, f64)> = store
                .list_loras(Some(&m.name))
                .map_err(|e| SupervisionError::Internal(anyhow!("{e}")))?
                .into_iter()
                .map(|l| (l.path, l.scale))
                .collect();
            // Same shared draft resolver as `ensure`: a spec=auto router
            // must not silently drop catalog-paired models with a false
            // "not pulled" error. Router mode has no per-request spec
            // (the gateway rejects options.spec there), so resolution
            // is overlay -> config only.
            let mut spec_mode = resolve_spec_mode(None, overlay.spec.clone(), &self.cfg().spec);
            // F2 evidence consult: a `tune --spec-race` measurement on
            // this exact hardware beats the heuristic chain, but only
            // at the auto tier - explicit pins above stay immune.
            if spec_mode == "auto"
                && let Ok(receipts) = store.list_spec_receipts(&m.name, &manifest.tag)
            {
                let draft_available = matches!(
                    pick_draft(
                        &store,
                        &m.name,
                        "auto",
                        lane_for(self.engine.kind()),
                        Some(&m.path),
                    ),
                    DraftPick::Paired(_)
                );
                let dflash_available = matches!(
                    pick_draft(
                        &store,
                        &m.name,
                        "dflash",
                        lane_for(self.engine.kind()),
                        Some(&m.path),
                    ),
                    DraftPick::Paired(_)
                );
                if let Some((mode, ratio)) = best_measured_spec_mode(
                    &receipts,
                    &manifest.spec_types,
                    draft_available,
                    dflash_available,
                ) {
                    tracing::info!(
                        model = %m.name,
                        mode,
                        ratio,
                        "spec=auto resolved from tune --spec-race receipts"
                    );
                    spec_mode = mode.to_string();
                }
            }
            let draft_pick = pick_draft(
                &store,
                &m.name,
                &spec_mode,
                lane_for(self.engine.kind()),
                Some(&m.path),
            );
            warn_draft_skip(&m.name, &draft_pick, lane_for(self.engine.kind()));
            let draft_path = match draft_pick {
                DraftPick::Paired(p) => Some(p),
                _ => None,
            };
            let input = ProfileInput {
                spec_mode: &spec_mode,
                engine_kind: self.engine.kind(),
                sibling_devices: Vec::new(),
                auto_tensor_split: None,
                auto_tp_size: None,
                model_name: &m.name,
                instance_key: &m.name,
                model_path: &m.path,
                model_bytes: u64::try_from(m.bytes.max(0)).unwrap_or(u64::MAX),
                meta: blazar_core::ModelMeta::Gguf(&gguf),
                hardware: &self.hardware,
                config: &input_cfg,
                overlay: &overlay,
                loras: &loras,
                draft_path: draft_path.as_deref(),
                draft_gguf: None, // router preset: one child, no co-residency planning
                draft_hold_note: None,
                mmproj_path: m.mmproj_path.as_deref(),
                components: &component_args(&m.components),
                // router preset: every pulled model rides one child incl
                // VL rows - force the projector on regardless of policy
                mmproj_force: true,
                engine_tag: &manifest.tag,
                supported_flags: &manifest.flags,
                spec_types: &manifest.spec_types,
                cache_types: &manifest.cache_types,
                endpoint: Endpoint::Tcp {
                    host: "127.0.0.1".into(),
                    port: 0,
                },
                data_dir: &data_dir_str,
                // Router child serves N models - the merged global hint is
                // the only meaningful granularity here.
                cache_hit_rate: self.cache_hint.get(),
                resident_ram_mib: self
                    .instances
                    .iter()
                    .filter(|e| e.key() != &m.name)
                    .map(|e| u64::try_from(e.value().model.bytes.max(0)).unwrap_or(0))
                    .sum::<u64>()
                    / (1024 * 1024),
                device_hint: None, // router preset: no per-GPU scoping
                engine_census: self.hardware.gpus.clone(),
            };
            match profile::compile(
                &input,
                &blazar_core::TuningOverrides {
                    fa: self.cfg().flash_attention,
                    ..Default::default()
                },
            ) {
                Ok(p) => {
                    if global.is_empty() {
                        global.clone_from(&p.argv);
                    }
                    sections.push((m.name.clone(), p.argv));
                }
                Err(e) => {
                    tracing::warn!(model = %m.name, "router preset skips model (profile): {e}");
                }
            }
        }
        if sections.is_empty() {
            return Err(SupervisionError::Internal(anyhow!(
                "router mode: no loadable models (metadata or manifest failures for all pulled models)"
            )));
        }
        let ini = blazar_core::profile::generate_router_preset(&sections, &global);
        let ini_path = self.dirs.run_dir().join("router-preset.ini");
        std::fs::write(&ini_path, &ini).map_err(|e| {
            SupervisionError::Internal(anyhow!("write {}: {e}", ini_path.display()))
        })?;
        tracing::info!(
            ini = %ini_path.display(),
            models = sections.len(),
            "router preset generated"
        );

        let synthetic_model = blazar_core::ModelRow {
            name: ROUTER_KEY.to_string(),
            repo: String::new(),
            quant: String::new(),
            path: ini_path.display().to_string(),
            bytes: 0,
            sha256: None,
            mmproj_path: None,
            components: vec![],
            shards: 1,
            arch: None,
            params: None,
            ctx_train: None,
            pulled_at: 0,
            last_used_at: 0,

            license: None,
        };

        let mut auth_keyfile: Option<std::path::PathBuf> = None;
        let mut child_died_during_load = false;
        // Dying router child's log tail (see spawn_instance for rationale).
        let mut last_load_tail = String::new();
        for _attempt in 0..2 {
            let endpoint = self.pick_endpoint(ROUTER_KEY)?;
            // Child auth dies with the child: minted per attempt (same
            // keyfile path, so retries overwrite), removed when this
            // attempt or the whole spawn fails.
            let auth = match self.mint_child_auth(
                ROUTER_KEY,
                &endpoint,
                manifest,
                blazar_core::engine_kind::EngineKind::LlamaCpp,
            ) {
                Ok(a) => a,
                Err(e) => {
                    if let Some(p) = &auth_keyfile {
                        let _ = std::fs::remove_file(p);
                    }
                    return Err(e);
                }
            };
            if let Some(p) = auth.as_ref().and_then(|a| a.keyfile.clone()) {
                auth_keyfile = Some(p);
            }
            let mut argv: Vec<String> = Vec::new();
            match &endpoint {
                Endpoint::Tcp { host, port } => {
                    argv.extend([
                        "--host".into(),
                        host.clone(),
                        "--port".into(),
                        port.to_string(),
                    ]);
                }
                Endpoint::Unix { socket } => {
                    argv.extend(["--host".into(), socket.clone()]);
                }
            }
            argv.extend(["--models-preset".into(), ini_path.display().to_string()]);
            // NOTE: no front-level --slot-save-path - a CLI value cascades
            // to model children and would OVERRIDE their per-model INI
            // paths (verified live). Sessions stay per-model via the INI.
            if self.cfg().router_max_models > 0 {
                argv.extend([
                    "--models-max".into(),
                    self.cfg().router_max_models.to_string(),
                ]);
            }
            // Router LRU autoload: None keeps the upstream default (off).
            match self.cfg().models_autoload {
                Some(true) if manifest.flags.contains("--models-autoload") => {
                    argv.push("--models-autoload".into());
                }
                Some(true) => {
                    tracing::warn!(
                        "models_autoload set but engine {} lacks --models-autoload; run: blazar engine update",
                        manifest.tag
                    );
                }
                Some(false) if manifest.flags.contains("--no-models-autoload") => {
                    argv.push("--no-models-autoload".into());
                }
                Some(false) | None => {}
            }
            if let Some(a) = &auth {
                argv.extend(a.argv.iter().cloned());
            }
            self.remap_device_argv(&mut argv, ROUTER_KEY).await;
            // Router child is always llamacpp: announced fleet workers
            // ride it exactly like a dedicated spawn (same snapshot
            // discipline - one read per spawn attempt). Deliberately
            // NOT fit-gated (contrast the dedicated-spawn site): router
            // mode exists to serve MANY models through ONE process, so
            // its capacity IS the fleet pool.
            if self.cfg().fleet_enabled {
                let announced = self.fleet.snapshot_targets(
                    std::time::Instant::now(),
                    std::time::Duration::from_secs(self.cfg().fleet_ttl_secs),
                    &self.bus,
                );
                crate::fleet::merge_fleet_argv(&mut argv, &announced);
            }
            // Router spawn is single-process by construction: no
            // sharding, no pinning - empty per-spawn env.
            let mut child = self
                .engine
                .spawn(&argv, &endpoint, &[])
                .await
                .map_err(|e| {
                    if let Some(p) = &auth_keyfile {
                        let _ = std::fs::remove_file(p);
                    }
                    SupervisionError::spawn_failure(&e)
                })?;
            if let Ok(Some(status)) = child.try_status() {
                tracing::warn!(
                    router = ROUTER_KEY,
                    "router died at spawn ({status}); retrying"
                );
                let _ = child.kill().await;
                let _ = child.reap().await;
                continue;
            }
            let (health, child_died) = self
                .wait_healthy(self.engine.as_ref(), &endpoint, &mut child)
                .await;
            match health {
                Ok(()) => {
                    let pid = child.id().ok_or_else(|| {
                        SupervisionError::Internal(anyhow!(
                            "router child has no pid; refusing to track instance"
                        ))
                    })?;
                    if pid <= 1 {
                        if let Some(p) = &auth_keyfile {
                            let _ = std::fs::remove_file(p);
                        }
                        return Err(SupervisionError::Internal(anyhow!(
                            "router child pid {pid} is not a safe process-group id"
                        )));
                    }
                    let inst = Arc::new(Instance {
                        name: ROUTER_KEY.to_string(),
                        // the router child IS a llama-server process of
                        // the daemon-global engine build
                        engine_tag: self.engine.capabilities().tag.clone(),
                        kind: blazar_core::engine_kind::EngineKind::LlamaCpp,
                        endpoint,
                        state: std::sync::RwLock::new(InstanceState::Ready),
                        last_used: std::sync::RwLock::new(Instant::now()),
                        in_flight: AtomicI64::new(0),
                        keep_until: std::sync::RwLock::new(None),
                        bank_dirty: AtomicBool::new(false),
                        bank_save_streak: AtomicU32::new(0),
                        bank_save_surrendered: AtomicBool::new(false),
                        started_at: Instant::now(),
                        // router serves EVERY pulled model incl VL rows -
                        // the preset compile forces attach, so reflect it
                        projector: argv.windows(2).any(|w| w[0] == "-mm" || w[0] == "--mmproj"),
                        argv,
                        model: synthetic_model.clone(),
                        profile_ctx: 0,
                        capacity: blazar_core::profile::CapacityStatus::Compiled,
                        gpu: "router".to_string(),
                        device: None,
                        device_id: None,
                        kv_est_bytes: None,
                        warnings: Vec::new(),
                        // router: no single spec mode (per-section drafts)
                        spec_mode: String::new(),
                        draft: None,
                        settled_mib: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
                        host_rss_mib: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
                        auth: auth.as_ref().map(|a| a.secret.clone()),
                        child: tokio::sync::Mutex::new(child),
                        pid,
                    });
                    if let Err(e) = std::fs::write(
                        self.dirs.run_dir().join(format!("{ROUTER_KEY}.pid")),
                        pid.to_string(),
                    ) {
                        tracing::warn!(
                            "pid-file write failed for {ROUTER_KEY}: {e}; unclean-death detection degraded"
                        );
                    }
                    self.instances.insert(ROUTER_KEY.to_string(), inst);
                    if self.unclean_dead.remove(ROUTER_KEY).is_some() {
                        self.record_restart(ROUTER_KEY);
                    }
                    self.bus.publish(BlazarEvent::InstanceStateChanged {
                        name: ROUTER_KEY.to_string(),
                        state: InstanceState::Ready,
                    });
                    let inst = self.instances.get(ROUTER_KEY).expect("just inserted");
                    return Ok(self.engine_ref(ROUTER_KEY, inst.value()));
                }
                Err(e) => {
                    child_died_during_load |= child_died;
                    if child_died {
                        tracing::error!(router = ROUTER_KEY, "router died during load: {e:#}");
                    } else {
                        tracing::warn!(router = ROUTER_KEY, "router health check failed: {e:#}");
                    }
                    last_load_tail = child.tail_joined();
                    let _ = child.kill().await;
                    let _ = child.reap().await;
                }
            }
        }
        if let Some(p) = &auth_keyfile {
            let _ = std::fs::remove_file(p);
        }
        Err(if child_died_during_load {
            SupervisionError::EngineCrashed(format!(
                "{ROUTER_KEY}: {}",
                Self::tail_excerpt(&last_load_tail)
            ))
        } else {
            SupervisionError::ModelLoadTimeout(ROUTER_KEY.to_string())
        })
    }

    /// Spawn the single openaihost lane child (litert-lm serve): a
    /// registry-wide server, so ONE process serves every `.litertlm`
    /// bundle - the router-instance pattern minus the preset INI (the
    /// child reads its own registry, blazar never enumerates it into
    /// argv). The lane row is the newest installed openaihost engine;
    /// no row = the same teaching the typed router verdict carries.
    #[allow(clippy::too_many_lines)]
    async fn spawn_openaihost_instance(&self) -> Result<EngineRef, SupervisionError> {
        let store =
            Store::open(&self.dirs).map_err(|e| SupervisionError::Internal(anyhow!("{e}")))?;
        let engines = store
            .list_engines()
            .map_err(|e| SupervisionError::Internal(anyhow!("{e}")))?;
        let row = engines
            .iter()
            .filter(|r| r.kind == blazar_core::engine_kind::EngineKind::OpenAiHost)
            .max_by_key(|r| r.installed_at)
            .cloned();
        // The teaching text lives in one place: the typed lane verdict's
        // Display. Rebuilding it here (same roster shape) keeps the spawn
        // error and the router verdict byte-identical by construction.
        let row = row.ok_or_else(|| {
            use blazar_core::engine_kind::LaneError;
            let roster = engines
                .iter()
                .map(|r| format!("{} ({})", r.tag, r.kind))
                .collect::<Vec<_>>()
                .join(", ");
            SupervisionError::UnsupportedModel(LaneError::LitertUnserved { roster }.to_string())
        })?;
        let mut manifest: crate::engine::manifest::Manifest = serde_json::from_str(&row.manifest)
            .map_err(|e| {
            SupervisionError::Internal(anyhow!(
                "openaihost engine {} manifest decode: {e}",
                row.tag
            ))
        })?;
        manifest.anchor_server_path(&self.dirs.data_dir);
        let env: Vec<(String, String)> = self
            .cfg()
            .engine_env
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let adapter: Arc<dyn Engine> = Arc::new(crate::engine_impl::OpenAiHostEngine::with_env(
            manifest.clone(),
            env,
        ));

        // Synthetic lane row + profile: the child serves a registry, not
        // a model, so there is no per-model compile - the profile is the
        // lane shape (runtime-managed, no ctx/KV math) and the adapter's
        // build_argv owns the whole launch grammar.
        let synthetic_model = blazar_core::ModelRow {
            name: OPENAIHOST_KEY.to_string(),
            repo: String::new(),
            quant: String::new(),
            path: String::new(),
            bytes: 0,
            sha256: None,
            mmproj_path: None,
            components: vec![],
            shards: 1,
            arch: None,
            params: None,
            ctx_train: None,
            pulled_at: 0,
            last_used_at: 0,

            license: None,
        };
        let profile = blazar_core::Profile {
            argv: Vec::new(),
            warnings: Vec::new(),
            ctx: 0,
            gpu: "auto",
            vram_mib: self.hardware.total_vram_mib(),
            kv_est_bytes: None,
            ctx_autofit: None,
            capacity: blazar_core::profile::CapacityStatus::RuntimeManaged,
        };

        self.dirs
            .ensure()
            .map_err(|e| SupervisionError::Internal(anyhow::anyhow!("runtime dirs ensure: {e}")))?;
        let mut child_died_during_load = false;
        let mut last_load_tail = String::new();
        for _attempt in 0..2 {
            let endpoint = self.pick_endpoint(OPENAIHOST_KEY)?;
            // litert-lm has no auth flags: mint_child_auth warns and
            // returns None (loopback + random port boundary, sdcpp
            // precedent) - the gateway stays the only public face.
            let auth = self.mint_child_auth(
                OPENAIHOST_KEY,
                &endpoint,
                &manifest,
                blazar_core::engine_kind::EngineKind::OpenAiHost,
            )?;
            let mut argv = adapter.build_argv(&synthetic_model, &profile, &endpoint);
            if argv.is_empty() {
                // Unix endpoint: refuse with teaching (the adapter cannot
                // express the listen pair on a socket transport).
                return Err(SupervisionError::Internal(anyhow!(
                    "openaihost engines have no unix-socket transport; set child_transport = \
                     \"tcp\" in the blazar config"
                )));
            }
            if let Some(a) = &auth {
                argv.extend(a.argv.iter().cloned());
            }
            let mut child = adapter
                .spawn(&argv, &endpoint, &[])
                .await
                .map_err(|e| SupervisionError::spawn_failure(&e))?;
            if let Ok(Some(status)) = child.try_status() {
                tracing::warn!(
                    lane = OPENAIHOST_KEY,
                    "openaihost child died at spawn ({status}); retrying"
                );
                let _ = child.kill().await;
                let _ = child.reap().await;
                continue;
            }
            let (health, child_died) = self
                .wait_healthy(adapter.as_ref(), &endpoint, &mut child)
                .await;
            match health {
                Ok(()) => {
                    let pid = child.id().ok_or_else(|| {
                        SupervisionError::Internal(anyhow!(
                            "openaihost child has no pid; refusing to track instance"
                        ))
                    })?;
                    if pid <= 1 {
                        return Err(SupervisionError::Internal(anyhow!(
                            "openaihost child pid {pid} is not a safe process-group id"
                        )));
                    }
                    let inst = Arc::new(Instance {
                        name: OPENAIHOST_KEY.to_string(),
                        engine_tag: row.tag.clone(),
                        kind: blazar_core::engine_kind::EngineKind::OpenAiHost,
                        endpoint,
                        state: std::sync::RwLock::new(InstanceState::Ready),
                        last_used: std::sync::RwLock::new(Instant::now()),
                        in_flight: AtomicI64::new(0),
                        keep_until: std::sync::RwLock::new(None),
                        bank_dirty: AtomicBool::new(false),
                        bank_save_streak: AtomicU32::new(0),
                        bank_save_surrendered: AtomicBool::new(false),
                        started_at: Instant::now(),
                        // Registry-wide host: projector/draft vocabulary
                        // does not apply (the runtime owns multimodality
                        // and speculation inside the bundle).
                        projector: false,
                        argv,
                        model: synthetic_model,
                        profile_ctx: 0,
                        capacity: blazar_core::profile::CapacityStatus::RuntimeManaged,
                        gpu: "auto".to_string(),
                        device: None,
                        device_id: None,
                        kv_est_bytes: None,
                        warnings: Vec::new(),
                        spec_mode: String::new(),
                        draft: None,
                        settled_mib: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
                        host_rss_mib: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
                        auth: auth.as_ref().map(|a| a.secret.clone()),
                        child: tokio::sync::Mutex::new(child),
                        pid,
                    });
                    if let Err(e) = std::fs::write(
                        self.dirs.run_dir().join(format!("{OPENAIHOST_KEY}.pid")),
                        pid.to_string(),
                    ) {
                        tracing::warn!(
                            "pid-file write failed for {OPENAIHOST_KEY}: {e}; unclean-death detection degraded"
                        );
                    }
                    self.instances.insert(OPENAIHOST_KEY.to_string(), inst);
                    if self.unclean_dead.remove(OPENAIHOST_KEY).is_some() {
                        self.record_restart(OPENAIHOST_KEY);
                    }
                    self.bus.publish(BlazarEvent::InstanceStateChanged {
                        name: OPENAIHOST_KEY.to_string(),
                        state: InstanceState::Ready,
                    });
                    let inst = self.instances.get(OPENAIHOST_KEY).expect("just inserted");
                    return Ok(self.engine_ref(OPENAIHOST_KEY, inst.value()));
                }
                Err(e) => {
                    child_died_during_load |= child_died;
                    if child_died {
                        tracing::error!(
                            lane = OPENAIHOST_KEY,
                            "openaihost child died during load: {e:#}"
                        );
                    } else {
                        tracing::warn!(
                            lane = OPENAIHOST_KEY,
                            "openaihost health check failed: {e:#}"
                        );
                    }
                    last_load_tail = child.tail_joined();
                    let _ = child.kill().await;
                    let _ = child.reap().await;
                }
            }
        }
        Err(if child_died_during_load {
            SupervisionError::EngineCrashed(format!(
                "{OPENAIHOST_KEY}: {}",
                Self::tail_excerpt(&last_load_tail)
            ))
        } else {
            SupervisionError::ModelLoadTimeout(OPENAIHOST_KEY.to_string())
        })
    }

    /// Race the health poll against child liveness: a child that dies
    /// mid-load must fail the spawn IMMEDIATELY, carrying its last output
    /// lines - never keep polling a corpse for the full `model_load_timeout`
    /// (mislabeling an instant crash as a slow model load).
    /// Returns the health result plus `true` when the failure is child death.
    ///
    /// The engine passed in is the one that SPAWNED the child - for a
    /// routed spawn that is the target lane's adapter, not the daemon's
    /// global engine. Health contracts are engine-specific (llamacpp
    /// answers `{"status":"ok"}`; sglang answers a bare 200 with an
    /// empty body), so gating a routed child on the global engine's
    /// parser rejects a healthy child for the whole load window.
    async fn wait_healthy(
        &self,
        engine: &dyn Engine,
        endpoint: &Endpoint,
        child: &mut ChildHandle,
    ) -> (anyhow::Result<()>, bool) {
        let mut health = Box::pin(engine.health_check(
            endpoint,
            Supervisor::resolved_load_timeout(self.load_timeout_secs, engine.kind()),
        ));
        let mut liveness = Box::pin(async {
            loop {
                if let Ok(Some(status)) = child.try_status() {
                    return status;
                }
                tokio::time::sleep(std::time::Duration::from_millis(250)).await;
            }
        });
        let outcome = tokio::select! {
            res = &mut health => return (res, false),
            status = &mut liveness => status,
        };
        // Release the liveness coroutine's unique child borrow before
        // reading the tail.
        drop(health);
        drop(liveness);
        let tail = child.tail_joined();
        (
            Err(anyhow::anyhow!(
                "engine exited during load ({outcome}); last output: {tail}"
            )),
            true,
        )
    }

    /// Map `--device` names in argv from manifest-era (install-context)
    /// names to the names the SERVING child context enumerates. The two
    /// enumerations can differ (install ran from a shell; serving spawns
    /// from the daemon) and the child is the authority - a name it does
    /// not accept is fatal to it. Name still enumerated: keep. Same
    /// device re-enumerated under a different name: rewrite (identity =
    /// vendor/description overlap + `total_mib` proximity). No live
    /// counterpart: drop the pair (llama.cpp auto-picks) and warn.
    fn map_devices(
        argv: &[String],
        frozen: &[crate::engine::manifest::DeviceDesc],
        live: &[crate::engine::manifest::DeviceDesc],
    ) -> (Vec<String>, Vec<String>) {
        use crate::engine::manifest::DeviceDesc;
        fn same_device(a: &DeviceDesc, b: &DeviceDesc) -> bool {
            use crate::engine::manifest::Vendor;
            let mem_close = a.total_mib.abs_diff(b.total_mib) <= 64;
            let vendor_match = a.vendor() == b.vendor() && a.vendor() != Vendor::Other;
            let desc_overlap = !a.description.is_empty()
                && (a.description.contains(&b.description)
                    || b.description.contains(&a.description));
            (vendor_match || desc_overlap) && mem_close
        }
        let mut out = Vec::with_capacity(argv.len());
        let mut warnings = Vec::new();
        let mut i = 0;
        while i < argv.len() {
            if argv[i] == "--device"
                && let Some(name) = argv.get(i + 1)
            {
                if live.iter().any(|d| &d.name == name) {
                    out.push(argv[i].clone());
                    out.push(name.clone());
                } else {
                    let mapped = frozen
                        .iter()
                        .find(|d| &d.name == name)
                        .and_then(|old| live.iter().find(|l| same_device(old, l)));
                    if let Some(l) = mapped {
                        out.push(argv[i].clone());
                        out.push(l.name.clone());
                        warnings.push(format!(
                            "device {name} re-enumerated as {} in the serving child context; using it",
                            l.name
                        ));
                    } else {
                        let sees = live
                            .iter()
                            .map(|d| d.name.as_str())
                            .collect::<Vec<_>>()
                            .join(", ");
                        warnings.push(format!(
                            "device {name} not visible to the serving child (sees: {sees}); dropping --device, llama.cpp will auto-pick"
                        ));
                    }
                }
                i += 2;
                continue;
            }
            out.push(argv[i].clone());
            i += 1;
        }
        (out, warnings)
    }

    /// Validate/rewrite `--device` entries in argv against the serving
    /// child's own enumeration. No-ops when the argv has no devices or
    /// the engine cannot enumerate (old builds, listing failure).
    async fn remap_device_argv(&self, argv: &mut Vec<String>, who: &str) {
        if !argv.iter().any(|a| a == "--device") {
            return;
        }
        let Ok(Some(live)) = self.engine.enumerate_devices().await else {
            return;
        };
        let (mapped, warnings) =
            Self::map_devices(argv, &self.engine.capabilities().devices, &live);
        for w in &warnings {
            tracing::warn!(ctx = who, "device-map: {w}");
        }
        *argv = mapped;
    }

    /// One cohesive spawn path (model load -> profile -> capacity -> spawn ->
    /// health -> track); splitting it would thread six one-use locals.
    #[allow(clippy::too_many_lines)]
    /// Spawn by INSTANCE key (`model` or `model#N`, B1): everything
    /// user-facing resolves through `model_of_key`, everything
    /// instance-scoped (pidfile, socket, sessions dir, maps, events)
    /// uses the full key so replicas never collide.
    /// Resolve the engine that should serve THIS spawn (routing v1).
    ///
    /// Precedence: per-model pin (`[model_overrides."<name>"] engine =
    /// "<tag-or-kind>"`) > format route in auto mode > `None` (keep the
    /// daemon's global engine; manual mode is byte-identical to a Blazar
    /// built without routing). An `Err` carries teaching for pins that
    /// name nothing installed, or formats nothing installed can serve.
    fn resolve_routed_engine(
        &self,
        store: &Store,
        overlay: &blazar_core::config::ModelOverride,
        model: &blazar_core::store::ModelRow,
    ) -> RoutedPick {
        use blazar_core::engine_kind::EngineKind;

        let rows = store
            .list_engines()
            .map_err(|e| format!("list engines: {e}"))?;
        if rows.is_empty() {
            return Ok(None);
        }
        // Local adapter for an installed row: manifest decode + the
        // same re-root + env + staging wiring `serve()` uses, so a
        // routed spawn behaves exactly like a daemon booted on that
        // row.
        let adapter_for = |row: &blazar_core::store::EngineRow| -> Option<Arc<dyn Engine>> {
            // The audio lane is gateway-owned and lazy: it never enters
            // the supervised model-serving roster. A whisper row reaching
            // here means routing surfaced it - log the surface bug
            // loudly and treat the row as non-serving.
            if row.kind.is_lazy_lane() {
                tracing::error!(
                    "{} engine row reached the supervised-adapter path - the audio lane serves lazily through the /v1/audio endpoints; treating it as non-serving",
                    row.kind
                );
                return None;
            }
            let mut manifest: crate::engine::manifest::Manifest =
                serde_json::from_str(&row.manifest).ok()?;
            // Rows store data-dir-relative server paths: anchor back to
            // an absolute live path (legacy absolute rows re-root, the
            // relative invariant joins the data dir) so the spawn never
            // execs the storage form raw.
            manifest.anchor_server_path(&self.dirs.data_dir);
            let env: Vec<(String, String)> = self
                .cfg()
                .engine_env
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            Some(match row.kind {
                EngineKind::MistralRs => {
                    Arc::new(crate::engine_impl::MistralRsEngine::with_staging(
                        manifest,
                        env,
                        Some(self.dirs.run_dir().join("mistralrs-staging")),
                    ))
                }
                EngineKind::Sglang => {
                    Arc::new(crate::engine_impl::SglangEngine::with_env(manifest, env))
                }
                EngineKind::Vllm => {
                    Arc::new(crate::engine_impl::VllmEngine::with_env(manifest, env))
                }
                EngineKind::Mlx => Arc::new(crate::engine_impl::MlxEngine::with_env(manifest, env)),
                EngineKind::OpenAiHost => Arc::new(crate::engine_impl::OpenAiHostEngine::with_env(
                    manifest, env,
                )),
                EngineKind::LlamaCpp => {
                    Arc::new(crate::engine_impl::LlamaCppEngine::with_env(manifest, env))
                }
                EngineKind::SdCpp => {
                    Arc::new(crate::engine_impl::SdCppEngine::with_env(manifest, env))
                }
                // Unreachable: the lazy-lane guard above returns early
                // (whisper transcription, piper/kokoro synthesis).
                EngineKind::Whisper
                | EngineKind::Piper
                | EngineKind::Kokoro
                | EngineKind::SpeechCpp => return None,
            })
        };
        let roster = || {
            rows.iter()
                .map(|r| format!("{} ({})", r.tag, r.kind.as_str()))
                .collect::<Vec<_>>()
                .join(", ")
        };

        // Capability-lane pin from a previous unknown-architecture
        // rescue: without a user overlay pin, the learned pin routes
        // straight back to the lane that last served this model. A pin
        // whose lane was removed (blazar engine rm) is dropped and
        // routing falls through to the normal resolver.
        if overlay.engine.is_none() {
            let pinned = self
                .capability_pins
                .lock()
                .expect("capability pins lock")
                .get(&model.name)
                .cloned();
            if let Some(tag) = pinned {
                if let Some(row) = rows.iter().find(|r| r.tag == tag) {
                    // A lane the daemon itself marked superseded (every
                    // rescued architecture now ships in a mainstream
                    // lane) must not keep holding the model: drop the
                    // learned pin and let the normal resolver prefer
                    // the newer mainstream lane.
                    let superseded =
                        serde_json::from_str::<crate::engine::manifest::Manifest>(&row.manifest)
                            .ok()
                            .and_then(|m| m.superseded_by);
                    if let Some(coverer) = superseded {
                        self.capability_pins
                            .lock()
                            .expect("capability pins lock")
                            .remove(&model.name);
                        tracing::info!(
                            model = %model.name,
                            tag = %tag,
                            coverer = %coverer,
                            "capability pin dropped - the rescued architectures now ship in a mainstream lane; routing normally"
                        );
                    } else if let Some(adapter) = adapter_for(row) {
                        tracing::info!(
                            model = %model.name,
                            engine = %row.tag,
                            "capability pin: spawn reuses the lane that rescued this model"
                        );
                        return Ok(Some((adapter, row.tag.clone())));
                    }
                } else {
                    self.capability_pins
                        .lock()
                        .expect("capability pins lock")
                        .remove(&model.name);
                    tracing::warn!(
                        model = %model.name,
                        tag = %tag,
                        "capability pin target no longer installed - routing normally"
                    );
                }
            }
        }

        // Shared decision (core `serving_lane`) - the gateway consults
        // the SAME function to predict the serving lane for per-child
        // protocol quirks, so supervisor and gateway can never disagree.
        // Lane class carries fork provenance so a capability shim never
        // shadows a mainstream build for overlapping architectures.
        let installed: Vec<(String, EngineKind, blazar_core::engine_kind::LaneClass)> = rows
            .iter()
            .map(|r| (r.tag.clone(), r.kind, r.lane_class()))
            .collect();
        let safetensors = std::path::Path::new(&model.path).is_dir();
        let shape = blazar_core::engine_kind::FormatShape {
            diffusion: model.has_component_set(),
            shards: blazar_core::engine_kind::ShardFormat::detect(
                safetensors,
                model.is_quantized_safetensors(),
                model.is_mlx(),
                model.is_litert_bundle(),
            ),
        };
        // Workload-aware policy derivation (same core fn the gateway's
        // /api/plan prediction consults, so the two can never disagree):
        // the model's measured usage mix over the evidence window
        // overrides the configured policy when one signal class
        // dominates. Thin or unreadable evidence keeps the configured
        // policy - derivation never guesses.
        let configured_policy = self.cfg().engine_routing.policy;
        let policy_decision = blazar_core::routing_policy::derive_policy_from_store(
            store,
            configured_policy,
            self.cfg().engine_routing.workload_aware,
            &model.name,
        );
        if policy_decision.derived {
            tracing::info!(
                model = %model.name,
                from = ?configured_policy,
                to = ?policy_decision.policy,
                reason = %policy_decision.reason,
                "workload-aware routing derived a policy from measured usage"
            );
        }
        let Some((tag, _kind)) = blazar_core::engine_kind::serving_lane(
            self.cfg().engine_routing.mode,
            policy_decision.policy,
            overlay.engine.as_deref(),
            shape,
            self.engine.kind(),
            &installed,
        )?
        else {
            // Manual mode, or auto picked the already-active lane.
            return Ok(None);
        };
        let row = rows.iter().find(|r| r.tag == tag).ok_or_else(|| {
            format!(
                "routing picked {tag:?} but its row vanished - roster: {}",
                roster()
            )
        })?;
        adapter_for(row)
            .map(|a| Some((a, row.tag.clone())))
            .ok_or_else(|| {
                format!(
                    "engine {tag:?}: manifest undecodable - reinstall it (blazar engine install)"
                )
            })
    }

    /// Effective weights bytes for planning. Dir rows re-measure from
    /// disk: a row adopted mid-download froze a partial size and
    /// reconcile only heals at boot, while engine updates and manual
    /// copies can change a dir between boots. Measurement is an accuracy
    /// upgrade, never a refusal - unreadable/empty dirs fall back to the
    /// stored row bytes. File rows (GGUF, mmproj) pass through as-is.
    fn measured_model_bytes(model: &ModelRow) -> u64 {
        let row_bytes = u64::try_from(model.bytes.max(0)).unwrap_or(u64::MAX);
        let path = std::path::Path::new(&model.path);
        if !path.is_dir() {
            return row_bytes;
        }
        match blazar_core::hfmeta::root_safetensors_bytes(path) {
            Some(measured) if measured != row_bytes => {
                tracing::warn!(
                    model = %model.name,
                    row_bytes,
                    measured,
                    "dir row bytes drifted from disk - planning on measured bytes \
                     (reconcile rewrites the row at next boot)"
                );
                measured
            }
            _ => row_bytes,
        }
    }

    /// Adapter set for a spawn: dense lanes load every attached row
    /// (`blazar lora add` = always-on, the pre-variant semantics); an
    /// on-demand `model+adapter` lane loads ONLY the named row so the
    /// adapted child coexists with the dense one as a separate instance.
    /// The suffix names the adapter by FILE NAME (a dotted name like
    /// `anonymizer-1.7b` addresses the whole name) or by STEM
    /// shorthand (`anonymizer-1`); unknown or duplicated
    /// suffixes are teaching errors, never silent drops. A resolved row
    /// whose adapter vanished from disk is likewise refused here -
    /// passing it downstream would surface as an engine-side load
    /// failure (child crash-loop), not a repairable message.
    fn resolve_lora_lane(
        rows: &[blazar_core::LoraRow],
        name: &str,
        stem: Option<&str>,
    ) -> Result<Vec<(String, f64)>, SupervisionError> {
        let resolved: Vec<&blazar_core::LoraRow> = match stem {
            None => rows.iter().collect(),
            Some(stem) => {
                let matches: Vec<&blazar_core::LoraRow> = rows
                    .iter()
                    .filter(|l| {
                        let p = std::path::Path::new(&l.path);
                        p.file_name().is_some_and(|s| s == stem)
                            || p.file_stem().is_some_and(|s| s == stem)
                    })
                    .collect();
                match matches.as_slice() {
                    [only] => vec![*only],
                    [] => {
                        return Err(SupervisionError::ModelNotFound(format!(
                            "no lora {stem:?} attached to {name:?}: attach it with \
                             `blazar lora add {name} <adapter-file>` then request \
                             `{name}+{stem}` (attached rows: `blazar lora list`)"
                        )));
                    }
                    many => {
                        let ids: Vec<i64> = many.iter().map(|l| l.id).collect();
                        return Err(SupervisionError::ModelNotFound(format!(
                            "lora {stem:?} on {name:?} is ambiguous (rows {ids:?}) - \
                             `blazar lora rm <id>` the duplicates"
                        )));
                    }
                }
            }
        };
        for l in &resolved {
            if !std::path::Path::new(&l.path).exists() {
                return Err(SupervisionError::ModelNotFound(format!(
                    "lora {} (row #{}) attached to {name:?} is missing on disk - \
                     re-download the adapter or `blazar lora rm {}` the row",
                    l.path, l.id, l.id
                )));
            }
        }
        Ok(resolved
            .into_iter()
            .map(|l| (l.path.clone(), l.scale))
            .collect())
    }

    /// LC4 seed for a spawn: in-memory adaptive slots fill in where the
    /// user left slots unset (manual overlay always wins; `tune --slots`
    /// writes the overlay, which then shadows any adoption). A pin with
    /// `adaptive_override` on is the one exception: the user delegated
    /// shape authority to adaptation, so the pin serves as the seed
    /// shape only and the adopted value supersedes it at spawn.
    ///
    /// A model with no live adoption but a burst earned inside the
    /// quiet-decay window starts at that shape: the window that would
    /// have kept it had the child stayed resident is the same window
    /// that re-earns it, so an evicted model does not re-learn its own
    /// burst stream by stream (live receipt 2026-11-28: every re-spawn
    /// after an idle unload paid the 2-tick growth plus reshape reload).
    /// The slot count a `blazar tune --slots` race measured for this
    /// much demand on this engine and hardware: the receipt with the
    /// most streams that does not exceed the demand, on a fingerprint
    /// equal to the live engine's. A shape raced on another machine is
    /// not evidence here. Store trouble logs and reads as "no receipt"
    /// - growth must never hang on bookkeeping.
    fn measured_shape(&self, model: &str, engine_tag: &str, demand: i64) -> Option<u32> {
        if demand <= 0 {
            return None;
        }
        let store = Store::open(&self.dirs).ok()?;
        let live = blazar_core::store::EvidenceAxes::hw_fingerprint_from_manifest(
            &store.active_engine().ok()??.manifest,
        )?;
        let rows = match store.list_shape_receipts(model, engine_tag) {
            Ok(rows) => rows,
            Err(e) => {
                tracing::warn!(
                    model,
                    "adaptive slots: slot receipts unreadable - growing by the computed step: {e}"
                );
                return None;
            }
        };
        rows.iter()
            .filter(|r| r.hw_fingerprint == live && r.clients <= demand && r.slots > 0)
            .max_by(|a, b| {
                a.clients
                    .cmp(&b.clients)
                    .then(a.agg_tok_per_s.total_cmp(&b.agg_tok_per_s))
            })
            .and_then(|r| u32::try_from(r.slots).ok())
    }

    fn seed_slots_from_history(
        &self,
        name: &str,
        overlay: &mut blazar_core::config::ModelOverride,
    ) {
        if overlay.slots.is_some() && !overlay.adaptive_override.unwrap_or(false) {
            return;
        }
        if let Some(adopted) = self.adopted_slots.get(name) {
            overlay.slots = Some(*adopted);
            return;
        }
        let cfg = self.cfg();
        let shape_allowed = cfg.adaptive_slots
            && cfg.slots_policy == blazar_core::config::SlotsPolicy::Demand
            && !overlay.deterministic.unwrap_or(cfg.deterministic)
            && overlay.replicas.unwrap_or(1) <= 1;
        if !shape_allowed {
            return;
        }
        let window = self.reaper_interval.saturating_mul(SLOTS_DECAY_TICKS);
        // The remembered shape divides the ctx it was earned under: a
        // ctx lowered since must not be split below the planner's own
        // autofit floor just to re-seed it.
        let spawn_ctx = overlay.ctx.unwrap_or(cfg.default_ctx);
        if let Some(entry) = self.burst_shape.get(name)
            && entry.value().0 > 1
            && entry.value().1.elapsed() < window
            && spawn_ctx / entry.value().0 >= blazar_core::profile::AUTOFIT_CTX_FLOOR
        {
            let (shape, at) = *entry.value();
            overlay.slots = Some(shape);
            self.adopted_slots.insert(name.to_string(), shape);
            tracing::info!(
                model = %name,
                slots = shape,
                earned_secs_ago = at.elapsed().as_secs(),
                "adaptive slots: starting at the shape the last burst earned - it decays back to the natural shape after the usual quiet window"
            );
        }
    }

    // Full child lifecycle in one pass: argv build, spawn, settle, health
    // gate, registration. Splitting it would scatter the invariants.
    async fn spawn_instance(&self, key: &str) -> Result<EngineRef, SupervisionError> {
        self.spawn_instance_forced(key, false, false).await
    }

    /// Captive spawn: identical to [`Self::spawn_instance`] except the
    /// admission loop refuses instead of evicting residents when the
    /// budget is full. Used by non-generation side loads (the semantic
    /// cache's embed model) that must never perturb generation
    /// residency.
    async fn spawn_instance_captive(&self, key: &str) -> Result<EngineRef, SupervisionError> {
        self.spawn_instance_forced(key, false, true).await
    }

    /// `spawn_instance` with the capability-rescue bound: `true` means
    /// this spawn IS already the single unknown-architecture re-route -
    /// classification still informs the error teaching, but a second
    /// re-route never happens (one rescue per spawn, however many
    /// in-spawn retries run).
    #[allow(clippy::too_many_lines)]
    async fn spawn_instance_forced(
        &self,
        key: &str,
        forced_lane: bool,
        captive: bool,
    ) -> Result<EngineRef, SupervisionError> {
        let name = model_of_key(key);
        let store =
            Store::open(&self.dirs).map_err(|e| SupervisionError::Internal(anyhow!("{e}")))?;
        let model = store
            .get_model(name)
            .map_err(|e| SupervisionError::Internal(anyhow!("{e}")))?
            .ok_or_else(|| SupervisionError::ModelNotFound(not_found_name(name)))?;
        let mut overlay = self.cfg().overlay_for(name);
        // PD-disagg pair keys (`{model}#pd-pre` / `{model}#pd-dec`) derive
        // their role from the key suffix, mirroring how `model_of_key`
        // already strips `#suffix` for store and overlay lookups: the
        // prefill child hosts the bootstrap server, the decode child
        // carries the decode-side knobs.
        let pd_role = if key.ends_with("#pd-pre") {
            Some("prefill")
        } else if key.ends_with("#pd-dec") {
            Some("decode")
        } else {
            None
        };
        if let Some(role) = pd_role {
            let sg = overlay
                .sglang
                .get_or_insert_with(|| self.cfg().sglang.clone());
            sg.disagg_mode = Some(role.to_string());
            tracing::info!(key, role, "PD pair role override engaged");
        }
        // LC4: in-memory adaptive slots fill in where the user left
        // slots unset (manual overlay always wins; `tune --slots` writes
        // the overlay, which then shadows any adoption). A pin with
        // `adaptive_override` on is the one exception: the user delegated
        // shape authority to adaptation, so the pin serves as the seed
        // shape only and the adopted value supersedes it at spawn.
        self.seed_slots_from_history(name, &mut overlay);
        // Engine routing v1: per-model pin (overlay `engine`, tag or
        // kind) > auto-format route (mode = "auto") > the daemon's
        // global engine (manual, byte-identical to no routing). A
        // routed spawn builds a LOCAL adapter for the target row -
        // adapters are cheap manifest+env structs - so the global
        // active engine and its daemon-lifetime Arc stay untouched.
        // Co-residency on small cards is handled by the same VRAM
        // ladders that guard any multi-instance box.
        let routed_tag: Option<String>;
        let engine: Arc<dyn Engine> = match self.resolve_routed_engine(&store, &overlay, &model) {
            Ok(Some((routed, tag))) => {
                tracing::info!(
                    model = name,
                    from = self.engine.kind().as_str(),
                    routed_to = tag.as_str(),
                    "engine routing: spawn uses a routed adapter"
                );
                routed_tag = Some(tag);
                routed
            }
            Ok(None) => {
                routed_tag = None;
                self.engine.clone()
            }
            Err(teach) => return Err(SupervisionError::UnsupportedModel(teach)),
        };
        // OpenAiHost lane collapse: the routed child is a registry-wide
        // server with no per-model argv, so every `.litertlm` spawn
        // shares ONE supervised serve child under the lane key (the
        // router-mode redirect pattern). A pin that routed elsewhere
        // (e.g. an explicit llamacpp tag) never reaches this arm - its
        // verdict is not OpenAiHost and the normal path below teaches
        // honestly on the format mismatch.
        if engine.kind() == blazar_core::engine_kind::EngineKind::OpenAiHost
            && key != OPENAIHOST_KEY
        {
            // Per-model `extra_args` validated by `compile_openaihost`
            // apply only to direct venv runs: this child is shared and
            // registry-wide, so the flags would be silently dropped
            // here. Say so at the moment the drop happens instead of
            // letting the preview/spawn shapes drift quietly apart.
            if let Some(extra) = self.cfg().overlay_for(&model.name).extra_args
                && !extra.is_empty()
            {
                tracing::warn!(
                    "openaihost lane: model {} override extra_args [{}] not applied - \
                     the supervised lane child is ONE shared registry server with no \
                     per-model argv; the flags apply only when running the venv \
                     child directly",
                    model.name,
                    extra.join(" ")
                );
            }
            return Box::pin(self.ensure_key_opts(OPENAIHOST_KEY, captive)).await;
        }
        let meta_box = read_model_meta(&model.path, engine.kind()).map_err(|e| {
            SupervisionError::UnsupportedModel(store_aware_remedy(
                &store,
                engine.kind(),
                &model.path,
                e,
            ))
        })?;
        // Block-diffusion LLM GGUFs: the arch is mainline in llama.cpp's
        // loader, so llama-server boots the model instead of dying with
        // the unknown-architecture error the capability rescue keys on -
        // and its autoregressive loop then decodes garbage while the
        // child looks healthy. Refuse at the route decision with the
        // paradigm named. Only a FORK lane advertising the arch (when a
        // diffusion-capable one ships) bypasses the guard - mainstream
        // mined sets record loader support, which is the hazard itself.
        if let blazar_core::hfmeta::ModelMeta::Gguf(g) = meta_box.borrow_meta()
            && let Some(teach) = Self::diffusion_paradigm_block(
                &g.architecture,
                &Self::fork_advertising_lanes(&g.architecture, &store),
            )
        {
            return Err(SupervisionError::UnsupportedModel(format!(
                "{}: {teach}",
                model.path
            )));
        }
        // Code-store admission (lane-agnostic, same teach-at-the-door
        // shape as the diffusion guard above): `.packed` tensor names
        // in the repo's index mark custom research quant formats
        // (PolarQuant/EOQ-style) that only the repo's own Python
        // loader can dequantize - every lane would die at weight load
        // with an opaque engine error, so the gate refuses at the
        // route decision naming the evidence and the levers.
        if let blazar_core::hfmeta::ModelMeta::Hf(_) = meta_box.borrow_meta()
            && let Some(teach) =
                blazar_core::hfmeta::code_store_teach(std::path::Path::new(&model.path))
        {
            return Err(SupervisionError::UnsupportedModel(format!(
                "{}: {teach}",
                model.path
            )));
        }
        // SGLang lane admission (config facts that predict engine death -
        // same teach-at-the-door pattern as the diffusion guard above): a
        // quant_method this build cannot load crashes the server during
        // weight load, and a vision-tower config without
        // preprocessor_config.json dies in processor init. Both would
        // otherwise surface as an opaque 502 ~30s later; the gate names
        // the offending value instead. Dense text models and complete
        // multimodal dirs pass untouched (verified against the live lane).
        if engine.kind() == blazar_core::engine_kind::EngineKind::Sglang
            && let blazar_core::hfmeta::ModelMeta::Hf(h) = meta_box.borrow_meta()
            && let Some(teach) = blazar_core::hfmeta::sglang_lane_teach(
                h,
                std::path::Path::new(&model.path),
                // The installed lane's own probed facts (version +
                // loader registry), so the refusal names the engine
                // actually running instead of a stale snapshot.
                &engine.capabilities().sglang_lane_facts(),
            )
        {
            return Err(SupervisionError::UnsupportedModel(format!(
                "{}: {teach}",
                model.path
            )));
        }
        let loras = Self::resolve_lora_lane(
            &store
                .list_loras(Some(name))
                .map_err(|e| SupervisionError::Internal(anyhow!("{e}")))?,
            name,
            lora_suffix_of_key(key),
        )?;
        // Draft resolution mirrors every other spawn path (router
        // preset, CLI bench/tune): one shared resolver, catalog pair ->
        // pulled store row. Compile-time freshness + manifest gates
        // live in profile::compile. A queued per-request spec
        // (`options.spec`) wins over overlay/config; consumed HERE,
        // before every loop in this fn, so retries never re-read it.
        // B2: the governor fills the default tier ONLY where the user
        // left it unset - per-request > overlay > governor > config.
        // A pin anywhere permanently exempts the model (the governor
        // itself refuses to act on pinned models).
        let mut spec_mode = resolve_spec_mode(
            self.pending_spec.remove(name).map(|(_, m)| m),
            overlay.spec.clone(),
            &self.governed_spec_default(name),
        );
        // F2 evidence consult: a `tune --spec-race` measurement on
        // this exact hardware beats the heuristic chain, but only at
        // the auto tier - queued/overlay/governor pins above stay
        // immune, and without receipts the planner chain is unchanged.
        // Lane-aware draft classification needs the main model's own
        // path (self-pair detection) - one cheap store read.
        let main_path: Option<String> =
            blazar_core::store::row_or_warn("models.get", store.get_model(name))
                .flatten()
                .map(|r| r.path);
        if spec_mode == "auto" {
            let caps = engine.capabilities();
            if let Ok(receipts) = store.list_spec_receipts(name, &caps.tag) {
                let draft_available = matches!(
                    pick_draft(
                        &store,
                        name,
                        "auto",
                        lane_for(engine.kind()),
                        main_path.as_deref(),
                    ),
                    DraftPick::Paired(_)
                );
                let dflash_available = matches!(
                    pick_draft(
                        &store,
                        name,
                        "dflash",
                        lane_for(engine.kind()),
                        main_path.as_deref(),
                    ),
                    DraftPick::Paired(_)
                );
                if let Some((mode, ratio)) = best_measured_spec_mode(
                    &receipts,
                    &caps.spec_types,
                    draft_available,
                    dflash_available,
                ) {
                    tracing::info!(
                        model = name,
                        mode,
                        ratio,
                        "spec=auto resolved from tune --spec-race receipts"
                    );
                    spec_mode = mode.to_string();
                }
            }
        }
        let lane = lane_for(engine.kind());
        let draft_pick = pick_draft(&store, name, &spec_mode, lane, main_path.as_deref());
        warn_draft_skip(name, &draft_pick, lane);
        let mut draft_path = match draft_pick {
            DraftPick::Paired(p) => Some(p),
            _ => None,
        };
        if draft_path.is_none() && self.cfg().spec_autopull {
            // opt-in: pull the missing catalog draft, then re-resolve.
            // Any failure falls back to exactly the without-autopull
            // behavior (dense degrade / explicit-mode compile error).
            draft_path = self.autopull_draft(name, &spec_mode).await;
        }
        // Draft header for the planner's device-KV charge (A15): the
        // spec pair allocates its own KV at the compiled ctx. An
        // unreadable header degrades to dense-only with a warn - it
        // must never block the spawn itself. sglang drafts are
        // safetensors dirs (eagle3 class): no GGUF header to read.
        // `mut`: the capacity gate below may hold a resolved draft back
        // (pair too heavy for every card) and clears it with the path.
        let mut draft_gguf = if engine.kind() == blazar_core::engine_kind::EngineKind::Sglang {
            None
        } else {
            draft_path.as_deref().and_then(|p| {
                match blazar_core::read_metadata_file(std::path::Path::new(p)) {
                    Ok(g) => Some(g),
                    Err(e) => {
                        tracing::warn!(
                            model = name,
                            draft = p,
                            "draft header unreadable; co-residency planner charges dense-only: {e}"
                        );
                        None
                    }
                }
            })
        };
        // Capacity: evict the COLDEST instance first - recency-weighted
        // prefix heat (hot models keep their warm cache across capacity
        // pressure; the radix-lite lane), ties broken by longest-idle.
        // Pinned models (overlay `pin = true`, A13) are never victims:
        // capacity pressure falls on unpinned instances instead, and
        // when everything live is pinned+busy the spawn fails loudly.
        // Gates: explicit `max_loaded_models` counts instances; auto on
        // GPU charges MEASURED resident footprints (settle report) plus
        // the incoming model's admission floor - weights + projector +
        // KV floor + spawn overhead, the same standing charges the
        // unified gpu-layers pin trusts (sglang lane: plus the engaged
        // draft pair and spec verify reserve, minus the host offload
        // the spawn actually runs with). Weights-only planning
        // oversubscribed an 8 GiB card on 2026-09-11 (measured 7302 +
        // 977 actual vs 5854 weights-sum -> NVRM NO_MEMORY crash-loop);
        // a cold box always admits one model, and the J3 spawn guard
        // owns the honest-refusal path for loads that cannot fit at all.
        // Parallelism-spanning preflight: will this spawn SHARD across
        // cards instead of landing on one? Per-card admission (and the
        // ModelTooLarge per-card verdict) is then the wrong question -
        // the summed pool is the honest denominator. Covers manual
        // sglang `tp_size`, manual llamacpp tensor-split / multi-device
        // pins, and the AUTO plans (sglang TP over census budgets,
        // mirroring largest_card_budget's empty-box discipline).
        let sglang_lane = engine.kind() == blazar_core::engine_kind::EngineKind::Sglang;
        let tun_probe = self
            .cfg()
            .overlay_for(name)
            .sglang
            .clone()
            .unwrap_or_else(|| self.cfg().sglang.clone());
        // Admission floor for the incoming spawn, and the offload /
        // draft facts behind it. The sglang lane charges what the spawn
        // will ACTUALLY put on the GPU: standing floor + engaged draft
        // weights + spec verify reserve - the host offload it runs with
        // (pin or Tier C derive, the same math the argv emission uses).
        // Before 2026-10-16 both directions lied: a 4 GiB offload pin
        // was ignored (7.5 GiB model refused as an 8.7 GiB "impossible
        // floor" while its real posture needed ~6 GiB), and the draft
        // pair loaded UNCOUNTED (oversubscribe risk). Other lanes keep
        // the dense floor. `j3`-prefixed facts feed the spawn-time
        // gates below so they judge the same posture.
        let row_weights = u64::try_from(model.bytes.max(0)).unwrap_or(u64::MAX);
        let vision_forced = key.ends_with("@vision");
        let (
            incoming_bytes,
            sglang_offload_bytes,
            j3_draft_bytes,
            paged_host_pinned_bytes,
            draft_rides,
            charged_projector_bytes,
            projector_lever,
            reserve_bytes,
        ) = if sglang_lane {
            let manifest = engine.capabilities();
            // Projector: charge only what this lane's argv actually
            // passes. The sglang emission never carries a projector
            // flag, so a pulled mmproj charges 0 here - an
            // unconditional charge refused runnable spawns for a file
            // that was never going to load (same family as the
            // non-sglang fix below). An explicit extra-args token or
            // the @vision respawn still carries it.
            let projector_bytes = blazar_core::profile::riding_projector(
                &self.cfg(),
                name,
                &overlay,
                model.mmproj_path.as_deref(),
                vision_forced,
                &manifest.flags,
            )
            .and_then(|p| std::fs::metadata(&p).ok())
            .map_or(0, |m| m.len());
            let projector_lever = match (
                projector_bytes > 0,
                blazar_core::profile::explicit_projector_arg(&self.cfg(), name, &overlay).is_some(),
            ) {
                (false, _) => None,
                (true, true) => Some(ProjectorLever::Explicit),
                (true, false) => Some(ProjectorLever::Policy),
            };
            let (draft_dir, spec_engaged) = sglang_engaged_draft(
                &tun_probe,
                draft_path.as_deref(),
                manifest.flags.contains("--speculative-algorithm"),
                manifest.flags.contains("--speculative-draft-model-path"),
            );
            let draft_bytes = draft_dir.map_or(0, |p| {
                blazar_core::hfmeta::root_safetensors_bytes(std::path::Path::new(p)).unwrap_or_else(
                    || {
                        tracing::warn!(
                            draft = p,
                            "sglang draft dir unreadable at admission - charging dense-only"
                        );
                        0
                    },
                )
            });
            // Same spec-chain reserve the compile-side ladder deducts
            // (verify graphs + prewarm sampling live in the dynamic
            // pool); charged here as spawn demand so the gate agrees
            // with what actually launches.
            let reserve_bytes = u64::from(spec_engaged).saturating_mul(
                blazar_core::profile::SGLANG_SPEC_DYNAMIC_RESERVE_MIB * 1024 * 1024,
            );
            let standing =
                blazar_core::profile::admission_floor_bytes(row_weights, projector_bytes)
                    .saturating_add(draft_bytes)
                    .saturating_add(reserve_bytes);
            let largest_budget = self
                .admission_candidates(name)
                .iter()
                .filter_map(|c| self.device_budget_bytes(c))
                .max()
                .unwrap_or(0);
            // Live-RAM clamp shared with the compile-side ladder
            // (sglang_clamp_offload_to_live_ram): a pin sized against
            // total RAM would trip the J3 host floor at spawn. Clamp
            // the pin to what the kernel can actually allocate so the
            // guard and the argv agree on one number.
            let cpu_offload_gb = tun_probe.cpu_offload_gb.map(|pin| {
                let requested_whole = pin.ceil();
                let clamped = blazar_core::profile::sglang_clamp_offload_to_live_ram(
                    requested_whole,
                    row_weights,
                    crate::probe::mem_available_mib(),
                );
                if clamped + 1e-3 < requested_whole {
                    tracing::warn!(
                        "sglang cpu_offload_gb {pin} reduced to {clamped} - \
                         MemAvailable cannot carry the requested offload; \
                         keeping the spawn viable instead of refusing at the \
                         memory guard"
                    );
                }
                clamped
            });
            let offload = blazar_core::profile::sglang_effective_offload_bytes(
                standing,
                largest_budget,
                cpu_offload_gb,
            );
            // E1 paged-experts mirror, geometry-level only. Admission
            // itself stays EXACTLY classic: the offload derive above
            // never refuses these spawns and the fit ladder owns K, so
            // duplicating the split math here would only diverge. What
            // the J3 host guard needs is the one number the classic
            // posture never charges - the page-locked expert store a
            // paged spawn pins (ALL routed experts, resident K or not).
            // Engagement: manual `paged_experts = true` (the config
            // layer already refused the invalid pairings) or the coarse
            // auto mirror - standing over the full admission budget
            // implies the tighter ceiling pool the ladder pages on.
            // False negatives undercharge exactly as pre-feature;
            // false positives overcharge conservatively.
            let paged_host_pinned_bytes = {
                let geom = blazar_core::hfmeta::moe_geometry(std::path::Path::new(&model.path));
                let eligible = geom.is_some()
                    && manifest.flags.contains("--enable-paged-experts")
                    && manifest.flags.contains("--paged-experts-num-resident")
                    && tun_probe.paged_experts != Some(false)
                    && cpu_offload_gb.is_none_or(|gb| gb == 0.0)
                    && !spec_engaged
                    && tun_probe.tp_size.as_ref().is_none_or(|n| *n <= 1)
                    && geom.as_ref().is_none_or(|g| {
                        g.quant_method.as_deref().is_none_or(|m| {
                            blazar_core::profile::SGLANG_PAGED_QUANT_METHODS.contains(&m)
                        })
                    });
                if eligible && (tun_probe.paged_experts == Some(true) || standing > largest_budget)
                {
                    geom.map_or(0, |g| g.expert_weights_bytes)
                } else {
                    0
                }
            };
            (
                standing.saturating_sub(offload),
                offload,
                draft_bytes,
                paged_host_pinned_bytes,
                spec_engaged,
                projector_bytes,
                projector_lever,
                reserve_bytes,
            )
        } else {
            // The gate charges only what this spawn loads: one
            // derivation (`device_charge`) decides whether the resolved
            // draft file rides and whether the projector is attached,
            // from the same predicates the planner emits argv with. A
            // draft file rides when compile will hand it to the engine
            // as a separate draft model (catalog pair for the mode, not
            // the main file, engine advertises the type) and the auto
            // branch is not drafting from the GGUF's own MTP head
            // instead. Charging a declined draft refused a runnable
            // model: live receipt 2026-11-27, a 5.2 GiB model plus its
            // 5.5 GiB catalog draft read as a 12.7 GiB floor on an 8 GiB
            // card (MODEL_TOO_LARGE) while the planner would have run it
            // dense.
            let manifest = engine.capabilities();
            let charge = blazar_core::profile::device_charge(&blazar_core::profile::SpawnLoad {
                model_name: name,
                spec_mode: &spec_mode,
                model_path: &model.path,
                draft_path: draft_path.as_deref(),
                gguf: match meta_box.borrow_meta() {
                    blazar_core::hfmeta::ModelMeta::Gguf(g) => Some(g),
                    blazar_core::hfmeta::ModelMeta::Hf(_) => None,
                },
                config: &self.cfg(),
                overlay: &overlay,
                mmproj_path: model.mmproj_path.as_deref(),
                mmproj_force: vision_forced,
                supported_flags: &manifest.flags,
                spec_types: &manifest.spec_types,
            });
            // Without this a spec pair is admitted as if it were dense:
            // live receipt 2026-11-24, a 4B model with a 0.6B draft
            // settled at 5970 MiB against a 3593 MiB floor.
            let draft_bytes = charge.draft_bytes;
            if draft_bytes > 0 {
                tracing::info!(
                    model = name,
                    draft = draft_path.as_deref().unwrap_or_default(),
                    draft_mib = draft_bytes / (1024 * 1024),
                    "admission floor includes the speculative draft weights"
                );
            }
            // The projector joins the floor only when this spawn passes
            // `-mm`: `skip` / `lazy` hold a pulled projector back (the
            // @vision respawn loads it later).
            let projector_lever = match (charge.projector_bytes > 0, charge.projector_explicit) {
                (false, _) => None,
                (true, true) => Some(ProjectorLever::Explicit),
                (true, false) => Some(ProjectorLever::Policy),
            };
            (
                blazar_core::profile::spec_pair_floor_bytes(
                    row_weights,
                    charge.projector_bytes,
                    draft_bytes,
                ),
                0,
                draft_bytes,
                0,
                charge.draft_rides,
                charge.projector_bytes,
                projector_lever,
                0,
            )
        };
        // PD pair atomic admission: the unit being admitted is BOTH
        // roles, not this child (live receipt 2026-11-14: per-role
        // charging let each role pass its solo floor check and the
        // blocked second spawn then evicted its own sibling in a
        // ~26-30s loop on an 8 GiB card).
        let (mut incoming_bytes, pair_charged) =
            self.pd_pair_admission_charge(key, name, incoming_bytes);
        let manual_tp = if sglang_lane {
            tun_probe.tp_size.filter(|n| *n > 1)
        } else {
            None
        };
        let manual_split_spanning = !sglang_lane
            && (!self.cfg().effective_tensor_split(name).is_empty()
                || self.cfg().effective_devices(name).len() > 1);
        let parallel_pins_unset = self.cfg().effective_tensor_split(name).is_empty()
            && self.cfg().effective_devices(name).is_empty()
            && self.cfg().main_gpu == blazar_core::Config::default().main_gpu
            && !tun_probe.parallel_pinned();
        let census_budgets: Vec<u64> = self
            .hardware
            .gpus
            .iter()
            .filter(|g| !g.is_integrated())
            .filter_map(|g| self.device_budget_bytes(&g.name))
            .collect();
        let census_names: Vec<String> = self
            .hardware
            .gpus
            .iter()
            .filter(|g| !g.is_integrated())
            .map(|g| g.name.clone())
            .collect();
        let lane_allows_vk = engine.kind() == blazar_core::engine_kind::EngineKind::LlamaCpp;
        let argv_device_free = self.cfg().effective_devices(name).is_empty()
            && self.cfg().main_gpu == blazar_core::Config::default().main_gpu;
        // RPC fleet pool (llamacpp lane, `rpc_servers` configured): the
        // child's placement pool extends beyond the local census, so the
        // fit verdicts below must judge the whole pool. Upstream
        // distributes across local+remote devices by its own free-memory
        // ordering - RPC devices register FIRST in the tensor-split
        // mapping (live-verified at engine b11429) - so Blazar judges
        // FIT but never emits cross-fleet split ratios. Queried once
        // per spawn attempt, concurrently; a worker unreachable here is
        // skipped with a warn (its VRAM simply doesn't count) - the
        // spawn preflight owns the loud refusal if it is still down
        // when the child launches.
        //
        // Automatic membership: announced workers (`--join`) extend the
        // STATIC list (per-model overlay keeps its replaces-global
        // semantics; announced endpoints append after it, deduped).
        // The snapshot is taken ONCE here and reused verbatim for the
        // argv merge below - two reads could race a mid-spawn join and
        // hand the budget probe a different fleet than the child dials.
        let static_rpc: Vec<String> = self
            .cfg()
            .effective_rpc_servers(name)
            .split(',')
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty())
            .collect();
        let fleet_announced: Vec<String> = if self.cfg().fleet_enabled {
            self.fleet.snapshot_targets(
                std::time::Instant::now(),
                std::time::Duration::from_secs(self.cfg().fleet_ttl_secs),
                &self.bus,
            )
        } else {
            Vec::new()
        };
        let rpc_configured = engine.kind() == blazar_core::engine_kind::EngineKind::LlamaCpp
            && !(static_rpc.is_empty() && fleet_announced.is_empty());
        let rpc_pool = if rpc_configured {
            let mut targets = static_rpc.clone();
            for ep in &fleet_announced {
                if !targets.contains(ep) {
                    targets.push(ep.clone());
                }
            }
            query_rpc_fleet_pool(&targets).await
        } else {
            RpcFleetPool::default()
        };
        for why in &rpc_pool.skipped {
            tracing::warn!(
                model = name,
                worker = %why,
                "rpc worker unreachable at spawn planning - its VRAM is not counted"
            );
        }
        // One verdict per posture. A resolved auto draft that NO card or
        // pool can host next to the model is held back here - before the
        // loop can evict a resident or refuse on its behalf - and the
        // loop then judges the dense floor the spawn really runs (live
        // receipt 2026-11-27: the pair floor refused a runnable 5.2 GiB
        // model on an 8 GiB card while the planner would have run it
        // dense; `spec = "auto"` never refuses a spawn). The check sits
        // AHEAD of the cold-box break: an empty box skips the blocked
        // probe, so a hold placed after it would only fire with a
        // resident present. Typed modes keep their hard error instead.
        let mut draft_rides = draft_rides;
        let mut j3_draft_bytes = j3_draft_bytes;
        let mut held_note: Option<String> = None;
        let spanning_ranks = loop {
            let spanning_ranks = manual_tp
                .or_else(|| {
                    (parallel_pins_unset
                        && ((sglang_lane && census_budgets.len() >= 2)
                            || (!sglang_lane
                                && engine.kind()
                                    == blazar_core::engine_kind::EngineKind::LlamaCpp
                                && census_budgets.len() >= 2)))
                        .then(|| {
                            // Empty-box verdict: census budgets, not measured
                            // free - matches largest_card_budget's discipline.
                            plan_auto_tp(&census_budgets, incoming_bytes)
                        })
                        .flatten()
                })
                .or_else(|| {
                    manual_split_spanning
                        .then(|| u32::try_from(census_budgets.len().max(2)).unwrap_or(2))
                })
                .or_else(|| {
                    // mistral.rs spans by LAYER mapping, not equal shards:
                    // with --device-layers omitted the engine distributes
                    // layers itself (verified: `mistralrs serve --help`,
                    // "Omit for automatic device mapping"), and an uneven
                    // split is legal - so the summed pool is the criterion.
                    (!sglang_lane
                        && engine.kind() == blazar_core::engine_kind::EngineKind::MistralRs
                        && census_budgets.len() >= 2)
                        .then(|| plan_mistralrs_sum_span(&census_budgets, incoming_bytes))
                        .flatten()
                });
            let spanning = spanning_ranks.is_some();
            if draft_rides
                && !pair_charged
                && spec_mode == "auto"
                && j3_draft_bytes > 0
                && let Some(cap) =
                    self.impossible_floor(name, incoming_bytes, spanning, rpc_pool.budget_bytes)
            {
                let spec_type = blazar_core::catalog::pair_for_spec_mode(name, &spec_mode)
                    .map_or("draft", |p| p.spec_type.as_str());
                held_note = Some(blazar_core::profile::draft_hold_teaching(
                    name,
                    spec_type,
                    row_weights / (1024 * 1024),
                    j3_draft_bytes / (1024 * 1024),
                    incoming_bytes / (1024 * 1024),
                    cap / (1024 * 1024),
                ));
                tracing::warn!(
                    model = name,
                    draft = draft_path.as_deref().unwrap_or_default(),
                    draft_mib = j3_draft_bytes / (1024 * 1024),
                    floor_mib = incoming_bytes / (1024 * 1024),
                    budget_mib = cap / (1024 * 1024),
                    "spec=auto: draft held back - the pair can never fit this box; spawning dense"
                );
                incoming_bytes = incoming_bytes.saturating_sub(j3_draft_bytes);
                j3_draft_bytes = 0;
                draft_rides = false;
                draft_path = None;
                draft_gguf = None;
                continue;
            }
            let blocked =
                self.admission_blocked(name, incoming_bytes, spanning, rpc_pool.budget_bytes);
            // A first-of-pair role is charged for BOTH roles (the pair
            // is one serving unit), so its doubled floor gets the
            // refuse-fast verdict even on an empty box - the
            // single-model empty-box exemption in `admission_blocked`
            // would otherwise wave role 1 through, strand the topology
            // half-loaded, and turn the refusal into a role-2
            // AllSlotsBusy instead of the pair teaching.
            if !Self::admission_probe_required(blocked, pair_charged) {
                break spanning_ranks;
            }
            // Impossible BEFORE eviction: a floor no card can ever hold
            // gets the same refusal verdict with or without bystanders,
            // so evicting residents on the way there is pure waste - an
            // unfit PD pair on a busy box evicted an innocent resident,
            // re-checked, and refused anyway (live receipt 2026-11-14).
            // A SHARDING or RPC-FLEET spawn judges the summed pool:
            // refuse fast only when even the combined cards cannot hold
            // it empty. Genuinely-evictable pressure keeps the
            // queueable AllSlotsBusy and the victim ladder below.
            if let Some(cap) =
                self.impossible_floor(name, incoming_bytes, spanning, rpc_pool.budget_bytes)
            {
                return Err(SupervisionError::ModelTooLarge(
                    Self::model_too_large_teaching(&RefusedFloor {
                        name,
                        floor: incoming_bytes,
                        weights: row_weights,
                        projector: charged_projector_bytes,
                        projector_lever,
                        draft: j3_draft_bytes,
                        reserve: reserve_bytes,
                        host_offload: sglang_offload_bytes,
                        pair_charged,
                        spanning_ranks,
                        rpc_fleet: rpc_pool.budget_bytes > 0,
                        budget: cap,
                    }),
                ));
            }
            // Pair role 1 that fits an empty card: admit like the
            // empty-box exemption always did.
            if !blocked {
                break spanning_ranks;
            }
            match self.blocked_action(key, captive) {
                BlockedAction::Evict(v) => {
                    tracing::info!(
                        victim = %v,
                        incoming = name,
                        "admission evict: making room for the blocked spawn"
                    );
                    self.evict(&v)
                        .await
                        .map_err(|e| SupervisionError::Internal(anyhow!("{e}")))?;
                }
                BlockedAction::Refuse => {
                    return Err(SupervisionError::AllSlotsBusy);
                }
            }
        };
        let spanning = spanning_ranks.is_some();
        // Per-spawn child env for SHARDING spawns only. Every
        // non-spanning spawn gets an empty env - child env
        // byte-identical to before this existed. Computed once per
        // spawn call (fresh probe), not per retry attempt. The Vulkan
        // path is llamacpp-only (its census names come from the
        // llamacpp child's own enumeration) and requires a
        // device-id-free argv: `--tensor-split` ratios and `--tp-size`
        // carry no ids, but explicit device pins / main-gpu indices
        // would be invalidated by the env's renumbering.
        let spawn_env = spanning_spawn_env(
            spanning_ranks,
            &census_names,
            lane_allows_vk,
            argv_device_free,
        );

        // Spawn-time memory guard (J3 + unified host ledger): below a
        // hard floor the mmap engine will thrash swap for minutes
        // instead of loading - fail fast with a named error. Floor =
        // half the model + 512 MiB (zero-false-positive: mmap streaming
        // needs roughly that resident even in the best case) PLUS the
        // sglang host offload: offloaded weights live resident in RAM,
        // and an offload pin sized against total rather than AVAILABLE
        // RAM OOM'd this box mid-load on 2026-10-16.
        //
        // The ledger corrects the supply side: MemAvailable counts
        // reclaimable page cache as available, so our own residents'
        // file-backed shares and in-flight spawns' predicted floors
        // must come off the number before the comparison - otherwise
        // Blazar's own pressure reads as free RAM (the 2026-11-21
        // finding that motivated the unified host ledger).
        let mut host_reservation: Option<HostReservation> = None;
        if self.cfg().spawn_mem_guard {
            // Unreadable memory = guard cannot enforce its floor; warn and
            // stand down (a refused snapshot must not brick every spawn).
            let avail = self.live_mem_available_mib().unwrap_or_else(|| {
                tracing::warn!(
                    "spawn memory guard skipped for {:?}: MemAvailable unreadable",
                    name
                );
                u64::MAX
            });
            let model_mib = u64::try_from(model.bytes.max(0)).unwrap_or(u64::MAX) / (1024 * 1024);
            let offload_mib = sglang_offload_bytes / (1024 * 1024);
            // sdcpp blanket offload: compile_sdcpp's `--offload-to-cpu`
            // posture streams the WHOLE recipe (DiT + VAE + TE) through
            // system RAM, the same resident slice sglang's offload pin
            // charges. Uncharged, the floor waves a 12 GiB recipe onto a
            // 13.7 GiB-RAM box and the host-pressure reaper kills the
            // child mid-load (live receipt 2026-12-03, qwen-image-2.1
            // Q6_K 502). Mirrors the compile's 75% fence so the charge
            // and the argv stay the same decision; the module-split TE
            // slice (reclaimable one-shot page cache) stays uncharged.
            let sdcpp_offload_bytes = if engine.kind()
                == blazar_core::engine_kind::EngineKind::SdCpp
                && !model.components.is_empty()
            {
                let sdcpp_vram = self
                    .admission_candidates(name)
                    .iter()
                    .filter_map(|c| self.device_budget_bytes(c))
                    .max()
                    .unwrap_or(0);
                let component_paths: Vec<&str> =
                    model.components.iter().map(|c| c.path.as_str()).collect();
                blazar_core::profile::sdcpp_host_offload_bytes(
                    model.path.as_str(),
                    model.bytes.max(0).cast_unsigned(),
                    &component_paths,
                    sdcpp_vram,
                )
            } else {
                0
            };
            let offload_mib = offload_mib + sdcpp_offload_bytes / (1024 * 1024);
            let expert_mib = paged_host_pinned_bytes / (1024 * 1024);
            // Paged spawns charge the HIGHER of the classic and paged
            // floors: never below the pre-feature floor (the classic
            // posture may still be what the ladder picks), never blind
            // to the page-locked store (the pinned bytes persist for
            // the child's whole life; the dense slice streams).
            let need = if expert_mib > 0 {
                blazar_core::profile::host_floor_mib(model_mib, offload_mib).max(
                    blazar_core::profile::paged_host_floor_mib(model_mib, expert_mib),
                )
            } else {
                blazar_core::profile::host_floor_mib(model_mib, offload_mib)
            };
            let committed_mib = self.host_committed_bytes() / (1024 * 1024);
            let effective = avail.saturating_sub(committed_mib);
            if effective < need {
                return Err(SupervisionError::InsufficientMemory(if expert_mib > 0 {
                    Self::paged_host_refusal_teaching(
                        name,
                        model_mib,
                        avail,
                        committed_mib,
                        need,
                        expert_mib,
                    )
                } else {
                    Self::host_refusal_teaching(
                        name,
                        model_mib,
                        avail,
                        committed_mib,
                        need,
                        offload_mib,
                    )
                }));
            }
            // Pressure teach (P1 controller): once the reaper's pressure
            // state machine has armed, new spawns stop adding load while
            // relief catches up - but only while Blazar itself holds a
            // meaningful slice (an externally-starved empty box keeps
            // the pre-ledger behavior: the floor above already refused
            // what genuinely cannot fit).
            let pressure = self.host_pressure.load(std::sync::atomic::Ordering::SeqCst);
            if pressure > 0
                && self.host_committed_bytes()
                    >= blazar_core::Hardware::bytes(HOST_PRESSURE_ACTIONABLE_MIB)
            {
                return Err(SupervisionError::InsufficientMemory(format!(
                    "insufficient memory to load {name:?}: host memory pressure - MemAvailable \
                     {avail} MiB has the box marked '{}' and the reaper is evicting for relief. \
                     Stop co-resident engines (blazar ps / ollama stop) or free RAM; admissions \
                     resume once pressure relieves. This per-spawn host check precedes VRAM \
                     admission, so a starved box refuses here before any pair-fit verdict",
                    self.host_pressure_label()
                )));
            }
            // Hold the floor against the pool for the load window: a
            // concurrent spawn must see this footprint before the child
            // settles into the resident charge (the insert/settle
            // handoff below converts the hold).
            host_reservation = Some(self.reserve_host(need.saturating_mul(1024 * 1024)));
        }

        let input_cfg = self.cfg();
        let manifest = engine.capabilities();
        // Belt over the stored row: dir rows re-measure so a frozen
        // mid-download size never feeds the fit ladder or the J3 warn.
        let model_bytes = Self::measured_model_bytes(&model);
        // One fresh hardware probe serves both spawn-time decisions: the
        // J3 VRAM preflight and the LC2 auto GPU pick. The boot-time
        // snapshot can be stale (other engines came and went).
        let pick_candidates = self.cfg().effective_devices(name).is_empty()
            && self.hardware.gpus.len() > 1
            && manifest.flags.contains("--device");
        let env_driven = takes_device_from_env(&manifest.devices);
        let wants_pick = pick_candidates && !env_driven;
        if pick_candidates && env_driven {
            tracing::info!(
                model = name,
                "auto GPU pick skipped: this engine takes its device from GGML_OPENVINO_DEVICE, so its census rows are not --device targets"
            );
        }
        // A `--device` token must be a name the ROUTED engine answers to.
        // The planner census below is the global engine's view: a
        // census-less lane falls back to system rows carrying vendor
        // product strings, which llama.cpp aborts with "invalid device".
        // So ask the routed engine itself, in its serving environment,
        // and never guess a token for a lane that lists nothing.
        let routed_devices: Option<Vec<crate::engine::manifest::DeviceDesc>> =
            if wants_pick && routed_tag.is_some() {
                match engine.enumerate_devices().await {
                    Ok(listed) => Some(listed.unwrap_or_default()),
                    Err(err) => {
                        tracing::info!(
                            model = name,
                            error = %err,
                            "auto GPU pick skipped: the routed engine device listing failed"
                        );
                        Some(Vec::new())
                    }
                }
            } else {
                None
            };
        let fresh = if self.cfg().spawn_mem_guard && self.hardware.has_gpu() || wants_pick {
            Some(self.live_hardware())
        } else {
            None
        };
        // The settle report is a free-VRAM delta, so its baseline must
        // come from the same census as the after-snapshot: the routed
        // engine's. The planner snapshot above is taken with the daemon's
        // global engine, which can name the cards differently.
        let settle_base = match &fresh {
            Some(pre) if self.engine.kind() == engine.kind() => Some(pre.clone()),
            Some(_) => Some(Self::live_hardware_with(&engine)),
            None => None,
        };
        // Spawn-time VRAM preflight (J3): warn when even the weights
        // the spawn keeps ON the GPU exceed free VRAM - for the sglang
        // lane that is weights + draft pair - host offload, the same
        // posture admission judged (raw weights would cry wolf on every
        // offloaded spawn). Teaching warn only: partial offload is
        // legitimate, probe failure is skipped, never blocks a spawn.
        // Free VRAM counts the reachable rpc fleet too: a model that
        // fits only with remote workers is the intended configuration,
        // not a spill.
        if let Some(f) = &fresh
            && self.cfg().spawn_mem_guard
            && self.hardware.has_gpu()
        {
            let free_vram: u64 = f
                .gpus
                .iter()
                .map(|g| g.free_mib)
                .sum::<u64>()
                .saturating_add(rpc_pool.free_bytes / (1024 * 1024));
            let weights_mib = model_bytes
                .saturating_add(j3_draft_bytes)
                .saturating_sub(sglang_offload_bytes)
                / (1024 * 1024);
            if free_vram > 0 && weights_mib > free_vram * 95 / 100 {
                tracing::warn!(
                    model = name,
                    weights_mib,
                    free_vram_mib = free_vram,
                    "model weights exceed free VRAM at spawn time - the engine will spill \
                         layers to CPU (slow) or fail mid-load; consider a smaller quant \
                         (blazar fit), freeing GPU memory (blazar ps), or kv quantization"
                );
            }
        }
        // Auto GPU bin-packing (LC2): with several cards and no manual
        // `devices` choice, place the child on the DISCRETE card with the
        // most free VRAM (integrated GPUs report shared-RAM "free" as if
        // it were dedicated - a bandwidth-starved trap; they serve only
        // when no discrete card exists) and scope every downstream VRAM
        // estimate (ngl ladder, KV, cache-ram, coresidency) to THAT card
        // instead of the summed pool - a child lands on one card, not the
        // sum. Manual overlay or global `devices` always wins; fail-open
        // (no pick on probe weirdness).
        let mut scoped_hw: Option<Hardware> = None;
        let mut picked_device: Option<String> = None;
        // Display twin of `picked_device` (census description, not the
        // backend id) for the ps card label.
        let mut picked_display: Option<String> = None;
        let mut sibling_devices: Vec<String> = Vec::new();
        let mut auto_split: Option<String> = None;
        // sglang twin of the tensor-split plan: TP rank count, planned
        // against MEASURED free (right-now verdict; the admission
        // preflight used census budgets for its empty-box bypass).
        let mut auto_tp: Option<u32> = None;
        // sdcpp placement token (`--backend` module target, e.g.
        // `Vulkan1`): deliberately NOT `picked_device` - that drives the
        // census-keyed ledger id, and the engine's token vocabulary is a
        // different namespace from the system census names.
        let mut sd_backend_token: Option<String> = None;
        // Tuning overrides are consumed exactly once, ABOVE the endpoint
        // retry loop (a retry attempt used to re-read an already-removed
        // `pending_ctx` entry), because the auto-split decision below
        // needs the candidate KV estimate before any card scoping.
        let mut tuning = self
            .pending_ctx
            .remove(name)
            .map(|(_, ctx)| blazar_core::TuningOverrides {
                ctx: Some(ctx),
                ..Default::default()
            })
            .unwrap_or_default();
        // Config-level FA override rides the same override path the
        // pending ctx uses; None keeps the profile heuristic (auto).
        tuning.fa = self.cfg().flash_attention;
        // D1 ubatch governor fills in ONLY where the user left the
        // micro-batch ceiling unset (no config `ubatch_size` pin - the
        // governor itself refuses pinned models; nothing else sets
        // tuning.ubatch at spawn). Same shadowing contract as the LC4
        // adaptive-slots adoption above.
        if tuning.ubatch.is_none() {
            tuning.ubatch = self.governed_ubatch(name);
        }
        // Candidate f16 KV over the FULL (unscoped) hardware: the split
        // decision compares weights+KV against the combined discrete
        // pool before single-card scoping exists. Sibling literal of the
        // per-attempt input below (that one carries the real endpoint
        // and the scoping decided here); this probe only feeds the KV
        // estimator, endpoint is irrelevant to it.
        let data_dir_str = self.dirs.data_dir.to_string_lossy().into_owned();
        let candidate_kv_mib = {
            let probe = ProfileInput {
                spec_mode: spec_mode.as_str(),
                engine_kind: engine.kind(),
                sibling_devices: Vec::new(),
                auto_tensor_split: None,
                auto_tp_size: None,
                model_name: name,
                instance_key: key,
                model_path: &model.path,
                model_bytes,
                meta: meta_box.borrow_meta(),
                hardware: fresh.as_ref().unwrap_or(&self.hardware),
                config: &input_cfg,
                overlay: &overlay,
                loras: &loras,
                draft_path: draft_path.as_deref(),
                draft_gguf: draft_gguf.as_ref(),
                draft_hold_note: None,
                mmproj_path: model.mmproj_path.as_deref(),
                components: &component_args(&model.components),
                // KV-estimate probe: policy-neutral (mirror the spawn's
                // own key-derived force below for estimate honesty).
                // Device-neutral too: this probe ladders KV without the
                // CUDA symmetric-pair rule the spawn applies once a
                // device is picked - the estimate errs toward MORE KV
                // bytes (mixed 3/8 vs the spawn's q4_0 1/4), so capacity
                // decisions stay conservative in that narrow window.
                mmproj_force: key.ends_with("@vision"),
                engine_tag: &manifest.tag,
                supported_flags: &manifest.flags,
                spec_types: &manifest.spec_types,
                cache_types: &manifest.cache_types,
                endpoint: Endpoint::Tcp {
                    host: "127.0.0.1".into(),
                    port: 0,
                },
                data_dir: &data_dir_str,
                cache_hit_rate: self.cache_hint_for(name),
                resident_ram_mib: self
                    .instances
                    .iter()
                    .filter(|e| e.key() != key)
                    .map(|e| u64::try_from(e.value().model.bytes.max(0)).unwrap_or(0))
                    .sum::<u64>()
                    / (1024 * 1024),
                device_hint: None,
                engine_census: fresh.as_ref().unwrap_or(&self.hardware).gpus.clone(),
            };
            blazar_core::profile::estimate_kv_vram_charge(&probe, tuning.ctx)
                .map_or(0, |b| b / (1024 * 1024))
        };
        // Last-resort auto tensor-split (#28c): the decision fn carries
        // the full gate contract (manual pins, rpc exclusion).
        if let Some(ratios) = self.auto_split_plan(
            name,
            model_bytes / (1024 * 1024),
            candidate_kv_mib,
            fresh.as_ref().unwrap_or(&self.hardware),
            rpc_configured,
        ) {
            tracing::info!(
                model = name,
                ratios = %ratios,
                "auto tensor-split: weights+KV exceed the best single card's free VRAM but fit the discrete cards combined (manual pins unset; split trades inter-card bandwidth for capacity)"
            );
            auto_split = Some(ratios);
        }
        // Auto tensor-parallelism (sglang): same last-resort posture -
        // every manual parallel pin unset, and the MEASURED pool says
        // weights+KV fit only when sharded across the discrete cards.
        // The profile ladder then plans per-rank and emits --tp-size.
        if sglang_lane && parallel_pins_unset && self.hardware.has_gpu() && auto_split.is_none() {
            let hw = fresh.as_ref().unwrap_or(&self.hardware);
            let free_bytes: Vec<u64> = hw
                .gpus
                .iter()
                .filter(|g| !g.is_integrated())
                .map(|g| blazar_core::Hardware::bytes(g.free_mib))
                .collect();
            let need_bytes = model_bytes.saturating_add(candidate_kv_mib * 1024 * 1024);
            if let Some(tp) = plan_auto_tp(&free_bytes, need_bytes) {
                tracing::info!(
                    model = name,
                    ranks = tp,
                    "auto tensor-parallelism: weights+KV exceed the best single card but fit {} discrete cards per-rank (manual parallel pins unset; ranks bind over every visible GPU via NCCL)",
                    tp
                );
                auto_tp = Some(tp);
            }
        }
        // Spanning spawns cover every card by construction - a single
        // -card pick would scope every downstream estimate wrongly.
        if wants_pick && !spanning {
            let system_hw = fresh.as_ref().unwrap_or(&self.hardware);
            let routed_pool = routed_devices.as_ref().map(|listed| {
                let mut pool = system_hw.clone();
                pool.gpus = accelerator_rows(listed)
                    .into_iter()
                    .filter(|g| g.total_mib > 0)
                    .collect();
                pool
            });
            let hw = routed_pool.as_ref().unwrap_or(system_hw);
            if let Some((idx, skipped_integrated)) = pick_gpu(&hw.gpus) {
                let best = &hw.gpus[idx];
                let mut scoped = hw.clone();
                scoped.gpus = vec![best.clone()];
                picked_device = Some(best.name.clone());
                picked_display = Some(best.display_name().to_string());
                scoped_hw = Some(scoped);
                // Spare discrete cards (manual picks only reserve what
                // `devices` names): the profile surfaces them as draft/
                // mmproj placement recommendations.
                sibling_devices = hw
                    .gpus
                    .iter()
                    .enumerate()
                    .filter(|(i, g)| *i != idx && !g.is_integrated())
                    .map(|(_, g)| g.name.clone())
                    .collect();
                tracing::info!(
                    model = name,
                    device = %best.name,
                    free_mib = best.free_mib,
                    "auto GPU pick: most free VRAM (manual `devices` unset)"
                );
                if skipped_integrated {
                    let igpu = hw
                        .gpus
                        .iter()
                        .find(|g| g.is_integrated())
                        .map_or("integrated", |g| g.name.as_str());
                    tracing::info!(
                        model = name,
                        "integrated GPU {igpu} reported more free memory but was skipped (shared-RAM bandwidth); pin it explicitly with `devices` if intended"
                    );
                }
            } else if routed_devices.is_some() {
                tracing::info!(
                    model = name,
                    "auto GPU pick skipped: the routed engine lists no accelerator of its own"
                );
            }
        }
        // sdcpp placement vocabulary: sd-server has no --device flag -
        // its `--backend` names engine-side module assignments using the
        // engine's OWN device tokens (registration-time --list-devices
        // census, e.g. `Vulkan1` on a vulkan build). Resolve the token
        // with the same policy as the llamacpp pick: best free VRAM
        // among discrete devices. Registration free bytes only ORDER the
        // choice (which card); capacity math above stays on the system
        // census. CPU-only censuses and unprobed manifests keep the
        // blanket posture (profile-side fence).
        if picked_device.is_none()
            && sd_backend_token.is_none()
            && engine.kind() == blazar_core::engine_kind::EngineKind::SdCpp
            && self.cfg().effective_devices(name).is_empty()
            && let Some((token, display)) = pick_sd_backend_device(&manifest.devices)
        {
            tracing::info!(
                model = name,
                device = %token,
                "sdcpp backend token: engine census pick for the --backend module split"
            );
            sd_backend_token = Some(token);
            picked_display = Some(display);
        }
        // Placement label for `ps` (`full@<card>`): auto-pick names its
        // card above; cover the other placements - manual `devices`
        // (joined, a multi-card pin spans cards), single-GPU boxes (the
        // child lands on the only card), and auto tensor-split (spans
        // all discrete cards). Nulled for pure-CPU spawns at Instance
        // construction.
        let card_label = picked_display
            .clone()
            .or_else(|| {
                let cfg = self.cfg();
                let manual = cfg.effective_devices(name);
                (!manual.is_empty()).then(|| manual.join("+"))
            })
            .or_else(|| {
                let hw = fresh.as_ref().unwrap_or(&self.hardware);
                (hw.gpus.len() == 1).then(|| hw.gpus[0].display_name().to_string())
            })
            .or_else(|| {
                (auto_split.is_some() || auto_tp.is_some()).then(|| {
                    let hw = fresh.as_ref().unwrap_or(&self.hardware);
                    hw.gpus
                        .iter()
                        .map(|g| g.display_name().to_string())
                        .collect::<Vec<_>>()
                        .join("+")
                })
            });
        // Census-keyed placement id (the ledger + co-residency key):
        // auto-pick's backend id, a single manual `devices` pin, or the
        // lone card of a single-GPU box. Multi-card pins and tensor
        // splits span devices - None routes them to the aggregate belt.
        let placement_device_id = picked_device
            .clone()
            .or_else(|| {
                let manual = self.cfg().effective_devices(name).to_vec();
                (manual.len() == 1).then(|| manual[0].clone())
            })
            .or_else(|| {
                let hw = fresh.as_ref().unwrap_or(&self.hardware);
                (hw.gpus.len() == 1).then(|| hw.gpus[0].name.clone())
            });
        // Reservation ledger (per-device admission): hold the incoming
        // floor against the picked card from placement to insert - a
        // concurrent spawn for another model must see this footprint in
        // admission BEFORE the child settles enough to join the resident
        // sum. The insert converts the reservation into a counted
        // resident; every failure path releases through the guard's Drop.
        let reservation = placement_device_id
            .as_ref()
            .map(|d| self.reserve_device(d, incoming_bytes));
        // Re-check under the reservation: a concurrent spawn may have
        // reserved or inserted between the admission loop and the pick.
        // The device load already carries this spawn's reservation -
        // re-adding the incoming floor here would double-count it and
        // evict residents the placement actually fits (seen live: a
        // 6.6 GiB floor evicted a coexisting 0.7 GiB neighbor on a
        // 7.6 GiB card that held both). Same evict-coldest / refuse
        // contract as the loop above.
        while placement_device_id
            .as_ref()
            .is_some_and(|d| !self.reservation_fits_device(d))
        {
            match self.blocked_action(key, captive) {
                BlockedAction::Evict(v) => {
                    self.evict(&v)
                        .await
                        .map_err(|e| SupervisionError::Internal(anyhow!("{e}")))?;
                }
                BlockedAction::Refuse => return Err(SupervisionError::AllSlotsBusy),
            }
        }
        // Cache-file dirs (speccache/, sessions/) must exist before the
        // child opens them; profile emission names these paths. Upstream
        // validates --slot-save-path IS a directory, so the per-model
        // subdir must pre-exist.
        self.dirs
            .ensure()
            .map_err(|e| SupervisionError::Internal(anyhow::anyhow!("runtime dirs ensure: {e}")))?;
        let _ = std::fs::create_dir_all(
            self.dirs
                .sessions_dir()
                .join(blazar_core::profile::path_safe(key)),
        );
        // Retry once on immediate port-race death (bind fail).
        let mut auth_keyfile: Option<std::path::PathBuf> = None;
        let mut child_died_during_load = false;
        // Last dying child's log tail: the single most useful artifact
        // when a spawn fails (upstream's own error, e.g. "failed to
        // create context") - carried into the EngineCrashed payload.
        let mut last_load_tail = String::new();
        // Whether any spawn attempt's argv dialed RPC backends
        // (`--rpc`): gates the handshake-failure classification at the
        // failure exit so a generic "failed to connect" tail from a
        // non-RPC child can never trip it.
        let mut argv_dialed_rpc = false;
        for _attempt in 0..2 {
            let endpoint = self.pick_endpoint(key)?;
            // Child auth dies with the child: minted per attempt (same
            // keyfile path, so retries overwrite), removed when this
            // attempt or the whole spawn fails.
            let auth = match self.mint_child_auth(key, &endpoint, manifest, engine.kind()) {
                Ok(a) => a,
                Err(e) => {
                    if let Some(p) = &auth_keyfile {
                        let _ = std::fs::remove_file(p);
                    }
                    return Err(e);
                }
            };
            if let Some(p) = auth.as_ref().and_then(|a| a.keyfile.clone()) {
                auth_keyfile = Some(p);
            }
            let input = ProfileInput {
                spec_mode: spec_mode.as_str(),
                engine_kind: engine.kind(),
                sibling_devices: sibling_devices.clone(),
                auto_tensor_split: auto_split.clone(),
                auto_tp_size: auto_tp,
                model_name: name,
                // Per-replica paths: the argv's sessions/speccache dirs
                // must match the dir created for THIS instance key.
                instance_key: key,
                model_path: &model.path,
                model_bytes,
                meta: meta_box.borrow_meta(),
                // Scoped (picked card) > fresh census > boot snapshot:
                // single-GPU boxes previously planned against the
                // BOOT-TIME free VRAM (live-repro'd: daemon booted
                // while a foreign 5 GiB context held the card -> every
                // later spawn needlessly CPU-split and declined its
                // draft, even with 7.8 GiB actually free).
                hardware: scoped_hw
                    .as_ref()
                    .or(fresh.as_ref())
                    .unwrap_or(&self.hardware),
                config: &input_cfg,
                overlay: &overlay,
                loras: &loras,
                draft_path: draft_path.as_deref(),
                draft_gguf: draft_gguf.as_ref(),
                draft_hold_note: held_note.as_deref(),
                mmproj_path: model.mmproj_path.as_deref(),
                components: &component_args(&model.components),
                // @vision respawn = caller demanded a projector-carrying
                // child (ensure_vision); every other spawn honors policy
                mmproj_force: key.ends_with("@vision"),
                engine_tag: &manifest.tag,
                supported_flags: &manifest.flags,
                spec_types: &manifest.spec_types,
                cache_types: &manifest.cache_types,
                endpoint: endpoint.clone(),
                data_dir: &data_dir_str,
                cache_hit_rate: self.cache_hint_for(name),
                resident_ram_mib: self
                    .instances
                    .iter()
                    .filter(|e| e.key() != key)
                    .map(|e| u64::try_from(e.value().model.bytes.max(0)).unwrap_or(0))
                    .sum::<u64>()
                    / (1024 * 1024),
                device_hint: sd_backend_token.as_deref().or(picked_device.as_deref()),
                // Build-class detection reads the FULL census: scoped
                // `hardware` above sizes capacity against the picked
                // card, but whether the engine binary is vulkan-class
                // (fat ctx-scaled compute buffers with a projector) is
                // a property of everything it enumerates.
                engine_census: fresh.as_ref().unwrap_or(&self.hardware).gpus.clone(),
            };
            // Co-residency planner (A15): when other models are already
            // resident, sum their (weights + post-quant KV) with the
            // candidate's f16 KV; if the box would not fit, downgrade the
            // candidate to q8_0 KV before spawning instead of OOMing mid-
            // load. Explicit kv_quant (bench-adopted) is never overridden.
            if tuning.kv_quant.is_none() {
                let candidate_kv =
                    blazar_core::profile::estimate_kv_vram_charge(&input, tuning.ctx);
                if self.coresidency_needs_kv_quant(
                    picked_device.as_deref(),
                    model_bytes,
                    candidate_kv,
                ) {
                    tracing::warn!(
                        model = name,
                        "co-residency planner: KV downgraded to q8_0 to fit alongside resident models (weights+KV exceed VRAM)"
                    );
                    tuning.kv_quant = Some(true);
                }
            }
            // The profile compiler is the teaching layer: its errors
            // name user-fixable conditions (wrong-lane model, unfit
            // pins, reserved flags) - UnsupportedModel maps them to a
            // 400 on the gateway instead of an opaque 500.
            let profile = profile::compile(&input, &tuning)
                .map_err(|e| SupervisionError::UnsupportedModel(format!("profile: {e}")))?;
            for w in &profile.warnings {
                tracing::warn!(model = name, "profile: {w}");
            }
            // Staged mlx warm-start (`blazar kv import --stage-mlx`): a
            // ready stage parks a converted prompt cache beside this
            // model's KV area. Arm the spawn wrapper - materialized
            // beside the lane shim so cwd semantics stay identical -
            // and point the child at the stage through spawn_env. The
            // engine side no-ops (plain shim spawn) when the wrapper is
            // absent, so a stale stage can never break a spawn.
            let mut spawn_env = spawn_env.clone();
            if engine.kind() == blazar_core::engine_kind::EngineKind::Vllm {
                // vLLM's offload connector allocates /dev/shm mmaps that
                // crash-leak (2 GiB each, observed three deep after a
                // debugging session); a full /dev/shm kills this spawn
                // with "Insufficient space" before any teaching fires.
                crate::shm_sweep::sweep_orphaned_offload_mmaps();
            }
            if engine.kind() == blazar_core::engine_kind::EngineKind::Mlx {
                let stage = crate::kv::mlx_preload::stage_dir(&self.dirs.data_dir, name);
                if crate::kv::mlx_preload::stage_ready(&stage) {
                    let shim = std::path::Path::new(&engine.capabilities().server_path);
                    let armed = (|| {
                        let python = crate::kv::mlx_preload::venv_python(shim)?;
                        let engine_dir = shim.parent()?;
                        crate::kv::mlx_preload::materialize_wrapper(engine_dir, &python).ok()
                    })()
                    .is_some();
                    if armed {
                        tracing::info!(
                            model = name,
                            stage = %stage.display(),
                            "mlx warm-start stage armed - wrapper preloads the staged prefix at spawn"
                        );
                        spawn_env.push((
                            crate::kv::mlx_preload::STAGE_ENV.to_string(),
                            stage.to_string_lossy().into_owned(),
                        ));
                    } else {
                        tracing::warn!(
                            model = name,
                            "mlx warm-start stage present but the lane venv has no python - spawning without preload"
                        );
                    }
                }
            }
            // Shared KV daemon lane: an LMCache-flagged profile dials
            // the daemon at child boot - ensure it (and the sglang
            // client YAML) exists BEFORE the spawn, else the child's
            // first dial races the daemon's healthcheck window.
            if crate::lmcache::argv_dials_lmcache(engine.kind(), &profile.argv) {
                let cfg = self.cfg();
                self.lmcache
                    .ensure(
                        &cfg.kv.lmcache,
                        &self.dirs.data_dir,
                        &self.dirs.engines_dir(),
                    )
                    .await
                    .map_err(|e| SupervisionError::spawn_failure(&e))?;
            }
            let mut argv = engine.build_argv(&model, &profile, &endpoint);
            if let Some(a) = &auth {
                argv.extend(a.argv.iter().cloned());
            }
            self.remap_device_argv(&mut argv, name).await;
            // Announced fleet workers ride the SAME snapshot the budget
            // probe used above (llamacpp lane only: sdcpp runs its own
            // RPC lane and must not grow a `--rpc` it does not parse).
            if engine.kind() == blazar_core::engine_kind::EngineKind::LlamaCpp
                && !fleet_announced.is_empty()
            {
                // Fit-gate: borrow the LAN only when it pays. A model
                // that fits locally keeps its tokens on the local bus -
                // sharding it would add per-token LAN hops for nothing.
                // A CPU-only gateway (budget 0) merges whenever workers
                // are announced: that IS the "borrow the LAN's GPUs"
                // mode. Static lists stay operator intent: always merge.
                if fleet_merge_wanted(
                    !static_rpc.is_empty(),
                    self.resident_bytes(),
                    u64::try_from(model.bytes).unwrap_or(0),
                    self.vram_budget_bytes(),
                ) {
                    crate::fleet::merge_fleet_argv(&mut argv, &fleet_announced);
                } else {
                    tracing::info!(
                        model = name,
                        "model fits locally - fleet workers idle for this spawn (sharding would add per-token LAN hops)"
                    );
                }
            }
            argv_dialed_rpc |= argv.iter().any(|flag| flag == "--rpc");
            let mut child = engine
                .spawn(&argv, &endpoint, &spawn_env)
                .await
                .map_err(|e| {
                    if let Some(p) = &auth_keyfile {
                        let _ = std::fs::remove_file(p);
                    }
                    SupervisionError::spawn_failure(&e)
                })?;

            // Child died instantly (port race)? Retry with a fresh port.
            if let Ok(Some(status)) = child.try_status() {
                tracing::warn!(model = name, "engine died at spawn ({status}); retrying");
                let _ = child.kill().await;
                let _ = child.reap().await;
                continue;
            }

            let (health, child_died) = self
                .wait_healthy(engine.as_ref(), &endpoint, &mut child)
                .await;
            match health {
                Ok(()) => {
                    // F1: an evict is tearing this name down right now -
                    // inserting here would race its cleanup (map remove +
                    // pidfile/apikey deletion). Kill this child and let
                    // the spawn loop retry; the winner inserts after the
                    // evict completes. Checked BEFORE the child moves
                    // into the Instance so it can still be signalled.
                    if self.evicting.lock().await.contains(key) {
                        tracing::info!(
                            model = name,
                            "spawn deferred: evict in progress for this name"
                        );
                        let _ = child.kill().await;
                        let _ = child.reap().await;
                        continue;
                    }
                    // Effective-config verification (llama.cpp, sglang,
                    // vllm lanes): the child's own introspection surface
                    // is the runtime truth of what it booted with; the
                    // argv is only what we asked for. Inline + bounded
                    // (loopback GETs) so a mismatch is named BEFORE any
                    // traffic, bank restore or warmup touches the child.
                    // Warn-only: a healthy child with drifted shape is
                    // reported, never rejected.
                    let effective_warnings = crate::effective::probe(
                        engine.kind(),
                        &endpoint,
                        auth.as_ref().map(|a| a.secret.as_str()),
                        &argv,
                    )
                    .await;
                    // Name the lane's actual introspection surface -
                    // the message is part of the observable contract
                    // validate.py pins ("effective config ..."). The
                    // same surface string feeds the /api/ps snapshot
                    // below, so the log line and the ps field can
                    // never disagree.
                    let surface = match engine.kind() {
                        blazar_core::engine_kind::EngineKind::LlamaCpp => "/props",
                        blazar_core::engine_kind::EngineKind::Sglang => "/server_info",
                        blazar_core::engine_kind::EngineKind::Vllm => "/v1/models",
                        _ => "engine introspection",
                    };
                    if effective_warnings.is_empty() {
                        tracing::debug!(
                            model = name,
                            "effective config verified against {surface}"
                        );
                    } else {
                        for w in &effective_warnings {
                            tracing::warn!(target: "blazar::effective", model = name, "{w}");
                        }
                    }
                    // Publish the verification result for /api/ps:
                    // drift visibility without log scraping. Replaced
                    // wholesale on every respawn of the model.
                    let verified_at = i64::try_from(
                        std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .unwrap_or_default()
                            .as_secs(),
                    )
                    .unwrap_or(i64::MAX);
                    self.effective_cfg.insert(
                        name.to_string(),
                        EffectiveCfgSnapshot {
                            surface: surface.to_string(),
                            findings: effective_warnings.clone(),
                            verified_at,
                        },
                    );

                    // Bank restore, choke point #2 - SYNCHRONOUS and
                    // BEFORE any generation touches the child (the
                    // warm-peg below included): a slot restore that
                    // races traffic wedges the racing request forever
                    // on the child's slot-0 pipeline (observed live x4:
                    // a deferred restore posted ~100ms after a
                    // generation completed; the next request never got
                    // headers - 300s pre-fix, bounded 504 + eviction
                    // post-fix, but the request still dies). On a
                    // freshly spawned child nothing has generated yet,
                    // so restore-then-serve is the only race-free
                    // ordering. Bounded; failure continues cold.
                    self.bank_restore_sync(
                        key,
                        &endpoint,
                        profile.ctx,
                        auth.as_ref().map(|a| a.secret.as_str()),
                        engine.kind(),
                        &manifest.tag,
                        argv_slots(&argv, self.cfg().slots),
                    )
                    .await;

                    // Warm-peg (sglang + llamacpp): drain residual JIT
                    // warmup and peg concurrent batch shapes. sglang
                    // BLOCKS here - its health flips 200 before the
                    // residual queue drains, so the first request pays
                    // ~30 s anyway; pegging before Ready hands that cost
                    // to the spawn instead, and every later request
                    // arrives warm. llamacpp DETACHES: its first-request
                    // cost is tiny and a blocking peg would tax every
                    // spawn on a slow child (pinned live: a 10 s/request
                    // child nearly tripled first-request latency).
                    // mistralrs serves eagerly (matrix:
                    // cold-to-first-token instant) and stays unpegged.
                    // Burst width mirrors the compiled slots (unpinned
                    // slots peg the auto default of 4). Probes hit the
                    // child directly - they never touch gateway slot
                    // accounting - and are bounded (90 s + 60 s).
                    // Warm-peg kind follows the SPAWN's engine (a routed
                    // adapter), never the global one: the peg's flags and
                    // blocking semantics are engine-specific.
                    let kind = engine.kind();
                    if self.cfg().warm_peg.enabled_for(&kind) {
                        let slots_flag = if kind == blazar_core::engine_kind::EngineKind::Sglang {
                            "--max-running-requests"
                        } else {
                            "-np"
                        };
                        let peg_n = argv
                            .windows(2)
                            .find_map(|w| {
                                (w[0] == slots_flag).then(|| w[1].parse::<usize>().unwrap_or(4))
                            })
                            .map_or(4, |v| v.clamp(1, 8));
                        if kind == blazar_core::engine_kind::EngineKind::Sglang {
                            warm_peg_child(
                                &model.name,
                                &argv,
                                &endpoint,
                                auth.as_ref().map(|a| a.secret.as_str()),
                                peg_n,
                            )
                            .await;
                        } else {
                            let model_name = model.name.clone();
                            let argv_snapshot = argv.clone();
                            let endpoint = endpoint.clone();
                            let secret = auth.as_ref().map(|a| a.secret.clone());
                            tokio::spawn(async move {
                                warm_peg_child(
                                    &model_name,
                                    &argv_snapshot,
                                    &endpoint,
                                    secret.as_deref(),
                                    peg_n,
                                )
                                .await;
                            });
                        }
                    }

                    // LoRA contract probe (llamacpp with spawn-attached
                    // adapters): detached, best-effort - verifies the
                    // child's /lora-adapters wire shape right where a
                    // field rename or attach shortfall originates, so
                    // drift is named at spawn instead of masquerading as
                    // "not loaded" teachings on later hot-attach calls.
                    if kind == blazar_core::engine_kind::EngineKind::LlamaCpp
                        && !Self::llamacpp_argv_lora_paths(&argv).is_empty()
                    {
                        let endpoint = endpoint.clone();
                        let argv_snapshot = argv.clone();
                        let secret = auth.as_ref().map(|a| a.secret.clone());
                        tokio::spawn(async move {
                            Self::llamacpp_lora_contract_probe(
                                &endpoint,
                                secret.as_deref(),
                                &argv_snapshot,
                            )
                            .await;
                        });
                    }

                    // NEVER default the pid: a 0 here would later target
                    // process group 0 (the whole session) on teardown.
                    let pid = child.id().ok_or_else(|| {
                        SupervisionError::Internal(anyhow!(
                            "engine child has no pid; refusing to track instance"
                        ))
                    })?;
                    if pid <= 1 {
                        if let Some(p) = &auth_keyfile {
                            let _ = std::fs::remove_file(p);
                        }
                        return Err(SupervisionError::Internal(anyhow!(
                            "engine child pid {pid} is not a safe process-group id"
                        )));
                    }
                    let autofit_model_name = model.name.clone();
                    let np_at_spawn = argv_np(&argv);
                    // Profile-compile warnings first, then any effective-
                    // config findings from the /props probe above - one
                    // list, surfaced through ps/show + tracing.
                    let mut instance_warnings = profile.warnings.clone();
                    instance_warnings.extend(effective_warnings);
                    let inst = Arc::new(Instance {
                        name: key.to_string(),
                        // routed adapter or daemon global - whichever
                        // build this child's binary came from
                        engine_tag: engine.capabilities().tag.clone(),
                        kind: engine.kind(),
                        endpoint: endpoint.clone(),
                        state: std::sync::RwLock::new(InstanceState::Ready),
                        last_used: std::sync::RwLock::new(Instant::now()),
                        in_flight: AtomicI64::new(0),
                        keep_until: std::sync::RwLock::new(None),
                        bank_dirty: AtomicBool::new(false),
                        bank_save_streak: AtomicU32::new(0),
                        bank_save_surrendered: AtomicBool::new(false),
                        started_at: Instant::now(),
                        projector: argv.windows(2).any(|w| w[0] == "-mm" || w[0] == "--mmproj"),
                        argv,
                        model,
                        profile_ctx: profile.ctx,
                        capacity: profile.capacity,
                        gpu: profile.gpu.to_string(),
                        device: if profile.gpu == "cpu" {
                            None
                        } else {
                            card_label.clone()
                        },
                        device_id: if profile.gpu == "cpu" {
                            None
                        } else {
                            placement_device_id.clone()
                        },
                        kv_est_bytes: profile.kv_est_bytes,
                        warnings: instance_warnings,
                        spec_mode: spec_mode.clone(),
                        draft: draft_path.as_deref().map(|p| {
                            std::path::Path::new(p)
                                .file_name()
                                .map_or_else(|| p.to_string(), |f| f.to_string_lossy().into_owned())
                        }),
                        settled_mib: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
                        host_rss_mib: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
                        auth: auth.as_ref().map(|a| a.secret.clone()),
                        child: tokio::sync::Mutex::new(child),
                        pid,
                    });
                    // Auto-fit visibility: the spawn traded ctx depth for
                    // parallel slots - surface it as an event so SSE
                    // (/api/events) and API consumers see WHY per-slot
                    // ctx shrank.
                    if let Some((per_slot, slots)) = profile.ctx_autofit {
                        // publish() reports how many subscribers saw the
                        // event; zero means it vanished (bus closed).
                        if self.bus.publish(BlazarEvent::SlotsCtxAutoFit {
                            model: autofit_model_name,
                            per_slot_ctx: per_slot,
                            slots,
                            total_ctx: slots * per_slot,
                        }) == 0
                        {
                            tracing::warn!("ctx-autofit event dropped: no active subscribers");
                        }
                    }
                    if let Err(e) = std::fs::write(
                        self.dirs.run_dir().join(format!("{key}.pid")),
                        pid.to_string(),
                    ) {
                        tracing::warn!(
                            "pid-file write failed for {key}: {e}; unclean-death detection degraded"
                        );
                    }
                    tracing::info!(
                        model = name,
                        key,
                        np = np_at_spawn,
                        overlay_slots = overlay.slots,
                        "engine child up: resident serving"
                    );
                    self.instances.insert(key.to_string(), inst);
                    // Registration fold: requests the admission gate
                    // counted prenatally (this instance did not exist
                    // when they began) move onto the live counter here,
                    // so ps()/drain/reshape readers see one source of
                    // truth from this point on.
                    self.fold_prenatal_load(key);
                    // The instance now counts as a resident on its card -
                    // convert the reservation into that resident and stop
                    // double-charging the ledger.
                    drop(reservation);
                    // Host-ledger handoff: an mmap-lane resident's charge
                    // (pre-settle: the half-weights estimate) starts
                    // counting the moment the instance joins the map, so
                    // its reservation releases HERE - the spawn->settle
                    // window for that lane stays covered without
                    // double-charging. A python-runtime lane keeps its
                    // reservation until the host settle task below
                    // measures RSS: its resident charge stays zero
                    // (anonymous pages are kernel-accounted), so the
                    // reservation is the only hold spanning the staging
                    // window.
                    let host_res_for_settle =
                        match blazar_core::profile::host_mem_lane(engine.kind()) {
                            blazar_core::profile::HostMemLane::PythonRuntime => {
                                host_reservation.take()
                            }
                            blazar_core::profile::HostMemLane::MmapStreaming => {
                                drop(host_reservation.take());
                                None
                            }
                        };
                    // A restart only counts when it follows an unclean
                    // death - churn (stop->run) is a cold start, not a
                    // crash loop (live-repro'd: 4 clean churns in 60s
                    // used to open the breaker and 503 the 5th).
                    if self.unclean_dead.remove(key).is_some() {
                        self.record_restart(key);
                    }
                    self.bus.publish(BlazarEvent::InstanceStateChanged {
                        name: key.to_string(),
                        state: InstanceState::Ready,
                    });
                    let inst = self.instances.get(key).expect("just inserted");
                    // Measured settle check (#28a), OFF the first-request
                    // critical path: the child is healthy and its
                    // weights+KV are resident - re-probe the card and
                    // report what the spawn ACTUALLY took vs the
                    // pre-spawn baseline. Teaching only (drift
                    // visibility); needs the pre-spawn probe as a
                    // baseline, skipped silently without one. Runs as a
                    // detached task AFTER the instance is visible so the
                    // cold first token never waits on the census
                    // subprocess - until the task stores the measured
                    // number, the bytes admission charges the
                    // weights-sum floor (the same pre-settle state that
                    // exists today).
                    if let Some(pre) = settle_base {
                        // Census with the spawn's (routed) engine: the
                        // settle report must probe the lane that actually
                        // serves, not the daemon's global one.
                        let engine = Arc::clone(&engine);
                        // Hold ONLY the settle counter, never the
                        // Instance Arc: this task outlives the spawn
                        // return, and any Instance pin here starves the
                        // prewarm cutover's re-key (try_unwrap).
                        let settled_mib = Arc::clone(&inst.value().settled_mib);
                        let picked = picked_device.clone();
                        let model_name = name.to_string();
                        let predicted_mib = model_bytes / (1024 * 1024)
                            + profile.kv_est_bytes.map_or(0, |b| b / (1024 * 1024));
                        tokio::spawn(async move {
                            let post = Supervisor::live_hardware_with(&engine);
                            if let Some((card, taken_mib, used_pct)) =
                                settle_report(&pre, &post, picked.as_deref())
                            {
                                settled_mib.store(taken_mib, std::sync::atomic::Ordering::Relaxed);
                                tracing::info!(
                                    model = %model_name,
                                    card = %card,
                                    measured_mib = taken_mib,
                                    predicted_mib,
                                    used_pct,
                                    "spawn settle: card free-VRAM delta after load (predicted = weights+KV estimate)"
                                );
                                if taken_mib > predicted_mib.saturating_add(predicted_mib / 10) {
                                    tracing::warn!(
                                        model = %model_name,
                                        card = %card,
                                        measured_mib = taken_mib,
                                        predicted_mib,
                                        "spawn settle: the card take exceeds the planner's estimate by more than the ladder's 10% reserve - admission charges the measured take from here; the gap is non-KV compute buffers the GGUF header does not size"
                                    );
                                }
                                if used_pct > 95 {
                                    tracing::warn!(
                                        model = %model_name,
                                        card = %card,
                                        used_pct,
                                        "card is over 95% committed after this load - expect KV pressure; consider kv quantization, a smaller quant (blazar fit), or freeing co-resident engines (blazar ps)"
                                    );
                                }
                            } else {
                                tracing::warn!(
                                    model = %model_name,
                                    "spawn settle skipped: no card of the pre-spawn census matches the post-load one - admission keeps charging this child its weights floor"
                                );
                            }
                        });
                    }
                    // Host settle (unified ledger): measure the child's
                    // process-group RSS now that health says the weights
                    // are in, store it on the instance (the mmap charge
                    // switches from the half-weights estimate to
                    // min(rss, weights)), and release the python-lane
                    // reservation this task carried. Detached and off the
                    // request path, mirroring the VRAM settle task;
                    // non-Linux boxes measure None and keep the estimate
                    // (the documented fallback - never a guessed number).
                    {
                        let host_rss = std::sync::Arc::clone(&inst.value().host_rss_mib);
                        let host_pgid = pid;
                        let host_model_name = name.to_string();
                        let host_pred_mib = model_bytes / (1024 * 1024);
                        let host_res_to_release = host_res_for_settle;
                        tokio::spawn(async move {
                            let measured = tokio::task::spawn_blocking(move || {
                                crate::probe::pgid_rss_mib(host_pgid)
                            })
                            .await
                            .ok()
                            .flatten();
                            match measured {
                                Some(rss_mib) => {
                                    host_rss.store(rss_mib, std::sync::atomic::Ordering::Relaxed);
                                    tracing::info!(
                                        model = %host_model_name,
                                        measured_host_rss_mib = rss_mib,
                                        weights_mib = host_pred_mib,
                                        "host settle: process-group RSS after load (ledger charge caps at the weights)"
                                    );
                                }
                                None => {
                                    // Non-Linux, or the group already
                                    // exited: the estimate charge stays;
                                    // the reservation (if any) still
                                    // releases below.
                                    tracing::debug!(
                                        model = %host_model_name,
                                        "host settle: process-group RSS unreadable - keeping the estimate charge"
                                    );
                                }
                            }
                            // Python-lane hold ends here (mmap lanes
                            // released theirs at insert).
                            drop(host_res_to_release);
                        });
                    }
                    // Engine proven healthy: clear the J2 crash-loop tracker.
                    self.engine_failures.lock().unwrap().clear();
                    return Ok(self.engine_ref(key, inst.value()));
                }
                Err(e) => {
                    // Health never came up: kill and retry once (port
                    // race), then surface the failure - classified by
                    // WHAT failed, not a blanket timeout label.
                    child_died_during_load |= child_died;
                    if child_died {
                        tracing::error!(model = name, "engine died during load: {e:#}");
                    } else {
                        tracing::warn!(model = name, "health check failed: {e:#}");
                    }
                    last_load_tail = child.tail_joined();
                    let _ = child.kill().await;
                    let _ = child.reap().await;
                }
            }
        }
        // Ultimate spawn failure (all in-spawn retries exhausted): feed the
        // J2 crash-loop detector before surfacing the failure.
        if let Some(p) = &auth_keyfile {
            let _ = std::fs::remove_file(p);
        }
        // A child that DIED mid-load is a crash-class restart for the
        // breaker's purposes: the num_ctx-storm shape (per-request
        // respawn of a child that can never create its context) ran 21
        // consecutive spawn-retries with the breaker never opening,
        // because record_restart only counted deaths of TRACKED
        // instances. Clean churn and pure load timeouts stay
        // uncounted (the wave-7 contract).
        if child_died_during_load {
            self.record_restart(key);
        }
        self.note_engine_failure(name);
        // Capability-lane rescue: a child that died rejecting the
        // model's architecture ("unknown model architecture: 'x'") is
        // exactly what fork lanes exist for. Bound the rescue to ONE
        // re-route per spawn (the recursive attempt runs with
        // forced_lane set) and never override a user pin - the overlay
        // pin is the user's explicit choice and stays untouched (H4).
        if let Some(arch) = Self::classify_unknown_arch(&last_load_tail) {
            let advertisers = Self::advertising_lanes(&arch, &store, routed_tag.as_deref());
            if !forced_lane
                && overlay.engine.is_none()
                && let Some(tag) = advertisers.first()
            {
                tracing::warn!(
                    model = name,
                    architecture = %arch,
                    engine = %tag,
                    "mainstream lane rejected this architecture - re-routing to the \
                     installed lane that advertises it (single attempt)"
                );
                self.capability_pins
                    .lock()
                    .expect("capability pins lock")
                    .insert(name.to_string(), tag.clone());
                return Box::pin(self.spawn_instance_forced(key, true, false)).await;
            }
            // No rescue available (no advertiser, already re-routed, or
            // the user pinned the failing lane): teach the escape hatch.
            let mut msg = format!("{key}: {}", Self::tail_excerpt(&last_load_tail));
            if child_died_during_load {
                if let Some(tag) = advertisers.first() {
                    let _ = write!(
                        msg,
                        " - engine(s) advertising '{arch}': {tag}; pin one with \
                         model_overrides.{name}.engine in config.toml"
                    );
                } else {
                    let _ = write!(
                        msg,
                        " - no installed engine advertises architecture '{arch}'. A llama.cpp \
                         fork may already support it: build a temporary capability lane with \
                         `blazar engine build --fork <owner>/llama.cpp@<commit-sha> --backend cpu`"
                    );
                    // Registry offer (bounded, fail-open): a curated lane
                    // published for exactly this architecture turns the
                    // dead-end into an actionable install command. The
                    // signature state rides along: only a verified
                    // registry may feed the automatic build pipeline.
                    if let Some((lane, sig_state)) = self.registry_offer(&arch).await {
                        let offer = Self::format_lane_offer(&lane);
                        let _ = write!(msg, "\n{offer}");
                        if sig_state != crate::engine::capability_registry::SignatureState::Verified
                        {
                            let _ = write!(
                                msg,
                                "\n(registry {} - automatic install is refused; manual install \
                                 with `blazar engine install --lane {}` still works)",
                                sig_state.as_str(),
                                lane.id
                            );
                        }
                        // Never override a model's explicit engine pin. The
                        // auto-install feature only consumes lanes whose
                        // registry signature verified.
                        else if !forced_lane
                            && overlay.engine.is_none()
                            && self.cfg().engine_routing.mode
                                == blazar_core::config::RoutingMode::Auto
                            && let Some(started) =
                                self.schedule_curated_auto_install(&arch, &lane.id)
                        {
                            let _ = write!(msg, "\n{started}");
                        }
                    }
                }
                return Err(SupervisionError::EngineCrashed(msg));
            }
        }
        // RPC handshake failure teaching: the spawn preflight only
        // proves TCP reachability - a worker on a mismatched ggml
        // build passes it and aborts the child at the first
        // handshake. Classified only when this spawn's argv actually
        // dialed RPC backends, so unrelated connect errors stay raw.
        if child_died_during_load
            && argv_dialed_rpc
            && let Some(teach) = Self::classify_rpc_handshake_failure(&last_load_tail)
        {
            return Err(SupervisionError::EngineCrashed(format!(
                "{key} [{}]: {} - {teach}",
                manifest.tag,
                Self::tail_excerpt(&last_load_tail)
            )));
        }
        Err(if child_died_during_load {
            SupervisionError::EngineCrashed(format!(
                "{key}: {}",
                Self::tail_excerpt(&last_load_tail)
            ))
        } else {
            SupervisionError::ModelLoadTimeout(key.to_string())
        })
    }

    /// Installed llama.cpp lanes whose manifest advertises `arch`
    /// (newest first, matching `list_engines` order), excluding the tag
    /// that already failed. The manifest's architecture set is mined
    /// from the source's `llama-arch.cpp` at build time - advertisement
    /// is a candidate filter; the actual load on the fork lane is the
    /// verification. The preference itself lives in core
    /// `advertising_lanes` so the listing previews can predict this very
    /// rescue through the same rule.
    fn advertising_lanes(arch: &str, store: &Store, exclude: Option<&str>) -> Vec<String> {
        let Ok(rows) = store.list_engines() else {
            return Vec::new();
        };
        // Decoded manifests must outlive the borrowed lane views below.
        let decoded: Vec<(&blazar_core::EngineRow, crate::engine::manifest::Manifest)> = rows
            .iter()
            .filter(|r| r.kind == blazar_core::engine_kind::EngineKind::LlamaCpp)
            .filter_map(|r| {
                serde_json::from_str::<crate::engine::manifest::Manifest>(&r.manifest)
                    .ok()
                    .map(|m| (r, m))
            })
            .collect();
        let lanes: Vec<blazar_core::engine_kind::LaneArchView> = decoded
            .iter()
            .map(|(r, m)| (r.tag.as_str(), r.lane_class(), m.advertised_archs()))
            .collect();
        blazar_core::engine_kind::advertising_lanes(arch, exclude, &lanes)
            .into_iter()
            .map(str::to_string)
            .collect()
    }

    /// Fork lanes advertising `arch` - the only lanes whose
    /// advertisement can mean "serves this arch correctly". Mainstream
    /// manifests mine loader-level support (every overlay build's set
    /// carries llada), which for block-diffusion archs is exactly the
    /// hazard: the loader accepts the file and the HTTP server then
    /// decodes it autoregressively into garbage.
    fn fork_advertising_lanes(arch: &str, store: &Store) -> Vec<String> {
        let Ok(rows) = store.list_engines() else {
            return Vec::new();
        };
        // Decoded manifests must outlive the borrowed lane views below.
        let decoded: Vec<(&blazar_core::EngineRow, crate::engine::manifest::Manifest)> = rows
            .iter()
            .filter(|r| r.kind == blazar_core::engine_kind::EngineKind::LlamaCpp)
            .filter(|r| r.lane_class() == blazar_core::engine_kind::LaneClass::Fork)
            .filter_map(|r| {
                serde_json::from_str::<crate::engine::manifest::Manifest>(&r.manifest)
                    .ok()
                    .map(|m| (r, m))
            })
            .collect();
        let lanes: Vec<blazar_core::engine_kind::LaneArchView> = decoded
            .iter()
            .map(|(r, m)| (r.tag.as_str(), r.lane_class(), m.advertised_archs()))
            .collect();
        blazar_core::engine_kind::advertising_lanes(arch, None, &lanes)
            .into_iter()
            .map(str::to_string)
            .collect()
    }

    /// Route-time paradigm guard for block-diffusion LLM architectures
    /// (see [`blazar_core::DIFFUSION_PARADIGM_ARCHS`]). The arch loads
    /// in llama.cpp's loader - no unknown-architecture crash for the
    /// capability rescue to key on - but no HTTP server in the family
    /// runs the diffusion decode loop, so the text lane would decode
    /// garbage while the child looks healthy. Returns the teaching
    /// error when `arch` is diffusion-paradigm and no FORK lane
    /// advertises it (callers pass [`Self::fork_advertising_lanes`]:
    /// mainstream advertisement is loader support, not serving - a
    /// diffusion-capable fork lane is the only honest bypass,
    /// mirroring the rescue's lane-capability logic).
    fn diffusion_paradigm_block(arch: &str, fork_advertisers: &[String]) -> Option<String> {
        if !blazar_core::DIFFUSION_PARADIGM_ARCHS.contains(&arch) || !fork_advertisers.is_empty() {
            return None;
        }
        Some(format!(
            "block-diffusion LLM (arch '{arch}') - no installed lane can serve it: \
             llama-server would decode it autoregressively into garbage, and llama.cpp \
             ships no HTTP diffusion server yet (upstream PR 24423 DiffusionGemma / \
             PR 17454 LLADA 2.0 tracking). Serve a transformer GGUF, or build a \
             capability lane once a diffusion-capable fork ships: \
             blazar engine build --fork <owner>/llama.cpp@<commit-sha>"
        ))
    }

    /// Classify a dead child's log tail as llama.cpp's
    /// unknown-architecture rejection and extract the architecture name
    /// it choked on:
    /// `... unknown model architecture: 'qwen35'` -> `qwen35`.
    /// Case-insensitive phrase match (loader wording varies slightly
    /// across versions); the architecture must appear in single quotes -
    /// anything else classifies as None (conservative: a wrong
    /// rescue is worse than no rescue).
    fn classify_unknown_arch(tail: &str) -> Option<String> {
        // Work entirely on the lowercased copy: mixing an offset from
        // `lower` with a slice of `tail` panics on multi-byte case folds
        // (U+0130, U+212A) that shift byte positions before the marker.
        // Lowercase extraction is also the better key - advertised
        // architecture names are lowercase by llama.cpp convention.
        let lower = tail.to_lowercase();
        let idx = lower.find("unknown model architecture")?;
        let after = &lower[idx + "unknown model architecture".len()..];
        let start = after.find('\'')? + 1;
        let rest = &after[start..];
        let end = rest.find('\'')?;
        let name = &rest[..end];
        (!name.is_empty()).then(|| name.to_string())
    }

    /// Classify a dead child's log tail as a ggml-RPC backend
    /// handshake failure. Upstream ggml-rpc.cpp emits three fatal
    /// shapes: `RPC server version mismatch: %d.%d.%d` (the worker
    /// answers TCP but speaks an incompatible RPC protocol),
    /// `RPC handshake failed for %s`, and the connect abort
    /// `Failed to connect to %s`. The spawn preflight only proves
    /// TCP reachability, so a stale worker passes it and kills the
    /// child here instead. Extracts the worker addresses from the
    /// `%s` shapes so the operator sees WHICH worker is stale;
    /// `None` when none of the markers appear (the caller keeps
    /// the raw tail excerpt).
    fn classify_rpc_handshake_failure(tail: &str) -> Option<String> {
        const VERSION_MISMATCH: &str = "rpc server version mismatch";
        const HANDSHAKE_FAILED: &str = "rpc handshake failed for ";
        const CONNECT_ABORT: &str = "failed to connect to ";
        // Lowercase once, extract on the same copy (multi-byte case
        // folds shift byte positions - same discipline as
        // classify_unknown_arch).
        let lower = tail.to_lowercase();
        let mut version_mismatch = false;
        let mut workers: Vec<&str> = Vec::new();
        for line in lower.lines() {
            if line.contains(VERSION_MISMATCH) {
                version_mismatch = true;
            }
            if line.contains(HANDSHAKE_FAILED)
                || (line.contains(CONNECT_ABORT) && line.contains("ggml"))
            {
                for marker in [HANDSHAKE_FAILED, CONNECT_ABORT] {
                    if let Some(idx) = line.find(marker) {
                        let after = line[idx + marker.len()..]
                            .trim_end_matches(['\'', '"', ',', ')', ';', '.']);
                        if !after.is_empty() {
                            workers.push(after);
                        }
                    }
                }
            }
        }
        if !version_mismatch && workers.is_empty() {
            return None;
        }
        let mut teach = String::from("RPC worker handshake failure");
        if version_mismatch {
            teach.push_str(
                ": an RPC worker answers TCP but speaks a different ggml-RPC \
protocol version",
            );
        }
        if !workers.is_empty() {
            let _ = write!(teach, " - worker(s): {}", workers.join(", "));
        }
        teach.push_str(
            ". Every --rpc worker must run a ggml-rpc build from the same era as the \
engine build named above (a stale worker passes the TCP preflight and aborts the \
child at the handshake); restart the listed worker(s) from a matching build, or \
drop them from rpc_servers in config.toml",
        );
        Some(teach)
    }

    /// Ask the capability registry for a curated lane serving `arch`
    /// (bounded by the fetch's own timeout, fail-open on every error -
    /// an unreachable registry must never delay or fail a spawn).
    /// Returns the lane plus its signature state: unsigned or
    /// invalid-signature registries may still be installed manually,
    /// but never feed the automatic build pipeline.
    async fn registry_offer(
        &self,
        arch: &str,
    ) -> Option<(
        crate::engine::capability_registry::RegistryLane,
        crate::engine::capability_registry::SignatureState,
    )> {
        let url = crate::engine::capability_registry::resolve_registry_url(
            self.cfg().capability_registry_url.as_deref(),
        )?;
        let client = crate::engine::capability_registry::http();
        let (lanes, sig_state) = match crate::engine::capability_registry::fetch_verified(
            client,
            &url,
            self.cfg().capability_registry_pubkey.as_deref(),
        )
        .await
        {
            Ok(pair) => pair,
            Err(e) => {
                tracing::debug!(error = %e, "capability registry unreachable - skipping offer");
                return None;
            }
        };
        let lane = crate::engine::capability_registry::offers_for_arch(&lanes, arch)
            .into_iter()
            .next()?
            .clone();
        tracing::warn!(
            architecture = %arch,
            lane = %lane.id,
            signature = sig_state.as_str(),
            "capability registry offers a curated lane for this architecture"
        );
        Some((lane, sig_state))
    }

    /// Schedule one opt-in registry build after a real unknown-architecture
    /// crash. This never delays the request's failure response: clients are
    /// told to retry after the detached build has finished. Registry data is
    /// re-fetched and validated by `EngineManager` immediately before checkout.
    #[allow(clippy::too_many_lines)] // one bounded detached-task lifecycle, kept next to its scheduling policy
    fn schedule_curated_auto_install(&self, arch: &str, lane_id: &str) -> Option<String> {
        let cfg = self.cfg();
        if !cfg.capability_lane_auto_install {
            return None;
        }

        if self.auto_installing_arches.contains_key(arch) {
            return Some(format!(
                "automatic installation for architecture '{arch}' is already running; retry after it completes"
            ));
        }
        if self
            .auto_install_failures
            .get(arch)
            .is_some_and(|failed_at| failed_at.elapsed() < Duration::from_secs(600))
        {
            return Some(format!(
                "automatic installation for architecture '{arch}' recently failed; inspect daemon logs or retry explicitly with 'blazar engine install --lane {lane_id}'"
            ));
        }
        // A second concurrent auto-build is rejected outright (never
        // queued) - the message tells the client to retry later.
        let Ok(permit) = Arc::clone(&self.auto_install_semaphore).try_acquire_owned() else {
            return Some(
                "another automatic engine build is running; this architecture was not queued - retry after that build completes"
                    .to_string(),
            );
        };
        match self.auto_installing_arches.entry(arch.to_string()) {
            dashmap::mapref::entry::Entry::Occupied(_) => {
                drop(permit);
                return Some(format!(
                    "automatic installation for architecture '{arch}' is already running; retry after it completes"
                ));
            }
            dashmap::mapref::entry::Entry::Vacant(entry) => {
                entry.insert(());
            }
        }

        let active = Arc::clone(&self.auto_installing_arches);
        let failures = Arc::clone(&self.auto_install_failures);
        let dirs = self.dirs.clone();
        let bus = self.bus.clone();
        let registry_url = cfg.capability_registry_url.clone();
        let registry_pubkey = cfg.capability_registry_pubkey.clone();
        let architecture = arch.to_string();
        let selected_lane = lane_id.to_string();
        let _task = tokio::spawn(async move {
            let _permit = permit;
            let result = async {
                let token = std::env::var("GH_TOKEN")
                    .ok()
                    .or_else(|| std::env::var("GITHUB_TOKEN").ok());
                let gh = crate::engine::gh::GhClient::new(token)?;
                let manager = crate::engine::EngineManager {
                    dirs,
                    gh,
                    bus,
                    asset_override: "auto".to_string(),
                };
                let mut progress = |line: &str| {
                    tracing::info!(
                        architecture = %architecture,
                        lane = %selected_lane,
                        "{line}"
                    );
                };
                manager
                    .install_curated_lane_for_arch(
                        &architecture,
                        &selected_lane,
                        registry_url.as_deref(),
                        registry_pubkey.as_deref(),
                        // Automated path: an unverified re-fetch refuses
                        // the build (the offer-side gate already skipped
                        // unsigned registries; this closes the swap window).
                        true,
                        &mut progress,
                    )
                    .await
            }
            .await;
            match result {
                Ok(row) => {
                    let _ = failures.remove(&architecture);
                    tracing::info!(
                        architecture = %architecture,
                        lane = %selected_lane,
                        engine = %row.tag,
                        "curated capability lane installed; retry the model request to route through it"
                    );
                }
                Err(error) => {
                    failures.insert(architecture.clone(), Instant::now());
                    tracing::warn!(
                        architecture = %architecture,
                        lane = %selected_lane,
                        error = %error,
                        "automatic curated capability-lane installation failed; use the explicit engine install command or inspect the build logs"
                    );
                }
            }
            let _ = active.remove(&architecture);
        });
        Some(format!(
            "automatic installation of curated lane '{lane_id}' for architecture '{arch}' started in the background; this request is not held open - retry after the build completes"
        ))
    }

    /// Teaching line for a registry lane that advertises a missing
    /// architecture: the exact install command plus the lane's identity
    /// (repo, pinned commit, size of the architecture set, upstream PR
    /// when known) so the user can decide before compiling third-party
    /// code.
    fn format_lane_offer(lane: &crate::engine::capability_registry::RegistryLane) -> String {
        let sha8: String = lane.ref_sha.chars().take(8).collect();
        let pr = lane
            .upstream_pr
            .map(|p| format!(", upstream PR #{p}"))
            .unwrap_or_default();
        format!(
            "curated lane available: `blazar engine install --lane {}` ({}@{}, {} \
             architectures{})",
            lane.id,
            lane.repo,
            sha8,
            lane.architectures.len(),
            pr
        )
    }

    /// Last few non-empty lines of a dead child's log tail, for the
    /// `EngineCrashed` payload - the upstream error line usually sits
    /// right at the end (e.g. "failed to create context").
    fn tail_excerpt(tail: &str) -> String {
        let lines: Vec<&str> = tail
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect();
        let take = lines.len().saturating_sub(3)..;
        lines[take].join(" | ")
    }

    /// J2 crash-loop detection: record that `model` failed to spawn and
    /// roll the active engine back to the previous install when the
    /// evidence points at the ENGINE (not the model):
    ///
    /// - `llama-server --version` fails on the active binary -> immediate
    ///   rollback (direct evidence; one model is enough), or
    /// - the binary probes fine but >=2 DISTINCT models keep failing to
    ///   spawn -> circumstantial engine evidence (e.g. a serving-path
    ///   regression that `--version` does not exercise).
    ///
    /// Single-model failures with a healthy probe stay model-level
    /// (VRAM, bad GGUF, ctx) - no rollback, no misattribution. Affects
    /// future spawns only; loud (`EngineRolledBack` event + warn) and
    /// reversible (`blazar engine use <tag>`).
    fn note_engine_failure(&self, model: &str) {
        // The failed boot invalidates the census TTL cache: the next
        // spawn must re-measure (the pre-spawn guard never trusts a
        // census that predates a failure - e.g. an external VRAM
        // squatter that appeared after the cached reading).
        *self.census_cache.lock().expect("census cache lock") = None;
        // LC4 rollback: a spawn failure after an adaptive adoption is
        // the capacity answer - the bumped shape did not fit. Drop the
        // adoption (and any queued reshape) so the next spawn returns
        // to the last-known-good shape instead of crash-looping on it.
        if self.adopted_slots.remove(model).is_some() {
            self.reshape_queue.remove(model);
            // The burst that earned the shape is void with it: a shape
            // that failed to load must not be re-seeded into the next
            // spawn (that would crash-loop on the same growth).
            self.burst_shape.remove(model);
            // The D1 cooldown belongs to the rolled-back adoption - a
            // failed reshape must not rate-limit the retry burst.
            self.fast_adopted_at.remove(model);
            tracing::warn!(
                model = model,
                "adaptive slots rolled back after spawn failure - the adopted shape did not fit"
            );
        }
        let trigger = {
            let mut fails = self.engine_failures.lock().unwrap();
            fails.insert(model.to_string());
            if !self.probe_active_engine() {
                Some("active engine binary failed its --version probe".to_string())
            } else if fails.len() >= 2 {
                Some(format!(
                    "spawn failures across {} distinct models with a healthy binary probe",
                    fails.len()
                ))
            } else {
                None
            }
        };
        if let Some(reason) = trigger
            && let Err(e) = self.rollback_active_engine(&reason)
        {
            tracing::warn!("engine rollback skipped: {e:#}");
        }
    }

    /// Liveness check of the ACTIVE engine's own binary, per kind (see
    /// `engine::verify_engine_binary`). Gates the rollback below: a
    /// false verdict de-thrones a healthy engine, so probes exec what
    /// the lane ships (llama-server --version / sglang venv metadata /
    /// mistralrs --version) under a per-kind budget instead of the old
    /// llamacpp-only name walk that structurally failed the venv lanes.
    fn probe_active_engine(&self) -> bool {
        let Ok(store) = Store::open(&self.dirs) else {
            return true; // cannot probe: assume innocent (H1: no false rollbacks)
        };
        let Ok(Some(row)) = store.active_engine() else {
            return true;
        };
        advise_cuda_build(&store, &row);
        crate::engine::verify_engine_binary(&row.kind, &self.dirs.data_dir, Some(&row.manifest))
    }

    /// Switch the active engine to the previous install (same ordering as
    /// `EngineManager::rollback`: next same-kind entry after the active =
    /// older - voice lanes and other kinds are never targets). Leaves
    /// the tracker armed for a fresh verdict on the new engine.
    fn rollback_active_engine(&self, reason: &str) -> Result<(String, String)> {
        let store = Store::open(&self.dirs)?;
        let engines = store.list_engines()?;
        let active = engines
            .iter()
            .find(|e| e.active)
            .ok_or_else(|| anyhow!("no active engine to roll back from"))?;
        let from = active.tag.clone();
        let target = crate::engine::rollback_candidate(&engines)
            .map(|e| e.tag.clone())
            .ok_or_else(|| {
                anyhow!(
                    "no older {} engine to roll back to (active: {from})",
                    active.kind
                )
            })?;
        drop(store);
        Store::open(&self.dirs)?.set_active_engine(&target)?;
        self.engine_failures.lock().unwrap().clear();
        tracing::warn!(
            "engine {from} rolled back to {target}: {reason} - new spawns use {target}; \
             `blazar engine use {from}` restores it"
        );
        self.bus.publish(BlazarEvent::EngineRolledBack {
            from: from.clone(),
            to: target.clone(),
            reason: reason.to_string(),
        });
        Ok((from, target))
    }

    /// Free TCP port (bind 0, read, drop) or a unix socket path.
    /// Socket names ride the shared `path_safe` sanitizer (a key like
    /// `llava@vision` keeps its `@`; hostile separators collapse) and
    /// must fit `sun_path` - an over-budget path fails the spawn with a
    /// teaching error instead of dying inside the child's `bind`.
    fn pick_endpoint(&self, name: &str) -> Result<Endpoint, SupervisionError> {
        if self.cfg().child_transport == "unix" {
            let socket = self
                .dirs
                .run_dir()
                .join(format!("{}.sock", blazar_core::profile::path_safe(name)))
                .display()
                .to_string();
            crate::uds::validate_socket_path(&socket).map_err(|e| {
                SupervisionError::Internal(anyhow::anyhow!("child socket for {name}: {e}"))
            })?;
            return Ok(Endpoint::Unix { socket });
        }
        let port = std::net::TcpListener::bind(("127.0.0.1", 0))
            .and_then(|l| l.local_addr())
            .map_or(0, |a| a.port());
        Ok(Endpoint::Tcp {
            host: "127.0.0.1".into(),
            port,
        })
    }

    fn record_restart(&self, name: &str) {
        let mut entry = self.restarts.entry(name.to_string()).or_default();
        entry.push(Instant::now());
        entry.retain(|t| t.elapsed() < self.circuit_window);
    }

    /// Time until the circuit breaker admits `name` again, while it is
    /// open. The breaker counts the restarts younger than
    /// `circuit_window`; it closes once all but the newest
    /// `max_restarts` of them have aged out, so the closing moment is
    /// set by the newest restart that has to leave the window.
    /// `None` while the circuit is closed. The gateway turns this into
    /// `Retry-After`, so a caller waits out the window instead of
    /// re-hitting a lane that cannot come back yet.
    #[must_use]
    pub fn circuit_remaining(&self, name: &str) -> Option<Duration> {
        let restarts = self.restarts.get(name)?;
        let now = Instant::now();
        let mut ages: Vec<Duration> = restarts
            .iter()
            .map(|t| now.saturating_duration_since(*t))
            .filter(|age| *age < self.circuit_window)
            .collect();
        if ages.len() <= self.max_restarts {
            return None;
        }
        ages.sort_unstable();
        let closes_when_gone = ages.get(self.max_restarts)?;
        Some(self.circuit_window.saturating_sub(*closes_when_gone))
    }

    /// True when no name is mid-teardown - leaked marks would defer
    /// every future spawn of that name (starvation class).
    pub async fn evicting_is_empty(&self) -> bool {
        self.evicting.lock().await.is_empty()
    }

    /// Idempotent; publishes
    /// Evicted.
    pub async fn evict(&self, name: &str) -> Result<()> {
        let Some(inst) = self.instances.get(name).map(|i| i.clone()) else {
            return Ok(());
        };
        // Every eviction path funnels through here (admission capacity,
        // header-timeout wedge, idle ladder, user stop) - one line so a
        // vanished resident is always attributable in serve logs.
        tracing::info!(
            model = name,
            pid = inst.pid,
            "evict: terminating child and releasing the slot"
        );
        // F1: mark the name as being torn down for the whole evict; a
        // concurrent spawn retries instead of inserting a fresh child
        // that our cleanup would then race (map remove + pidfile/apikey
        // deletion under it). Cleared explicitly on every exit path -
        // see EvictingName (no Drop: it cannot await).
        let evicting = EvictingName::guard(self, name).await;
        let result = self.evict_teardown(name, &inst).await;
        evicting.release().await;
        self.park_adopted_shape(name);
        result
    }

    /// An adopted shape must not outlive the child that earned it: a
    /// cold spawn hours later would inherit a slot count no recent burst
    /// asked for (live receipt 2026-11-28: an adoption survived an unload
    /// and re-pinned the next spawn). Park it in the burst memory instead,
    /// dated from the eviction, so the next spawn re-seeds it only while
    /// the burst is still recent. A sibling that stays resident (pre-warm
    /// cutover, replicas) keeps the adoption - that shape is still in
    /// service. So does a reshape: it evicts its own model to respawn it
    /// at the adopted count while the queue entry is still pending.
    fn park_adopted_shape(&self, key: &str) {
        let model = model_of_key(key).to_string();
        let still_resident = self
            .instances
            .iter()
            .any(|inst| model_of_key(inst.key()) == model);
        if !still_resident
            && !self.reshape_queue.contains_key(model.as_str())
            && let Some(shape) = self.adopted_slots.remove(&model).map(|(_, shape)| shape)
        {
            self.burst_shape.insert(model, (shape, Instant::now()));
        }
    }

    async fn evict_teardown(&self, name: &str, inst: &Arc<Instance>) -> Result<()> {
        // Our own teardown just (re)claimed card capacity: the census
        // cache must not survive it, or the next spawn plans against the
        // PRE-evict free-VRAM reading (live-repro'd: 7637 MiB free, a
        // stale census said 3177, and the 8B spawn needlessly split
        // layers / declined its draft).
        *self.census_cache.lock().expect("census cache lock") = None;
        // A clean teardown (user stop / idle ladder / capacity) resets
        // the crash history for this key: the next spawn is a cold
        // start, not a respawn-after-crash.
        self.unclean_dead.remove(name);
        // Session bank, choke point #1 (FIX1): EVERY eviction path -
        // gateway requests, idle ladder, capacity pressure - flows
        // through here, so the `_auto-<ctx>` checkpoint is saved exactly
        // once, bounded, and only for idle instances (live requests own
        // their KV).
        self.bank_save(inst).await;
        // LC1 negative feedback: an eviction with the never-served flag
        // still set falsified the predictive preload - decay the
        // transitions that spawned it so they stop resurrecting the
        // model every reaper tick. `name` is the instance key; the
        // flag and the graph key by model.
        let model = model_of_key(name);
        if self.preload_awaiting_use.remove(model).is_some() {
            self.decay_transitions_to(model);
        }
        *inst.state.write().expect("state lock") = InstanceState::Evicted;
        self.evictions.fetch_add(1, Ordering::Relaxed);
        self.bus.publish(BlazarEvent::InstanceStateChanged {
            name: name.to_string(),
            state: InstanceState::Evicted,
        });
        {
            let mut child = inst.child.lock().await;
            terminate_group(inst.pid, self.shutdown_grace, &mut child).await?;
        }
        // F1: a concurrent respawn can insert a FRESH instance under
        // this name while we waited in the terminate grace; only tear
        // down the map entry + runtime files when the live entry is
        // still OURS (ptr identity). Deleting a fresh child here would
        // orphan it (kill_on_drop SIGKILL mid-request) and remove its
        // pidfile/apikey under it.
        if self
            .instances
            .remove_if(name, |_k, live| Arc::ptr_eq(live, inst))
            .is_some()
        {
            let _ = std::fs::remove_file(self.dirs.run_dir().join(format!("{name}.pid")));
            // Child-auth keyfile dies with the child (its secret too).
            let _ = std::fs::remove_file(self.dirs.run_dir().join(format!("{name}.apikey")));
            // Unix-transport socket dies with the child - under the same
            // ptr-identity guard: a respawn that won the race rebound
            // this exact path, and unlinking it would pull the live
            // child's transport out from under it.
            if let Endpoint::Unix { socket } = &inst.endpoint {
                let _ = std::fs::remove_file(socket);
            }
        } else {
            tracing::info!(
                model = name,
                "evict: map entry was replaced by a respawn during termination - fresh instance left intact"
            );
        }
        Ok(())
    }

    /// Model-level evict (B1): stop the model AND all its replicas
    /// (`qwen`, `qwen#1`, `qwen#2`, ...). This is the user-facing stop
    /// (gateway /api/stop, CLI); internal paths (reaper, capacity)
    /// call [`Supervisor::evict`] with one exact key. Force wins over
    /// session pins: they die with the model (R3).
    pub async fn evict_model(&self, model: &str) -> Result<()> {
        let released = self.sessions.release_model(model);
        if released > 0 {
            tracing::info!(target: "blazar::sessions", model = %model, released, "force stop released session pins");
        }
        // Every instance-key grammar of this model dies with it: plain,
        // `#replica`, `@vision` (lazy projector respawn), and combined
        // forms - a bare `model@vision` slot survived keep_alive:0 pings
        // before (live-repro'd: the vision bench lane respawned under the
        // suffixed key, the unload ping evicted only the text slot, and
        // the server still "held a live slot" minutes later).
        let keys: Vec<String> = self
            .instances
            .iter()
            .map(|e| e.key().clone())
            .filter(|k| model_of_key(k) == model)
            .collect();
        for k in keys {
            self.evict(&k).await?;
        }
        Ok(())
    }

    /// Bank filename for an instance: ctx-scoped (FIX4) so a checkpoint
    /// saved at ctx A never restores into a child spawned at ctx B.
    fn bank_file(&self, name: &str, ctx: u32) -> std::path::PathBuf {
        self.dirs
            .sessions_dir()
            .join(blazar_core::profile::path_safe(name))
            .join(format!("_auto-{ctx}"))
    }

    /// Bank filename for slot `id` of an instance: slot 0 keeps the
    /// legacy `_auto-<ctx>` name (banks written before multi-slot saves
    /// stay restorable); slots > 0 bank as `_auto-<ctx>-s<id>`.
    fn bank_slot_file(&self, name: &str, ctx: u32, id: u32) -> std::path::PathBuf {
        if id == 0 {
            return self.bank_file(name, ctx);
        }
        self.bank_file(name, ctx)
            .with_file_name(format!("_auto-{ctx}-s{id}"))
    }

    /// Parse a bank filename back to its slot id: `_auto-<ctx>` is slot
    /// 0 (legacy), `_auto-<ctx>-s<N>` is slot N; anything else - other
    /// ctx banks, identity manifests - is not part of this set.
    fn bank_slot_of(file: &std::ffi::OsStr, ctx: u32) -> Option<u32> {
        let name = file.to_str()?;
        if name == format!("_auto-{ctx}") {
            return Some(0);
        }
        name.strip_prefix(&format!("_auto-{ctx}-s"))
            .and_then(|tail| tail.parse::<u32>().ok())
    }

    /// The child's decode-slot count from its own argv (`-np` /
    /// `--parallel`), config fallback, floor 1 - the same walk
    /// `slot_headroom` does per replica.
    fn instance_slot_count(&self, inst: &Arc<Instance>) -> u32 {
        argv_slots(&inst.argv, self.cfg().slots)
    }

    /// Session-bank restore, IN-SPAWN and synchronous: warms the child's
    /// KV for conversation continuations (ctx-matched bank sets) BEFORE
    /// anything generates on the child. Every `_auto-<ctx>` member is
    /// restored into its own slot id - a `-np N` child wakes with ALL
    /// banked conversations warm, not just slot 0's. The previous
    /// detached design posted the restore into live traffic after a
    /// busy-poll race - a request arriving inside the restore window
    /// wedged on the child's slot pipeline forever (observed x4 live,
    /// including two benchmark requests). Runs inside the spawn path
    /// only; the trigger request and every later one find the bank
    /// already applied. Bounded (5 s per slot): a slow or dead endpoint
    /// continues cold - the bank stays on disk for the next spawn.
    /// A #20 identity mismatch SKIPS the set: injecting KV from a
    /// different runtime shape is worse than a cold start.
    // Call-shape is fixed by the spawn site (identity inputs); the arg
    // count mirrors the identity tuple it verifies.
    #[allow(clippy::too_many_arguments)]
    async fn bank_restore_sync(
        &self,
        key: &str,
        endpoint: &blazar_core::Endpoint,
        ctx: u32,
        auth: Option<&str>,
        kind: blazar_core::engine_kind::EngineKind,
        engine_tag: &str,
        slots: u32,
    ) {
        if !self.cfg().session_bank {
            return;
        }
        // Engine capability gate: `/slots/{id}?action=restore` is a
        // llama-server API. On lanes without it the sweep below would
        // post dead requests (or silently skip) - the honest behavior
        // is to not look for banks at all.
        if !kind.supports_slot_banks() {
            return;
        }
        // The bank set of this shape: slot 0's legacy `_auto-<ctx>` plus
        // every `_auto-<ctx>-s<id>` written by the multi-slot sweep
        // (sorted so slot 0 - the hot path - restores first).
        let file = self.bank_file(key, ctx);
        let mut restores: Vec<(u32, String)> = Vec::new();
        if file.exists() {
            restores.push((0, format!("_auto-{ctx}")));
        }
        if let Some(dir) = file.parent()
            && let Ok(rd) = std::fs::read_dir(dir)
        {
            for entry in rd.flatten() {
                let name = entry.file_name();
                if let Some(id) = Self::bank_slot_of(&name, ctx)
                    && id != 0
                {
                    restores.push((id, name.to_string_lossy().into_owned()));
                }
            }
        }
        restores.sort_unstable();
        // A child with N decode slots has no slot N+ to inject into: the
        // bank of a wider shape keeps those files on disk (the next
        // reshape back restores them) instead of posting restores the
        // engine must refuse.
        restores.retain(|(id, _)| *id < slots.max(1));
        if restores.is_empty() {
            return;
        }
        // Identity gate (config + weights + engine unchanged since the
        // bank was written): a stale bank restores garbage prefixes.
        // Manifests are identical across the set (same live instance),
        // so any member's manifest gates the whole set.
        let gate_file = self.bank_slot_file(key, ctx, restores[0].0);
        // Fail-closed: a missing manifest or an unavailable current
        // identity REJECTS the restore (cold start) instead of an empty
        // mismatch list that would let unverified state through. The
        // identity is built from the canonical model name (instance
        // keys carry `#N` replica suffixes) and the engine actually
        // serving it, then compared with the strict restore verifier.
        let canonical = key.split('#').next().unwrap_or(key);
        let diffs = match (
            blazar_core::session_identity::read_manifest(&gate_file),
            blazar_core::session_identity::build_for_instance(
                &self.dirs,
                &self.cfg(),
                canonical,
                engine_tag,
                kind,
                ctx,
                slots,
            ),
        ) {
            (Some(saved), Some(cur)) => {
                blazar_core::session_identity::verify_for_restore(&saved, &cur)
            }
            (None, _) => vec!["checkpoint identity manifest missing".to_string()],
            (_, None) => vec!["current runtime identity unavailable".to_string()],
        };
        if !diffs.is_empty() {
            tracing::warn!(
                target: "blazar::bank",
                model = key,
                "bank identity mismatch - SKIPPING restore ({}); continuing cold",
                diffs.join("; ")
            );
            return;
        }
        // Same REST surface on both transports (b11147 llama-server
        // binds .sock paths via --host); the dial helper picks the
        // client, the slot endpoints are unchanged.
        let (client, base) = child_dial(endpoint);
        for (id, filename) in restores {
            self.bank_restore_one(&client, &base, key, auth, kind, id, &filename)
                .await;
        }
    }

    /// One slot's restore POST with truth-check logging. HTTP 200 alone
    /// does not prove KV injection (upstream has a restored-then-empty
    /// re-prefill bug class): the response's `n_restored` is the
    /// injection count, and the first request's cached-token counter
    /// (gateway A9) backstops the lookup-miss variant. Live-probed on
    /// b11070: restore of 31 saved tokens -> next same-prefix completion
    /// ran `cache_n=23`, `prompt_n=1`.
    // Eight params: the truth-check logging policy keeps key/auth/kind
    // alongside the dial context rather than a bundle struct for one caller.
    #[allow(clippy::too_many_arguments)]
    async fn bank_restore_one(
        &self,
        client: &reqwest::Client,
        base: &str,
        key: &str,
        auth: Option<&str>,
        kind: blazar_core::engine_kind::EngineKind,
        id: u32,
        filename: &str,
    ) {
        // Same protocol as the save sweep, through the same
        // engine-neutral connector; logging here remains the
        // truth-check policy (n_restored is the injection count).
        let cfg = self.cfg();
        let connector = crate::kv::registry::connector_for(
            kind,
            auth.map(str::to_string),
            cfg.router.then(|| key.to_string()),
            cfg.kv.lmcache.enabled && cfg.sglang.lmcache.enabled,
        );
        match connector
            .import_prefix(crate::kv::KvImportRequest {
                slot: id,
                filename,
                client,
                base,
            })
            .await
        {
            Ok(receipt) => {
                let tokens_back = receipt.tokens;
                match tokens_back {
                    Some(0) => tracing::warn!(
                        target: "blazar::bank",
                        model = key,
                        "bank restore returned ok but restored 0 tokens - empty or incompatible checkpoint; continuing cold"
                    ),
                    Some(n) => tracing::info!(
                        target: "blazar::bank",
                        model = key,
                        "restored banked session {filename} into slot {id} ({n} tokens into slot KV)"
                    ),
                    None if id == 0 => tracing::info!(
                        target: "blazar::bank",
                        model = key,
                        "restored banked session {filename} (no token count in response)"
                    ),
                    None => {}
                }
            }
            Err(e) => {
                tracing::warn!(
                    target: "blazar::bank",
                    model = key,
                    "bank restore failed on slot {id}: {e:#} - continuing cold"
                );
            }
        }
    }
    /// Best-effort `_auto-<ctx>` saves before termination: EVERY slot of
    /// the child, not just slot 0 - with `-np N` the conversation lands
    /// on a nondeterministic slot and a slot-0-only bank misses it (the
    /// 2026-09-27 prod sweep caught exactly that). Each save is bounded
    /// (2 s) and the sweep stops at `BANK_SAVE_TOTAL_BUDGET`; failures
    /// cost a re-prefill, never the evict. A slot reporting `n_saved: 0`
    /// held no cached prefix - its file is removed. The truth indicator
    /// is the save response itself: the `/slots` listing's
    /// `n_prompt_tokens_cache` reads 0 on idle slots even when a save
    /// banks hundreds of tokens (live-probed on b11202).
    // slot listing, per-slot save calls, and the hoard guard form one ledger
    #[allow(clippy::too_many_lines)]
    async fn bank_save(&self, inst: &Arc<Instance>) {
        if !self.cfg().session_bank || inst.in_flight.load(Ordering::SeqCst) > 0 {
            return;
        }
        // PD-family keys (`#pd-pre`/`#pd-dec`/`#pd-router`) are one
        // disaggregated unit, not independent cache owners - the
        // router never holds model KV and worker KV moves through the
        // engine's own transfer lane. The capability gate below
        // already excludes their engine today; this guard survives any
        // future widening of it. Cold beats a checkpoint of a synthetic
        // identity.
        if is_pd_family_key(&inst.name) {
            return;
        }
        // Dirty gate: the sweep exists to persist KV that is NEWER than
        // the last bank. A not-dirty instance has nothing new - and for
        // a child that already slept (KV dropped at sleep, live-repro'd
        // 2026-11-03) a save would answer `n_saved: 0` and the Some(0)
        // branch would DELETE the good pre-sleep checkpoint. Never dial,
        // never touch files.
        if !inst.bank_dirty.load(Ordering::SeqCst) {
            tracing::debug!(
                target: "blazar::bank",
                model = %inst.name,
                "bank sweep skipped: no requests completed since the last bank"
            );
            return;
        }
        // Engine capability gate: the save sweep speaks llama-server's
        // `/slots/{id}?action=save`. On any other lane each evict would
        // burn up to 2 s of timeout per slot against an endpoint that
        // 404s - skip the sweep and say why once, so the absence of
        // session continuity is explicit rather than silent.
        if !inst.kind.supports_slot_banks() {
            tracing::debug!(
                target: "blazar::bank",
                model = %inst.name,
                engine = inst.kind.as_str(),
                "session bank skipped: engine kind lacks the /slots checkpoint API"
            );
            return;
        }
        let slots = self.instance_slot_count(inst);
        let t0 = std::time::Instant::now();
        let mut banked_bytes = 0u64;
        let mut failed = 0u32;
        let mut complete = true;
        for id in 0..slots {
            if t0.elapsed() > BANK_SAVE_TOTAL_BUDGET {
                tracing::warn!(
                    target: "blazar::bank",
                    model = %inst.name,
                    "bank sweep past budget - slots {id}..{slots} left unbanked"
                );
                complete = false;
                break;
            }
            let filename = if id == 0 {
                format!("_auto-{}", inst.profile_ctx)
            } else {
                format!("_auto-{}-s{id}", inst.profile_ctx)
            };
            let file = self.bank_slot_file(&inst.name, inst.profile_ctx, id);
            // Slot IO rides the engine-neutral connector; file naming,
            // budgeting and identity manifests stay here (the
            // connector owns the protocol, the supervisor the policy).
            let (client, base) = child_dial(&inst.endpoint);
            let cfg = self.cfg();
            let connector = crate::kv::registry::connector_for(
                inst.kind,
                inst.auth.clone(),
                cfg.router.then(|| inst.name.clone()),
                cfg.kv.lmcache.enabled && cfg.sglang.lmcache.enabled,
            );
            let (saved, ok) = match connector
                .export_prefix(crate::kv::KvExportRequest {
                    slot: id,
                    filename: &filename,
                    client: &client,
                    base: &base,
                })
                .await
            {
                Ok(receipt) => (receipt.tokens, true),
                Err(e) => {
                    tracing::debug!(
                        target: "blazar::bank",
                        model = %inst.name,
                        "slot {id} export failed: {e}"
                    );
                    (None, false)
                }
            };
            if !ok {
                failed += 1;
                tracing::debug!(
                    target: "blazar::bank",
                    model = %inst.name,
                    "slot {id} save failed (child busy or gone)"
                );
                continue;
            }
            if saved == Some(0) {
                // The slot held no cached prefix - drop the empty file.
                tracing::debug!(
                    target: "blazar::bank",
                    model = %inst.name,
                    "slot {id} held no cached prefix - empty bank removed"
                );
                let _ = std::fs::remove_file(&file);
                continue;
            }
            if let Some(n) = saved {
                tracing::debug!(
                    target: "blazar::bank",
                    model = %inst.name,
                    "banked {filename} checkpoint: {n} tokens"
                );
            }
            if let Ok(md) = std::fs::metadata(&file) {
                banked_bytes += md.len();
            }
            // #20 identity manifest: stamp the shape so bank restores
            // can refuse stale KV. Bound to the ACTUAL serving instance
            // (engine tag/kind from the instance, effective ctx and
            // live slot count) and the CANONICAL model name - instance
            // keys carry `#N` replica suffixes that would miss the
            // model row and silently weaken identity to None==None.
            let canonical = inst.name.split('#').next().unwrap_or(&inst.name);
            match blazar_core::session_identity::build_for_instance(
                &self.dirs,
                &self.cfg(),
                canonical,
                &inst.engine_tag,
                inst.kind,
                inst.profile_ctx,
                self.instance_slot_count(inst),
            ) {
                Some(id) => {
                    if let Err(e) = blazar_core::session_identity::write_manifest(&file, &id) {
                        tracing::warn!(target: "blazar::bank", model = %inst.name, "bank identity write failed: {e}");
                    }
                }
                None => {
                    tracing::warn!(target: "blazar::bank", model = %inst.name, "bank identity indeterminate - checkpoint left unverified");
                }
            }
        }
        // Sweep summary: the per-slot lines above are debug - a default-
        // INFO log must still answer "did the bank land, and how much".
        if failed > 0 {
            // W2: a failed sweep re-arms by design, but a child whose
            // slot state is permanently broken would be dialed every
            // reaper tick for its whole life (observed 2026-11-29:
            // suspend-damaged slot, 60+ consecutive failed sweeps).
            // Count the streak, escalate once, then stop dialing until
            // new traffic re-arms (`mark_bank_dirty`) or the ladder
            // evicts the instance - both clear the streak.
            self.bank_save_failures_total
                .fetch_add(u64::from(failed), Ordering::Relaxed);
            let streak = inst.bank_save_streak.fetch_add(1, Ordering::SeqCst) + 1;
            if streak >= Self::BANK_SAVE_SURRENDER_STREAK
                && !inst.bank_save_surrendered.swap(true, Ordering::SeqCst)
            {
                // Escalate exactly once per surrender epoch: the
                // every-sweep WARN below is the heartbeat of the
                // failure; this ERROR is the "it is not transient"
                // line an operator greps for.
                tracing::error!(
                    target: "blazar::bank",
                    model = %inst.name,
                    streak,
                    "slot saves failed {streak} sweeps straight - bank surrendering, those sessions restore cold; new traffic re-arms the sweep"
                );
            }
            tracing::warn!(
                target: "blazar::bank",
                model = %inst.name,
                streak,
                "{failed} slot save(s) failed - those sessions restore cold"
            );
        } else if complete {
            // Every slot answered: the on-disk bank now represents the
            // child's KV. Close the dirty epoch (a later completed
            // request re-arms it) and clear any failure streak - the
            // child recovered. A failed sweep stays armed and the
            // reaper retries while the child is still awake, until
            // the streak surrenders it.
            inst.bank_save_streak.store(0, Ordering::SeqCst);
            inst.bank_save_surrendered.store(false, Ordering::SeqCst);
            inst.bank_dirty.store(false, Ordering::SeqCst);
        }
        if banked_bytes > 0 {
            // u64 byte counts stay exact in f64 far past any real bank size
            #[allow(clippy::cast_precision_loss)]
            let banked_mib = banked_bytes as f64 / 1_048_576.0;
            tracing::info!(
                target: "blazar::bank",
                model = %inst.name,
                "banked {} MiB of slot KV - session restore covers the next spawn",
                banked_mib
            );
        }
        // Hoard guard: a per-model bank set over 512 MiB is storage
        // abuse, not a cache - drop the whole set and say so once.
        if banked_bytes > 512 * 1024 * 1024 {
            for id in 0..slots {
                let _ = std::fs::remove_file(self.bank_slot_file(&inst.name, inst.profile_ctx, id));
            }
            tracing::warn!(
                target: "blazar::bank",
                model = %inst.name,
                "banked set {} MiB across {slots} slots exceeds the 512 MiB cap - dropped",
                banked_bytes / (1024 * 1024)
            );
        }
    }

    /// F3/W2 re-arm: a completed request may have changed slot KV, so
    /// the bank-before-sleep sweep must run again (cleared by the
    /// reaper once banked). New traffic is also the recovery signal
    /// for a surrendered sweep - a child that failed its saves past
    /// the streak threshold gets a fresh chance each busy epoch, so a
    /// child that recovered re-banks on its next idle window instead
    /// of staying cold until eviction replaces it.
    fn mark_bank_dirty(&self, i: &Instance) {
        // `self` is unused on purpose: the re-arm reads as a
        // supervisor action at the call sites (`sup.mark_bank_dirty`)
        // so the lane's bookkeeping stays one story.
        let _ = self;
        i.bank_dirty.store(true, Ordering::SeqCst);
        i.bank_save_surrendered.store(false, Ordering::SeqCst);
        i.bank_save_streak.store(0, Ordering::SeqCst);
    }

    /// Live instances whose slot-save sweep has surrendered (metrics
    /// gauge): children failing saves past the streak threshold, cold
    /// until new traffic re-arms or eviction replaces them.
    #[must_use]
    pub fn bank_save_stuck(&self) -> usize {
        self.instances
            .iter()
            .filter(|e| e.value().bank_save_surrendered.load(Ordering::SeqCst))
            .count()
    }

    /// Stop every instance (daemon shutdown). Bounded by grace per child.
    pub async fn shutdown_all(&self) -> Result<()> {
        let names: Vec<String> = self.instances.iter().map(|e| e.key().clone()).collect();
        for n in names {
            self.evict(&n).await?;
        }
        // Shared KV daemon dies with the fleet it served - the L1 pool
        // is pinned RAM and must not outlive the supervisor.
        self.lmcache.shutdown().await;
        // Children are reaped above; any offload mmap still in /dev/shm
        // has no owner left and would outlive the daemon.
        crate::shm_sweep::sweep_orphaned_offload_mmaps();
        Ok(())
    }

    /// Daemon idle gate: the same argv predicate that armed the spawn
    /// hook decides liveness here, so the reap can neither strand a
    /// consumer nor hold the pinned L1 pool past the last one. Budget
    /// rides the operator's engine idle knob (`idle_timeout_secs`).
    async fn reap_lmcache_daemon(&self) {
        let consumers = self
            .instances
            .iter()
            .filter(|e| crate::lmcache::argv_dials_lmcache(e.value().kind, &e.value().argv))
            .count();
        let budget = std::time::Duration::from_secs(self.cfg().idle_timeout_secs);
        self.lmcache.reap_idle(budget, consumers).await;
    }

    /// Liveness breadcrumb emitted from the reaper loop: one INFO line
    /// per interval so a future silent-logging window shows up as a
    /// provable timestamp gap in the durable log instead of being
    /// indistinguishable from quiet. Born from the 2026-11-22 incident
    /// (docs/issues/012-silent-log-freeze.md): all log sinks went dark
    /// for ~10 minutes under load while the daemon kept serving, and
    /// post-mortems had no way to bound when emission stopped.
    const DAEMON_HEARTBEAT_INTERVAL: std::time::Duration = std::time::Duration::from_secs(60);

    /// Consecutive failed save sweeps before an instance's bank sweep
    /// surrenders (stops dialing the child). Six sweeps at the ~10 s
    /// reaper cadence bounds the churn window to about a minute while
    /// still riding out transient child hiccups.
    const BANK_SAVE_SURRENDER_STREAK: u32 = 6;

    /// Minimum wall-vs-monotonic divergence (milliseconds) before a
    /// heartbeat window is reported as a host suspend. Small drifts
    /// between the two clocks stay under this; a real S3 sleep leaves
    /// the wall clock seconds-to-hours ahead of the monotonic one.
    const HOST_SUSPEND_REPORT_MS: u64 = 2_000;

    /// Suspend/step detection math, isolated for tests: given the wall
    /// and monotonic deltas over one heartbeat window, the gap the host
    /// spent suspended (or the wall clock jumped forward). Zero when
    /// the clocks agree or the wall clock stepped backwards.
    #[must_use]
    fn suspend_gap_ms(wall_delta: std::time::Duration, mono_delta: std::time::Duration) -> u64 {
        let wall_ms = wall_delta.as_millis();
        let mono_ms = mono_delta.as_millis() + u128::from(Self::HOST_SUSPEND_REPORT_MS);
        if wall_ms > mono_ms {
            // Saturate rather than truncate: a u64 of milliseconds is
            // 584 million years of host sleep.
            u64::try_from(wall_ms - mono_ms).unwrap_or(u64::MAX)
        } else {
            0
        }
    }

    /// Reaper: implements the ladder (Ready->Sleeping at `idle_sleep_secs`,
    /// ->Evicted at `idle_timeout_secs`). Runs until the manager is dropped.
    #[must_use]
    pub fn spawn_reaper(self: &Arc<Self>) -> tokio::task::JoinHandle<()> {
        let mgr = Arc::clone(self);
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(mgr.reaper_interval);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            let mut heartbeat_at = Instant::now();
            // Wall/mono pair sampled at each heartbeat; the FIRST beat
            // only establishes the baseline (nothing to compare yet).
            let mut clock_baseline: Option<(std::time::SystemTime, Instant)> = None;
            loop {
                tokio::select! {
                    _ = ticker.tick() => {
                        mgr.reap_dead_children().await;
                        mgr.reap_once().await;
                        mgr.reap_lmcache_daemon().await;
                        mgr.autotune_schedule_tick();
                        if heartbeat_at.elapsed() >= Self::DAEMON_HEARTBEAT_INTERVAL {
                            heartbeat_at = Instant::now();
                            let wall_now = std::time::SystemTime::now();
                            if let Some((wall_then, mono_then)) = clock_baseline {
                                let wall_delta = wall_now
                                    .duration_since(wall_then)
                                    .unwrap_or_default();
                                let gap = Self::suspend_gap_ms(
                                    wall_delta,
                                    mono_then.elapsed(),
                                );
                                if gap > 0 {
                                    mgr.host_suspend_ms_total
                                        .fetch_add(gap, std::sync::atomic::Ordering::Relaxed);
                                    mgr.host_suspend_events_total
                                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    // A separate line, deliberately: the
                                    // steady heartbeat stays byte-identical
                                    // for existing log parsers.
                                    tracing::info!(
                                        target: "blazar::heartbeat",
                                        approx_ms = gap,
                                        "host_suspended"
                                    );
                                }
                            }
                            clock_baseline = Some((wall_now, Instant::now()));
                            let resident = mgr.instances.len();
                            let inflight = mgr
                                .instances
                                .iter()
                                .map(|entry| entry.value().in_flight.load(Ordering::SeqCst))
                                .sum::<i64>();
                            tracing::info!(
                                target: "blazar::heartbeat",
                                resident,
                                inflight,
                                "daemon heartbeat"
                            );
                        }
                    }
                    // A model with a queued reshape went idle between
                    // ticks: drain now so the reshape lands at quiesce
                    // instead of up to a full tick later. Same task as
                    // the tick body, so the two drains never overlap.
                    () = mgr.reshape_nudge.notified() => {
                        mgr.drain_reshape_queue().await;
                    }
                }
            }
        })
    }

    /// F1 gate: the idle-to-RAM warm is pointless (and fights the
    /// engine) under `direct-io`, which exists precisely to bypass the
    /// page cache.
    fn idle_ram_warm_enabled(config: &Config) -> bool {
        config.idle_ram_warm && config.load_mode != "direct-io"
    }

    /// F1 primitive: sequentially read a file back into the OS page
    /// cache. Returns the bytes re-paged. Plain buffered reads - the
    /// kernel does the caching; the data itself is discarded.
    fn repage_file(path: &std::path::Path) -> std::io::Result<u64> {
        use std::io::Read;
        let mut file = std::fs::File::open(path)?;
        let mut buf = vec![0u8; RAM_WARM_CHUNK_BYTES];
        let mut total: u64 = 0;
        loop {
            let n = file.read(&mut buf)?;
            if n == 0 {
                return Ok(total);
            }
            total += n as u64;
        }
    }

    async fn reap_once(&self) {
        let now = Instant::now();
        // R3 session pins: drop expired windows first, then honor the
        // rest - a model with a live session skips the idle-eviction
        // branch (sleep-marking still applies: the process + RAM cache
        // survive a sleep, wake is cheap).
        let session_ttl = self.session_ttl();
        for expired in self.sessions.sweep(session_ttl) {
            tracing::debug!(target: "blazar::sessions", session = %expired, "session pin expired");
        }
        let mut evictions: Vec<(String, ModelRow)> = Vec::new();
        for entry in &self.instances {
            let inst = entry.value();
            if inst.in_flight.load(Ordering::SeqCst) > 0 {
                continue; // never evict or sleep-mark under load
            }
            let idle = now.duration_since(*inst.last_used.read().expect("idle lock"));
            let state = *inst.state.read().expect("state lock");
            let session_pinned = self
                .sessions
                .pins(model_of_key(&inst.name), session_ttl)
                .live;
            // F12 ollama keep_alive pin: same protection class as a live
            // session - a client that asked to keep the model loaded gets
            // no evict and no sleep-mark until its window lapses.
            let keep_alive = inst
                .keep_until
                .read()
                .expect("idle lock")
                .is_some_and(|t| t > now);
            if idle >= Duration::from_secs(self.cfg().idle_timeout_secs)
                && !session_pinned
                && !keep_alive
            {
                evictions.push((inst.name.clone(), inst.model.clone()));
            } else if state == InstanceState::Ready
                && self.hardware.has_gpu()
                && !keep_alive
                && inst.kind.supports_slot_banks()
                && inst.bank_dirty.load(Ordering::SeqCst)
                // W2: a surrendered instance has failed its saves past
                // the streak threshold - dialing it again this tick is
                // the unbounded churn the surrender exists to stop.
                // New traffic re-arms via `mark_bank_dirty`.
                && !inst.bank_save_surrendered.load(Ordering::SeqCst)
                && idle
                    >= Duration::from_secs(
                        self.cfg()
                            .idle_sleep_secs
                            .saturating_sub(BANK_LEADIN_SECS)
                            .max(1),
                    )
            {
                // F3 bank-before-sleep: the child drops slot KV at its
                // own sleep threshold, so the checkpoint must be swept
                // while it is still awake. Same idle clock both sides:
                // a late request resets this timer AND the child's, and
                // re-marks the instance dirty, so the next tick banks
                // again. bank_save owns the dirty marker: it clears the
                // marker when the sweep completes (a failed sweep stays
                // armed and retries next tick until sleep, evict, or
                // the failure streak surrenders the epoch).
                let inst2 = inst.clone();
                drop(entry);
                self.bank_save(&inst2).await;
            } else if idle >= Duration::from_secs(self.cfg().idle_sleep_secs)
                && state == InstanceState::Ready
                && self.hardware.has_gpu()
                && !keep_alive
            {
                // Child sleeps itself (--sleep-idle-seconds); mark observed.
                let inst2 = inst.clone();
                drop(entry);
                *inst2.state.write().expect("state lock") = InstanceState::Sleeping;
                self.bus.publish(BlazarEvent::InstanceStateChanged {
                    name: inst2.name.clone(),
                    state: InstanceState::Sleeping,
                });
            }
        }
        for (name, row) in evictions {
            if let Err(e) = self.evict(&name).await {
                tracing::error!(model = %name, "evict: {e:#}");
                continue;
            }
            // F1 RAM tier: refresh the evicted weights in the OS page
            // cache so a re-spawn mmaps warm instead of faulting from
            // storage. Best-effort, holds no VRAM.
            self.warm_ram_after_evict(&name, &row);
        }
        // LC1/LC4 ride the 10s reaper tick.
        self.maybe_preload().await;
        self.adaptive_slots_reap().await;
        self.measured_pressure_tick();
        self.autotune_advise_tick();
        self.host_pressure_tick().await;
    }

    /// Host-memory pressure state machine (P1 controller), one reaper
    /// tick at a time. Arms at DEGRADED, escalates at CRITICAL, and
    /// only relieves above RELIEVED (hysteresis - a box bouncing
    /// across one threshold must not flap admissions). Under PRESSURE
    /// the tick evicts exactly one coldest zero-in-flight resident via
    /// the existing capacity victim picker (never a model mid-request,
    /// never half a PD pair) - relief lands incrementally, not as a
    /// purge. Unreadable `MemAvailable` stands the machine down (state
    /// holds; the spawn guard still enforces its floor).
    async fn host_pressure_tick(&self) {
        let Some(avail_mib) = self.live_mem_available_mib() else {
            return;
        };
        let cur = self.host_pressure.load(std::sync::atomic::Ordering::SeqCst);
        let next = if avail_mib >= HOST_PRESSURE_RELIEVED_MIB {
            0
        } else if avail_mib <= HOST_PRESSURE_CRITICAL_MIB {
            2
        } else if avail_mib <= HOST_PRESSURE_DEGRADED_MIB {
            cur.max(1)
        } else {
            // Hysteresis band between DEGRADED and RELIEVED: hold the
            // armed state instead of flapping back to normal.
            cur
        };
        if next != cur {
            tracing::warn!(
                mem_available_mib = avail_mib,
                from = cur,
                to = next,
                "host memory pressure state changed (0 normal / 1 degraded / 2 pressure)"
            );
            self.host_pressure
                .store(next, std::sync::atomic::Ordering::SeqCst);
        }
        if next == 2 {
            if let Some(victim) = self.victim_key("") {
                tracing::warn!(
                    victim = %victim,
                    mem_available_mib = avail_mib,
                    "host pressure: evicting the coldest idle resident for RAM relief"
                );
                if let Err(e) = self.evict(&victim).await {
                    tracing::error!(model = %victim, "host-pressure evict: {e:#}");
                }
            } else {
                tracing::warn!(
                    mem_available_mib = avail_mib,
                    "host pressure: nothing evictable - all residents busy or pinned; admissions stay paused"
                );
            }
        }
    }

    /// How often the `autotune = "advise"` scan re-runs the evidence
    /// adviser across the store. Advice is cheap (local SQLite reads)
    /// but the log/event channel should not repeat every 10s reaper
    /// tick - once per 10 minutes matches the other teach dedups.
    const AUTOTUNE_ADVISE_INTERVAL: Duration = Duration::from_secs(600);

    /// `autotune = "advise"` posture: periodically run the read-only
    /// evidence adviser over every model and surface the opportunities
    /// it finds - one info log line plus a
    /// [`BlazarEvent::AutotuneAdvice`] per model with recommendations.
    /// Read-only by construction (`build_plan` mutates nothing); the
    /// operator closes each gap by hand (`optimize --plan` to inspect,
    /// `--run`/`--apply` to act). Skipped entirely - zero store opens -
    /// unless the config enables the posture and the interval elapsed.
    /// Public so integration tests drive the exact production scan
    /// without waiting on the reaper timer.
    pub fn autotune_advise_tick(&self) {
        if !self.cfg().autotune_advise() {
            return;
        }
        {
            let mut last = self
                .autotune_advise_at
                .lock()
                .expect("autotune advise lock");
            match *last {
                Some(at) if at.elapsed() < Self::AUTOTUNE_ADVISE_INTERVAL => return,
                _ => *last = Some(Instant::now()),
            }
        }
        // Unreadable evidence degrades loudly, never silently.
        let store = match Store::open(&self.dirs) {
            Ok(s) => s,
            Err(e) => {
                tracing::warn!("autotune advise: store unavailable, skipping scan: {e}");
                return;
            }
        };
        let engine = match store.active_engine() {
            Ok(e) => e,
            Err(e) => {
                tracing::warn!("autotune advise: engine row unreadable: {e}");
                return;
            }
        };
        let models = match store.list_models() {
            Ok(rows) => rows,
            Err(e) => {
                tracing::warn!("autotune advise: model list unreadable: {e}");
                return;
            }
        };
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            // epoch seconds cannot exceed i64::MAX physically; saturate
            // rather than wrap so a clock far in the future stays honest
            .map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX));
        for row in &models {
            let inputs = blazar_core::optimize::OptimizeInputs {
                row,
                engine: engine.as_ref(),
                config_ctx: self.cfg().default_ctx,
                now,
                workload_min_requests: blazar_core::optimize::WORKLOAD_MIN_REQUESTS,
            };
            match blazar_core::optimize::build_plan(&store, &inputs) {
                Ok(plan) if !plan.recs.is_empty() => {
                    let next = plan.recs.first().map(|r| r.cmd.clone());
                    tracing::info!(
                        model = %plan.model,
                        recs = plan.recs.len(),
                        "autotune advise: run `blazar optimize {} --plan` (next: {})",
                        plan.model,
                        next.as_deref().unwrap_or("n/a")
                    );
                    self.bus.publish(BlazarEvent::AutotuneAdvice {
                        model: plan.model.clone(),
                        warnings: plan
                            .findings
                            .iter()
                            .filter(|f| matches!(f.severity, blazar_core::optimize::Severity::Warn))
                            .count()
                            .try_into()
                            .unwrap_or(u32::MAX),
                        recommendations: plan.recs.len().try_into().unwrap_or(u32::MAX),
                        next,
                    });
                }
                Ok(_) => {}
                Err(e) => {
                    tracing::warn!(model = %row.name, "autotune advise: plan build failed: {e}");
                }
            }
        }
    }

    /// How often the `autotune = "scheduled"` posture starts a race
    /// pass. A pass spawns real engine children (about a minute per
    /// arm) and evicts the raced model's instances, so the cadence is
    /// hours, not minutes; within the window every model also carries
    /// its own freshness gate (see [`AUTOTUNE_SPEC_RECEIPT_MAX_AGE`]).
    const AUTOTUNE_SCHEDULE_INTERVAL: Duration = Duration::from_hours(6);

    /// Receipt freshness for the scheduled pass: a model whose newest
    /// spec receipt on this engine is younger than this stays
    /// untouched; older, hardware-mismatched or missing evidence
    /// re-races. Long enough that a tuned model is not re-measured
    /// daily, short enough that an engine upgrade (new fingerprint)
    /// or a week of drift gets caught.
    const AUTOTUNE_SPEC_RECEIPT_MAX_AGE: i64 = 7 * 24 * 3600;

    /// Workload-evidence window for race candidacy: a model is only
    /// raced when the gateway measured chat-shaped traffic for it in
    /// this window. Mirrors [`WORKLOAD_MIN_REQUESTS`]'s window so the
    /// scheduler's notion of "a model in use" never disagrees with the
    /// optimize ladder's.
    const AUTOTUNE_EVIDENCE_WINDOW_DAYS: i64 = 30;

    /// Fixed greedy probes for the parity gate: verified speculation
    /// (target-side acceptance) is output-equivalent to dense by
    /// construction, so every speculation arm must reproduce the dense
    /// reference's greedy text on these prompts. Wording is frozen on
    /// purpose - identical probes keep receipts comparable across
    /// passes - and the six shapes (code / exact instruction / factual
    /// recap / arithmetic / ordered formatting / token reordering) give
    /// a degraded arm six independent ways to trip. Receipts record
    /// `parity_pass`/`parity_total` counts rather than per-prompt
    /// outputs, so receipts raced under an older probe count remain
    /// valid evidence under their own n (the freshness gate re-races
    /// them onto the current set regardless).
    const AUTOTUNE_PARITY_PROMPTS: [&str; 6] = [
        "Write a Python function fib(n) that returns the n-th Fibonacci number using iteration, nothing else.",
        "List exactly three European capital cities, comma-separated, nothing else.",
        "Answer in one sentence: why does the sun rise in the east?",
        "Compute 17 * 23. Reply with only the final number, nothing else.",
        "Name the first four planets from the sun in order, comma-separated with no spaces, nothing else.",
        "Reply with the words apple banana cherry in reverse order, space-separated, nothing else.",
    ];

    /// `autotune = "scheduled"` posture: periodically race spec modes
    /// for models with stale receipts and land the measurements as
    /// receipts. This is the same race the manual `blazar tune <model>
    /// --race` runs, with two additions the unattended context
    /// demands: the pass only starts (and only continues) while a
    /// model's lane is idle - real traffic aborts that model's
    /// remaining arms - and every arm carries parity probes whose
    /// greedy outputs are compared against the dense reference before
    /// the receipt counts as adoption evidence (a parity-failed arm
    /// is still recorded, but [`best_measured_spec_mode`] refuses
    /// it). No config is ever written: adoption happens at spawn
    /// through the same receipt consult the manual path feeds.
    /// Detached from the reaper tick so a slow pass never delays the
    /// reaper ladder. Public so integration tests drive the exact
    /// production pass without waiting on the timer.
    pub fn autotune_schedule_tick(self: &Arc<Self>) {
        if !self.cfg().autotune_scheduled() {
            return;
        }
        {
            let mut last = self
                .autotune_schedule_at
                .lock()
                .expect("autotune schedule lock");
            match *last {
                Some(at) if at.elapsed() < Self::AUTOTUNE_SCHEDULE_INTERVAL => return,
                _ => *last = Some(Instant::now()),
            }
        }
        if self
            .autotune_race_busy
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            return;
        }
        let mgr = Arc::clone(self);
        tokio::spawn(async move {
            // Drop releases the single-flight guard on every exit path
            // of the pass, panics included.
            struct RaceGuard<'a>(&'a AtomicBool);
            impl Drop for RaceGuard<'_> {
                fn drop(&mut self) {
                    self.0.store(false, Ordering::SeqCst);
                }
            }
            let _guard = RaceGuard(&mgr.autotune_race_busy);
            mgr.autotune_race_pass().await;
        });
    }

    /// A model is raceable only when fully idle: no live instance of
    /// any of its keys carries traffic, and no spawn is mid-load. The
    /// scheduled pass must never race under (or evict) a serving child.
    fn model_lane_idle(&self, model: &str) -> bool {
        self.instances.iter().all(|e| {
            model_of_key(e.key()) != model || e.value().in_flight.load(Ordering::SeqCst) <= 0
        }) && !self.loading.contains_key(model)
    }

    /// Test-facing read of the scheduled-race single-flight flag:
    /// integration tests assert the guard releases after a pass.
    #[must_use]
    pub fn autotune_race_busy_for_test(&self) -> bool {
        self.autotune_race_busy.load(Ordering::SeqCst)
    }

    /// One scheduled race pass: for each stale GGUF model on the
    /// llamacpp lane (the only lane spec racing drives today), evict
    /// its idle children, race every manifest-advertised spec mode
    /// against dense with parity probes, land receipts, and warm the
    /// model back if it was resident. Traffic-aware at every step - a
    /// model that gains traffic is skipped, a model whose traffic
    /// returns mid-race aborts its remaining arms.
    // One scheduled pass, linearly ordered: lane setup -> evidence
    // floor -> per-model eligibility cascade -> race -> receipt write.
    // The ordering IS the invariant (a model is evicted only after it
    // clears every gate), and the autotune integration tests pin the
    // sequence - splitting for line count would scatter that contract.
    #[allow(clippy::too_many_lines)]
    async fn autotune_race_pass(self: &Arc<Self>) {
        let store = match Store::open(&self.dirs) {
            Ok(s) => s,
            Err(e) => {
                tracing::warn!("autotune race: store unavailable, skipping pass: {e}");
                return;
            }
        };
        // Same lane rule as the manual tune lane: the race drives
        // llama-server children, so argv compile needs a llamacpp
        // engine row (active-if-llamacpp, else first installed).
        let Some(engine_row) = store
            .active_engine()
            .ok()
            .flatten()
            .filter(|e| e.kind == blazar_core::engine_kind::EngineKind::LlamaCpp)
            .or_else(|| {
                store
                    .list_engines()
                    .ok()?
                    .into_iter()
                    .find(|e| e.kind == blazar_core::engine_kind::EngineKind::LlamaCpp)
            })
        else {
            tracing::debug!("autotune race: no llamacpp engine installed; nothing to race");
            return;
        };
        let mut manifest: crate::Manifest = match serde_json::from_str(&engine_row.manifest) {
            Ok(m) => m,
            Err(e) => {
                tracing::warn!("autotune race: engine manifest unreadable: {e}");
                return;
            }
        };
        manifest.anchor_server_path(&self.dirs.data_dir);
        // Race-provenance fingerprint matches the manual lane: the
        // engine row's manifest, not the live census.
        let race_hw =
            blazar_core::store::EvidenceAxes::hw_fingerprint_from_manifest(&engine_row.manifest);
        let bench_bin = match crate::bench::find_bench_bin(&self.dirs) {
            Ok(b) => b,
            Err(e) => {
                tracing::warn!("autotune race: llama-bench not found, skipping pass: {e}");
                return;
            }
        };
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX));
        let models = match store.list_models() {
            Ok(rows) => rows,
            Err(e) => {
                tracing::warn!("autotune race: model list unreadable: {e}");
                return;
            }
        };
        // Evidence floor: race only what the gateway has actually
        // served chat-shaped traffic for. Embedders, rerankers, TTS
        // voices and translation/OCR models are GGUF rows too, but
        // spec-decoding receipts are meaningless for them - and racing
        // a multi-GiB model nobody chats with is pure churn on the
        // lane. A fresh install earns its first race after its first
        // use, the same evidence-driven posture as the optimize
        // ladder's WORKLOAD_MIN_REQUESTS floor.
        let chat_evidenced: Vec<String> = store
            .list_usage_workload(Self::AUTOTUNE_EVIDENCE_WINDOW_DAYS)
            .unwrap_or_default()
            .into_iter()
            .filter(|w| {
                matches!(
                    w.kind.as_str(),
                    "interactive_chat" | "tool_execution" | "long_prefill"
                )
            })
            .map(|w| w.model)
            .collect();
        for row in models {
            // Chat-evidence gate (see above). `name:quant` request
            // traffic addresses this row through the gateway's alias
            // convention, so a suffixed workload row counts for its
            // base model.
            let evidenced = chat_evidenced
                .iter()
                .any(|m| m == &row.name || m.starts_with(&format!("{}:", row.name)));
            if !evidenced {
                tracing::debug!(
                    model = %row.name,
                    "autotune race: no chat workload evidence, skipping model"
                );
                continue;
            }
            // GGUF-only lane: the race compiles llama.cpp argv against
            // GGUF metadata (read failure = not a GGUF row / unreadable
            // file - skip either way, the manual lane owns the loud
            // error path).
            let Ok(gguf) = blazar_core::read_metadata_file(std::path::Path::new(&row.path)) else {
                continue;
            };
            let receipts = store
                .list_spec_receipts(&row.name, &engine_row.tag)
                .unwrap_or_default();
            let freshest = receipts.iter().map(|r| r.measured_at).max();
            let stale = match freshest {
                None => true,
                Some(at) => {
                    now - at > Self::AUTOTUNE_SPEC_RECEIPT_MAX_AGE
                        || receipts
                            .iter()
                            .all(|r| r.hw_fingerprint.as_deref() != race_hw.as_deref())
                }
            };
            if !stale {
                continue;
            }
            // Lane agreement: race only models that would actually
            // spawn on the llamacpp lane. Same resolver the spawn path
            // uses, so the scheduler can never race a model it would
            // never serve here; a routing refusal (uninstallable pin,
            // format with no lane) means the spawn would fail too -
            // not raceable either way.
            let overlay = self.cfg().overlay_for(&row.name);
            match self.resolve_routed_engine(&store, &overlay, &row) {
                Ok(Some((engine, _)))
                    if engine.kind() != blazar_core::engine_kind::EngineKind::LlamaCpp =>
                {
                    tracing::debug!(
                        model = %row.name,
                        "autotune race: routed off the llamacpp lane, skipping model"
                    );
                    continue;
                }
                Ok(_) => {}
                Err(_) => continue,
            }
            if !self.model_lane_idle(&row.name) {
                tracing::info!(
                    model = %row.name,
                    "autotune race: lane busy, skipping model this pass"
                );
                continue;
            }
            let was_resident = self
                .instances
                .iter()
                .any(|e| model_of_key(e.key()) == row.name);
            if let Err(e) = self.evict_model(&row.name).await {
                tracing::warn!(model = %row.name, "autotune race: evict failed: {e}");
                continue;
            }
            // Store reads before the async race: rusqlite handles are
            // !Send, so the racing fn never holds a connection.
            let draft_pick = crate::pick_draft(
                &store,
                &row.name,
                "auto",
                crate::lane_for(blazar_core::engine_kind::EngineKind::LlamaCpp),
                Some(&row.path),
            );
            // Typed draft-dflash pair, resolved with the same spawn
            // truth: only a Paired pick may race the dflash arm
            // (spawn-side compile refuses the mode without its pair).
            let dflash_pick = crate::pick_draft(
                &store,
                &row.name,
                "dflash",
                crate::lane_for(blazar_core::engine_kind::EngineKind::LlamaCpp),
                Some(&row.path),
            );
            let loras: Vec<(String, f64)> = store
                .list_loras(Some(&row.name))
                .unwrap_or_default()
                .into_iter()
                .map(|l| (l.path, l.scale))
                .collect();
            match self
                .autotune_race_model(
                    &row,
                    &gguf,
                    &engine_row,
                    &manifest,
                    &bench_bin,
                    draft_pick,
                    dflash_pick,
                    &loras,
                )
                .await
            {
                Ok(summary) => {
                    tracing::info!(
                        model = %row.name,
                        arms = summary.arms,
                        parity_failures = summary.parity_failures,
                        best = summary.best_mode.as_deref().unwrap_or("n/a"),
                        "autotune race: receipts landed (adoption resolves at spawn)"
                    );
                    self.bus.publish(BlazarEvent::AutotuneRace {
                        model: row.name.clone(),
                        arms: summary.arms,
                        parity_failures: summary.parity_failures,
                        best_mode: summary.best_mode,
                        best_gain_pct: summary.best_gain_pct,
                    });
                }
                Err(e) => {
                    tracing::warn!(model = %row.name, "autotune race: pass aborted: {e}");
                }
            }
            // Warm-back: a model the pass evicted from residency
            // returns to it, exactly as if it had been spawned for the
            // race itself.
            if was_resident && self.model_lane_idle(&row.name) {
                let mgr = Arc::clone(self);
                let key = row.name.clone();
                tokio::spawn(async move {
                    if let Err(e) = mgr.spawn_instance(&key).await {
                        tracing::warn!(
                            model = %key,
                            "autotune race: warm-back spawn failed: {e}"
                        );
                    }
                });
            }
        }
    }

    /// Race every advertised spec mode for one model and land the
    /// receipts. Returns a pass summary for the event/log lane. The
    /// dense arm always runs first (it is the parity reference and the
    /// throughput baseline); a mid-race traffic return aborts the
    /// remaining arms with the arms already landed kept. Store rows
    /// (loras, draft pick) are read by the caller - this fn never
    /// holds a store connection across an await (rusqlite handles are
    /// !Send), landing each receipt through a fresh per-use open.
    // One model's full race: dense reference arm first, then every
    // advertised spec arm, receipts landed per-arm through fresh store
    // opens (rusqlite is !Send). The parameter list is the race
    // context the caller already resolved - one slot per race axis.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    async fn autotune_race_model(
        self: &Arc<Self>,
        row: &ModelRow,
        gguf: &blazar_core::GgufMeta,
        engine_row: &blazar_core::store::EngineRow,
        manifest: &crate::Manifest,
        bench_bin: &std::path::Path,
        draft_pick: DraftPick,
        dflash_pick: DraftPick,
        loras: &[(String, f64)],
    ) -> Result<RacePassSummary> {
        let cfg = self.cfg();
        // Candidate arms exactly as the manual race builds them:
        // manifest-advertised modes only. The dflash arm additionally
        // needs the typed pair actually resolvable - advertised alone
        // would race a draft-free shape spawn-side compile refuses,
        // landing a receipt adoption could never serve.
        let mut modes = vec!["dense".to_string()];
        if manifest.spec_types.iter().any(|s| s == "ngram-simple") {
            modes.push("ngram".to_string());
        }
        let dflash_draft: Option<String> = match &dflash_pick {
            DraftPick::Paired(p) if manifest.spec_types.iter().any(|s| s == "draft-dflash") => {
                Some(p.clone())
            }
            _ => None,
        };
        if dflash_draft.is_some() {
            modes.push("dflash".to_string());
        }
        // Draft arm: resolve the catalog pair and verify the planner
        // actually engages it (identical compile-degrade guards as the
        // manual lane - a degraded pair must never reach the race).
        let overlay = cfg.overlay_for(&row.name);
        let data_dir = self.dirs.data_dir.to_string_lossy().into_owned();
        let hw = self.live_hardware();
        let base_input = crate::bench::build_input(
            &row.name,
            &row.path,
            u64::try_from(row.bytes.max(0)).unwrap_or(u64::MAX),
            blazar_core::ModelMeta::Gguf(gguf),
            &hw,
            &cfg,
            &overlay,
            loras,
            None,
            &engine_row.tag,
            &manifest.flags,
            &manifest.spec_types,
            &manifest.cache_types,
            Endpoint::Tcp {
                host: "127.0.0.1".into(),
                port: 0,
            },
            &data_dir,
            blazar_core::engine_kind::EngineKind::LlamaCpp,
        );
        let mut draft_pair: Option<(String, u32)> = None;
        if let DraftPick::Paired(dp) = &draft_pick
            && manifest.spec_types.iter().any(|s| s == "draft-simple")
        {
            let input_d = crate::bench::build_input(
                &row.name,
                &row.path,
                u64::try_from(row.bytes.max(0)).unwrap_or(u64::MAX),
                blazar_core::ModelMeta::Gguf(gguf),
                &hw,
                &cfg,
                &overlay,
                loras,
                Some(dp),
                &engine_row.tag,
                &manifest.flags,
                &manifest.spec_types,
                &manifest.cache_types,
                Endpoint::Tcp {
                    host: "127.0.0.1".into(),
                    port: 0,
                },
                &data_dir,
                blazar_core::engine_kind::EngineKind::LlamaCpp,
            );
            if let Ok(prof_d) = profile::compile(&input_d, &blazar_core::TuningOverrides::default())
            {
                let engaged = prof_d
                    .argv
                    .windows(2)
                    .any(|w| w == ["--spec-type", "draft-simple"]);
                if engaged {
                    let n_max = prof_d
                        .argv
                        .iter()
                        .position(|a| a == "--spec-draft-n-max")
                        .and_then(|i| prof_d.argv.get(i + 1))
                        .and_then(|v| v.parse::<u32>().ok())
                        .unwrap_or(3);
                    draft_pair = Some((dp.clone(), n_max));
                    modes.push("draft".to_string());
                } else {
                    tracing::debug!(
                        model = %row.name,
                        "autotune race: draft arm skipped - planner degraded the pair"
                    );
                }
            }
        }
        let base_race = profile::compile(&base_input, &blazar_core::TuningOverrides::default())
            .map_err(|e| anyhow!("profile: {e}"))?;
        let ngram_knobs = (cfg.ngram_size_m, cfg.ngram_size_n, cfg.ngram_min_hits);
        let mut summary = RacePassSummary {
            arms: 0,
            parity_failures: 0,
            best_mode: None,
            best_gain_pct: None,
        };
        let mut dense_tps = 0.0_f64;
        let mut dense_reference: Vec<String> = Vec::new();
        for mode in &modes {
            // In-flight abort: traffic that arrived since the last arm
            // stops the pass for this model - the arms already landed
            // stay, the remaining arms wait for the next stale pass.
            if summary.arms > 0 && !self.model_lane_idle(&row.name) {
                anyhow::bail!(
                    "traffic returned after {} arm(s) - aborting remaining arms",
                    summary.arms
                );
            }
            let race_argv = base_race.argv.clone();
            let mode_for_task = mode.clone();
            let draft = draft_pair.as_ref().map(|(p, n)| (p.clone(), *n));
            let dflash_path = dflash_draft.clone();
            let dirs = self.dirs.clone();
            let bin = bench_bin.to_path_buf();
            let outcome = tokio::task::spawn_blocking(move || {
                let tuner = crate::bench::Tuner {
                    dirs: &dirs,
                    bench_bin: bin,
                };
                tuner.race_one_mode(
                    &race_argv,
                    &mode_for_task,
                    draft.as_ref().map(|(p, n)| (p.as_str(), *n)),
                    dflash_path.as_deref(),
                    Some(ngram_knobs),
                    None,
                    &Self::AUTOTUNE_PARITY_PROMPTS,
                )
            })
            .await
            .map_err(|e| anyhow!("race task join failed: {e}"))??;
            if mode == "dense" {
                dense_tps = outcome.tok_per_s;
                dense_reference = outcome.greedy_outputs;
            } else {
                let parity_total = dense_reference.len().min(outcome.greedy_outputs.len());
                let parity_pass = dense_reference
                    .iter()
                    .zip(outcome.greedy_outputs.iter())
                    .take(Self::AUTOTUNE_PARITY_PROMPTS.len())
                    .filter(|(d, s)| d == s)
                    .count();
                let parity_ok = parity_total > 0 && parity_pass == parity_total;
                if !parity_ok {
                    summary.parity_failures += 1;
                }
                // Receipt params mirror the manual lane's provenance,
                // extended with the parity verdict the resolver's gate
                // reads. A parity-failed arm is recorded tuned=false:
                // untuned evidence must never adopt, whatever the
                // throughput said.
                let (params, tuned_arm) = match mode.as_str() {
                    "ngram" => {
                        let (size_m, size_n, min_hits) = ngram_knobs;
                        if size_m > 0 {
                            (
                                Some(format!(
                                    "{{\"size_m\":{size_m},\"size_n\":{size_n},\"min_hits\":{min_hits}}}"
                                )),
                                true,
                            )
                        } else {
                            (None, false)
                        }
                    }
                    "draft" => draft_pair.as_ref().map_or((None, false), |(path, n)| {
                        (
                            Some(format!("{{\"draft\":\"{path}\",\"draft_len\":{n}}}")),
                            true,
                        )
                    }),
                    _ => (None, true),
                };
                let params = Some(match params {
                    Some(p) => format!(
                        "{},\"parity_pass\":{parity_pass},\"parity_total\":{parity_total}}}",
                        p.trim_end_matches('}')
                    ),
                    None => {
                        format!("{{\"parity_pass\":{parity_pass},\"parity_total\":{parity_total}}}")
                    }
                });
                let tuned_arm = tuned_arm && parity_ok;
                Store::open(&self.dirs)?.put_spec_receipt(
                    &row.name,
                    &engine_row.tag,
                    mode,
                    outcome.tok_per_s,
                    dense_tps,
                    &blazar_core::store::SpecProvenance {
                        hw_fingerprint: race_hw_for(engine_row).as_deref(),
                        spec_params: params.as_deref(),
                        tuned: tuned_arm,
                        reps: 1,
                    },
                )?;
                summary.arms += 1;
                // round() first, so the cast lands on an integral-valued
                // f64; the ratio of two measured tok/s rates cannot reach
                // i64 range, so truncation is unreachable in practice.
                #[allow(clippy::cast_possible_truncation)]
                let gain = if dense_tps > 0.0 {
                    Some(((outcome.tok_per_s / dense_tps - 1.0) * 100.0).round() as i64)
                } else {
                    None
                };
                if summary
                    .best_gain_pct
                    .as_ref()
                    .is_none_or(|best| gain.is_some_and(|g| g > *best))
                {
                    summary.best_mode = Some(mode.clone());
                    summary.best_gain_pct = gain;
                }
            }
        }
        // Dense receipt lands last-shape-identical to the manual lane:
        // the baseline with no knobs to record. It carries no parity
        // keys - the resolver skips dense by construction.
        Store::open(&self.dirs)?.put_spec_receipt(
            &row.name,
            &engine_row.tag,
            "dense",
            dense_tps,
            dense_tps,
            &blazar_core::store::SpecProvenance {
                hw_fingerprint: race_hw_for(engine_row).as_deref(),
                spec_params: None,
                tuned: true,
                reps: 1,
            },
        )?;
        summary.arms += 1;
        Ok(summary)
    }

    /// Measured-pressure feedback loop (#28b): re-probe the GPU census
    /// Live hardware view: CPU/RAM via sysinfo + a REAL `--list-devices`
    /// census from the engine binary (llama lane; mistral.rs has no
    /// census flag). Falls back to the manifest's install-day snapshot
    /// when the census yields nothing (binary missing, backend init
    /// failed). The census spawns the engine binary - callers throttle
    /// to spawn-time and >=60s periodic.
    /// Live census cache lifetime: short enough that the pre-spawn
    /// guard re-measures on any normal (non-burst) spawn, long enough
    /// that a cold-start burst (spawn -> settle -> pressure tick -> next
    /// model's spawn) doesn't exec the census subprocess per step.
    const CENSUS_TTL: Duration = Duration::from_secs(10);

    /// TTL cache read (pure; testable without spawning the engine).
    fn census_from_cache(
        cache: &std::sync::Mutex<Option<(Instant, Hardware)>>,
        ttl: Duration,
    ) -> Option<Hardware> {
        let guard = cache.lock().expect("census cache lock");
        match guard.as_ref() {
            Some((at, hw)) if at.elapsed() < ttl => Some(hw.clone()),
            _ => None,
        }
    }

    fn live_hardware(&self) -> Hardware {
        if let Some(hw) = Self::census_from_cache(&self.census_cache, Self::CENSUS_TTL) {
            return hw;
        }
        let fresh = Self::live_hardware_with(&self.engine);
        *self.census_cache.lock().expect("census cache lock") =
            Some((Instant::now(), fresh.clone()));
        fresh
    }

    /// Engine-only live census, no `self` borrow: lets the post-spawn
    /// settle task run detached from the supervisor while the first
    /// request is already being served.
    fn live_hardware_with(engine: &Arc<dyn Engine>) -> Hardware {
        let manifest = engine.capabilities();
        if engine.kind() == blazar_core::engine_kind::EngineKind::LlamaCpp {
            return crate::probe::live_census_hardware(
                std::path::Path::new(&manifest.server_path),
                manifest,
            );
        }
        crate::probe::hardware_census(Vec::new(), manifest)
    }

    /// Live free VRAM across all census-visible cards, in MiB (the
    /// census TTL cache rides `live_hardware`). Zero when the census
    /// sees no GPU: callers must treat that as "gate inert", not
    /// "zero budget" - a headless box has no free-share to judge and
    /// keeps its boot-hardware behavior.
    pub fn live_free_vram_mib(&self) -> u64 {
        self.live_hardware().free_vram_mib()
    }

    /// The resident instance's measured settled VRAM in MiB (the
    /// card free-VRAM delta the post-spawn settle task recorded;
    /// 0 until the first settle). `None` when nothing is resident.
    /// Telemetry-grade by design: a stale or unsettle value only
    /// shifts one gate decision by one request cycle.
    pub fn settled_vram_mib(&self, model: &str) -> Option<u64> {
        self.instances
            .get(model)
            .map(|i| i.settled_mib.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// (at most once per minute - the probe spawns `--list-devices`) and
    /// teach loudly when any card runs over 95% committed. Card-LEVEL by
    /// design: a co-resident squatter (ollama, a desktop app) counts the
    /// same as our own children - the number that matters is what the
    /// NEXT spawn would see. Teach-only; spawn-time policy stays with the
    /// card-scoped planner (A15), whose inputs the spawn-path probe
    /// already refreshes.
    fn measured_pressure_tick(&self) {
        if self.instances.is_empty() || !self.hardware.has_gpu() {
            return;
        }
        let due = {
            let mut m = self.measured.lock().expect("measured lock");
            let due = m
                .last_probe
                .is_none_or(|t| t.elapsed() >= Duration::from_mins(1));
            if due {
                m.last_probe = Some(Instant::now());
            }
            due
        };
        if !due {
            return;
        }
        let now = self.live_hardware();
        for g in &now.gpus {
            if g.total_mib == 0 {
                continue;
            }
            let used_pct = (g.total_mib.saturating_sub(g.free_mib)) * 100 / g.total_mib;
            if used_pct <= 95 {
                continue;
            }
            let mut m = self.measured.lock().expect("measured lock");
            let stale = m
                .warned_cards
                .get(&g.name)
                .is_none_or(|t| t.elapsed() >= Duration::from_mins(10));
            if stale {
                m.warned_cards.insert(g.name.clone(), Instant::now());
                drop(m);
                tracing::warn!(
                    card = %g.name,
                    used_pct,
                    free_mib = g.free_mib,
                    "measured VRAM pressure: card is over 95% committed - new spawns will spill or degrade; free co-resident engines (blazar ps / ollama stop) or kv-quantize"
                );
            }
        }
    }

    /// Projector bytes the preload planner charges for a candidate:
    /// policy-level derivation only - an explicit extra-args token or a
    /// forced-vision respawn. The Attach arm needs the lane's flag
    /// support, which only the spawn-side charge resolves, so it is
    /// conservatively not charged here; the spawn's own admission
    /// re-check under the instances lock owns the exact verdict.
    fn policy_projector_bytes(&self, name: &str, row: &blazar_core::store::ModelRow) -> u64 {
        blazar_core::profile::riding_projector(
            &self.cfg(),
            name,
            &self.cfg().overlay_for(name),
            row.mmproj_path.as_deref(),
            false,
            &std::collections::BTreeSet::new(),
        )
        .and_then(|p| std::fs::metadata(&p).ok())
        .map_or(0, |m| m.len())
    }

    /// LC1 predictive pre-loading: when exactly one model is resident
    /// and idle, and history says B reliably follows A, spawn B NOW so
    /// the user's next switch is warm instead of a cold start. Every
    /// guard is fail-open: any miss (no history, no capacity, no VRAM,
    /// backoff) simply skips this tick.
    async fn maybe_preload(&self) {
        if !self.cfg().predictive_preload {
            return;
        }
        // Exactly one live non-router instance, idle.
        let mut live: Vec<(String, u64)> = Vec::new(); // (key, model bytes)
        for e in &self.instances {
            let i = e.value();
            if model_of_key(&i.name) == ROUTER_KEY {
                continue;
            }
            let state = *i.state.read().expect("state lock");
            if matches!(state, InstanceState::Ready | InstanceState::Sleeping)
                && i.in_flight.load(Ordering::SeqCst) == 0
            {
                live.push((
                    i.name.clone(),
                    u64::try_from(i.model.bytes.max(0)).unwrap_or(u64::MAX),
                ));
            }
        }
        if live.len() != 1 || !self.loading.is_empty() {
            return;
        }
        let (key, _a_bytes) = live[0].clone();
        let current = model_of_key(&key).to_string();
        // Confident transition target.
        let Some(target) = self
            .transitions
            .iter()
            .filter(|e| e.key().0 == current && e.key().1 != current)
            .filter(|e| {
                // Not already live and not the router pseudo-model.
                e.key().1 != ROUTER_KEY
                    && !self
                        .instances
                        .iter()
                        .any(|i| model_of_key(i.key()) == e.key().1)
            })
            .max_by_key(|e| *e.value())
            .map(|e| (e.key().1.clone(), *e.value()))
        else {
            return;
        };
        let (next, count) = target;
        if count < PRELOAD_MIN_TRANSITIONS {
            return;
        }
        // Recent-failure backoff.
        if let Some(t) = self.preload_failures.get(&next)
            && t.elapsed() < PRELOAD_BACKOFF
        {
            return;
        }
        // Known model + capacity headroom.
        let Ok(store) = Store::open(&self.dirs) else {
            return;
        };
        let Ok(Some(row)) = store.get_model(&next) else {
            return;
        };
        let b_bytes = u64::try_from(row.bytes.max(0)).unwrap_or(u64::MAX);
        let b_projector = self.policy_projector_bytes(&next, &row);
        let b_floor = blazar_core::profile::admission_floor_bytes(b_bytes, b_projector);
        // Early-exit gates only (the spawn admission re-checks under the
        // instances lock; the fresh free-VRAM preflight below still owns
        // the co-residency verdict on live numbers). Both sides charge
        // admission floors: A's measured footprint (weights floored) and
        // B's floor - weights-sum planning is what crashed the 8 GiB
        // card on 2026-09-11.
        if self
            .instance_cap()
            .is_some_and(|cap| self.instances.len() >= cap)
        {
            return;
        }
        if self.bytes_admission_active()
            && self.resident_bytes().saturating_add(b_floor) > self.vram_budget_bytes()
        {
            return;
        }
        // Fresh VRAM check: both footprints must fit on the GPU pool.
        let fresh = self.live_hardware();
        let free_vram: u64 = fresh.gpus.iter().map(|g| g.free_mib).sum();
        let need_mib = (self.resident_bytes().saturating_add(b_floor)) / (1024 * 1024);
        if fresh.has_gpu() && free_vram > 0 && need_mib > free_vram * 95 / 100 {
            tracing::debug!(model = %next, need_mib, free_vram, "preload skipped: VRAM");
            return;
        }
        tracing::info!(model = %next, from = %current, count, "predictive preload");
        match self.spawn_instance(&next).await {
            Ok(_) => {
                // Track the spawn as an open prediction until first serve.
                self.preload_awaiting_use.insert(next.clone(), ());
                let _ = self.bus.publish(BlazarEvent::ModelPreloaded {
                    model: next,
                    from: current,
                });
            }
            Err(e) => {
                tracing::warn!("predictive preload of {next} failed: {e:#}");
                self.preload_failures.insert(next, Instant::now());
            }
        }
    }

    /// F1 startup preload: spawn every model in `config.preload`, one at
    /// a time, right after the listener binds. Warn-not-fail by
    /// contract - an unknown name teaches `blazar pull`, a spawn that
    /// cannot fit teaches the planner's verdict, and neither ever fails
    /// the daemon. Idempotent: already-live models are skipped.
    pub async fn preload_listed(&self) {
        if self.cfg().preload.is_empty() {
            return;
        }
        let names = self.cfg().preload.clone();
        tracing::info!(count = names.len(), "startup preload list engaged");
        for name in names {
            if name == ROUTER_KEY
                || self
                    .instances
                    .iter()
                    .any(|i| model_of_key(i.key()) == name.as_str())
            {
                continue;
            }
            match self.spawn_instance(&name).await {
                Ok(_) => {
                    tracing::info!(model = %name, "startup preload: resident before first request");
                }
                Err(e) => tracing::warn!(
                    model = %name,
                    "startup preload failed: {e:#} - pull it first: blazar pull {name}"
                ),
            }
        }
    }

    /// Pure policy core for [`Self::on_ac_power`] over `(online, status)`
    /// pairs so the battery gate is unit-testable without sysfs. Any
    /// adapter reporting `online=1` or any battery reporting a plugged
    /// state counts as AC; only a discharging battery with no AC source
    /// counts as battery; no readable evidence stays unknown.
    fn ac_power_from_pairs(pairs: &[(Option<String>, Option<String>)]) -> Option<bool> {
        let mut saw_battery = false;
        let mut saw_ac = false;
        for (online, status) in pairs {
            if online.as_deref().is_some_and(|v| v.trim() == "1") {
                saw_ac = true;
            }
            match status.as_deref().map(str::trim) {
                Some("Discharging") => saw_battery = true,
                Some("Charging" | "Full" | "Not charging") => saw_ac = true,
                _ => {}
            }
        }
        if saw_ac {
            Some(true)
        } else if saw_battery {
            Some(false)
        } else {
            None
        }
    }

    /// AC-power detection for intent-time warming. `None` (unknown,
    /// non-Linux, or unreadable class) fails OPEN - a server without a
    /// battery must never be gate-locked out of warm-on-pull.
    #[cfg(target_os = "linux")]
    fn on_ac_power() -> Option<bool> {
        let dir = std::fs::read_dir("/sys/class/power_supply").ok()?;
        let mut pairs = Vec::new();
        for entry in dir.flatten() {
            let p = entry.path();
            let online = std::fs::read_to_string(p.join("online")).ok();
            let status = std::fs::read_to_string(p.join("status")).ok();
            if online.is_some() || status.is_some() {
                pairs.push((online, status));
            }
        }
        Self::ac_power_from_pairs(&pairs)
    }

    #[cfg(not(target_os = "linux"))]
    fn on_ac_power() -> Option<bool> {
        // Empty pairs = no evidence = unknown; identical to the old
        // bare None, but keeps the policy helper referenced on every
        // platform so lib-only builds never see it dead.
        Self::ac_power_from_pairs(&[])
    }

    /// Effective `warm_on_pull` for a model (per-model override wins,
    /// else the global knob). Off by default: background residency is
    /// an explicit opt-in, never a surprise VRAM claim.
    #[must_use]
    pub fn warm_on_pull_enabled(&self, model: &str) -> bool {
        self.cfg()
            .overlay_for(model_of_key(model))
            .warm_on_pull
            .unwrap_or(self.cfg().warm_on_pull)
    }

    /// Wave L pre-spawn: fire when a pull completes so the first
    /// request finds a warm engine instead of paying the cold boot.
    /// Same contract as [`Self::preload_listed`] - idempotent,
    /// warn-not-fail - plus the battery gate (a laptop on battery
    /// keeps its power; first request cold-starts normally).
    pub async fn warm_on_pull_if_enabled(&self, model: &str) {
        let base = model_of_key(model);
        if base == ROUTER_KEY || !self.warm_on_pull_enabled(model) {
            return;
        }
        if self.loading.contains_key(base)
            || self.instances.iter().any(|i| model_of_key(i.key()) == base)
        {
            return;
        }
        if Self::on_ac_power() == Some(false) {
            tracing::info!(model = %base,
                "warm_on_pull skipped: running on battery - first request cold-starts normally");
            return;
        }
        match self.spawn_instance(base).await {
            Ok(_) => tracing::info!(model = %base, "warm_on_pull: resident before first request"),
            Err(e) => tracing::warn!(model = %base,
                "warm_on_pull spawn failed: {e:#} - first request will cold-start"),
        }
    }

    /// One bus subscription drives warming for every future pull.
    /// Lagged batches are skipped (the next pull re-fires the event);
    /// a closed bus means daemon shutdown.
    pub async fn listen_warm_on_pull(self: &Arc<Self>) {
        let mut rx = self.bus.subscribe();
        loop {
            match rx.recv().await {
                Ok(BlazarEvent::ModelPulled { name, .. }) => {
                    self.warm_on_pull_if_enabled(&name).await;
                }
                Ok(_) => {}
                Err(tokio::sync::broadcast::error::RecvError::Lagged(n)) => {
                    tracing::warn!(skipped = n, "warm_on_pull listener lagged");
                }
                Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
            }
        }
    }

    /// F1 idle-to-RAM tier: after the idle ladder evicts a child, the
    /// kernel page cache usually still holds the weights - but under
    /// memory pressure it may not. A sequential re-read refreshes the
    /// RAM tier so the next spawn faults from memory, not storage.
    /// Detached and single-flight per path; holds no VRAM.
    fn warm_ram_after_evict(&self, model: &str, row: &ModelRow) {
        if !Self::idle_ram_warm_enabled(&self.cfg()) || model == ROUTER_KEY {
            return;
        }
        let mut paths = vec![std::path::PathBuf::from(&row.path)];
        if let Some(mmproj) = row.mmproj_path.as_deref() {
            paths.push(std::path::PathBuf::from(mmproj));
        }
        for path in paths {
            let key = path.display().to_string();
            match self.ram_warming.entry(key.clone()) {
                dashmap::mapref::entry::Entry::Occupied(_) => continue,
                dashmap::mapref::entry::Entry::Vacant(slot) => {
                    slot.insert(());
                }
            }
            if !path.is_file() {
                self.ram_warming.remove(&key);
                continue;
            }
            let guard = Arc::clone(&self.ram_warming);
            let model = model.to_string();
            tokio::task::spawn_blocking(move || {
                let started = std::time::Instant::now();
                match Self::repage_file(&path) {
                    Ok(bytes) => tracing::debug!(
                        model = %model,
                        bytes,
                        ms = started.elapsed().as_millis(),
                        "idle-to-RAM warm: weights re-paged into the OS cache"
                    ),
                    Err(e) => {
                        tracing::debug!(model = %model, "idle-to-RAM warm skipped: {e}");
                    }
                }
                guard.remove(&key);
            });
        }
    }

    /// LC4 adaptive slots: a model under sustained concurrent load
    /// (queueing visible as in-flight > live slots across ticks) earns
    /// an in-memory slots bump. The live slot count is read from the
    /// spawned child's argv (`-np`), so capacity-shaped auto spawns
    /// (config `slots = 0`) adapt too - the pre-2026-09-12 form only
    /// saw `slots = 1` configs and left the default auto shape inert.
    /// Explicit overlay slots, replicas, and `deterministic` exclude
    /// the model (a pin is a policy statement); opt-in via config.
    /// Adoption queues a respawn (see [`Self::drain_reshape_queue`]).
    /// D1 burst fast-path: a window peak of >= 2x the effective slots
    /// shortens the streak to [`SLOTS_FAST_STREAK_TICKS`] (rate-limited
    /// by [`SLOTS_FAST_COOLDOWN`]) - sub-minute bursts used to queue out
    /// the whole 60 s standard window before the first adoption.
    #[allow(clippy::too_many_lines)] // one saturation story per instance; splitting hides the branch pairs
    fn adaptive_slots_tick(&self) {
        if !self.cfg().adaptive_slots {
            return;
        }
        for e in &self.instances {
            let key = e.key().clone();
            let model = model_of_key(&key).to_string();
            let i = e.value();
            let state = *i.state.read().expect("state lock");
            if !matches!(state, InstanceState::Ready) {
                self.busy_streak.remove(&key);
                self.idle_streak.remove(&key);
                continue;
            }
            // A `#warm` instance is a transitional prewarm child waiting
            // for its cutover - invisible to routing by key grammar, so
            // it must be invisible to adaptation too. Adopting against
            // it would queue a reshape keyed `#warm`, whose cutover
            // "old-gone" guard then evicts the resident warm child
            // itself (live-repro'd as a 10 s spawn/evict churn loop).
            if key.ends_with("#warm") {
                continue;
            }
            let overlay = self.cfg().overlay_for(&model);
            // Manual slots, replicas, or deterministic mode exclude the
            // model (deterministic spawns pin slots = 1 by design -
            // adoption would fight the pin every tick). D2: the pin
            // arm is liftABLE per model - `adaptive_override on` treats
            // the pin as the base shape instead of a ceiling; the
            // replicas/deterministic exclusions stay either way.
            let deterministic = overlay.deterministic.unwrap_or(self.cfg().deterministic);
            let replicated = overlay.replicas.unwrap_or(1) > 1;
            let pin_only = overlay.slots.is_some() && !overlay.adaptive_override.unwrap_or(false);
            if pin_only || replicated || deterministic {
                self.busy_streak.remove(&key);
                self.idle_streak.remove(&key);
                // Shape authority returns to the exclusion: adaptation no
                // longer owns this model's slot count, so any adopted
                // value (e.g. recorded before the pin landed) must not
                // keep shadowing spawns and `slot_cap` displays.
                self.adopted_slots.remove(&model);
                self.burst_shape.remove(&model);
                self.fast_adopted_at.remove(&model);
                // D2: a pin is policy, but a sustained queueing floor
                // behind it must not stay silent.
                if pin_only && !replicated && !deterministic {
                    self.pinned_pressure_teach(&model, &key, i, &overlay);
                }
                continue;
            }
            // Live shape from the child's own argv (source of truth);
            // fabricated test instances without argv fall back to the
            // config value, preserving the pre-generalization semantics.
            let resolved = argv_np(&i.argv).unwrap_or(self.cfg().slots);
            let effective = self
                .adopted_slots
                .get(&model)
                .map_or(resolved, |v| *v.value());
            let in_flight = i.in_flight.load(Ordering::SeqCst);
            // Demand signal: admission pressure since the last tick (the
            // gateway reports every request that queued on AllSlotsBusy).
            // in_flight alone is unreachable past the slot count -
            // admission caps it there (live-proven 2026-09-12: 6-stream
            // load left in_flight pinned at 4 while 2 requests queued).
            // gauge PEEK, not a drain: entries live for as long as the
            // queued request is parked, so sustained queueing shows up
            // on every tick in the window (an event-drain resets the
            // streak after one tick - live-caught 2026-09-12)
            let pressure = self.slot_pressure.get(&model).map_or(0, |v| *v);
            tracing::debug!(
                model = %model,
                pressure,
                in_flight,
                effective,
                "adaptive tick probe"
            );
            // The gauge oscillates at request granularity: a parked
            // waiter is released (gauge--), re-checks, is admitted, and
            // the freed worker's next request parks again (gauge++) -
            // the level dips below 1 for sub-second windows between
            // completions, and a 10s tick sampling those dips resets
            // the streak (live receipt 2026-09-29: sustained 8-stream
            // load sampled 4,0,4,1,4,0,3,1 - max 2 consecutive
            // saturated ticks, adoption never fired). With admission
            // gating, in_flight pins AT the ceiling (never above), so a
            // capacity-pinned child only reads as saturated while the
            // demand is attested recently: pressure seen within the
            // last two tick windows keeps the streak alive across the
            // dips; a full child with NO recent queue stays quiet. The
            // paired latched max sizes the adoption step to the window
            // PEAK (dip samples must not shrink the step).
            let (demand_recent, latched_max) =
                self.slot_pressure_seen.get(&model).map_or((false, 0), |e| {
                    let (seen, max) = *e.value();
                    (seen.elapsed() < self.reaper_interval.saturating_mul(2), max)
                });
            let saturated = pressure > 0
                || (effective > 0 && in_flight > i64::from(effective))
                || (effective > 0 && in_flight >= i64::from(effective) && demand_recent);
            if saturated {
                // Saturation cancels any pending decay count.
                self.idle_streak.remove(&key);
                // D5 decode-scaling awareness: when fresh solo + loaded
                // throughput evidence says the model's aggregate decode
                // barely scales with concurrency (GPU-bound decode), a
                // reshape buys queue relief at best while paying the
                // transition - teach instead of adopt. The gate stands
                // down (None) until both regimes were sampled inside
                // DECODE_FRESH_WINDOW, and `adaptive_decode_gate` is the
                // one-knob kill-switch.
                if self.cfg().adaptive_decode_gate
                    && let Some(ratio) = self.decode_scaling_ratio(&model)
                    && ratio < DECODE_SCALE_ADOPT_MIN
                {
                    self.busy_streak.remove(&key);
                    if self
                        .decode_bound_warned_at
                        .get(&model)
                        .is_none_or(|t| t.elapsed() >= DECODE_BOUND_TEACH_DEDUP)
                    {
                        self.decode_bound_warned_at
                            .insert(model.clone(), Instant::now());
                        let (solo_tps, loaded_tps, loaded_conc) =
                            self.decode_scaling_detail(&model);
                        tracing::warn!(
                            model = %model,
                            ratio,
                            solo_tps,
                            loaded_tps,
                            loaded_conc,
                            "sustained queueing but decode is the bottleneck - measured aggregate decode barely scales with concurrency, so more slots would pay a reshape for queue relief only - keep the shape (or raise it explicitly with `blazar tune --slots`) or disable this gate per daemon with `adaptive_decode_gate = false`"
                        );
                        self.bus.publish(BlazarEvent::SlotsDecodeBound {
                            model: model.clone(),
                            solo_tps,
                            loaded_tps,
                            loaded_conc,
                            ratio,
                        });
                    }
                    continue;
                }
                self.decode_bound_warned_at.remove(&model);
                // D1 burst fast-path: total attested demand - streams
                // in flight plus the window's peak of queued arrivals
                // (every queued arrival climbed through each gauge
                // level) - at >= 2x the effective slots, so 2 ticks
                // prove what the standard window re-proves for 6. Live
                // receipt 2026-11-28: judging the queued peak alone
                // never fired for two streams on one slot (one queued,
                // not two), so a 2-stream load rode the 60 s window
                // while a fixed 2-slot lane served it in parallel.
                // Rate-limited per model: right after an adoption the
                // reshape has not landed yet, so a fresh burst reads as
                // "cooldown" and takes the standard path instead of
                // stacking a second bump before the first is testable.
                let peak = latched_max.max(pressure);
                let demand = i64::from(peak).saturating_add(in_flight);
                let fast_eligible = effective > 0
                    && demand >= 2 * i64::from(effective)
                    && self
                        .fast_adopted_at
                        .get(&model)
                        .is_none_or(|t| t.elapsed() >= SLOTS_FAST_COOLDOWN);
                let threshold = if fast_eligible {
                    SLOTS_FAST_STREAK_TICKS
                } else {
                    SLOTS_STREAK_TICKS
                };
                // Scope the entry guard: it must drop BEFORE the remove
                // below, or the DashMap shard self-deadlocks.
                let hit_threshold = {
                    let mut streak = self.busy_streak.entry(key.clone()).or_insert(0);
                    *streak += 1;
                    *streak >= threshold
                };
                if hit_threshold {
                    let from = effective;
                    // Demand-sized step off the WINDOW PEAK: the latch
                    // carries the max gauge level seen since the last
                    // adoption (every park climbs through each level, so
                    // the peak is always attested), and the live gauge
                    // covers a stale-latch edge - one adoption reaches
                    // the demanded shape instead of climbing +1 per 60s
                    // streak off dip samples. Fit-safe: the spawn
                    // re-spends the same total-ctx budget across slots
                    // and the profile walk caps what the card hosts.
                    let step = peak.max(1);
                    let mut to = (from + step).min(adopt_cap(&i.argv));
                    // A shape measured for this much demand on this
                    // hardware replaces the climb: one reshape to the
                    // receipt's slot count instead of a step per window.
                    // When the race picked the shape already running,
                    // that is the answer too - the streams are served
                    // best without a reshape.
                    if let Some(measured) = self
                        .measured_shape(&model, &i.engine_tag, demand)
                        .map(|slots| slots.min(adopt_cap(&i.argv)))
                    {
                        if measured <= from {
                            tracing::info!(
                                model = %model,
                                from,
                                demand,
                                "adaptive slots: holding the current shape - a slot receipt raced for this many streams on this hardware picked it"
                            );
                            continue;
                        }
                        if measured > to {
                            tracing::info!(
                                model = %model,
                                from,
                                to = measured,
                                demand,
                                "adaptive slots: growing to the measured shape - a slot receipt raced for this many streams on this hardware picked it"
                            );
                        }
                        to = measured;
                    }
                    self.busy_streak.remove(&key);
                    // Hardware bounds on the growth itself: the context
                    // floor (every slot keeps the planner's autofit ctx)
                    // and the card's free VRAM (the per-slot compute the
                    // planner charges for the added slots). A refused
                    // growth teaches once per window instead of paying a
                    // failed respawn for the same answer.
                    let wanted_mib = growth_mib(&i.argv, from, to);
                    let free_mib = (to > from && wanted_mib > 0)
                        .then(|| self.live_hardware())
                        .and_then(|hw| roomiest_free_mib(&hw));
                    let teachable = self
                        .growth_bound_warned_at
                        .get(&model)
                        .is_none_or(|t| t.elapsed() >= DECODE_BOUND_TEACH_DEDUP);
                    if let Some(free) = free_mib.filter(|free| *free < wanted_mib) {
                        if teachable {
                            self.growth_bound_warned_at
                                .insert(model.clone(), Instant::now());
                            tracing::warn!(
                                model = %model,
                                from,
                                to,
                                free_mib = free,
                                wanted_mib,
                                "adaptive slots: not growing - the roomiest card holds less free VRAM than the planner charges the extra slots - free VRAM (blazar ps) or set slots explicitly"
                            );
                        }
                        continue;
                    }
                    if from + step > to && teachable {
                        self.growth_bound_warned_at
                            .insert(model.clone(), Instant::now());
                        tracing::info!(
                            model = %model,
                            from,
                            asked = from + step,
                            to,
                            "adaptive slots: growth capped - every slot keeps the planner's autofit ctx floor; a larger ctx raises the cap"
                        );
                    }
                    if to > from {
                        if fast_eligible {
                            self.fast_adopted_at.insert(model.clone(), Instant::now());
                        }
                        self.adopted_slots.insert(model.clone(), to);
                        // Queue the respawn: the drain below performs it
                        // once live streams finish (in-flight = 0), so
                        // the reshape never kills an active stream.
                        self.reshape_queue.insert(model.clone(), key.clone());
                        // A new (larger) adoption re-arms the drain
                        // budget: the episode that cutover out of
                        // starvation earns a fresh parking window for
                        // its bigger shape.
                        self.reshape_draining.remove(&model);
                        // Consume the latch: the next window must attest
                        // its own peak, not inherit this one's.
                        self.slot_pressure_seen.remove(&model);
                        tracing::info!(
                            model = %model,
                            from,
                            to,
                            fast_path = fast_eligible,
                            "adaptive slots adopted"
                        );
                        self.bus
                            .publish(BlazarEvent::SlotsAutoAdopted { model, from, to });
                    }
                }
            } else if in_flight == 0
                && self.adopted_slots.contains_key(&model)
                // Never decay while a reshape is pending/draining: parked
                // waiters keep in_flight at 0 and would let the decay
                // reshape back to the natural shape mid-drain (thrash).
                && !self.reshape_queue.contains_key(&model)
                && !self.reshape_draining.contains_key(&model)
            {
                // Decay: the adopted shape buys queue-latency under load
                // and costs per-stream ITL (np8 ITL 60ms vs np4 37ms,
                // flagprobe 2026-09-12) - after a long
                // fully-quiet window, fall back to the natural shape so
                // single-stream latency recovers. One-shot to base: the
                // adopt path re-raises in 60s if demand returns.
                let decayed = {
                    let mut streak = self.idle_streak.entry(key.clone()).or_insert(0);
                    *streak += 1;
                    *streak >= SLOTS_DECAY_TICKS
                };
                if decayed {
                    self.idle_streak.remove(&key);
                    self.busy_streak.remove(&key);
                    self.adopted_slots.remove(&model);
                    self.burst_shape.remove(&model);
                    // Full quiet reset clears the D1 cooldown too: the
                    // burst that earned the (now decayed) adoption is
                    // ancient history at this point. The D5 teach dedup
                    // resets with it - the next queueing episode earns a
                    // fresh verdict.
                    self.fast_adopted_at.remove(&model);
                    self.decode_bound_warned_at.remove(&model);
                    self.growth_bound_warned_at.remove(&model);
                    self.reshape_queue.insert(model.clone(), key.clone());
                    tracing::info!(
                        model = %model,
                        to = resolved,
                        "adaptive slots decayed: sustained quiet - respawning at the natural shape (per-stream latency recovers)"
                    );
                }
            } else {
                self.busy_streak.remove(&key);
                self.idle_streak.remove(&key);
                // Quiet tick: the demand latch has gone stale - drop it
                // so the map never outlives the model's last real queue.
                self.slot_pressure_seen.remove(&model);
            }
        }
    }

    /// D2: sustained admission pressure on a lane excluded from
    /// adaptation ONLY by a manual `slots` pin. The pin stays
    /// authoritative - no adoption happens - this only makes the
    /// queueing floor visible: after [`SLOTS_STREAK_TICKS`] saturated
    /// ticks, ONE throttled [`BlazarEvent::SlotsPinnedPressure`] event +
    /// log per [`SLOTS_PINNED_TEACH_DEDUP`] window, carrying the
    /// one-command remedy that lifts the pin exclusion per model.
    fn pinned_pressure_teach(
        &self,
        model: &str,
        key: &str,
        i: &Instance,
        overlay: &blazar_core::config::ModelOverride,
    ) {
        // Same saturation rule as the adoption path: the pinned cap is
        // argv-resolved (the pin's own `-np`), with the overlay value as
        // the fallback for fabricated/test instances without argv.
        let effective = argv_np(&i.argv).unwrap_or(overlay.slots.unwrap_or(self.cfg().slots));
        let in_flight = i.in_flight.load(Ordering::SeqCst);
        let pressure = self.slot_pressure.get(model).map_or(0, |v| *v);
        let demand_recent = self
            .slot_pressure_seen
            .get(model)
            .is_some_and(|e| e.value().0.elapsed() < self.reaper_interval.saturating_mul(2));
        let saturated = pressure > 0
            || (effective > 0 && in_flight > i64::from(effective))
            || (effective > 0 && in_flight >= i64::from(effective) && demand_recent);
        if !saturated {
            self.pinned_streak.remove(key);
            return;
        }
        // Scope the entry guard: it must drop before the removes below
        // or the DashMap shard self-deadlocks (same shape as the
        // adoption streak).
        let hit = {
            let mut streak = self.pinned_streak.entry(key.to_string()).or_insert(0);
            *streak += 1;
            *streak >= SLOTS_STREAK_TICKS
        };
        if !hit {
            return;
        }
        self.pinned_streak.remove(key);
        if self
            .pinned_warned_at
            .get(model)
            .is_some_and(|t| t.elapsed() < SLOTS_PINNED_TEACH_DEDUP)
        {
            return;
        }
        self.pinned_warned_at
            .insert(model.to_string(), std::time::Instant::now());
        tracing::warn!(
            model = %model,
            pinned_slots = effective,
            pressure,
            "sustained queueing behind a manual slots pin (no adaptation while pinned) - lift it per model with: blazar config set model_overrides.\"{model}\".adaptive_override on"
        );
        self.bus.publish(BlazarEvent::SlotsPinnedPressure {
            model: model.to_string(),
            slots: effective,
            pressure,
        });
    }

    /// LC4 reaper half: observe saturation, then reshape. Runs on the
    /// 10s tick; see [`Self::adaptive_slots_tick`] for the adoption
    /// rule and [`Self::drain_reshape_queue`] for the respawn.
    /// Public so integration tests can drive the exact production
    /// cycle (tick + drain) without waiting on the 10s timer.
    pub async fn adaptive_slots_reap(&self) {
        self.adaptive_slots_tick();
        self.drain_reshape_queue().await;
    }

    /// True while the model's queued reshape is parking admissions: the
    /// admission gate consults this on every pass through its re-check
    /// loop. The D3 `Cutover` phase deliberately reports false - the
    /// parking budget was exceeded and the gate reopened into the old
    /// shape (the reshape waits for a natural quiesce instead).
    pub fn is_reshaping(&self, model: &str) -> bool {
        self.reshape_draining
            .get(model)
            .is_some_and(|m| matches!(*m.value(), ReshapeDrain::Parking(_)))
    }

    /// Respawn adopted models once their streams drain. A busy instance
    /// gets its drain mark set: the admission gate then parks NEW
    /// requests for the model, so in-flight falls as streams complete
    /// and the reshape lands in one max-stream duration - the pre-drain
    /// behavior (skip while busy) deferred the reshape forever under
    /// sustained 24/7 load, leaving the system saturated exactly when
    /// capacity mattered most (live receipt: 20260924-all-engines
    /// campaign, flat 39 t/s at C=8 with TTFT p99 23s for ~2min).
    /// Residual race (a request admitted in the instant between the
    /// mark and the gate noticing) self-heals via the existing
    /// child-send retry path, which respawns and retries once.
    #[allow(clippy::too_many_lines)]
    async fn drain_reshape_queue(&self) {
        let entries: Vec<(String, String)> = self
            .reshape_queue
            .iter()
            .map(|e| (e.key().clone(), e.value().clone()))
            .collect();
        for (model, key) in entries {
            let busy = self
                .instances
                .get(&key)
                .is_some_and(|i| i.in_flight.load(Ordering::SeqCst) > 0);
            if busy {
                // The FIRST busy observation dates the parking episode.
                // Replacing the entry every tick would hand the bound a
                // fresh instant each time, so it could never trip, and
                // would re-park an episode that had already cut over.
                match self.reshape_draining.entry(model.clone()) {
                    dashmap::mapref::entry::Entry::Vacant(entry) => {
                        entry.insert(ReshapeDrain::Parking(std::time::Instant::now()));
                        tracing::info!(
                            model = %model,
                            "adaptive slots: holding admissions to drain live streams for the reshape"
                        );
                    }
                    dashmap::mapref::entry::Entry::Occupied(mut entry) => {
                        // Cutover phase: admissions are open by decision -
                        // never re-park this episode; the reshape lands at
                        // the next natural quiesce the not-busy arm below
                        // catches.
                        //
                        // D3 starvation bound: the reshape is a latency
                        // optimization - a parking floor longer than the
                        // budget costs more tail latency than the reshape
                        // recovers. Reopen admissions into the old shape;
                        // the reshape waits for the next natural quiesce
                        // instead of holding waiters.
                        let elapsed = match *entry.get() {
                            ReshapeDrain::Cutover => None,
                            ReshapeDrain::Parking(since) => {
                                let age = since.elapsed();
                                (age >= SLOTS_DRAIN_BOUND).then_some(age)
                            }
                        };
                        if let Some(age) = elapsed {
                            entry.insert(ReshapeDrain::Cutover);
                            drop(entry);
                            tracing::warn!(
                                model = %model,
                                waited_secs = age.as_secs(),
                                "adaptive slots: drain exceeded the parking bound - admissions reopen, reshape lands at the next natural quiesce"
                            );
                            self.bus.publish(BlazarEvent::SlotsDrainCutover {
                                model: model.clone(),
                                waited_secs: age.as_secs(),
                            });
                        }
                    }
                }
                continue;
            }
            // The draining mark and the queue entry stay held THROUGH the
            // respawn: the admission gate must keep parking requests while
            // the lane is child-less (evict -> spawn -> healthy takes a
            // model-load of wall time), not just while streams drain.
            // Re-arming to `Parking` here also covers the cutover phase:
            // a quiesce observed during cutover still gets its reshape,
            // and the gate parks through the child-less window.
            self.reshape_draining.insert(
                model.clone(),
                ReshapeDrain::Parking(std::time::Instant::now()),
            );
            let slots = self
                .adopted_slots
                .get(&model)
                .map_or(self.cfg().slots, |v| *v.value());
            // Replica pre-warm cutover (slot reprovisioning spike, D3 alternative): the
            // replacement-shape child loads UNDER a `#warm` key while the
            // old child keeps serving, so the reshape lands with zero
            // admission gap instead of a drain + model-load of parking.
            // Captive spawn: the warm load must never evict the old child
            // as its VRAM victim - a refusal (common on 8 GB cards: two
            // residents of one model) falls back to the drain-reshape
            // verbatim below. Trade-off vs the fallback: the warm child
            // starts before the old one banks its KV, so past-conversation
            // cache warmth re-prefills (~100 ms class) instead of
            // restoring - in-flight streams are unaffected (this arm only
            // runs at quiesce).
            let warm_key = format!("{model}#warm");
            // A warm child already resident (a prior cutover deferred by
            // Arc contention) must never be re-spawned: the spawn would
            // overwrite the map entry and orphan a live child. Go
            // straight to the cutover instead. Only a Ready warm may
            // skip the spawn - a crashed one must be replaced (the
            // overwrite drops the dead child's Arc; kill_on_drop reaps).
            let warm_waiting = self.instances.get(&warm_key).is_some_and(|w| {
                matches!(*w.state.read().expect("state lock"), InstanceState::Ready)
            });
            let spawn_result = if warm_waiting {
                Ok(())
            } else {
                self.spawn_instance_captive(&warm_key).await.map(|_| ())
            };
            match spawn_result {
                Ok(()) => {
                    // Cutover at quiesce: the old child is idle by this
                    // arm's own busy-check. The parked gate (draining
                    // held above) stays closed through the swap, so no
                    // admission can spawn a competing child mid-rekey.
                    //
                    // Ordering contract (live-repro'd churn): take and
                    // unwrap the warm Arc BEFORE evicting the old child.
                    // try_unwrap can fail while a transient gauge or
                    // iterator holds a clone; retry briefly in-line so a
                    // microsecond holder does not cost a whole reaper
                    // tick - and on final failure the ONLY safe retry
                    // leaves both children exactly where they are (old
                    // still serving under the plain key, warm still
                    // waiting). Evicting first would strand the lane
                    // child-less and hand it to a competing ensure-spawn.
                    let mut taken: Option<Instance> = None;
                    let mut vanished = false;
                    for attempt in 0..PREWARM_UNWRAP_ATTEMPTS {
                        if let Some(warm_arc) = self.instances.remove(&warm_key).map(|(_, a)| a) {
                            match Arc::try_unwrap(warm_arc) {
                                Ok(warm) => {
                                    taken = Some(warm);
                                    break;
                                }
                                Err(shared) => {
                                    if attempt + 1 < PREWARM_UNWRAP_ATTEMPTS {
                                        tokio::time::sleep(PREWARM_UNWRAP_BACKOFF).await;
                                    }
                                    // Reinsert between attempts so the map
                                    // is never child-less while we wait the
                                    // holder out; the tick skips `#warm`
                                    // keys, so nothing else consumes it.
                                    self.instances.insert(warm_key.clone(), shared);
                                }
                            }
                        } else {
                            vanished = true;
                            break;
                        }
                    }
                    match taken {
                        Some(mut warm) => {
                            let old_gone = self.instances.get(&key).is_none();
                            if !old_gone && let Err(e) = self.evict(&key).await {
                                // Old-child teardown failed: retire the
                                // unwrapped warm child we are holding
                                // and hold the queue for a clean retry
                                // next tick (re-spawn, no orphan).
                                tracing::warn!(model = %model, "adaptive reshape evict: {e:#}");
                                let _ = self.terminate_warm(&mut warm).await;
                                continue;
                            }
                            // Runtime files follow the instance key
                            // (pid/apikey are per-key): rebase the
                            // warm child's onto the plain model key
                            // so a later evict cleans the right
                            // names. Best-effort renames - a missing
                            // file is inert (`let _` cleanup parity
                            // with evict).
                            let run = self.dirs.run_dir();
                            let _ = std::fs::rename(
                                run.join(format!("{warm_key}.pid")),
                                run.join(format!("{model}.pid")),
                            );
                            let _ = std::fs::rename(
                                run.join(format!("{warm_key}.apikey")),
                                run.join(format!("{model}.apikey")),
                            );
                            let key = model.clone();
                            warm.name.clone_from(&key);
                            self.instances.insert(key, Arc::new(warm));
                            self.reshape_draining.remove(&model);
                            self.reshape_queue.remove(&model);
                            tracing::info!(
                                model = %model,
                                slots,
                                "adaptive slots: pre-warm cutover - replacement shape served Ready under #warm, routing swapped with zero admission gap"
                            );
                            self.bus.publish(BlazarEvent::SlotsPrewarmCutover {
                                model: model.clone(),
                                slots,
                            });
                            // Completion contract: listeners waiting
                            // for "the reshape landed" must not care
                            // which path landed it.
                            self.bus
                                .publish(BlazarEvent::SlotsReshaped { model, slots });
                        }
                        None if vanished => {
                            // Warm vanished mid-cutover (crash race):
                            // fall through to the drain-reshape.
                            tracing::warn!(
                                model = %model,
                                "adaptive pre-warm child vanished before cutover - falling back to drain-reshape"
                            );
                            self.fallback_reshape(&model, &key, slots).await;
                        }
                        None => {
                            // Every unwrap attempt lost the race to a
                            // longer-lived holder. Both children are
                            // exactly where they belong (old serving
                            // under the plain key, warm reinserted and
                            // waiting); hold the queue and retry the
                            // re-key on the next drain.
                            tracing::warn!(
                                model = %model,
                                "adaptive pre-warm cutover deferred: the warm child's Arc is still held - retrying next tick"
                            );
                        }
                    }
                }
                Err(e) => {
                    // Fit-refusal (typical) or spawn failure: the old
                    // drain-reshape path, verbatim semantics.
                    tracing::info!(
                        model = %model,
                        "adaptive pre-warm refused ({e:#}) - falling back to drain-reshape (two residents of one model will not fit)"
                    );
                    self.fallback_reshape(&model, &key, slots).await;
                }
            }
        }
    }

    /// Drain-reshape fallback for the pre-warm path: the pre-D3 shape -
    /// evict the idle child, respawn at the adopted shape, hold the
    /// parking gate through the child-less window. Kept as its own method
    /// so both call sites (pre-warm refusal, warm-vanished race) share
    /// identical semantics with the pre-warm wave's code.
    /// Retire a warm child the cutover could not install (old-child
    /// teardown failed and the lane must retry clean). The instance is
    /// already off the map at every call site - this owns only process
    /// teardown, mirroring `evict`'s `terminate_group` contract.
    async fn terminate_warm(&self, warm: &mut Instance) -> Result<()> {
        let mut child = warm.child.lock().await;
        terminate_group(warm.pid, self.shutdown_grace, &mut child).await
    }

    /// Would the reshape's respawn be refused by the profile compiler?
    /// Mirrors the gate the gateway's `num_ctx` preflight runs (same
    /// post-evict budget class: live census free VRAM plus the
    /// resident's measured settled footprint, which frees on evict)
    /// against the demand `ensure`'s compile will judge: weights plus
    /// the KV ladder at the ctx the respawn pins (a queued per-request
    /// `num_ctx` first, else the shape the resident runs today, read
    /// from the resident's own row). False when the census is inert
    /// (no GPU) or the shape is not derivable: the caller keeps
    /// today's reshape behavior.
    fn reshape_respawn_would_refuse(&self, model: &str, key: &str) -> bool {
        let live_free = self.live_free_vram_mib();
        if live_free == 0 {
            return false;
        }
        let Some(resident) = self.instances.get(key) else {
            return false;
        };
        let settled = resident
            .settled_mib
            .load(std::sync::atomic::Ordering::Relaxed);
        let queued = self.pending_ctx.get(model).map(|c| i64::from(*c.value()));
        let target_ctx: i64 = queued.unwrap_or_else(|| i64::from(resident.profile_ctx));
        let weights = u64::try_from(resident.model.bytes.max(0)).unwrap_or(u64::MAX);
        let path = resident.model.path.clone();
        let name = resident.model.name.clone();
        drop(resident);
        if target_ctx == 0 {
            return false;
        }
        let Ok(meta) = blazar_core::read_metadata_file(std::path::Path::new(&path)) else {
            return false;
        };
        let Some(kv_f16) = meta.kv_f16_bytes(u64::try_from(target_ctx).unwrap_or(u64::MAX)) else {
            return false;
        };
        let (eff_k, eff_v) = self.cfg().effective_cache_type_kv(&name);
        let budget = blazar_core::profile::post_evict_budget_mib(live_free, settled);
        !blazar_core::profile::kv_ladder_fits(weights, kv_f16, &eff_k, &eff_v, budget, target_ctx)
    }

    async fn fallback_reshape(&self, model: &str, key: &str, slots: u32) {
        if self.reshape_respawn_would_refuse(model, key) {
            // The pre-warm spawn already refused once; gambling the
            // healthy resident on a respawn the compile will also
            // refuse kills the lane (pinned ctx sovereignty turns the
            // child-less window into teaching 400s until VRAM frees -
            // live receipt 20261130-9b-golden-chat-adaptive lane-a-v4).
            // Keep the resident warm and the queue armed: the retry is
            // budget arithmetic on a cached census, and the reshape
            // lands at the quiesce where free VRAM allows it.
            let teachable = self
                .reshape_deferred_warned_at
                .get(model)
                .is_none_or(|t| t.elapsed() >= RESHAPE_DEFER_DEDUP);
            if teachable {
                self.reshape_deferred_warned_at
                    .insert(model.to_string(), Instant::now());
                tracing::info!(
                    model = %model,
                    slots,
                    "adaptive slots: reshape deferred - the respawn would refuse the post-evict free share (pin, ctx, and co-tenants at blazar ps); the warm resident keeps serving and the reshape lands when free VRAM allows"
                );
            }
            return;
        }
        tracing::warn!(
            model = %model,
            slots,
            "adaptive slots: respawning with the new slot count \
             (the KV bank carries conversations across the reshape)"
        );
        if let Err(e) = self.evict(key).await {
            // keep the queue entry + mark: retry the reshape next tick
            tracing::warn!(model = %model, "adaptive reshape evict: {e:#}");
            return;
        }
        match self.ensure(model).await {
            Ok(_) => {
                self.reshape_draining.remove(model);
                self.reshape_queue.remove(model);
                self.bus.publish(BlazarEvent::SlotsReshaped {
                    model: model.to_string(),
                    slots,
                });
            }
            Err(e) => {
                // Respawn failed: hold admissions one more tick and
                // retry - never publish completion for a dead lane.
                tracing::warn!(model = %model, "adaptive reshape respawn: {e:#}");
            }
        }
    }

    /// Gateway admission brackets queue-waits with enter/leave calls -
    /// this is a GAUGE of requests currently parked in the admission
    /// queue, not an event counter. Live-proven 2026-09-12: an event
    /// counter drains after the first reaper tick (each queued stream
    /// reports exactly once on `AllSlotsBusy` and then parks inside
    /// `queue.wait` without retrying), so a per-tick streak built on
    /// accumulated events can never reach its threshold. The reaper
    /// needs the LEVEL (how many are waiting right now), which only a
    /// gauge carries across ticks.
    pub fn note_slot_pressure(&self, model: &str) {
        let level = {
            let mut e = self.slot_pressure.entry(model.to_string()).or_insert(0);
            *e.value_mut() += 1;
            *e.value()
        };
        // Latch the WINDOW MAX alongside the timestamp: the gauge
        // oscillates at request granularity (a parked waiter is released,
        // admitted, and the freed worker's next request re-parks), so the
        // 10s tick samples whatever slice it lands in - live receipt
        // 2026-09-29 sized adoptions +1..+3 off dip samples while the
        // window peak was 4 and the demanded shape needed one streak.
        // Every park climbs the gauge through each level, so the peak is
        // always observed by a note.
        self.slot_pressure_seen
            .entry(model.to_string())
            .and_modify(|(seen, max)| {
                *seen = std::time::Instant::now();
                if level > *max {
                    *max = level;
                }
            })
            .or_insert((std::time::Instant::now(), level));
    }

    /// The leaving half of the admission-pressure gauge: the queued
    /// request either acquired a slot or gave up - either way it is no
    /// longer demand the slot reshaper should react to.
    pub fn note_slot_pressure_release(&self, model: &str) {
        if let Some(mut e) = self.slot_pressure.get_mut(model) {
            let left = e.value().saturating_sub(1);
            *e.value_mut() = left;
            if left == 0 {
                drop(e);
                self.slot_pressure.remove(model);
            }
        }
    }

    /// D4 `/metrics` snapshot: per RESIDENT model (canonicalized,
    /// replica keys deduped) the current admission-pressure level, the
    /// adopted slot target when one is active, and the effective live
    /// cap (adopted -> child argv `-np` -> config). Sorted by model for a
    /// stable exposition - the queueing floor used to need offline log
    /// parsing to see.
    #[must_use]
    pub fn slots_gauge_snapshot(&self) -> Vec<(String, u32, Option<u32>, u32)> {
        let mut rows: Vec<(String, u32, Option<u32>, u32)> = self
            .instances
            .iter()
            .map(|e| {
                let model = model_of_key(e.key()).to_string();
                let i = e.value();
                let pressure = self.slot_pressure.get(&model).map_or(0, |v| *v);
                let adopted = self.adopted_slots.get(&model).map(|v| *v.value());
                let effective =
                    adopted.unwrap_or_else(|| argv_np(&i.argv).unwrap_or(self.cfg().slots));
                (model, pressure, adopted, effective)
            })
            .collect();
        rows.sort_by(|a, b| a.0.cmp(&b.0));
        rows.dedup_by(|a, b| a.0 == b.0);
        rows
    }

    /// Live slot ceiling for the gateway admission gate. The static
    /// `config.slots` is the AUTO sentinel (0) most of the time - a
    /// hardcoded fallback there would silently cap admission below an
    /// adopted/reshaped child (live-caught 2026-09-12: `slots == 0`
    /// mapped to a flat 4 while the reshape path can adopt up to 8).
    /// Resolution order: adopted count (the reshaper's decision) -> the
    /// live child argv `-np` (source of truth, same parse as the
    /// adaptive tick) -> explicit config value -> modest auto default.
    pub fn slot_cap(&self, model: &str) -> i64 {
        // Canonicalize first: the gateway may hand a replica key
        // ("m#1") while adoption is recorded against the base model.
        let model = model_of_key(model);
        if let Some(v) = self.adopted_slots.get(model) {
            return i64::from(*v);
        }
        let argv_cap = self.instances.iter().find_map(|e| {
            if model_of_key(e.key()) != model {
                return None;
            }
            argv_np(&e.value().argv).map(i64::from)
        });
        argv_cap
            .or_else(|| {
                // The manual overlay pin shaped the spawn itself
                // (profile resolves `overlay.slots` into the engine's
                // parallel flag); admitting past it parks requests in
                // an engine-side queue the gateway cannot observe.
                // `ps` labels this authority "pinned" - the number and
                // the label must agree (live-caught 2026-11-21:
                // slots_configured 4 while the child ran
                // --max-running-requests 1).
                self.cfg().overlay_for(model).slots.map(i64::from)
            })
            .or_else(|| {
                let s = self.cfg().slots;
                if s > 0 { Some(i64::from(s)) } else { None }
            })
            .unwrap_or(4)
    }

    /// In-flight ceiling for the gateway's admission gate. The gate parks
    /// a request before routing it, so a model configured with `replicas`
    /// children must be admitted up to `replicas x slot_cap`: with a
    /// per-child ceiling the requests that would have reached the second
    /// child never leave the queue.
    #[must_use]
    pub fn admission_ceiling(&self, model: &str) -> i64 {
        let model = model_of_key(model);
        let replicas = self
            .cfg()
            .overlay_for(model)
            .replicas
            .unwrap_or(1)
            .clamp(1, MAX_REPLICAS);
        self.slot_cap(model).saturating_mul(i64::from(replicas))
    }

    /// Effective `deterministic_isolate` for a model (per-model override
    /// wins, else the global knob). The gateway consults this before
    /// deciding whether a temp-0 + seeded request takes the child
    /// exclusively.
    #[must_use]
    pub fn deterministic_isolate(&self, model: &str) -> bool {
        self.cfg()
            .overlay_for(model_of_key(model))
            .deterministic_isolate
            .unwrap_or(self.cfg().deterministic_isolate)
    }

    /// True while an exclusive deterministic request is mid-flight for
    /// the model - every other admission parks until the holder's guard
    /// drops.
    #[must_use]
    pub fn exclusive_active(&self, model: &str) -> bool {
        self.exclusive_holders.contains_key(model_of_key(model))
    }

    /// Atomically claim deterministic exclusivity: succeeds only when no
    /// holder exists AND the canonical load (live replicas + prenatal)
    /// is zero, so the holder truly starts on a quiescent child. The
    /// entry-vs-load ordering leaves a microscopic window where a
    /// concurrently-admitting request can slip in between the load read
    /// and the insert - both are admission-granularity events with no
    /// await between them; the guarantee is "alone from admission
    /// onward", which is the reproducibility contract that matters.
    pub fn try_acquire_exclusive(&self, model: &str) -> bool {
        let base = model_of_key(model);
        match self.exclusive_holders.entry(base.to_string()) {
            dashmap::mapref::entry::Entry::Occupied(_) => false,
            dashmap::mapref::entry::Entry::Vacant(v) => {
                if self.request_load(base) > 0 {
                    return false;
                }
                v.insert(());
                true
            }
        }
    }

    /// Release the exclusive claim; called from the admission guard's
    /// `Drop` AFTER `end_request`, so waiters woken by the subsequent
    /// `signal_free` observe a fully clean model state.
    pub fn release_exclusive(&self, model: &str) {
        self.exclusive_holders.remove(model_of_key(model));
    }

    /// Request accounting: gateway brackets proxied calls with these.
    pub fn begin_request(&self, name: &str) {
        if let Some(i) = self.instances.get(name) {
            i.in_flight.fetch_add(1, Ordering::SeqCst);
            *i.last_used.write().expect("idle lock") = Instant::now();
            return;
        }
        // Cold-spawn window: the instance is not registered yet, but the
        // request is real and the admission gate must see it. Count
        // prenatally; the spawn registration folds this onto the live
        // counter (see the fold in `spawn_instance_forced`).
        let base = model_of_key(name).to_string();
        *self.prenatal_load.entry(base).or_insert(0) += 1;
    }

    pub fn end_request(&self, name: &str) {
        // Prenatal bracket: a request that began during the spawn window
        // ends either prenatally (spawn still running, entry still > 0)
        // or - after the registration fold moved its count onto the
        // instance - on the instance counter (prenatal reads zero then;
        // fall through). Base-keyed, matching `begin_request`.
        let base = model_of_key(name).to_string();
        if let Some(mut e) = self.prenatal_load.get_mut(&base)
            && *e > 0
        {
            *e -= 1;
            return;
        }
        // Replica lanes: the guard may spell a base name while the load
        // landed on a `model#N` replica. Decrement a holder that still
        // has load (exact key first, then any replica) - the SUM is what
        // admission and drain logic read, so keeping the sum right is
        // the contract; the exact key remains the no-load fallback so
        // `last_used` still refreshes on over-end.
        let victim = self
            .instances
            .get(name)
            .filter(|i| i.in_flight.load(Ordering::SeqCst) > 0)
            .map(|i| i.clone())
            .or_else(|| {
                self.instances.iter().find_map(|e| {
                    (model_of_key(e.key()) == base
                        && e.value().in_flight.load(Ordering::SeqCst) > 0)
                        .then(|| e.value().clone())
                })
            })
            .or_else(|| self.instances.get(name).map(|i| i.clone()));
        let Some(i) = victim else {
            return;
        };
        // F1 companion: a request that began on a PREVIOUS generation
        // of this name can end after a respawn replaced the map entry;
        // never let the shared counter go negative (a negative value
        // would read as permanently-busy in ps/admission).
        let mut cur = i.in_flight.load(Ordering::SeqCst);
        while cur > 0 {
            match i
                .in_flight
                .compare_exchange(cur, cur - 1, Ordering::SeqCst, Ordering::SeqCst)
            {
                Ok(_) => break,
                Err(now) => cur = now,
            }
        }
        // The last live stream of a model with a queued reshape just
        // ended: wake the reaper now instead of at the next tick, so the
        // reshape lands at quiesce and parked admissions reopen seconds
        // earlier (live receipt 2026-11-28: 8 of the 28 s a parked
        // request waited were the idle gap before the next 10 s tick).
        // Coarse by design - the drain re-checks busy state per entry.
        if cur <= 1 && !self.reshape_queue.is_empty() {
            self.reshape_nudge.notify_one();
        }
        *i.last_used.write().expect("idle lock") = Instant::now();
        // F3: a completed request may have changed slot KV - arm the
        // bank-before-sleep sweep (cleared by the reaper once banked).
        self.mark_bank_dirty(&i);
    }

    /// True in-flight request load for `model` (base or replica spelling):
    /// every live replica's counter plus requests admitted during the
    /// cold-spawn window that no instance has absorbed yet. The
    /// admission gates read this - a `ps()` row cannot express load for
    /// a model whose instance does not exist yet.
    #[must_use]
    pub fn request_load(&self, model: &str) -> i64 {
        let base = model_of_key(model);
        let live: i64 = self
            .instances
            .iter()
            .filter(|e| model_of_key(e.key()) == base)
            .map(|e| e.value().in_flight.load(Ordering::SeqCst))
            .sum();
        let prenatal = self.prenatal_load.get(base).map_or(0, |v| *v);
        live + prenatal
    }

    /// Spawn registration: absorb the prenatal load for `key`'s base
    /// model onto the just-inserted instance, exactly once. After the
    /// fold, prenatally-begun requests end on the instance counter
    /// (`end_request` falls through when the prenatal entry is empty).
    fn fold_prenatal_load(&self, key: &str) {
        let base = model_of_key(key);
        if let Some((_, p)) = self.prenatal_load.remove(base)
            && p > 0
            && let Some(i) = self.instances.get(key)
        {
            i.in_flight.fetch_add(p, Ordering::SeqCst);
        }
    }

    /// Last effective-config verification snapshot for a model, if
    /// this daemon ever verified one of its spawns. `/api/ps` joins
    /// this as `blazar_effective_config`.
    #[must_use]
    pub fn effective_config_for(&self, model: &str) -> Option<EffectiveCfgSnapshot> {
        self.effective_cfg.get(model).map(|s| s.clone())
    }

    /// Prompt limit (tokens) of the instance serving `model`: its live
    /// slot ctx adjusted for the child's KV layout (`prompt_ctx_for`).
    /// `None` while no compiled instance serves the model.
    #[must_use]
    pub fn prompt_ctx(&self, model: &str) -> Option<u32> {
        self.instances.iter().find_map(|entry| {
            let instance = entry.value();
            (display_name_of_key(&instance.name) == model && instance.profile_ctx > 0)
                .then(|| prompt_ctx_for(&instance.argv, instance.profile_ctx))
        })
    }

    /// ps rows for CLI/API.
    #[must_use]
    pub fn ps(&self) -> Vec<PsRow> {
        self.instances
            .iter()
            .map(|e| {
                let i = e.value();
                let heat = self.heat_of(&i.name);
                // What the child's argv actually carries - the join's
                // charge, kept honest by the same rule as the gate.
                let (projector_bytes, draft_bytes) = argv_riding_bytes(&i.argv);
                // What the child's argv engages - the posture `auto`
                // actually resolved to, not the configured mode.
                let spec_effective = argv_spec_posture(&i.argv);
                PsRow {
                    // Display keeps the `+lora` variant marker (dense vs
                    // adapted children must be distinguishable); heat,
                    // bank, and keep_alive matching use the plain model
                    // name via model_of_key elsewhere.
                    name: display_name_of_key(&i.name).to_string(),
                    engine: i.engine_tag.clone(),
                    replica: split_replica(&i.name).map(|(_, idx)| idx),
                    state: i.state.read().expect("state lock").as_str(),
                    endpoint: match &i.endpoint {
                        Endpoint::Tcp { host, port } => format!("{host}:{port}"),
                        Endpoint::Unix { socket } => socket.clone(),
                    },
                    idle_secs: i.last_used.read().expect("idle lock").elapsed().as_secs(),
                    in_flight: i.in_flight.load(Ordering::SeqCst),
                    ctx: i.profile_ctx,
                    capacity: i.capacity.ps_label(),
                    slots: argv_np(&i.argv),
                    slots_configured: if i.name == ROUTER_KEY {
                        None
                    } else {
                        Some(u32::try_from(self.slot_cap(&i.name)).unwrap_or(u32::MAX))
                    },
                    slots_source: if i.name == ROUTER_KEY {
                        None
                    } else {
                        // Canonicalize: replica/variant keys record their
                        // override against the base model (same as the
                        // adopted lookup directly above).
                        let base = model_of_key(&i.name);
                        Some(if self.adopted_slots.get(base).is_some() {
                            "adapted"
                        } else if self.cfg().overlay_for(base).slots.is_some() {
                            "pinned"
                        } else if argv_np(&i.argv).is_some() {
                            "auto"
                        } else {
                            "engine"
                        })
                    },
                    gpu: i.gpu.clone(),
                    device: i.device.clone(),
                    device_id: i.device_id.clone(),
                    warnings: i.warnings.clone(),
                    spec_mode: i.spec_mode.clone(),
                    draft: i.draft.clone(),
                    pid: i.pid,
                    bytes: i.model.bytes,
                    // What the child's argv actually carries - the join's
                    // charge, kept honest by the same rule as the gate.
                    projector_bytes,
                    draft_bytes,
                    // Posture the argv engages (what `auto` resolved to).
                    spec_effective,
                    heat,
                    keep_alive_secs: i
                        .keep_until
                        .read()
                        .expect("idle lock")
                        .map(|t| t.saturating_duration_since(Instant::now()).as_secs()),
                    host_rss_mib: i.host_rss_mib.load(Ordering::Relaxed),
                    host_charge_bytes: Self::instance_host_charge_bytes(i),
                }
            })
            .collect()
    }

    /// Startup sweep: a SIGKILL'd daemon leaves engine children behind
    /// (own process groups). `<run>/<model>.pid` markers whose recorded
    /// process is still alive get a single-pid TERM followed by the
    /// shared TERM->grace->KILL escalation (a child hung in graceful
    /// shutdown must not survive the sweep that came for it); markers
    /// are cleared. The daemon's own `blazar.pid` and pull locks are NOT
    /// engines.
    pub fn sweep_orphans(&self) -> Vec<String> {
        let mut swept = Vec::new();
        let mut termed: Vec<u32> = Vec::new();
        let Ok(entries) = std::fs::read_dir(self.dirs.run_dir()) else {
            return swept;
        };
        for e in entries.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            #[allow(clippy::case_sensitive_file_extension_comparisons)] // our own marker names
            if name == "blazar.pid" || name.starts_with("pull-") || !name.ends_with(".pid") {
                continue;
            }
            let Ok(content) = std::fs::read_to_string(e.path()) else {
                continue;
            };
            let Ok(pid) = content.trim().parse::<u32>() else {
                continue;
            };
            if pid > 1 && crate::daemon::process_alive_by_pid(pid) {
                tracing::warn!("orphan engine pid {pid} ({name}) from a dead daemon; terminating");
                // Pidfile strays carry no env marker (they predate it),
                // so identity is liveness-only here. On Linux the pidfd
                // lane pins the process before the signal, closing the
                // PID-reuse window the marker-less check cannot. Both
                // lanes fall through: the marker file is consumed on
                // every swept pid, exactly as before the pidfd lane.
                #[cfg(target_os = "linux")]
                let pinned = crate::daemon::pidfd_guarded_signal(
                    pid,
                    libc::SIGTERM,
                    crate::daemon::process_alive_by_pid,
                )
                .is_some();
                #[cfg(not(target_os = "linux"))]
                let pinned = false;
                if !pinned {
                    #[cfg(unix)]
                    #[allow(unsafe_code)]
                    // SAFETY: single positive pid from our own marker file.
                    unsafe {
                        libc::kill(i32::try_from(pid).unwrap_or(-1), libc::SIGTERM);
                    }
                }
                termed.push(pid);
                swept.push(format!("{name}={pid}"));
            }
            let _ = std::fs::remove_file(e.path());
        }
        // Pidfile strays carry no env marker (they predate it): identity
        // is liveness-only here - the marker file was already consumed.
        #[cfg(unix)]
        crate::daemon::escalate_orphans(&termed, self.shutdown_grace, |_| true);
        swept
    }

    /// Queue a ctx override for the model's next spawn (per-request
    /// `options.num_ctx`). Consumed once; clamped by the profile compiler
    /// against the model's trained context.
    pub fn set_next_ctx(&self, model: &str, ctx: u32) {
        self.pending_ctx.insert(model.to_string(), ctx);
    }

    /// Queue a spec-mode override for the model's next spawn
    /// (per-request `options.spec` / `X-Blazar-Spec`). Consumed once;
    /// callers that want the shape to persist across evictions re-queue
    /// on every request (the REPL's `--no-draft` does).
    pub fn set_next_spec(&self, model: &str, mode: &str) {
        self.pending_spec
            .insert(model.to_string(), mode.to_string());
    }

    /// Opt-in (`spec_autopull` config) missing-draft pull on the ensure
    /// lane: resolve the catalog pair for (model, mode), pull
    /// `pair.draft_repo` through the standard Puller (progress rides
    /// the event bus like any `blazar pull`), then re-resolve. Never
    /// fails the spawn - every error logs and returns `None` so the
    /// caller keeps exactly the without-autopull behavior (dense
    /// degrade under auto, hard compile error under explicit modes).
    /// Takes no `&Store`: the store handle is `!Sync`, and holding the
    /// caller's borrow across the download await would make the ensure
    /// future non-Send - a fresh handle is opened after the pull ends.
    async fn autopull_draft(&self, name: &str, spec_mode: &str) -> Option<String> {
        let pair = blazar_core::pair_for_spec_mode(name, spec_mode)?;
        let client = match crate::hf::HfClient::new(std::env::var("HF_TOKEN").ok()) {
            Ok(c) => c
                .with_download_connections(self.cfg().download_connections)
                .with_download_speed_limit(self.cfg().download_speed_limit_mb),
            Err(e) => {
                tracing::warn!(model = name, "spec_autopull skipped (hf client): {e:#}");
                return None;
            }
        };
        let puller = crate::Puller {
            dirs: self.dirs.clone(),
            client,
            bus: self.bus.clone(),
            force: false,
        };
        tracing::info!(
            model = name,
            draft = %pair.draft_repo,
            "spec_autopull: pulling missing draft model"
        );
        match puller.pull(&pair.draft_repo).await {
            Ok(outcome) => {
                tracing::info!(
                    model = name,
                    draft = %outcome.row.name,
                    already_present = outcome.already_present,
                    "spec_autopull: draft available"
                );
                Store::open(&self.dirs)
                    .ok()
                    .and_then(|s| resolve_draft_path(&s, name, spec_mode))
            }
            Err(e) => {
                tracing::warn!(
                    model = name,
                    "spec_autopull failed; keeping without-autopull behavior: {e:#}"
                );
                None
            }
        }
    }

    /// Apply an ollama `keep_alive` request to a live instance (F12):
    /// `secs > 0` pins for that window, `secs < 0` pins to a far-future
    /// cap ("forever"), `0` clears any prior pin (the response lane then
    /// evicts explicitly). Returns whether the instance was found live.
    pub fn set_keep_alive(&self, key: &str, secs: i64) -> bool {
        let Some(inst) = self.instances.get(key) else {
            return false;
        };
        let window = match secs {
            0 => None,
            n if n > 0 => Some(Duration::from_secs(
                u64::try_from(n).unwrap_or(u64::MAX / 2),
            )),
            _ => Some(KEEP_ALIVE_FOREVER),
        };
        let window = window.map(|d| Instant::now() + d.min(KEEP_ALIVE_FOREVER));
        *inst.keep_until.write().expect("idle lock") = window;
        true
    }

    /// Prefix heat: +1 per chat-family hit (saturating), decaying with a
    /// 10-minute half-life on read - recent traffic dominates old, an
    /// hour-old hot model cools to evictable. Drives capacity-eviction
    /// victim choice (hot caches survive).
    pub fn note_prefix_hit(&self, model: &str) {
        let mut heat = self.heat.lock().expect("heat lock");
        let e = heat.entry(model.to_string()).or_insert((0, Instant::now()));
        e.0 = e.0.saturating_add(1).min(1000);
        e.1 = Instant::now();
        // Bound the table: models come and go; 256 entries is far beyond
        // any live box's model count.
        if heat.len() > 256
            && let Some((coldest, _)) = heat.iter().min_by_key(|(_, v)| v.0)
        {
            let coldest = coldest.clone();
            heat.remove(&coldest);
        }
    }

    /// Decay-adjusted heat of a model (0 = cold / never seen). Half-life
    /// 10 min: heat >> whole half-lives elapsed since the last hit.
    pub fn heat_of(&self, model: &str) -> u64 {
        self.heat
            .lock()
            .expect("heat lock")
            .get(model)
            .map_or(0, |(h, at)| h >> (at.elapsed().as_secs() / 600).min(63))
    }

    /// Circuit reset (`blazar ps --reset`).
    pub fn reset_circuit(&self, name: Option<&str>) {
        match name {
            Some(n) => {
                self.restarts.remove(n);
            }
            None => self.restarts.clear(),
        }
    }

    /// Detect a dead child (crash) and drop it from the map so the next
    /// `ensure()` respawns. Called by the reaper.
    pub async fn reap_dead_children(&self) {
        // Snapshot FIRST, then await: iterating a DashMap holds a read
        // guard on the current shard, and `child.lock().await` below
        // would park that guard across an await - every write to the
        // shard (spawn `insert`, evict `remove`) then blocks its worker
        // thread in a sync futex. A tick coinciding with an evict that
        // holds the child mutex through a slow terminate was observed
        // stalling the whole runtime (accept, /health, SIGTERM drain);
        // this snapshot removes the map guard from the await path.
        let snapshot: Vec<std::sync::Arc<Instance>> =
            self.instances.iter().map(|e| e.value().clone()).collect();
        let mut crashed: Vec<(std::sync::Arc<Instance>, std::process::ExitStatus)> = Vec::new();
        for inst in &snapshot {
            let mut child = inst.child.lock().await;
            match child.try_status() {
                Ok(Some(status)) => crashed.push((inst.clone(), status)),
                Ok(None) => {}
                Err(e) => tracing::warn!(model = %inst.name, "child poll: {e}"),
            }
        }
        for (inst, status) in crashed {
            self.reap_exited(&inst, status);
        }
    }

    /// Drop a child that exited from the instance map and announce it.
    /// Shared by the reaper and the crash triage so both agree on what an
    /// exit means.
    fn reap_exited(&self, inst: &Arc<Instance>, status: std::process::ExitStatus) {
        // Exit 0 = the child shut itself down on purpose
        // (--sleep-idle-seconds idle exit, upstream clean shutdown) -
        // not a crash; ERROR here would cry wolf.
        if status.success() {
            tracing::info!(
                model = %inst.name,
                "engine exited cleanly ({status}) - idle sleep or upstream shutdown; next request will respawn"
            );
        } else {
            tracing::error!(
                model = %inst.name,
                "engine crashed ({status}); next request will respawn"
            );
            // Unclean death: the next successful spawn of
            // this key counts toward the circuit breaker.
            self.unclean_dead.insert(inst.name.clone(), ());
        }
        // F1: only drop the map entry (and runtime files) when the
        // live entry is still the CRASHED instance - a concurrent
        // ensure() may have already respawned a fresh child under
        // this name; deleting it here would orphan it. F3: the
        // crash lane now also removes the child-auth keyfile (it
        // previously leaked as a stale secret file).
        let name = inst.name.clone();
        if self
            .instances
            .remove_if(&name, |_k, live| Arc::ptr_eq(live, inst))
            .is_some()
        {
            let _ = std::fs::remove_file(self.dirs.run_dir().join(format!("{name}.pid")));
            let _ = std::fs::remove_file(self.dirs.run_dir().join(format!("{name}.apikey")));
        }
        self.bus.publish(BlazarEvent::InstanceStateChanged {
            name,
            state: InstanceState::Crashed,
        });
    }
}

/// F1: clears the evict-in-progress mark when the evict lane ends, on
/// every path (success, error, early return).
/// F1: in-flight eviction marks. NOT RAII - Drop cannot await, and a
/// best-effort sync clear could leak the mark (permanently deferring
/// spawns). `evict` clears explicitly on every path; the set is
/// advisory (spawn deferral), so a same-name re-evict race at worst
/// lets a spawn through mid-teardown, which the F1 ptr-identity check
/// in the teardown itself already handles.
struct EvictingName<'a>(&'a Supervisor, String);
impl<'a> EvictingName<'a> {
    async fn guard(s: &'a Supervisor, name: &str) -> Self {
        s.evicting.lock().await.insert(name.to_string());
        Self(s, name.to_string())
    }
    async fn release(&self) {
        self.0.evicting.lock().await.remove(&self.1);
    }
}

/// Waiters clone the loader's cached outcome. The error keeps its
/// variant - a cached admission refusal (`UnsupportedModel`) rewrapped
/// as `Internal` would answer an opaque 500 instead of the honest
/// 400-class teach (live-repro'd: REPL background warm took the
/// refusal first, so the first chat turn read the cache, not the gate).
/// Only `Internal` gains the `(from {name})` attribution - the typed
/// variants already name the model in their message.
fn clone_load_result(
    res: &Result<EngineRef, Arc<SupervisionError>>,
    name: &str,
) -> Result<EngineRef, SupervisionError> {
    match res {
        Ok(ep) => Ok(ep.clone()),
        Err(shared) => Err(match shared.as_ref() {
            SupervisionError::Internal(e) => {
                SupervisionError::Internal(anyhow!("{e} (from {name})"))
            }
            other => other.clone_err(),
        }),
    }
}

/// Stage the loader's outcome for waiters: the `EngineRef` clones, the
/// typed error shares behind an Arc.
fn map_result(r: &Result<EngineRef, SupervisionError>) -> Result<EngineRef, Arc<SupervisionError>> {
    match r {
        Ok(ep) => Ok(ep.clone()),
        Err(e) => Err(Arc::new(e.clone_err())),
    }
}

/// Audit trail that survives session death: every signal decision is
/// appended here so any future incident has exact evidence.
fn audit_signal(action: &str, pid: u32, note: &str) {
    use std::io::Write as _;
    let line = format!(
        "{} action={} pid={} note={}\n",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs(),
        action,
        pid,
        note
    );
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open("/tmp/blazar-signal-audit.log")
    {
        let _ = f.write_all(line.as_bytes());
    }
}

/// Terminate one child by SINGLE-PID signals only (TERM, then KILL).
///
/// Design rule after two session-death incidents: NEVER signal a process
/// group from Blazar. Group math (-pgid) is one removed step from
/// signalling an unrelated group (pid reuse, group 0 = the session);
/// a single positive pid of our own unreaped child cannot miss.
#[allow(unsafe_code)] // one audited libc::kill call below
async fn terminate_group(pid: u32, grace: Duration, child: &mut ChildHandle) -> Result<()> {
    let still_ours_and_alive = pid > 1 && matches!(child.try_status(), Ok(None));
    if still_ours_and_alive {
        audit_signal("TERM", pid, "graceful stop of own child");
        #[cfg(unix)]
        // SAFETY: pid > 1 was verified against our own unreaped child two
        // lines above; libc::kill signals exactly that pid, no group.
        unsafe {
            libc::kill(i32::try_from(pid).unwrap_or(-1), libc::SIGTERM);
        }
    }
    let deadline = tokio::time::Instant::now() + grace;
    loop {
        // Exited (or not forked): nothing more to signal either way.
        if !matches!(child.try_status(), Ok(None)) {
            return Ok(());
        }
        if tokio::time::Instant::now() >= deadline {
            tracing::warn!(pid, "engine child did not exit within grace; SIGKILL");
            let _ = child.kill().await;
            let _ = child.reap().await;
            return Ok(());
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

#[cfg(test)]
#[allow(non_snake_case)] // scenario-style test names match the repo convention
mod routing_tests {
    use super::*;
    use crate::engine::manifest::Manifest;
    use blazar_core::{GpuInfo, ModelOverride, Profile};

    #[test]
    fn unit__pick_draft__lane_aware_and_self_paired() {
        let tmp = tempfile::tempdir().unwrap();
        let dirs = blazar_core::BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        std::fs::create_dir_all(&dirs.data_dir).unwrap();
        let store = Store::open(&dirs).unwrap();
        // Real catalog pair for qwen3-0.6b (its generic draft resolves
        // back to the model itself - the live self-pair case).
        let pair = blazar_core::catalog::pair_for_spec_mode("qwen3-0.6b", "auto")
            .expect("catalog pair for qwen3-0.6b");
        let (repo, file) = pair
            .draft_repo
            .split_once(':')
            .unwrap_or((&pair.draft_repo, ""));
        let draft_name = crate::hf::draft_aware_name(
            repo,
            match file {
                "" => None,
                file => Some(file),
            },
        );
        let row = |name: &str, path: &str| {
            serde_json::from_value::<blazar_core::ModelRow>(serde_json::json!({
                "name": name, "repo": "r", "quant": "q",
                "path": path, "bytes": 1, "pulled_at": 0,
            }))
            .unwrap()
        };
        let main_path = tmp.path().join("main.gguf");
        std::fs::write(&main_path, "x").unwrap();
        store
            .upsert_model(&row("qwen3-0.6b", main_path.to_str().unwrap()))
            .unwrap();

        // Draft row parked on the main file: self-pair, any lane.
        store
            .upsert_model(&row(&draft_name, main_path.to_str().unwrap()))
            .unwrap();
        assert!(matches!(
            pick_draft(
                &store,
                "qwen3-0.6b",
                "auto",
                DraftLane::Gguf,
                Some(main_path.to_str().unwrap())
            ),
            DraftPick::SelfPaired(_)
        ));

        // GGUF draft on a GGUF lane pairs; on a safetensors lane it is
        // the exact shape sglang rejects.
        let gguf_draft = tmp.path().join("draft.gguf");
        std::fs::write(&gguf_draft, "x").unwrap();
        store
            .upsert_model(&row(&draft_name, gguf_draft.to_str().unwrap()))
            .unwrap();
        assert!(matches!(
            pick_draft(
                &store,
                "qwen3-0.6b",
                "auto",
                DraftLane::Gguf,
                Some(main_path.to_str().unwrap())
            ),
            DraftPick::Paired(_)
        ));
        assert!(matches!(
            pick_draft(
                &store,
                "qwen3-0.6b",
                "auto",
                DraftLane::Safetensors,
                Some(main_path.to_str().unwrap())
            ),
            DraftPick::IncompatibleLane(_)
        ));

        // Dir-shaped draft flips the verdict per lane.
        let dir_draft = tmp.path().join("draft-hf-dir");
        std::fs::create_dir_all(&dir_draft).unwrap();
        store
            .upsert_model(&row(&draft_name, dir_draft.to_str().unwrap()))
            .unwrap();
        assert!(matches!(
            pick_draft(
                &store,
                "qwen3-0.6b",
                "auto",
                DraftLane::Gguf,
                Some(main_path.to_str().unwrap())
            ),
            DraftPick::IncompatibleLane(_)
        ));
        assert!(matches!(
            pick_draft(
                &store,
                "qwen3-0.6b",
                "auto",
                DraftLane::Safetensors,
                Some(main_path.to_str().unwrap())
            ),
            DraftPick::Paired(_)
        ));
    }

    #[test]
    fn unit__slot_reported_tokens__distinguishes_zero_from_missing() {
        // Live shape from b11070 (probed 2026-09-22): save -> {"id_slot":3,
        // "n_saved":31,...}; restore -> {"n_restored":31,...}. Zero is a
        // legitimate answer (200 with an empty/incompatible checkpoint) and
        // must NOT be conflated with a missing field.
        let saved = serde_json::json!({"id_slot": 3, "n_saved": 31, "n_written": 382_044});
        assert_eq!(crate::kv::slot_reported_tokens(&saved, "n_saved"), Some(31));
        let empty = serde_json::json!({"id_slot": 0, "n_saved": 0});
        assert_eq!(crate::kv::slot_reported_tokens(&empty, "n_saved"), Some(0));
        // Missing field / wrong type / empty body: unverifiable, not zero.
        let no_field = serde_json::json!({"id_slot": 0});
        assert_eq!(crate::kv::slot_reported_tokens(&no_field, "n_saved"), None);
        let wrong_type = serde_json::json!({"n_saved": "31"});
        assert_eq!(
            crate::kv::slot_reported_tokens(&wrong_type, "n_saved"),
            None
        );
        assert_eq!(
            crate::kv::slot_reported_tokens(&serde_json::json!({}), "n_restored"),
            None
        );
    }

    #[test]
    fn unit__resolved_load_timeout__per_kind_default_and_user_pin() {
        use blazar_core::engine_kind::EngineKind as K;
        use std::time::Duration as D;
        // Unset: per-kind defaults (sglang's cold JIT lane gets headroom;
        // precompiled lanes keep the tight 180 s).
        assert_eq!(
            Supervisor::resolved_load_timeout(None, K::Sglang),
            D::from_mins(10)
        );
        assert_eq!(
            Supervisor::resolved_load_timeout(None, K::LlamaCpp),
            D::from_mins(3)
        );
        assert_eq!(
            Supervisor::resolved_load_timeout(None, K::MistralRs),
            D::from_mins(3)
        );
        // User-set pins EVERY lane - the explicit knob wins, never
        // silently widened by the per-kind fallback.
        for kind in [K::Sglang, K::LlamaCpp, K::MistralRs] {
            assert_eq!(
                Supervisor::resolved_load_timeout(Some(45), kind),
                D::from_secs(45)
            );
        }
    }

    #[test]
    fn unit__read_model_meta__kvless_component_gguf_teaches_diffusion() {
        use blazar_core::engine_kind::EngineKind as K;
        // Minimal valid-header GGUF with ZERO metadata KVs - the
        // diffusion-component shape (qwen-image DiT: 0 KVs, 297
        // tensors). The raw parse error ("missing
        // general.architecture") taught nothing; the guard must name
        // the component nature and the missing lane.
        let mut gguf = b"GGUF".to_vec();
        gguf.extend_from_slice(&3u32.to_le_bytes());
        gguf.extend_from_slice(&297u64.to_le_bytes());
        gguf.extend_from_slice(&0u64.to_le_bytes());
        let file = std::env::temp_dir().join("blazar-kvless-component.gguf");
        std::fs::write(&file, &gguf).expect("write fixture");
        match read_model_meta(file.to_str().unwrap(), K::LlamaCpp) {
            Ok(_) => panic!("kvless GGUF must not parse as a text model"),
            Err(e) => {
                assert!(e.contains("diffusion/model-component"), "{e}");
                assert!(e.contains("no architecture metadata"), "{e}");
                assert!(e.contains("sdcpp"), "{e}");
                assert!(e.contains("component set"), "{e}");
                assert!(e.contains("blazar pull"), "{e}");
            }
        }
    }

    #[test]
    fn unit__diffusion_paradigm_block__teaches_only_when_no_lane_advertises() {
        // llada/llada-moe are mainline-loadable in llama.cpp TODAY - the
        // guard set must carry them; llada2/diffusion-gemma ride the set
        // pre-merge so the merge day needs no blazar change.
        assert_eq!(
            blazar_core::DIFFUSION_PARADIGM_ARCHS,
            &["llada", "llada-moe", "llada2", "diffusion-gemma"]
        );
        // No advertiser: teaching names the paradigm, the upstream
        // tracking PRs, and the fork-lane escape hatch.
        let teach = Supervisor::diffusion_paradigm_block("llada", &[])
            .expect("llada with no advertising lane must teach");
        assert!(teach.contains("block-diffusion LLM"), "{teach}");
        assert!(teach.contains("'llada'"), "{teach}");
        assert!(teach.contains("24423"), "{teach}");
        assert!(teach.contains("17454"), "{teach}");
        assert!(teach.contains("blazar engine build --fork"), "{teach}");
        // A fork lane advertising the arch bypasses the guard.
        assert_eq!(
            Supervisor::diffusion_paradigm_block("llada", &["my-diffusion-fork".to_string()]),
            None
        );
        // Transformer arches never trip the guard, advertisers or not.
        assert_eq!(Supervisor::diffusion_paradigm_block("qwen3", &[]), None);
    }

    #[test]
    fn unit__fork_advertising_lanes__mainstream_loader_ad_does_not_bypass() {
        // Live-overlay shape, pinned: an overlay build's manifest mines
        // 150+ loader archs INCLUDING llada, provenance upstream. The
        // paradigm guard must ignore that advertisement - loading is
        // not serving - while a fork lane advertising llada counts.
        // Hermetic store: routing_sup's fixed /tmp dirs persist across
        // runs, and this very test seeds a fork lane that would poison
        // every later execution of the first assert.
        let data_dir = std::env::temp_dir().join("blazar-fork-lanes-test-data");
        let _ = std::fs::remove_dir_all(&data_dir);
        std::fs::create_dir_all(&data_dir).unwrap();
        let sup = Supervisor::new(
            BlazarDirs {
                config_dir: std::env::temp_dir().join("blazar-fork-lanes-test-cfg"),
                data_dir,
            },
            Config::default(),
            EventBus::default(),
            Hardware {
                physical_cores: 1,
                total_ram_mib: 1024,
                mem_available_mib: None,
                gpus: vec![],
            },
            Arc::new(FakeEngine(Manifest::default())),
        );
        let store = Store::open(&sup.dirs).unwrap();
        let mainstream = blazar_core::EngineRow {
            tag: "b-overlay-cuda".into(),
            manifest: serde_json::to_string(&crate::engine::manifest::Manifest {
                tag: "b-overlay-cuda".into(),
                source: crate::engine::manifest::EngineSource::Upstream,
                architectures: ["llada", "qwen3", "gemma3"]
                    .iter()
                    .map(|s| (*s).to_string())
                    .collect(),
                ..Default::default()
            })
            .unwrap(),
            ..lane_row("b-overlay-cuda", &[], 1000)
        };
        store.upsert_engine(&mainstream).unwrap();
        assert!(
            Supervisor::fork_advertising_lanes("llada", &store).is_empty(),
            "mainstream loader advertisement must not bypass the paradigm guard"
        );
        store
            .upsert_engine(&lane_row("fork-diff/llama.cpp-4444-cpu", &["llada"], 9000))
            .unwrap();
        assert_eq!(
            Supervisor::fork_advertising_lanes("llada", &store),
            vec!["fork-diff/llama.cpp-4444-cpu".to_string()]
        );
    }

    #[test]
    fn unit__read_model_meta__llada_gguf_parses_so_only_the_paradigm_guard_catches_it() {
        use blazar_core::engine_kind::EngineKind as K;
        // The hazard premise, pinned: a GGUF carrying
        // general.architecture=llada parses CLEANLY on the text lane -
        // no shape error, no missing-arch teaching. The meta layer
        // cannot catch it; only the route-time paradigm guard does.
        let mut gguf = b"GGUF".to_vec();
        gguf.extend_from_slice(&3u32.to_le_bytes());
        gguf.extend_from_slice(&0u64.to_le_bytes()); // 0 tensors
        gguf.extend_from_slice(&1u64.to_le_bytes()); // 1 KV
        let key = b"general.architecture";
        gguf.extend_from_slice(&(key.len() as u64).to_le_bytes());
        gguf.extend_from_slice(key);
        gguf.extend_from_slice(&8u32.to_le_bytes()); // GGUF v3 string
        let val = b"llada";
        gguf.extend_from_slice(&(val.len() as u64).to_le_bytes());
        gguf.extend_from_slice(val);
        let file = std::env::temp_dir().join("blazar-llada.gguf");
        std::fs::write(&file, &gguf).expect("write fixture");
        let meta = read_model_meta(file.to_str().unwrap(), K::LlamaCpp)
            .expect("llada GGUF parses on the text lane - that IS the hazard");
        match meta.borrow_meta() {
            blazar_core::hfmeta::ModelMeta::Gguf(g) => assert_eq!(g.architecture, "llada"),
            other @ blazar_core::hfmeta::ModelMeta::Hf(_) => {
                panic!("GGUF file must parse as GGUF meta, got {other:?}")
            }
        }
    }

    #[test]
    fn unit__read_model_meta__sdcpp_diT_parses_as_component_not_text() {
        use blazar_core::engine_kind::EngineKind as K;
        // Same 0-KV component GGUF as the teaching pin above - under the
        // sdcpp lane it must NOT teach (the DiT is expected there): the
        // meta is a placeholder and compile_sdcpp drives off the
        // component set, never off GgufMeta.
        let mut gguf = b"GGUF".to_vec();
        gguf.extend_from_slice(&3u32.to_le_bytes());
        gguf.extend_from_slice(&297u64.to_le_bytes());
        gguf.extend_from_slice(&0u64.to_le_bytes());
        let file = std::env::temp_dir().join("blazar-kvless-sdcpp.gguf");
        std::fs::write(&file, &gguf).expect("write fixture");
        let meta = read_model_meta(file.to_str().unwrap(), K::SdCpp)
            .expect("sdcpp accepts its component DiT");
        match meta.borrow_meta() {
            blazar_core::hfmeta::ModelMeta::Gguf(g) => assert_eq!(g.architecture, ""),
            other @ blazar_core::hfmeta::ModelMeta::Hf(_) => {
                panic!("sdcpp meta must be the placeholder GGUF shape, got {other:?}")
            }
        }
        // A directory under the sdcpp lane is a shape error with a
        // re-pull remedy, never an hf-config parse attempt.
        let dir = std::env::temp_dir().join("blazar-sdcpp-dir-probe");
        std::fs::create_dir_all(&dir).expect("mkdir fixture");
        match read_model_meta(dir.to_str().unwrap(), K::SdCpp) {
            Ok(_) => panic!("dir under sdcpp must error"),
            Err(e) => assert!(e.contains("DiT"), "{e}"),
        }
    }

    #[test]
    fn unit__read_model_meta__wrong_lane_pairs_teach_the_engine_remedy() {
        use blazar_core::engine_kind::EngineKind as K;
        // MetaBox is not Debug, so expect_err cannot be used - take the
        // error arm explicitly.
        fn err_of(r: Result<MetaBox, String>) -> String {
            match r {
                Ok(_) => panic!("expected the wrong-lane guard to fire"),
                Err(e) => e,
            }
        }
        // A safetensors directory on the llama.cpp lane: the raw
        // "gguf metadata: Is a directory" io-error taught nothing; the
        // guard must name the sglang/mistralrs install remedy.
        let dir = std::env::temp_dir().join("blazar-lane-guard-dir");
        std::fs::create_dir_all(&dir).expect("mkdir fixture");
        let err = err_of(read_model_meta(dir.to_str().unwrap(), K::LlamaCpp));
        assert!(
            err.contains("engine install --kind sglang"),
            "llamacpp-on-dir teaching missing remedy: {err}"
        );
        // A GGUF file on the sglang lane: mirror guard.
        let file = std::env::temp_dir().join("blazar-lane-guard.gguf");
        std::fs::write(&file, b"gguf").expect("write fixture");
        let err = err_of(read_model_meta(file.to_str().unwrap(), K::Sglang));
        assert!(
            err.contains("mistralrs"),
            "sglang-on-file teaching missing remedy: {err}"
        );
        // mistral.rs follows the on-disk shape: a directory goes down
        // the HF-config reader (even when the read itself fails, the
        // error names that reader - never the GGUF one).
        let err = err_of(read_model_meta(dir.to_str().unwrap(), K::MistralRs));
        assert!(
            err.starts_with("hf config:"),
            "mistralrs-on-dir must read HF config, got: {err}"
        );
    }

    #[test]
    fn unit__remedy_suffix__names_installed_lane_and_auto_routing() {
        use blazar_core::engine_kind::EngineKind as K;
        let installed = vec![
            ("b10980-cuda".to_string(), K::LlamaCpp),
            ("sglang-0.5.19".to_string(), K::Sglang),
        ];
        // The exact user hit: llamacpp active, safetensors model,
        // sglang installed - the remedy names the tag + routing.
        let s = remedy_suffix(&installed, K::LlamaCpp, true).expect("remedy");
        assert!(s.contains("sglang-0.5.19 is already installed"), "{s}");
        assert!(s.contains("blazar engine use sglang-0.5.19"), "{s}");
        assert!(s.contains("engine_routing.mode auto"), "{s}");
        // Mirror case: sglang active, GGUF model, llamacpp installed.
        let s = remedy_suffix(&installed, K::Sglang, false).expect("remedy");
        assert!(s.contains("b10980-cuda is already installed"), "{s}");
        // Nothing servable installed (llamacpp only, safetensors):
        // generic install advice stays, no bogus tag.
        let llama_only = vec![("b10980-cuda".to_string(), K::LlamaCpp)];
        assert!(remedy_suffix(&llama_only, K::LlamaCpp, true).is_none());
        // Same-kind rows never count as an alternative lane.
        assert!(remedy_suffix(&llama_only, K::LlamaCpp, false).is_none());
    }

    /// Engine stub: routing never spawns, so every method is inert.
    struct FakeEngine(Manifest);
    #[async_trait::async_trait]
    impl Engine for FakeEngine {
        fn kind(&self) -> blazar_core::engine_kind::EngineKind {
            blazar_core::engine_kind::EngineKind::LlamaCpp
        }
        fn capabilities(&self) -> &Manifest {
            &self.0
        }
        fn build_argv(
            &self,
            _model: &ModelRow,
            _profile: &Profile,
            _endpoint: &Endpoint,
        ) -> Vec<String> {
            vec![]
        }
        async fn spawn(
            &self,
            _argv: &[String],
            endpoint: &Endpoint,
            _spawn_env: &[(String, String)],
        ) -> Result<ChildHandle> {
            // Real sleeper child: the drain/reshape tests run the full
            // evict -> respawn path, and every other routing test never
            // reaches spawn.
            Ok(ChildHandle::new(endpoint.clone(), dummy_process()))
        }
        async fn health_check(&self, _endpoint: &Endpoint, _timeout: Duration) -> Result<()> {
            Ok(())
        }
    }

    /// Growth follows a receipt only when it was raced on this hardware
    /// and for no more streams than the demand attests.
    #[test]
    fn unit__measured_shape__follows_only_a_receipt_raced_here() {
        let sup = routing_sup(1);
        let store = Store::open(&sup.dirs).unwrap();
        let manifest = serde_json::json!({
            "devices": [{"name": "NVIDIA GeForce RTX 4070", "total_mib": 8_188}]
        })
        .to_string();
        let here = blazar_core::store::EvidenceAxes::hw_fingerprint_from_manifest(&manifest)
            .expect("fingerprint off the manifest");
        store
            .upsert_engine(&blazar_core::store::EngineRow {
                tag: "b1".into(),
                asset: "a".into(),
                sha256: String::new(),
                installed_at: 1,
                active: true,
                manifest,
                kind: blazar_core::engine_kind::EngineKind::default(),
            })
            .unwrap();
        let receipt =
            |fingerprint: &str, clients: i64, slots: i64| blazar_core::store::ShapeReceiptRow {
                model: "m".into(),
                engine_tag: "b1".into(),
                hw_fingerprint: fingerprint.into(),
                clients,
                slots,
                agg_tok_per_s: 100.0,
                per_stream_tok_per_s: 50.0,
                ctx: 16_384,
                measured_at: 1,
            };
        store.put_shape_receipt(&receipt(&here, 2, 2)).unwrap();
        store.put_shape_receipt(&receipt(&here, 4, 4)).unwrap();
        store
            .put_shape_receipt(&receipt("gpu=Other|vram_mib=24576|cpu=x86_64", 2, 16))
            .unwrap();
        assert_eq!(sup.measured_shape("m", "b1", 2), Some(2));
        assert_eq!(
            sup.measured_shape("m", "b1", 5),
            Some(4),
            "the widest raced stream count the demand covers"
        );
        assert_eq!(
            sup.measured_shape("m", "b1", 1),
            None,
            "single-stream demand matches no race"
        );
        assert_eq!(
            sup.measured_shape("m", "b2", 4),
            None,
            "another engine lane holds no receipts"
        );
        assert_eq!(sup.measured_shape("other", "b1", 4), None);
        drop(store);
    }

    fn routing_sup(replicas: u32) -> Supervisor {
        // Full llamacpp-style flag surface: the drain/reshape respawn
        // runs the real profile builder, which validates every emitted
        // argv flag against the manifest. Other routing tests never
        // reach spawn, so the richer surface is inert for them.
        let flags: std::collections::BTreeSet<String> = [
            "-m",
            "--host",
            "--port",
            "--alias",
            "--jinja",
            "--metrics",
            "--flash-attn",
            "--ctx-size",
            "--threads",
            "--gpu-layers",
            "--cache-reuse",
            "--cache-type-k",
            "--cache-type-v",
            "--cpu-moe",
            "--sleep-idle-seconds",
            "-np",
            "--rpc",
            "--lora",
            "--lora-scaled",
            "--spec-type",
            "--spec-draft-model",
            "--spec-draft-n-max",
            "--cache-ram",
            "-mm",
            "--mmproj",
            "-p",
            "-n",
            "-r",
            "-c",
            "-t",
            "-ctk",
            "-ctv",
        ]
        .iter()
        .map(|f| (*f).into())
        .collect();
        let manifest = Manifest {
            tag: "fake".into(),
            build_number: 1,
            version_raw: "b1".into(),
            devices: vec![],
            flags,
            spec_types: vec![],
            cache_types: Vec::new(),
            server_path: String::new(),
            ..Default::default()
        };
        let mut config = Config::default();
        config.model_overrides.insert(
            "m".into(),
            ModelOverride {
                replicas: Some(replicas),
                ..Default::default()
            },
        );
        // nextest runs every test as its own process, so a fixed /tmp path
        // would be shared by a hundred parallel processes; per-pid dirs keep
        // each test's store isolated, and the wipe clears stale state a
        // crashed earlier run may have left behind.
        let cfg_dir = std::path::PathBuf::from(format!(
            "/tmp/blazar-routing-test-cfg-{}",
            std::process::id()
        ));
        let data_dir = std::path::PathBuf::from(format!(
            "/tmp/blazar-routing-test-data-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&cfg_dir);
        let _ = std::fs::remove_dir_all(&data_dir);
        Supervisor::new(
            BlazarDirs {
                config_dir: cfg_dir,
                data_dir,
            },
            config,
            EventBus::default(),
            Hardware {
                physical_cores: 1,
                total_ram_mib: 1024,
                mem_available_mib: None,
                gpus: vec![],
            },
            Arc::new(FakeEngine(manifest)),
        )
    }

    /// Child-auth mint matrix: the manifest's parsed flag surface decides
    /// the lane. `--api-key-file` (llama-server today) keeps the secret out
    /// of argv entirely; an argv-only engine (sglang 0.5.21) gets NO mint -
    /// /proc cmdline is world-readable, so a pretend key only leaks it;
    /// gaining the file flag on an engine update flips the lane with no
    /// blazar-side change.
    #[allow(non_snake_case)]
    // One cohesive lane scenario: keyfile lane + four gate variants.
    #[allow(clippy::too_many_lines)]
    #[test]
    fn unit__mint_child_auth__keyfile_lane_argv_refused_and_gates() {
        use blazar_core::engine_kind::EngineKind as K;
        let root = tempfile::TempDir::new().unwrap();
        let dirs = BlazarDirs {
            config_dir: root.path().join("cfg"),
            data_dir: root.path().join("data"),
        };
        std::fs::create_dir_all(dirs.run_dir()).unwrap();
        let manifest = |flags: &[&str]| Manifest {
            tag: "fake".into(),
            build_number: 1,
            version_raw: "b1".into(),
            devices: vec![],
            flags: flags.iter().map(|s| (*s).to_string()).collect(),
            spec_types: vec![],
            cache_types: Vec::new(),
            server_path: String::new(),
            ..Default::default()
        };
        let sup = |config: Config| {
            Supervisor::new(
                dirs.clone(),
                config,
                EventBus::default(),
                Hardware {
                    physical_cores: 1,
                    total_ram_mib: 1024,
                    mem_available_mib: None,
                    gpus: vec![],
                },
                Arc::new(FakeEngine(manifest(&[]))),
            )
        };
        let tcp = Endpoint::Tcp {
            host: "127.0.0.1".into(),
            port: 1,
        };
        let auto = sup(Config::default());

        // File lane: keyfile minted 0600, argv carries the path only.
        let file_lane = auto
            .mint_child_auth(
                "m1",
                &tcp,
                &manifest(&["--api-key", "--api-key-file"]),
                K::LlamaCpp,
            )
            .unwrap()
            .unwrap();
        let keyfile = dirs.run_dir().join("m1.apikey");
        assert_eq!(
            file_lane.argv,
            vec!["--api-key-file".to_string(), keyfile.display().to_string()]
        );
        assert_eq!(file_lane.keyfile.as_deref(), Some(keyfile.as_path()));
        assert!(
            file_lane.secret.starts_with("plm_") && file_lane.secret.len() == 52,
            "plm_ + 24 bytes hex"
        );
        #[cfg(unix)] // PermissionsExt mode bits are unix-only
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&keyfile).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600, "keyfile must be owner-only");
        }

        // Argv-only engine (sglang today): /proc cmdline is world-readable,
        // so the argv lane is refused outright - no mint, no leak, no
        // keyfile written.
        assert!(
            auto.mint_child_auth("m2", &tcp, &manifest(&["--api-key"]), K::LlamaCpp)
                .unwrap()
                .is_none()
        );
        assert!(
            !dirs.run_dir().join("m2.apikey").exists(),
            "refused lane must not mint a keyfile"
        );

        // Engine update gaining --api-key-file flips the lane on its own.
        let flipped = auto
            .mint_child_auth("m3", &tcp, &manifest(&["--api-key-file"]), K::LlamaCpp)
            .unwrap()
            .unwrap();
        assert!(
            flipped.keyfile.is_some(),
            "file flag alone upgrades the lane"
        );

        // No auth flag surface: warn-skip, child stays open.
        assert!(
            auto.mint_child_auth("m4", &tcp, &manifest(&[]), K::LlamaCpp)
                .unwrap()
                .is_none()
        );

        // Unix socket: filesystem permissions already gate it (auto-off).
        let uds = Endpoint::Unix {
            socket: "/unused/blazar.sock".into(),
        };
        assert!(
            auto.mint_child_auth("m5", &uds, &manifest(&["--api-key"]), K::LlamaCpp)
                .unwrap()
                .is_none()
        );

        // Explicit opt-out beats any manifest surface.
        let off = blazar_core::Config {
            child_auth: Some(false),
            ..Config::default()
        };
        assert!(
            sup(off)
                .mint_child_auth(
                    "m6",
                    &tcp,
                    &manifest(&["--api-key", "--api-key-file"]),
                    K::LlamaCpp
                )
                .unwrap()
                .is_none()
        );
    }

    #[cfg(unix)]
    fn uds_sup(dirs: &BlazarDirs, config: Config) -> Supervisor {
        let manifest = Manifest {
            tag: "fake".into(),
            build_number: 1,
            version_raw: "b1".into(),
            devices: vec![],
            flags: std::collections::BTreeSet::new(),
            spec_types: vec![],
            cache_types: Vec::new(),
            server_path: String::new(),
            ..Default::default()
        };
        Supervisor::new(
            dirs.clone(),
            config,
            EventBus::default(),
            Hardware {
                physical_cores: 1,
                total_ram_mib: 1024,
                mem_available_mib: None,
                gpus: vec![],
            },
            Arc::new(FakeEngine(manifest)),
        )
    }

    #[cfg(unix)]
    #[allow(non_snake_case)]
    #[test]
    fn unit__pick_endpoint__unix_transport_shape_and_determinism() {
        // The sockaddr_un.sun_path budget is 100 bytes and the teaching
        // error fires by design - but macOS runners get a deep default
        // TMPDIR (/var/folders/...), which made this test unwrap the
        // budget error instead of the shape assertions. Anchor the run
        // dir under a shallow root so every unix host exercises the
        // shape, not the platform's temp-dir depth.
        let root = tempfile::Builder::new()
            .prefix("bz-uds-")
            .tempdir_in("/tmp")
            .expect("shallow temp root for the sockaddr budget");
        let dirs = BlazarDirs {
            config_dir: root.path().join("cfg"),
            data_dir: root.path().join("data"),
        };
        let config = Config {
            child_transport: "unix".into(),
            ..Config::default()
        };
        let sup = uds_sup(&dirs, config);

        // Sanitized, .sock-suffixed, deterministic (a respawn rebinds the
        // same path - the boot sweep relies on this).
        let key = "llava@vision";
        let first = sup.pick_endpoint(key).unwrap();
        let second = sup.pick_endpoint(key).unwrap();
        let Endpoint::Unix { socket } = &first else {
            panic!("unix transport must carry a socket endpoint, got {first:?}");
        };
        assert_eq!(first, second, "per-name socket path is deterministic");
        let file = socket.rsplit('/').next().unwrap_or(socket);
        assert!(
            file.starts_with("llava")
                && std::path::Path::new(file)
                    .extension()
                    .is_some_and(|e| e == std::ffi::OsStr::new("sock")),
            "sanitized stem in {socket}"
        );
        assert!(socket.starts_with(dirs.run_dir().display().to_string().as_str()));
        assert!(socket.len() <= crate::uds::MAX_SOCKET_PATH_BYTES);

        // A distinct name never collides.
        assert_ne!(
            sup.pick_endpoint("llava@vision#1").unwrap(),
            first,
            "replica keys get their own socket"
        );
    }

    #[cfg(unix)]
    #[allow(non_snake_case)]
    #[test]
    fn unit__pick_endpoint__unix_over_budget_path_fails_with_teaching_error() {
        let root = tempfile::TempDir::new().unwrap();
        let dirs = BlazarDirs {
            config_dir: root.path().join("cfg"),
            data_dir: root.path().join("x".repeat(120)),
        };
        let config = Config {
            child_transport: "unix".into(),
            ..Config::default()
        };
        let sup = uds_sup(&dirs, config);
        let err = sup.pick_endpoint("m").unwrap_err().to_string();
        assert!(
            err.contains("sun_path") && err.contains("child socket for m"),
            "teaching error, got: {err}"
        );
    }

    #[cfg(unix)]
    #[allow(non_snake_case)]
    #[tokio::test]
    async fn unit__evict__unix_endpoint_unlinks_socket_file() {
        let root = tempfile::TempDir::new().unwrap();
        let dirs = BlazarDirs {
            config_dir: root.path().join("cfg"),
            data_dir: root.path().join("data"),
        };
        std::fs::create_dir_all(dirs.run_dir()).unwrap();
        let sup = uds_sup(&dirs, Config::default());

        // A REAL bound socket: proves teardown unlinks an actual
        // filesystem node, not just a fabricated path string.
        let socket_path = dirs.run_dir().join("unixx.sock");
        let listener = tokio::net::UnixListener::bind(&socket_path).unwrap();
        assert!(socket_path.exists());

        let (inst, _pid) = fake_instance_at(
            "unixx",
            InstanceState::Ready,
            0,
            Endpoint::Unix {
                socket: socket_path.display().to_string(),
            },
        );
        sup.instances.insert("unixx".to_string(), inst);
        sup.evict("unixx").await.unwrap();

        assert!(
            !socket_path.exists(),
            "evict must unlink the child's socket alongside pidfile/apikey"
        );
        drop(listener);
    }

    #[cfg(unix)]
    /// J2 harness: real temp dirs + store rows + a script posing as
    /// llama-server under engines/{tag}/llama-{tag}/.
    fn j2_sup(exit_code: i32) -> (Supervisor, tempfile::TempDir, EventBus) {
        use std::os::unix::fs::PermissionsExt;
        let bus = EventBus::default();
        let root = tempfile::TempDir::new().unwrap();
        let dirs = BlazarDirs {
            config_dir: root.path().join("cfg"),
            data_dir: root.path().join("data"),
        };
        std::fs::create_dir_all(&dirs.config_dir).unwrap();
        std::fs::create_dir_all(dirs.engines_dir().join("b_bad/llama-b_bad")).unwrap();
        std::fs::create_dir_all(dirs.engines_dir().join("b_good/llama-b_good")).unwrap();
        for tag in ["b_bad", "b_good"] {
            let bin = dirs
                .engines_dir()
                .join(tag)
                .join(format!("llama-{tag}"))
                .join("llama-server");
            std::fs::write(&bin, format!("#!/bin/sh\nexit {exit_code}\n")).unwrap();
            std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let store = Store::open(&dirs).unwrap();
        let now = 1_000_000;
        store
            .upsert_engine(&blazar_core::store::EngineRow {
                tag: "b_bad".into(),
                asset: "a".into(),
                sha256: String::new(),
                installed_at: now + 1,
                active: true,
                manifest: String::new(),
                kind: blazar_core::engine_kind::EngineKind::default(),
            })
            .unwrap();
        store
            .upsert_engine(&blazar_core::store::EngineRow {
                tag: "b_good".into(),
                asset: "a".into(),
                sha256: String::new(),
                installed_at: now,
                active: false,
                manifest: String::new(),
                kind: blazar_core::engine_kind::EngineKind::default(),
            })
            .unwrap();
        let sup = Supervisor::new(
            dirs,
            Config::default(),
            bus.clone(),
            Hardware {
                physical_cores: 1,
                total_ram_mib: 1024,
                mem_available_mib: None,
                gpus: vec![],
            },
            Arc::new(FakeEngine(Manifest {
                tag: "fake".into(),
                build_number: 1,
                version_raw: "b1".into(),
                devices: vec![],
                flags: std::collections::BTreeSet::new(),
                spec_types: vec![],
                cache_types: Vec::new(),
                server_path: String::new(),
                ..Default::default()
            })),
        );
        (sup, root, bus)
    }

    // V3 escalation parity for the pidfile sweep: a marker-file stray
    // that ignores SIGTERM must die to the KILL arm, not survive the
    // sweep that found it (the exact m0500 orphan survival mode).
    #[cfg(target_os = "linux")]
    #[test]
    fn unit__sweep_orphans__term_ignoring_stray_is_killed() {
        let (sup, _root) = gpu_sup();
        let mut stubborn = std::process::Command::new("bash")
            .arg("-c")
            .arg("trap '' TERM; sleep 300")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("stubborn decoy");
        let pidfile = sup.dirs.run_dir().join("m.pid");
        std::fs::create_dir_all(sup.dirs.run_dir()).unwrap();
        std::fs::write(&pidfile, format!("{}\n", stubborn.id())).unwrap();

        let swept = sup.sweep_orphans();
        assert_eq!(swept, vec![format!("m.pid={}", stubborn.id())]);
        assert!(!pidfile.exists(), "marker consumed");
        // Reap before the liveness assert: a KILLed child of THIS test
        // process is a zombie until waited on; kill(pid,0) reports
        // zombies alive (real orphans reparent to init, which reaps).
        let mut exited = None;
        for _ in 0..50 {
            if let Some(status) = stubborn.try_wait().unwrap() {
                exited = Some(status);
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        assert!(
            exited.is_some(),
            "TERM-ignoring stray must be KILLed within the grace window"
        );
    }

    #[test]
    fn unit__map_devices__keeps_live_rewrites_reenumerated_drops_invisible() {
        fn dev(name: &str, desc: &str, mib: u64) -> crate::engine::manifest::DeviceDesc {
            crate::engine::manifest::DeviceDesc {
                name: name.into(),
                description: desc.into(),
                total_mib: mib,
                free_mib: mib,
            }
        }
        let argv = |d: &str| {
            vec![
                "-m".to_string(),
                "x".to_string(),
                "--device".to_string(),
                d.to_string(),
                "-t".to_string(),
                "4".to_string(),
            ]
        };
        let frozen = vec![dev("Vulkan1", "NVIDIA GeForce RTX 4070 Laptop GPU", 8188)];
        // (a) name still enumerated: kept verbatim, no warnings.
        let live = vec![
            dev("Vulkan0", "Intel(R) Graphics (RPL-S)", 10256),
            dev("Vulkan1", "NVIDIA GeForce RTX 4070 Laptop GPU", 8188),
        ];
        let (out, w) = Supervisor::map_devices(&argv("Vulkan1"), &frozen, &live);
        assert!(out.contains(&"Vulkan1".to_string()));
        assert_eq!(w.len(), 0);
        // (b) same hardware re-enumerated under a new name: rewritten.
        let live2 = vec![dev("Vulkan0", "NVIDIA GeForce RTX 4070 Laptop GPU", 8188)];
        let (out, w) = Supervisor::map_devices(&argv("Vulkan1"), &frozen, &live2);
        assert!(out.contains(&"Vulkan0".to_string()));
        assert!(!out.contains(&"Vulkan1".to_string()));
        assert_eq!(w.len(), 1);
        // (c) no live counterpart: pair dropped with an explanatory warn.
        let (out, w) = Supervisor::map_devices(&argv("Vulkan1"), &frozen, &[]);
        assert!(!out.iter().any(|a| a == "--device"));
        assert_eq!(w.len(), 1);
        assert!(w[0].contains("not visible"));
    }

    #[cfg(unix)]
    #[test]
    fn unit__j2__broken_binary_probe_rolls_back_immediately() {
        let (sup, _root, bus) = j2_sup(1); // --version exits 1: broken
        let mut events = bus.subscribe();
        sup.note_engine_failure("model-a");
        let active = Store::open(&sup.dirs)
            .unwrap()
            .active_engine()
            .unwrap()
            .unwrap();
        assert_eq!(active.tag, "b_good");
        assert!(matches!(
            events.try_recv().unwrap(),
            BlazarEvent::EngineRolledBack { from, .. } if from == "b_bad"
        ));
    }

    #[cfg(unix)]
    #[test]
    fn unit__j2__healthy_binary_single_model_failure_no_rollback() {
        let (sup, _root, _bus) = j2_sup(0); // healthy probe
        sup.note_engine_failure("model-a");
        let active = Store::open(&sup.dirs)
            .unwrap()
            .active_engine()
            .unwrap()
            .unwrap();
        assert_eq!(active.tag, "b_bad"); // untouched: model-level failure
    }

    #[cfg(unix)]
    #[test]
    fn unit__j2__healthy_binary_two_distinct_models_rolls_back() {
        let (sup, _root, _bus) = j2_sup(0);
        sup.note_engine_failure("model-a");
        sup.note_engine_failure("model-b");
        let active = Store::open(&sup.dirs)
            .unwrap()
            .active_engine()
            .unwrap()
            .unwrap();
        assert_eq!(active.tag, "b_good"); // LC4: healthy probe or not, two distinct-model spawn failures dethrone the engine
    }

    #[test]
    fn unit__vision_is_intrinsic__tower_dir_without_mmproj_rides_plain_routing() {
        // Same evidence the sglang spawn gate reads: a safetensors dir with
        // a vision tower carries intrinsic vision, so the mmproj lazy-attach
        // machinery must stand aside and route the model as-is.
        let root = tempfile::TempDir::new().unwrap();
        let dirs = BlazarDirs {
            config_dir: root.path().join("cfg"),
            data_dir: root.path().join("data"),
        };
        std::fs::create_dir_all(&dirs.config_dir).unwrap();
        let store = Store::open(&dirs).unwrap();
        let tower_dir = root.path().join("vlm");
        std::fs::create_dir_all(&tower_dir).unwrap();
        std::fs::write(
            tower_dir.join("config.json"),
            r#"{"architectures": ["Qwen2VLForConditionalGeneration"],
                "vision_config": {"depth": 27}}"#,
        )
        .unwrap();
        let row = |name: &str, path: &str, mmproj: Option<String>| blazar_core::store::ModelRow {
            name: name.into(),
            repo: "r".into(),
            quant: "Q4_K_M".into(),
            path: path.into(),
            bytes: 1,
            sha256: None,
            mmproj_path: mmproj,
            components: Vec::new(),
            shards: 1,
            arch: None,
            params: None,
            ctx_train: None,
            pulled_at: 0,
            last_used_at: 0,

            license: None,
        };
        store
            .upsert_model(&row("tower-model", tower_dir.to_str().unwrap(), None))
            .unwrap();
        store
            .upsert_model(&row(
                "tower-with-mmproj",
                tower_dir.to_str().unwrap(),
                Some("proj.gguf".into()),
            ))
            .unwrap();
        store
            .upsert_model(&row("gguf-model", "/tmp/nonexistent.gguf", None))
            .unwrap();
        // Tower dir, no mmproj: intrinsic.
        assert!(Supervisor::vision_is_intrinsic(&dirs, "tower-model"));
        // mmproj present: the projector machinery owns vision instead.
        assert!(!Supervisor::vision_is_intrinsic(&dirs, "tower-with-mmproj"));
        // Plain GGUF lane without mmproj: not intrinsic.
        assert!(!Supervisor::vision_is_intrinsic(&dirs, "gguf-model"));
        // Unknown model: false, so the mmproj path delivers its own teaching.
        assert!(!Supervisor::vision_is_intrinsic(&dirs, "no-such-model"));
    }

    fn autotune_sup(autotune: Option<&str>) -> (Supervisor, tempfile::TempDir, EventBus) {
        let bus = EventBus::default();
        let root = tempfile::TempDir::new().unwrap();
        let dirs = BlazarDirs {
            config_dir: root.path().join("cfg"),
            data_dir: root.path().join("data"),
        };
        std::fs::create_dir_all(&dirs.config_dir).unwrap();
        let store = Store::open(&dirs).unwrap();
        store
            .upsert_engine(&blazar_core::store::EngineRow {
                tag: "b1".into(),
                asset: "a".into(),
                sha256: String::new(),
                installed_at: 1_000_000,
                active: true,
                manifest: String::new(),
                kind: blazar_core::engine_kind::EngineKind::default(),
            })
            .unwrap();
        // A fresh model: no bench, no profile, no receipts - the adviser
        // must recommend the full evidence ladder.
        store
            .upsert_model(&blazar_core::store::ModelRow {
                name: "fresh-model".into(),
                repo: "r".into(),
                quant: "Q4_K_M".into(),
                path: "/tmp/nonexistent.gguf".into(),
                bytes: 1,
                sha256: None,
                mmproj_path: None,
                components: Vec::new(),
                shards: 1,
                arch: None,
                params: None,
                ctx_train: None,
                pulled_at: 0,
                last_used_at: 0,

                license: None,
            })
            .unwrap();
        let cfg = Config {
            autotune: autotune.map(str::to_string),
            ..Config::default()
        };
        let sup = Supervisor::new(
            dirs,
            cfg,
            bus.clone(),
            Hardware {
                physical_cores: 1,
                total_ram_mib: 1024,
                mem_available_mib: None,
                gpus: vec![],
            },
            Arc::new(FakeEngine(Manifest {
                tag: "fake".into(),
                ..Default::default()
            })),
        );
        (sup, root, bus)
    }

    #[test]
    fn unit__autotune_advise__scan_publishes_event_then_gates_on_interval() {
        let (sup, _root, bus) = autotune_sup(Some("advise"));
        let mut events = bus.subscribe();
        sup.autotune_advise_tick();
        match events.try_recv().unwrap() {
            BlazarEvent::AutotuneAdvice {
                model,
                warnings,
                recommendations,
                next,
            } => {
                assert_eq!(model, "fresh-model");
                assert!(warnings >= 1, "fresh model must carry warn findings");
                assert!(recommendations >= 1);
                assert!(next.is_some_and(|cmd| cmd.contains("bench")));
            }
            other => panic!("expected AutotuneAdvice, got {other:?}"),
        }
        // Interval gate: an immediate second scan is a no-op.
        sup.autotune_advise_tick();
        assert!(events.try_recv().is_err());
    }

    #[test]
    fn unit__autotune_advise__default_posture_never_scans() {
        let (sup, _root, bus) = autotune_sup(None);
        let mut events = bus.subscribe();
        sup.autotune_advise_tick();
        assert!(events.try_recv().is_err());
    }

    /// GPU supervisor with one 8188 MiB card - the 2026-09-11 crash box
    /// shape (`NVRM NO_MEMORY` storm from a weights-only admission).
    fn gpu_sup() -> (Supervisor, tempfile::TempDir) {
        gpu_sup_with(
            vec![GpuInfo {
                name: "g".into(),
                description: "S".into(),
                total_mib: 8_188,
                free_mib: 8_188,
            }],
            Config::default(),
        )
    }

    /// `gpu_sup` with a caller-supplied census and config - the rpc
    /// fleet pool tests need multi-card boxes and `rpc_servers` set.
    fn gpu_sup_with(gpus: Vec<GpuInfo>, config: Config) -> (Supervisor, tempfile::TempDir) {
        let bus = EventBus::default();
        let root = tempfile::TempDir::new().unwrap();
        let dirs = BlazarDirs {
            config_dir: root.path().join("cfg"),
            data_dir: root.path().join("data"),
        };
        std::fs::create_dir_all(&dirs.config_dir).unwrap();
        let sup = Supervisor::new(
            dirs,
            config,
            bus,
            Hardware {
                physical_cores: 1,
                total_ram_mib: 16_000,
                mem_available_mib: None,
                gpus,
            },
            Arc::new(FakeEngine(Manifest {
                tag: "fake".into(),
                build_number: 1,
                version_raw: "b1".into(),
                devices: vec![],
                flags: std::collections::BTreeSet::new(),
                spec_types: vec![],
                cache_types: Vec::new(),
                server_path: String::new(),
                ..Default::default()
            })),
        );
        (sup, root)
    }

    /// GPU-resident fabricated instance carrying a settle-measured
    /// footprint - mirrors `fake_instance` but with real weights and a
    /// measured card delta.
    fn gpu_instance(key: &str, weights_bytes: i64, settled_mib: u64) -> (Arc<Instance>, u32) {
        let proc = dummy_process();
        let pid = proc.id().expect("fabricated child pid");
        let endpoint = Endpoint::Tcp {
            host: "127.0.0.1".into(),
            port: 0,
        };
        let inst = Instance {
            name: key.to_string(),
            engine_tag: "test-engine".to_string(),
            kind: blazar_core::engine_kind::EngineKind::LlamaCpp,
            endpoint: endpoint.clone(),
            state: std::sync::RwLock::new(InstanceState::Ready),
            last_used: std::sync::RwLock::new(Instant::now()),
            in_flight: AtomicI64::new(0),
            keep_until: std::sync::RwLock::new(None),
            bank_dirty: AtomicBool::new(false),
            bank_save_streak: AtomicU32::new(0),
            bank_save_surrendered: AtomicBool::new(false),
            started_at: Instant::now(),
            argv: vec![],
            projector: false,
            model: ModelRow {
                name: key.to_string(),
                repo: String::new(),
                quant: String::new(),
                path: String::new(),
                bytes: weights_bytes,
                sha256: None,
                mmproj_path: None,
                components: vec![],
                shards: 1,
                arch: None,
                params: None,
                ctx_train: None,
                pulled_at: 0,
                last_used_at: 0,

                license: None,
            },
            profile_ctx: 8,
            capacity: blazar_core::profile::CapacityStatus::Compiled,
            gpu: "full".into(),
            device: None,
            device_id: None,
            kv_est_bytes: None,
            warnings: Vec::new(),
            spec_mode: "off".into(),
            draft: None,
            settled_mib: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(settled_mib)),
            host_rss_mib: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
            auth: None,
            child: tokio::sync::Mutex::new(ChildHandle::new(endpoint, proc)),
            pid,
        };
        (Arc::new(inst), pid)
    }

    #[tokio::test]
    async fn unit__ps_row__carries_instance_device() {
        let (sup, _root) = gpu_sup();
        let (mut inst, pid) = gpu_instance("dev-model", 1000, 0);
        // Auto-pick records the card; ps() must surface it so `full@card`
        // renders in the CLI GPU column.
        if let Some(i) = Arc::get_mut(&mut inst) {
            i.device = Some("RTX 4070".into());
        }
        sup.instances.insert("dev-model".to_string(), inst);
        let rows = sup.ps();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].gpu, "full");
        assert_eq!(rows[0].device.as_deref(), Some("RTX 4070"));
        // The serving engine tag rides every row - the `engine rm`
        // live-children guard keys off it.
        assert_eq!(rows[0].engine, "test-engine");
        kill_all(&[pid]);
    }

    #[test]
    fn unit__settle_budget__derived_from_shutdown_grace_and_bounded() {
        // A hung child is never awaited for the whole shutdown grace: a
        // quarter of it, inside the band that covers a measured exit.
        assert_eq!(
            settle_budget(Duration::from_secs(10)),
            Duration::from_secs(2)
        );
        assert_eq!(
            settle_budget(Duration::from_secs(4)),
            Duration::from_secs(1)
        );
        assert_eq!(
            settle_budget(Duration::from_millis(200)),
            Duration::from_millis(250)
        );
    }

    #[tokio::test]
    async fn unit__lane_triage__guard_releases_the_mark_and_every_joiner() {
        let (sup, _root) = gpu_sup();
        let triage = Arc::new(LaneTriage::new());
        sup.triage.insert("m".to_string(), triage.clone());
        let mut joiners = Vec::new();
        for _ in 0..8 {
            let joined = triage.clone();
            joiners.push(tokio::spawn(async move { joined.join().await }));
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
        // Nobody moves while the lane is under triage.
        assert!(joiners.iter().all(|joiner| !joiner.is_finished()));
        let guard = TriageGuard {
            sup: &sup,
            key: "m",
            triage,
        };
        drop(guard);
        for joiner in joiners {
            tokio::time::timeout(Duration::from_secs(2), joiner)
                .await
                .expect("joiner released")
                .unwrap();
        }
        assert!(sup.triage.get("m").is_none(), "mark released");
    }

    #[tokio::test]
    async fn unit__ensure_key__waits_while_the_lane_is_under_triage() {
        let (sup, _root) = gpu_sup();
        let (inst, pid) = gpu_instance("m", 1000, 0);
        let endpoint = inst.endpoint.clone();
        sup.instances.insert("m".to_string(), inst);
        let triage = Arc::new(LaneTriage::new());
        sup.triage.insert("m".to_string(), triage.clone());
        let wait = sup.ensure_key("m");
        tokio::pin!(wait);
        assert!(
            tokio::time::timeout(Duration::from_millis(100), &mut wait)
                .await
                .is_err(),
            "the fast path must not hand out a lane under triage"
        );
        let guard = TriageGuard {
            sup: &sup,
            key: "m",
            triage,
        };
        drop(guard);
        let live = tokio::time::timeout(Duration::from_secs(2), wait)
            .await
            .expect("ensure released by the triage end")
            .unwrap();
        assert_eq!(live.endpoint, endpoint);
        assert_eq!(sup.ps()[0].pid, pid, "the settled lane is the one served");
        assert!(sup.triage.get("m").is_none());
        kill_all(&[pid]);
    }

    #[tokio::test]
    async fn unit__revive_lane__listener_alive_keeps_the_lane() {
        let (sup, _root) = gpu_sup();
        let (mut inst, pid) = gpu_instance("m", 1000, 0);
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .expect("bind a live listener");
        let live_endpoint = Endpoint::Tcp {
            host: "127.0.0.1".into(),
            port: listener.local_addr().expect("listener address").port(),
        };
        if let Some(owned) = Arc::get_mut(&mut inst) {
            owned.endpoint = live_endpoint.clone();
        }
        sup.instances.insert("m".to_string(), inst);
        let began = Instant::now();
        let live = sup.revive_lane("m", &live_endpoint).await.unwrap();
        // A transient transport failure keeps the child: its other
        // streams are unaffected. The exit floor is paid first - a child
        // that is still dying must not pass for healthy.
        assert!(began.elapsed() < Duration::from_secs(2));
        assert_eq!(live.endpoint, live_endpoint);
        assert_eq!(sup.ps().len(), 1);
        assert_eq!(sup.ps()[0].pid, pid);
        assert!(sup.triage.get("m").is_none());
        assert!(!sup.unclean_dead.contains_key("m"));
        kill_all(&[pid]);
    }

    #[tokio::test]
    async fn unit__revive_lane__replaced_lane_is_left_alone() {
        let (sup, _root) = gpu_sup();
        let (inst, pid) = gpu_instance("m", 1000, 0);
        let live_endpoint = inst.endpoint.clone();
        sup.instances.insert("m".to_string(), inst);
        // The caller talked to an endpoint the map no longer holds: a
        // fresh replica already took the lane, nothing to settle.
        let stale = Endpoint::Tcp {
            host: "127.0.0.1".into(),
            port: 1,
        };
        let live = sup.revive_lane("m", &stale).await.unwrap();
        assert_eq!(live.endpoint, live_endpoint);
        assert_eq!(sup.ps()[0].pid, pid);
        assert!(sup.triage.get("m").is_none());
        kill_all(&[pid]);
    }

    #[tokio::test]
    async fn unit__revive_lane__exited_child_is_reaped_before_the_respawn() {
        let (sup, _root) = gpu_sup();
        let (inst, pid) = gpu_instance("m", 1000, 0);
        let failed = inst.endpoint.clone();
        sup.instances.insert("m".to_string(), inst);
        kill_all(&[pid]);
        // The crash lands while the map still reads Ready: no reap and
        // no sleep ahead of the call - the triage must find the exit.
        let outcome = sup.revive_lane("m", &failed).await;
        assert!(sup.ps().is_empty(), "dead child dropped from the map");
        assert!(
            sup.unclean_dead.contains_key("m"),
            "counted as an unclean death"
        );
        assert!(sup.triage.get("m").is_none(), "triage mark released");
        // The model store is empty in this harness, so the respawn has
        // nothing to spawn; the lane state above is the contract.
        assert!(outcome.is_err());
    }

    #[tokio::test]
    async fn unit__revive_lane__child_without_listener_is_evicted() {
        let (mut sup, _root) = gpu_sup();
        let (inst, pid) = gpu_instance("m", 1000, 0);
        let failed = inst.endpoint.clone();
        sup.instances.insert("m".to_string(), inst);
        // Port 0 never accepts: the child is alive but not serving. The
        // settle budget floors at 250 ms; a short grace keeps the
        // terminate quick.
        sup.shutdown_grace = Duration::from_millis(200);
        let began = Instant::now();
        let outcome = sup.revive_lane("m", &failed).await;
        assert!(began.elapsed() < Duration::from_secs(5));
        assert!(sup.ps().is_empty(), "unresponsive child evicted");
        assert!(sup.unclean_dead.contains_key("m"));
        assert!(sup.triage.get("m").is_none());
        assert!(outcome.is_err());
        kill_all(&[pid]);
    }

    #[test]
    fn unit__circuit_remaining__set_by_the_newest_restart_that_must_age_out() {
        let (sup, _root) = gpu_sup();
        assert_eq!(sup.circuit_remaining("m"), None, "no restarts: closed");

        let now = Instant::now();
        let ago = |secs: u64| {
            now.checked_sub(Duration::from_secs(secs))
                .expect("a minute ago is representable")
        };
        // max_restarts is 3: three young restarts keep the circuit closed.
        sup.restarts
            .insert("m".to_string(), vec![ago(50), ago(20), ago(5)]);
        assert_eq!(sup.circuit_remaining("m"), None);

        // Five restarts open it. The two oldest have to leave the 60 s
        // window; it closes when the younger of the two (40 s old) ages
        // out, i.e. 20 s from now.
        sup.restarts.insert(
            "m".to_string(),
            vec![ago(50), ago(40), ago(20), ago(10), ago(1)],
        );
        let remaining = sup.circuit_remaining("m").expect("circuit is open");
        assert!(
            remaining > Duration::from_secs(19) && remaining < Duration::from_secs(21),
            "remaining {remaining:?}"
        );
    }

    /// F3 observability: the ps row must carry the child's OWN slot shape
    /// (argv `-np`), not the adopted ceiling - observers watching a
    /// reshape (bench lane, `blazar ps`) need the shape the child is
    /// actually serving with. The 20260928-gguf-full reshape verdict was
    /// void precisely because no shape was observable anywhere.
    /// `slots_configured` is the complementary truth: the ceiling the
    /// admission gate enforces (adopted shape wins), so mid-reshape the
    /// row reads child 2 / configured 8, and slot-less engines
    /// (mistral.rs argv has no `-np`) still surface a ceiling.
    #[tokio::test]
    async fn unit__ps_row__carries_child_slot_shape() {
        let sup = routing_sup(1);
        let (mut inst, ph) = fake_instance("m", InstanceState::Ready, 2);
        Arc::get_mut(&mut inst).expect("sole owner").argv =
            vec!["llama-server".into(), "-np".into(), "2".into()];
        sup.instances.insert("m".into(), inst);
        // Adoption raises the ceiling, but the child still runs -np 2
        // until the reshape respawns it - the row must say 2.
        sup.adopted_slots.insert("m".to_string(), 8);
        let rows = sup.ps();
        assert_eq!(rows[0].slots, Some(2));
        assert_eq!(
            rows[0].slots_configured,
            Some(8),
            "configured = adopted ceiling the gate enforces"
        );
        kill_all(&[ph]);

        // Slot-less lane (mistral.rs shape: no -np in argv): child truth
        // stays None, but the gate still caps at slot_cap's fallback
        // (no adoption, config.slots 0/auto -> 4).
        let (inst2, ph2) = fake_instance("m2", InstanceState::Ready, 0);
        sup.instances.insert("m2".into(), inst2);
        let slotless = sup
            .ps()
            .into_iter()
            .find(|r| r.name == "m2")
            .expect("m2 row");
        assert_eq!(slotless.slots, None);
        assert_eq!(slotless.slots_configured, Some(4));
        kill_all(&[ph2]);
    }

    /// F4 deterministic isolation lifecycle: the claim is granted only
    /// on a quiescent model (zero canonical load, no holder), blocks a
    /// second claim while held, and is re-grantable after release. The
    /// `deterministic_isolate` resolution must honor per-model override
    /// over the global knob.
    #[tokio::test]
    async fn unit__exclusive_isolation__claim_requires_quiescence_and_serializes() {
        let sup = routing_sup(1);
        let mut config = blazar_core::config::Config {
            deterministic_isolate: true,
            ..blazar_core::config::Config::default()
        };
        config.model_overrides.insert(
            "pinned-off".into(),
            blazar_core::config::ModelOverride {
                deterministic_isolate: Some(false),
                ..Default::default()
            },
        );
        let sup = {
            let mut s = sup;
            s.config = ConfigHandle::new(config);
            s
        };
        assert!(sup.deterministic_isolate("m"));
        assert!(
            !sup.deterministic_isolate("pinned-off"),
            "per-model override wins over the global knob"
        );

        // Load on the model blocks the claim (canonical request_load,
        // prenatal included): in_flight 1 via a live instance.
        let (inst, ph) = fake_instance("m", InstanceState::Ready, 1);
        sup.instances.insert("m".into(), inst);
        assert!(!sup.try_acquire_exclusive("m"));
        assert!(!sup.exclusive_active("m"));
        // Drain to quiescence: the claim succeeds, holds, and blocks.
        let i = sup.instances.get("m").expect("inserted");
        i.in_flight.fetch_sub(1, Ordering::SeqCst);
        assert!(sup.try_acquire_exclusive("m"));
        assert!(sup.exclusive_active("m"));
        assert!(
            !sup.try_acquire_exclusive("m#2"),
            "replica-keyed claim canonicalizes to the same holder"
        );
        sup.release_exclusive("m");
        assert!(!sup.exclusive_active("m"));
        assert!(
            sup.try_acquire_exclusive("m#2"),
            "re-grantable after release"
        );
        sup.release_exclusive("m");
        kill_all(&[ph]);
    }

    /// Wave L `warm_on_pull`: knob resolution (per-model override wins
    /// over the global) and the battery-gate policy core over
    /// (online, status) pairs.
    #[test]
    fn unit__warm_on_pull__knob_resolution_and_battery_policy() {
        let mut sup = routing_sup(1);
        assert!(!sup.warm_on_pull_enabled("m"), "off by default");
        let mut config = Config {
            warm_on_pull: true,
            ..Config::default()
        };
        config.model_overrides.insert(
            "off-model".into(),
            ModelOverride {
                warm_on_pull: Some(false),
                ..Default::default()
            },
        );
        sup.config = ConfigHandle::new(config);
        assert!(sup.warm_on_pull_enabled("m"), "global on");
        assert!(
            sup.warm_on_pull_enabled("other"),
            "unset model inherits global"
        );
        assert!(!sup.warm_on_pull_enabled("off-model"), "override wins");
        assert!(
            !sup.warm_on_pull_enabled("off-model#2"),
            "replica keys canonicalize to the override"
        );

        let ac = Some("1".to_string());
        let off = Some("0".to_string());
        let discharging = Some("Discharging".to_string());
        let full = Some("Full".to_string());

        assert_eq!(
            Supervisor::ac_power_from_pairs(&[(off.clone(), discharging.clone())]),
            Some(false),
            "discharging battery with adapter offline = battery"
        );
        assert_eq!(
            Supervisor::ac_power_from_pairs(&[(ac.clone(), None)]),
            Some(true),
            "adapter online = AC"
        );
        assert_eq!(
            Supervisor::ac_power_from_pairs(&[(off, full)]),
            Some(true),
            "full battery counts as plugged"
        );
        assert_eq!(
            Supervisor::ac_power_from_pairs(&[(ac.clone(), Some("Charging".to_string()))]),
            Some(true),
            "charging battery is plugged"
        );
        assert_eq!(
            Supervisor::ac_power_from_pairs(&[(ac, discharging)]),
            Some(true),
            "adapter wins over a discharging battery"
        );
        assert_eq!(
            Supervisor::ac_power_from_pairs(&[(Some("0".to_string()), None)]),
            None,
            "adapter offline with no battery evidence = unknown, fail-open"
        );
        assert_eq!(Supervisor::ac_power_from_pairs(&[]), None);
    }

    /// Wave L `warm_on_pull`: a pull event for an already-live model must
    /// not attempt a second spawn (idempotence), and a spawn that fails
    /// must stay warn-not-fail - no panic, no half-instance.
    #[tokio::test]
    async fn unit__warm_on_pull__idempotent_and_warn_not_fail() {
        let mut sup = routing_sup(1);
        let config = Config {
            warm_on_pull: true,
            ..Config::default()
        };
        sup.config = ConfigHandle::new(config);
        let (inst, ph) = fake_instance("m", InstanceState::Ready, 0);
        sup.instances.insert("m".to_string(), inst);

        sup.warm_on_pull_if_enabled("m").await;
        assert_eq!(sup.instances.iter().count(), 1, "no duplicate instance");
        assert!(sup.loading.is_empty(), "no loading entry for a live model");

        sup.instances.remove("m");
        // routing_sup's fake manifest registers spawns fine, so drive
        // the failure arm with a model the (fresh /tmp) store has never
        // seen: spawn must refuse, warn, and leave nothing behind.
        sup.warm_on_pull_if_enabled("no-such-model").await;
        assert_eq!(
            sup.instances.iter().count(),
            0,
            "unknown-model spawn refuses and leaves nothing behind"
        );
        kill_all(&[ph]);
    }

    /// Audit MM5 regression: media-job polls bracket via
    /// `begin_request`/`end_request` - the bracket must bump `in_flight`
    /// (holds the child against idle eviction) and refresh `last_used`
    /// on BOTH ends, and end must clamp at zero (a request outliving a
    /// respawn must never read the shared counter negative).
    #[tokio::test]
    async fn unit__request_accounting__bracket_touches_activity_and_clamps() {
        let (sup, _root) = gpu_sup();
        let (inst, _pid) = gpu_instance("m", 1000, 0);
        sup.instances.insert("m".to_string(), inst);
        let i = sup.instances.get("m").expect("inserted");
        let stale = Instant::now()
            .checked_sub(std::time::Duration::from_secs(600))
            .expect("600s fits any monotonic clock");
        *i.last_used.write().expect("idle lock") = stale;

        sup.begin_request("m");
        assert_eq!(i.in_flight.load(Ordering::SeqCst), 1, "begin bumps");
        assert!(
            *i.last_used.read().expect("idle lock") > stale,
            "begin refreshes last_used (reaper must not idle-evict mid-job)"
        );

        sup.end_request("m");
        assert_eq!(i.in_flight.load(Ordering::SeqCst), 0, "end decrements");
        assert!(
            *i.last_used.read().expect("idle lock") > stale,
            "end refreshes last_used too"
        );

        // Over-end (request began on a previous generation of the name):
        // the CAS loop must leave the counter at zero, not negative.
        sup.end_request("m");
        assert_eq!(i.in_flight.load(Ordering::SeqCst), 0, "end clamps at zero");

        // Unknown names: prenatal bracket, balanced and self-cleaning
        // (the instance never appears; the entries above expire with
        // their matching ends).
        sup.begin_request("ghost");
        sup.end_request("ghost");
    }

    /// Cold-spawn admission window (2026-09-29): requests the gate
    /// admits BEFORE the instance exists must still count - the gate's
    /// busy read is `request_load`, so a lost begin here let the next
    /// arrivals over-admit onto the busy child. The registration fold
    /// then moves the prenatal total onto the live counter exactly
    /// once, and post-fold ends decrement the instance.
    #[tokio::test]
    async fn unit__request_load__prenatal_counts_survive_cold_spawn_window() {
        let (sup, _root) = gpu_sup();
        // Gate admits two requests while the spawn is still running:
        // no instance yet, both land prenatally (replica spelling
        // canonicalizes to the base model).
        sup.begin_request("m");
        sup.begin_request("m#1");
        assert_eq!(sup.request_load("m"), 2, "prenatal load is gate-visible");
        assert_eq!(
            sup.request_load("m#1"),
            2,
            "replica spelling reads the same load"
        );

        // Registration: the fold moves the prenatal total onto the live
        // instance; request_load is unchanged (no double count, no loss).
        let (inst, pid) = gpu_instance("m", 1000, 0);
        sup.instances.insert("m".to_string(), inst);
        sup.fold_prenatal_load("m");
        assert!(
            sup.prenatal_load.get("m").is_none(),
            "fold consumed the entry"
        );
        assert_eq!(sup.request_load("m"), 2, "fold is lossless");
        assert_eq!(
            sup.instances
                .get("m")
                .map_or(0, |i| i.in_flight.load(Ordering::SeqCst)),
            2,
            "ps()/drain readers see the folded counter"
        );

        // A prenatally-begun request ends AFTER the fold: prenatal is
        // empty, so the end lands on the instance counter.
        sup.end_request("m");
        assert_eq!(
            sup.request_load("m"),
            1,
            "post-fold end decrements instance"
        );

        // A request ending while the spawn is STILL running (client
        // aborted mid-spawn): pure prenatal decrement, instance clean.
        sup.begin_request("cold");
        sup.end_request("cold");
        assert_eq!(
            sup.request_load("cold"),
            0,
            "aborted spawn request uncounted"
        );
        kill_all(&[pid]);
    }

    #[tokio::test]
    async fn unit__warm_peg_sglang__unix_endpoint_noop_fast() {
        // sglang is TCP-only; a unix endpoint must return instantly
        // without touching the network - the fail-fast guard before any
        // HTTP machinery spins up.
        let started = std::time::Instant::now();
        warm_peg_child(
            "m",
            &[],
            &Endpoint::Unix {
                socket: "/tmp/blazar-test.sock".into(),
            },
            None,
            4,
        )
        .await;
        // Wall-clock bound, generous on purpose: this only proves no
        // HTTP machinery spins up (a real dial far exceeds it). Tight
        // bounds flake under a saturated parallel test run.
        assert!(
            started.elapsed() < std::time::Duration::from_secs(2),
            "unix guard returns without HTTP"
        );
    }

    /// sglang variant aliasing: the `model+adapter` request must ride
    /// the BASE child on the sglang lane (validated stem, stale
    /// adapter-less residents evicted), and stay on the dedicated
    /// variant child everywhere else.
    #[tokio::test]
    async fn unit__sglang_variant_rides_base__validates_stems_and_respawns_stale() {
        use blazar_core::engine_kind::EngineKind;
        let (sup, root) = gpu_sup();
        // Model: a safetensors DIRECTORY (the format fact that routes
        // auto-mode serving to sglang when that lane is installed).
        let model_dir = root.path().join("m.d");
        std::fs::create_dir_all(&model_dir).unwrap();
        // Adapter present on disk (resolve_lora_lane checks existence).
        let adapter = root.path().join("adapters").join("anonymizer");
        std::fs::create_dir_all(&adapter).unwrap();
        let store = Store::open(&sup.dirs).unwrap();
        store
            .upsert_model(&blazar_core::ModelRow {
                name: "m".into(),
                repo: "m".into(),
                quant: "BF16".into(),
                path: model_dir.to_string_lossy().into_owned(),
                bytes: 1,
                sha256: None,
                mmproj_path: None,
                components: vec![],
                shards: 1,
                arch: None,
                params: None,
                ctx_train: None,
                pulled_at: 0,
                last_used_at: 0,

                license: None,
            })
            .unwrap();
        // No engines installed: routing stays global/indeterminate -
        // the legacy dedicated variant child must be kept.
        assert!(
            !sup.sglang_variant_rides_base("m", "anonymizer")
                .await
                .unwrap(),
            "empty roster keeps the variant child"
        );
        // Install the sglang lane (valid manifest, kind override).
        store
            .upsert_engine(&blazar_core::EngineRow {
                kind: blazar_core::engine_kind::EngineKind::Sglang,
                manifest: serde_json::to_string(&crate::engine::manifest::Manifest {
                    tag: "sglang-t".into(),
                    ..Default::default()
                })
                .unwrap(),
                ..lane_row("sglang-t", &[], 1000)
            })
            .unwrap();
        // Missing adapter stem: the variant-child teaching fires
        // IDENTICALLY (attach remedy names the `+stem` request form).
        let err = sup
            .sglang_variant_rides_base("m", "absent")
            .await
            .unwrap_err();
        match &err {
            SupervisionError::ModelNotFound(msg) => assert!(
                msg.contains("blazar lora add") && msg.contains("m+absent"),
                "teaching lost the remedy: {msg}"
            ),
            other => panic!("expected ModelNotFound teaching, got {other:?}"),
        }
        // Attached + on disk: alias fires.
        store
            .add_lora("m", &adapter.to_string_lossy(), 1.0, None)
            .unwrap();
        assert!(
            sup.sglang_variant_rides_base("m", "anonymizer")
                .await
                .unwrap(),
            "sglang lane + valid stem aliases to the base child"
        );
        // A resident base child WITHOUT --enable-lora cannot serve
        // variants: the alias evicts it so the ensure that follows
        // respawns with every row adapter attached.
        let (mut stale, stale_pid) = fake_instance("m", InstanceState::Ready, 0);
        Arc::get_mut(&mut stale).unwrap().kind = EngineKind::Sglang;
        Arc::get_mut(&mut stale).unwrap().argv =
            vec!["python".into(), "-m".into(), "sglang.launch_server".into()];
        sup.instances.insert("m".to_string(), stale);
        assert!(
            sup.sglang_variant_rides_base("m", "anonymizer")
                .await
                .unwrap(),
            "stale resident still aliases (after eviction)"
        );
        assert!(
            !sup.instances.contains_key("m"),
            "adapter-less resident must be evicted for the respawn"
        );
        // An adapter-CAPABLE resident stays: it already serves every
        // attached adapter through per-request selection.
        let (mut capable, capable_pid) = fake_instance("m", InstanceState::Ready, 0);
        {
            let inst = Arc::get_mut(&mut capable).unwrap();
            inst.kind = EngineKind::Sglang;
            inst.argv = vec![
                "python".into(),
                "--enable-lora".into(),
                "--lora-paths".into(),
                format!("anonymizer={}", adapter.to_string_lossy()),
            ];
        }
        sup.instances.insert("m".to_string(), capable);
        assert!(
            sup.sglang_variant_rides_base("m", "anonymizer")
                .await
                .unwrap()
        );
        assert!(sup.instances.contains_key("m"), "capable resident stays");
        kill_all(&[stale_pid, capable_pid]);
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)] // one resident shape per arm, mirrors the sglang pin
    async fn unit__llamacpp_variant_rides_base__validates_stems_and_evicts_drifted() {
        use blazar_core::engine_kind::EngineKind;
        let (sup, root) = gpu_sup();
        // Model: a GGUF file (the format fact that routes auto-mode
        // serving to llamacpp when that lane is installed).
        let model_gguf = root.path().join("m.gguf");
        std::fs::write(&model_gguf, b"gguf").unwrap();
        // Adapter present on disk as a file (llamacpp --lora cargo).
        let adapter = root.path().join("adapters").join("anonymizer.gguf");
        std::fs::create_dir_all(adapter.parent().unwrap()).unwrap();
        std::fs::write(&adapter, b"gguf").unwrap();
        let store = Store::open(&sup.dirs).unwrap();
        store
            .upsert_model(&blazar_core::ModelRow {
                name: "m".into(),
                repo: "m".into(),
                quant: "Q4_K_M".into(),
                path: model_gguf.to_string_lossy().into_owned(),
                bytes: 1,
                sha256: None,
                mmproj_path: None,
                components: vec![],
                shards: 1,
                arch: None,
                params: None,
                ctx_train: None,
                pulled_at: 0,
                last_used_at: 0,

                license: None,
            })
            .unwrap();
        // No engines installed: routing stays global/indeterminate -
        // the legacy dedicated variant child must be kept.
        assert!(
            !sup.llamacpp_variant_rides_base("m", "anonymizer")
                .await
                .unwrap(),
            "empty roster keeps the variant child"
        );
        // Install the llamacpp lane (valid manifest, kind override).
        store
            .upsert_engine(&blazar_core::EngineRow {
                kind: EngineKind::LlamaCpp,
                manifest: serde_json::to_string(&crate::engine::manifest::Manifest {
                    tag: "llamacpp-t".into(),
                    ..Default::default()
                })
                .unwrap(),
                ..lane_row("llamacpp-t", &[], 1000)
            })
            .unwrap();
        // Missing adapter stem: the variant-child teaching fires
        // IDENTICALLY (attach remedy names the `+stem` request form).
        let err = sup
            .llamacpp_variant_rides_base("m", "absent")
            .await
            .unwrap_err();
        match &err {
            SupervisionError::ModelNotFound(msg) => assert!(
                msg.contains("blazar lora add") && msg.contains("m+absent"),
                "teaching lost the remedy: {msg}"
            ),
            other => panic!("expected ModelNotFound teaching, got {other:?}"),
        }
        // Attached + on disk: alias fires.
        store
            .add_lora("m", &adapter.to_string_lossy(), 1.0, None)
            .unwrap();
        assert!(
            sup.llamacpp_variant_rides_base("m", "anonymizer")
                .await
                .unwrap(),
            "llamacpp lane + valid stem aliases to the base child"
        );
        // A resident base child spawned WITHOUT --lora cannot serve
        // variants (the per-request field only addresses loaded
        // adapters): evict so the ensure that follows respawns with
        // every row adapter in argv.
        let (mut dense, dense_pid) = fake_instance("m", InstanceState::Ready, 0);
        {
            let inst = Arc::get_mut(&mut dense).unwrap();
            inst.kind = EngineKind::LlamaCpp;
            inst.argv = vec!["llama-server".into(), "-m".into(), "m.gguf".into()];
        }
        sup.instances.insert("m".to_string(), dense);
        assert!(
            sup.llamacpp_variant_rides_base("m", "anonymizer")
                .await
                .unwrap(),
            "dense resident still aliases (after eviction)"
        );
        assert!(
            !sup.instances.contains_key("m"),
            "adapter-less resident must be evicted for the respawn"
        );
        // An adapter-LOADED resident stays: it serves every attached
        // adapter through the per-request `lora` field.
        let (mut loaded, loaded_pid) = fake_instance("m", InstanceState::Ready, 0);
        {
            let inst = Arc::get_mut(&mut loaded).unwrap();
            inst.kind = EngineKind::LlamaCpp;
            inst.argv = vec![
                "llama-server".into(),
                "-m".into(),
                "m.gguf".into(),
                "--lora".into(),
                adapter.to_string_lossy().into_owned(),
            ];
        }
        sup.instances.insert("m".to_string(), loaded);
        assert!(
            sup.llamacpp_variant_rides_base("m", "anonymizer")
                .await
                .unwrap()
        );
        assert!(sup.instances.contains_key("m"), "loaded resident stays");
        // A DRIFTED resident (adapter set != current store rows) is
        // evicted for consolidation onto the current spawn set.
        let (mut drifted, drifted_pid) = fake_instance("m", InstanceState::Ready, 0);
        {
            let inst = Arc::get_mut(&mut drifted).unwrap();
            inst.kind = EngineKind::LlamaCpp;
            inst.argv = vec![
                "llama-server".into(),
                "-m".into(),
                "m.gguf".into(),
                "--lora-scaled".into(),
                format!("{}:0.5", root.path().join("stale.gguf").to_string_lossy()),
            ];
        }
        sup.instances.insert("m".to_string(), drifted);
        assert!(
            sup.llamacpp_variant_rides_base("m", "anonymizer")
                .await
                .unwrap(),
            "drifted resident still aliases (after eviction)"
        );
        assert!(
            !sup.instances.contains_key("m"),
            "drifted adapter set must be evicted for the respawn"
        );
        kill_all(&[dense_pid, loaded_pid, drifted_pid]);
    }

    #[test]
    fn unit__warm_peg_surface__argv_markers_pick_the_served_endpoint() {
        // Generative spawn (llama.cpp -m, no embedding markers): chat.
        let chat = vec!["-m".to_string(), "m.gguf".to_string()];
        assert_eq!(
            super::warm_peg_surface(&chat),
            super::WarmPegSurface::Chat,
            "no embedding markers -> chat surface"
        );
        // Native embedder / parity arm: embeddings first, systemone
        // held as the classifier fallback.
        let embed = vec![
            "--embeddings".to_string(),
            "--pooling".to_string(),
            "cls".to_string(),
        ];
        assert_eq!(
            super::warm_peg_surface(&embed),
            super::WarmPegSurface::EmbeddingsThenSystemone,
            "--embeddings -> embeddings ladder"
        );
        // Reranker carries both markers; --reranking owns the surface.
        let rerank = vec!["--embeddings".to_string(), "--reranking".to_string()];
        assert_eq!(
            super::warm_peg_surface(&rerank),
            super::WarmPegSurface::Rerank,
            "--reranking wins over --embeddings"
        );
    }

    #[test]
    fn unit__warm_peg_served_model__echoes_sglang_and_mlx_ids_ignores_llamacpp() {
        // sglang: --served-model-name is the child-served id.
        let sglang = vec![
            "--model-path".to_string(),
            "/models/q.d".to_string(),
            "--served-model-name".to_string(),
            "q-flat".to_string(),
        ];
        assert_eq!(
            super::warm_peg_served_model(&sglang).as_deref(),
            Some("q-flat")
        );
        // mlx: --model (the full dir path) is the served id.
        let mlx = vec![
            "--model".to_string(),
            "/models/q.d".to_string(),
            "--port".to_string(),
            "46523".to_string(),
        ];
        assert_eq!(
            super::warm_peg_served_model(&mlx).as_deref(),
            Some("/models/q.d")
        );
        // llama.cpp: -m is not a served-name flag - flat name applies.
        let llamacpp = vec!["-m".to_string(), "m.gguf".to_string()];
        assert_eq!(super::warm_peg_served_model(&llamacpp), None);
    }

    #[test]
    fn unit__sglang_engaged_draft__mirrors_compile_precedence() {
        use blazar_core::config::SglangTuning;
        let dflash = SglangTuning {
            spec_algorithm: Some("dflash".into()),
            spec_draft_path: Some("/models/qwen3-4b-dflash-b16.d".into()),
            ..SglangTuning::default()
        };
        // Knob lane owns the spawn: draft charged, spec engaged.
        assert_eq!(
            super::sglang_engaged_draft(&dflash, Some("/models/catalog-pair.d"), true, true),
            (Some("/models/qwen3-4b-dflash-b16.d"), true)
        );
        // Missing engine flags: compile degrades dense, so does admission.
        assert_eq!(
            super::sglang_engaged_draft(&dflash, None, false, true),
            (None, false)
        );
        // ngram drafts from the context: engaged, nothing to charge.
        let ngram = SglangTuning {
            spec_algorithm: Some("ngram".into()),
            ..SglangTuning::default()
        };
        assert_eq!(
            super::sglang_engaged_draft(&ngram, None, true, false),
            (None, true)
        );
        // No knob: the catalog pair rides in when the engine can serve it.
        assert_eq!(
            super::sglang_engaged_draft(
                &SglangTuning::default(),
                Some("/models/qwen3-8b-draft.d"),
                true,
                true
            ),
            (Some("/models/qwen3-8b-draft.d"), true)
        );
        // GGUF draft: compile refuses dense (teaching warn), admission
        // charges nothing.
        assert_eq!(
            super::sglang_engaged_draft(
                &SglangTuning::default(),
                Some("/models/draft.gguf"),
                true,
                true
            ),
            (None, false)
        );
        // Knob dflash without a path: config validation rejects at load;
        // the defensive net degrades dense.
        let orphan = SglangTuning {
            spec_algorithm: Some("dflash".into()),
            ..SglangTuning::default()
        };
        assert_eq!(
            super::sglang_engaged_draft(&orphan, None, true, true),
            (None, false)
        );
    }

    #[tokio::test]
    #[allow(non_snake_case)]
    async fn unit__blocked_action__captive_never_selects_a_victim() {
        // Captive contract: under the same pressure that would evict
        // the resident for a generation spawn, the captive verdict is a
        // flat refusal - the semantic-cache embed model must never
        // decide which generation models stay resident.
        let (sup, _root) = gpu_sup();
        let (big, pid) = gpu_instance("big", 5_800 * 1024 * 1024, 7_302);
        sup.instances.insert("big".to_string(), big);
        let floor = blazar_core::profile::admission_floor_bytes(500 * 1024 * 1024, 0);
        assert!(
            sup.admission_blocked("other", floor, false, 0),
            "precondition: the small model does not fit alongside big"
        );
        assert_eq!(
            sup.blocked_action("other", false),
            BlockedAction::Evict("big".to_string()),
            "generation spawn under pressure evicts the coldest resident"
        );
        assert_eq!(
            sup.blocked_action("other", true),
            BlockedAction::Refuse,
            "captive spawn must refuse instead of naming a victim"
        );
        // The refusal left the resident untouched.
        assert!(sup.instances.contains_key("big"));
        sup.evict("big").await.unwrap();
        let _ = pid;
    }

    #[tokio::test]
    #[allow(non_snake_case)]
    async fn unit__victim_key__pd_family_never_victims() {
        // The PD pair is one serving unit: a blocked spawn must never
        // carve a live pair for VRAM. Live receipt 2026-11-14: each
        // role spawn evicted its own sibling in a ~26-30s ping-pong
        // loop on an 8 GiB card, so pair roles are un-evictable here
        // (ensure_pd owns the whole-topology teardown instead).
        let (sup, _root) = gpu_sup();
        let (dec, pid) = gpu_instance("m#pd-dec", 5_800 * 1024 * 1024, 7_302);
        sup.instances.insert("m#pd-dec".to_string(), dec);
        // Only a pair role is resident: nothing is evictable for any
        // incoming spawn, including the sibling role of the same pair.
        assert_eq!(sup.victim_key("other"), None);
        assert_eq!(sup.victim_key("m#pd-pre"), None);
        // A regular resident next to the pair stays a fair victim.
        let (idle, pid2) = gpu_instance("other", 500 * 1024 * 1024, 300);
        sup.instances.insert("other".to_string(), idle);
        assert_eq!(sup.victim_key("m#pd-pre"), Some("other".to_string()));
        sup.evict("other").await.unwrap();
        sup.evict("m#pd-dec").await.unwrap();
        let _ = (pid, pid2);
    }

    #[tokio::test]
    #[allow(non_snake_case)]
    async fn unit__pd_pair_admission_charge__solo_vs_pair() {
        // The first role of a pair is charged for BOTH roles so the
        // pair admits or refuses as a unit; once the sibling is
        // resident its bytes already sit in resident_bytes and the
        // charge returns to solo (fitting pairs admit exactly as
        // before the pair-aware teaching).
        let (sup, _root) = gpu_sup();
        let floor = 4_000u64 * 1024 * 1024;
        // Non-PD spawns are untouched by the pair logic.
        assert_eq!(
            sup.pd_pair_admission_charge("m", "m", floor),
            (floor, false)
        );
        // Router children ride the pair but never carry weights.
        assert!(super::is_pd_family_key("m#pd-router"));
        // No sibling resident yet: doubled charge, pair flag on - in
        // both role directions.
        assert_eq!(
            sup.pd_pair_admission_charge("m#pd-dec", "m", floor),
            (floor * 2, true)
        );
        assert_eq!(
            sup.pd_pair_admission_charge("m#pd-pre", "m", floor),
            (floor * 2, true)
        );
        // Sibling already resident: solo charge from here on.
        let (pre, pid) = gpu_instance("m#pd-pre", 5_800 * 1024 * 1024, 6_000);
        sup.instances.insert("m#pd-pre".to_string(), pre);
        assert_eq!(
            sup.pd_pair_admission_charge("m#pd-dec", "m", floor),
            (floor, false)
        );
        sup.evict("m#pd-pre").await.unwrap();
        let _ = pid;
    }

    #[test]
    #[allow(non_snake_case)]
    fn unit__admission_probe_required__pair_role_verdict_beats_empty_box() {
        // The recipe the admission loop follows, pinned: an empty box
        // (blocked=false) admits a plain spawn untouched, but a
        // pair-charged first role ALWAYS gets the refuse-fast verdict -
        // the empty-box exemption must not strand half a topology
        // (regression pin for the 2026-11-14 restructure).
        assert!(!Supervisor::admission_probe_required(false, false));
        assert!(Supervisor::admission_probe_required(false, true));
        assert!(Supervisor::admission_probe_required(true, false));
        assert!(Supervisor::admission_probe_required(true, true));
        // And the ingredients compose into the unit refusal on this
        // 8188 MiB box shape: the doubled floor of a ~4.4 GiB-weights
        // pair is physically impossible, the solo floor is not.
        let (sup, _root) = gpu_sup();
        let solo = 4_500u64 * 1024 * 1024;
        let doubled = solo * 2;
        assert!(sup.instances.is_empty(), "empty-box premise");
        assert!(
            !sup.admission_blocked("m", doubled, false, 0),
            "empty-box exemption waves even the doubled floor through"
        );
        assert_eq!(
            sup.impossible_floor("m", solo, false, 0),
            None,
            "solo floor fits an empty card: queueable, never a refusal"
        );
        assert_eq!(
            sup.impossible_floor("m", doubled, false, 0),
            Some(8_188 * 1024 * 1024),
            "doubled pair floor exceeds every card: refuse-fast with the numbers"
        );
    }

    #[test]
    fn unit__fleet_merge_wanted__four_verdicts() {
        // Static list configured: operator intent always wins, even
        // when the model would fit locally.
        assert!(fleet_merge_wanted(true, 0, 1_000, 1_000_000));
        // Fits locally: keep tokens on the local bus.
        assert!(!fleet_merge_wanted(false, 2_000, 1_000, 1_000_000));
        // Does not fit: borrow the LAN (the sharding case).
        assert!(fleet_merge_wanted(false, 2_000, 3_000, 4_000));
        // CPU-only gateway (budget 0): any model merges - the
        // wifi-GPU-borrowing mode.
        assert!(fleet_merge_wanted(false, 0, 1_000, 0));
    }

    #[tokio::test]
    #[allow(non_snake_case)]
    async fn unit__admission_blocked__cold_box_admits_one_model() {
        let (sup, _root) = gpu_sup();
        let floor = blazar_core::profile::admission_floor_bytes(8_000 * 1024 * 1024, 0);
        // Empty GPU box: any single model admits (J3 owns honest refusal).
        assert!(!sup.admission_blocked("big", floor, false, 0));
        // Occupied and over budget: blocked.
        let (big, _pid) = gpu_instance("big", 5_800 * 1024 * 1024, 6_000);
        sup.instances.insert("big".to_string(), big);
        assert!(sup.admission_blocked("other", floor, false, 0));
        // Occupied but within budget: not blocked. The tiny floor
        // carries the fixed KV (512 MiB) + spawn overhead (700 MiB)
        // charge, so "fits" means weights + 1212 MiB under headroom.
        let tiny_floor = blazar_core::profile::admission_floor_bytes(50 * 1024 * 1024, 0);
        assert_eq!(
            tiny_floor,
            (50 + 512 + 700) * 1024 * 1024,
            "floor arithmetic this test relies on"
        );
        assert!(!sup.admission_blocked("other", tiny_floor, false, 0));
    }

    #[tokio::test]
    #[allow(non_snake_case)]
    async fn unit__admission_blocked__rpc_fleet_pool_widens_the_belt() {
        let (sup, _root) = gpu_sup();
        let (big, pid) = gpu_instance("big", 5_800 * 1024 * 1024, 6_000);
        sup.instances.insert("big".to_string(), big);
        let floor = blazar_core::profile::admission_floor_bytes(4_000 * 1024 * 1024, 0);
        assert!(
            sup.admission_blocked("other", floor, false, 0),
            "local-only: resident 6000 MiB + 5212 MiB floor exceeds the 8188 MiB card"
        );
        let fleet = 16_384 * 1024 * 1024;
        assert!(
            !sup.admission_blocked("other", floor, false, fleet),
            "same pressure with a 16 GiB remote worker: the fleet pool admits it"
        );
        let huge = blazar_core::profile::admission_floor_bytes(24_000 * 1024 * 1024, 0);
        assert!(
            sup.admission_blocked("other", huge, false, fleet),
            "floor beyond even the fleet sum stays blocked (honest ceiling)"
        );
        let _ = pid;
    }

    #[test]
    #[allow(non_snake_case)]
    fn unit__impossible_floor__rpc_fleet_extends_the_combined_denominator() {
        let (sup, _root) = gpu_sup();
        let mib = |m: u64| m * 1024 * 1024;
        // 6000 MiB weights -> 7212 MiB floor: fits the 8188 MiB card
        // empty, so never impossible.
        let fits = blazar_core::profile::admission_floor_bytes(6_000 * 1024 * 1024, 0);
        assert_eq!(sup.impossible_floor("other", fits, false, 0), None);
        // 9000 MiB weights -> 10212 MiB floor: beyond the local card.
        let over_local = blazar_core::profile::admission_floor_bytes(9_000 * 1024 * 1024, 0);
        assert_eq!(
            sup.impossible_floor("other", over_local, false, 0),
            Some(mib(8_188)),
            "local-only non-spanning keeps the largest-card verdict"
        );
        let remote = mib(4_096);
        assert_eq!(
            sup.impossible_floor("other", over_local, false, remote),
            None,
            "fleet pool (8188 local + 4096 remote) holds it: queueable, not impossible"
        );
        let giant = blazar_core::profile::admission_floor_bytes(24_000 * 1024 * 1024, 0);
        assert_eq!(
            sup.impossible_floor("other", giant, false, remote),
            Some(mib(8_188) + remote),
            "the refusal cap reports the fleet sum"
        );
        // Spanning regression pin (rpc 0): the combined-candidates math
        // is byte-identical to the pre-extraction refuse arm.
        assert_eq!(
            sup.impossible_floor("other", giant, true, 0),
            Some(mib(8_188))
        );
    }

    #[test]
    #[allow(non_snake_case)]
    fn unit__auto_split_plan__rpc_fleet_configured_suppresses_ratio_emission() {
        let gpus = vec![
            GpuInfo {
                name: "a".into(),
                description: "A".into(),
                total_mib: 8_188,
                free_mib: 5_000,
            },
            GpuInfo {
                name: "b".into(),
                description: "B".into(),
                total_mib: 3_996,
                free_mib: 3_000,
            },
        ];
        let (sup, _root) = gpu_sup_with(gpus.clone(), Config::default());
        let hw = Hardware {
            physical_cores: 1,
            total_ram_mib: 16_000,
            mem_available_mib: None,
            gpus,
        };
        // 7000 MiB weights + 500 MiB KV: over the best single free card
        // (5000), within the combined pool (8000) - a local box splits.
        assert_eq!(
            sup.auto_split_plan("m", 7_000, 500, &hw, false),
            Some("1,1".to_string()),
            "no-rpc box keeps the last-resort local split"
        );
        // Same box with the rpc fleet configured: split ratios map
        // POSITIONALLY onto an RPC-FIRST device order upstream, so
        // local-only ratios would land on the wrong devices -
        // suppressed; the engine's own distribution owns placement.
        assert_eq!(
            sup.auto_split_plan("m", 7_000, 500, &hw, true),
            None,
            "rpc fleet configured: no local-only ratio emission"
        );
    }

    #[tokio::test]
    #[allow(non_snake_case)]
    async fn unit__query_rpc_fleet_pool__aggregates_reachable_workers_and_skips_dead() {
        use crate::rpc_fleet::test_support::{FakeBehavior, spawn_fake};
        let live = spawn_fake(7, 0, 0, vec![(6 << 20, 8 << 20)], FakeBehavior::Normal).await;
        // A port that answers nothing: bind, note, drop.
        let dead_port = {
            let l = tokio::net::TcpListener::bind(("127.0.0.1", 0))
                .await
                .unwrap();
            let p = l.local_addr().unwrap().port();
            drop(l);
            p
        };
        let pool =
            query_rpc_fleet_pool(&[live.endpoint.clone(), format!("127.0.0.1:{dead_port}")]).await;
        assert_eq!(pool.reachable_workers, 1);
        assert_eq!(
            pool.budget_bytes,
            8 << 20,
            "device totals feed the denominator"
        );
        assert_eq!(pool.free_bytes, 6 << 20, "device free feeds the J3 warn");
        assert_eq!(
            pool.skipped.len(),
            1,
            "dead endpoint is skipped, not fatal: {pool:?}"
        );
        assert!(
            pool.skipped[0].contains("unreachable"),
            "{}",
            pool.skipped[0]
        );
    }

    /// Two-card fake box whose descriptions differ from the census ids -
    /// the display-label/id split real censuses exhibit. The per-device
    /// ledger and the card-scoped co-residency planner must key on the
    /// id, never on the label.
    #[test]
    fn unit__pick_sd_backend_device__census_token_discrete_and_cpu_skipped() {
        let devs = vec![
            // Huge-free CPU entry: a placement candidate for nobody.
            crate::engine::manifest::DeviceDesc {
                name: "CPU".into(),
                description: "CPU".into(),
                total_mib: 64_000,
                free_mib: 60_000,
            },
            crate::engine::manifest::DeviceDesc {
                name: "Vulkan0".into(),
                description: "Intel(R) Graphics (RPL-S)".into(),
                total_mib: 16_384,
                free_mib: 16_000,
            },
            crate::engine::manifest::DeviceDesc {
                name: "Vulkan1".into(),
                description: "NVIDIA GeForce RTX 4070 Laptop GPU".into(),
                total_mib: 8_188,
                free_mib: 7_790,
            },
        ];
        let (token, display) = pick_sd_backend_device(&devs).unwrap();
        assert_eq!(token, "Vulkan1");
        assert!(display.contains("4070"), "{display}");

        let cpu_only = vec![crate::engine::manifest::DeviceDesc {
            name: "CPU".into(),
            description: "CPU".into(),
            total_mib: 1,
            free_mib: 1,
        }];
        assert!(pick_sd_backend_device(&cpu_only).is_none());
        assert!(pick_sd_backend_device(&[]).is_none());
    }

    /// The rows a `--device` pick may draw from: every accelerator the
    /// engine's census names, with its memory numbers untouched, and no
    /// CPU entry (llama.cpp rejects `--device CPU` outright).
    #[test]
    fn unit__accelerator_rows__cpu_row_is_not_an_accelerator() {
        let devs = vec![
            crate::engine::manifest::DeviceDesc {
                name: "cpu".into(),
                description: "STUB CPU".into(),
                total_mib: 64_000,
                free_mib: 60_000,
            },
            crate::engine::manifest::DeviceDesc {
                name: "CUDA1".into(),
                description: "NVIDIA GeForce RTX 4070 Laptop GPU".into(),
                total_mib: 7_807,
                free_mib: 6_709,
            },
        ];
        let rows = accelerator_rows(&devs);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].name, "CUDA1");
        assert_eq!(rows[0].description, "NVIDIA GeForce RTX 4070 Laptop GPU");
        assert_eq!((rows[0].total_mib, rows[0].free_mib), (7_807, 6_709));
        assert_eq!(accelerator_rows(&[]), [] as [blazar_core::GpuInfo; 0]);
    }

    /// The `OpenVINO` build is the one engine whose device comes from an
    /// environment variable: its census rows are the menu for that
    /// variable, not `--device` targets.
    #[test]
    fn unit__takes_device_from_env__only_an_all_openvino_census() {
        let row = |name: &str, description: &str| crate::engine::manifest::DeviceDesc {
            name: name.into(),
            description: description.into(),
            total_mib: 1,
            free_mib: 1,
        };
        let openvino = vec![
            row(
                "OPENVINO0",
                "GGML_OPENVINO_DEVICE=CPU (selected) - stub cpu",
            ),
            row("OPENVINO1", "GGML_OPENVINO_DEVICE=GPU - stub gpu"),
        ];
        assert!(takes_device_from_env(&openvino));
        assert!(!takes_device_from_env(&[
            row("CUDA0", "NVIDIA GeForce RTX 4070 Laptop GPU"),
            row("CUDA1", "NVIDIA GeForce RTX 4090"),
        ]));
        assert!(!takes_device_from_env(&[
            row("Vulkan0", "stub igpu"),
            row("Vulkan1", "stub dgpu"),
        ]));
        // A mixed census is not that build: its tokens must still be placed.
        assert!(!takes_device_from_env(&[
            row("OPENVINO0", "stub"),
            row("CUDA0", "stub"),
        ]));
        assert!(!takes_device_from_env(&[]));
    }

    fn dual_gpu_sup() -> (Supervisor, tempfile::TempDir) {
        let bus = EventBus::default();
        let root = tempfile::TempDir::new().unwrap();
        let dirs = BlazarDirs {
            config_dir: root.path().join("cfg"),
            data_dir: root.path().join("data"),
        };
        std::fs::create_dir_all(&dirs.config_dir).unwrap();
        let sup = Supervisor::new(
            dirs,
            Config::default(),
            bus,
            Hardware {
                physical_cores: 1,
                total_ram_mib: 32_000,
                mem_available_mib: None,
                gpus: vec![
                    gpu("GPU0", "NVIDIA GeForce RTX 4070", 8_188, 8_188),
                    gpu("GPU1", "NVIDIA GeForce RTX 5070", 8_188, 8_188),
                ],
            },
            Arc::new(FakeEngine(Manifest {
                tag: "fake".into(),
                build_number: 1,
                version_raw: "b1".into(),
                devices: vec![],
                flags: std::collections::BTreeSet::new(),
                spec_types: vec![],
                cache_types: Vec::new(),
                server_path: String::new(),
                ..Default::default()
            })),
        );
        (sup, root)
    }

    /// `gpu_instance` twin that records its census card placement the way
    /// a real spawn does: display label in `device`, backend id in
    /// `device_id`.
    fn placed_gpu_instance(
        key: &str,
        weights_bytes: i64,
        settled_mib: u64,
        card: &str,
        label: &str,
    ) -> (Arc<Instance>, u32) {
        let (mut inst, pid) = gpu_instance(key, weights_bytes, settled_mib);
        if let Some(i) = Arc::get_mut(&mut inst) {
            i.device = Some(label.to_string());
            i.device_id = Some(card.to_string());
        }
        (inst, pid)
    }

    #[tokio::test]
    #[allow(non_snake_case)]
    async fn unit__admission_blocked__per_device_two_cards() {
        let mib = |m: u64| m * 1024 * 1024;
        let (sup, _root) = dual_gpu_sup();
        let (big0, _p0) = placed_gpu_instance(
            "big0",
            mib(100).cast_signed(),
            6_000,
            "GPU0",
            "NVIDIA GeForce RTX 4070",
        );
        sup.instances.insert("big0".to_string(), big0);
        // One card loaded: a 5000 MiB floor still fits the EMPTY card -
        // per-device and the old aggregate pool agree here.
        assert!(!sup.admission_blocked("other", mib(5_000), false, 0));
        let (big1, _p1) = placed_gpu_instance(
            "big1",
            mib(100).cast_signed(),
            6_000,
            "GPU1",
            "NVIDIA GeForce RTX 5070",
        );
        sup.instances.insert("big1".to_string(), big1);
        // Both cards loaded: 6000 + 3000 > 8188 on EACH card -> blocked,
        // even though the summed pool (12_000 resident + 3000 floor <=
        // 16_376) still says room - the exact one-card collision the
        // aggregate admission used to wave through.
        assert!(sup.admission_blocked("other", mib(3_000), false, 0));
    }

    #[tokio::test]
    #[allow(non_snake_case)]
    async fn unit__largest_card_budget__impossible_vs_busy_vs_fail_open() {
        let mib = |m: u64| m * 1024 * 1024;
        let (sup, _root) = dual_gpu_sup();
        // Both cards are 8188 MiB: a 9000 MiB floor cannot fit either one
        // even on an empty box - physically unschedulable, must surface as
        // the largest budget so the refusal can teach the numbers.
        assert_eq!(
            sup.largest_card_budget("other", mib(9_000)),
            Some(mib(8_188))
        );
        // 3000 MiB fits an empty card: any blocking is residents in the
        // way - honestly queueable, never a physical refusal.
        assert_eq!(sup.largest_card_budget("other", mib(3_000)), None);
        // Exactly-budget edge: fits (<=), not impossible.
        assert_eq!(sup.largest_card_budget("other", mib(8_188)), None);
        // Manual pin to a card the census cannot judge: fail open - the
        // spawn-time probe owns that refuse, never a false "too large".
        sup.mut_config(|c| c.devices = vec!["CUDA9".to_string()]);
        assert_eq!(sup.largest_card_budget("other", mib(9_000)), None);
        // Reachability of the refusal arm: with a resident on one card,
        // the 9000 MiB floor is admission-blocked AND physically
        // impossible - the Refuse arm must classify it ModelTooLarge.
        sup.mut_config(|c| c.devices = Vec::new());
        let (big0, _p0) = placed_gpu_instance(
            "big0",
            mib(100).cast_signed(),
            6_000,
            "GPU0",
            "NVIDIA GeForce RTX 4070",
        );
        sup.instances.insert("big0".to_string(), big0);
        assert!(sup.admission_blocked("other", mib(9_000), false, 0));
        assert!(sup.largest_card_budget("other", mib(9_000)).is_some());
    }

    /// Live receipt 2026-11-27: a 5.2 GiB model was refused with "admission
    /// floor 12.7 GiB ... lower the ctx/slots". More than half that floor
    /// was a 5.5 GiB speculative draft the message never named, and ctx and
    /// slots are not part of the floor at all. The refusal must show what
    /// the floor is made of and suggest only levers that move it.
    #[test]
    #[allow(non_snake_case)]
    fn unit__model_too_large_teaching__breakdown_and_levers_name_the_real_culprit() {
        let mib = |m: u64| m * 1024 * 1024;
        let msg = Supervisor::model_too_large_teaching(&RefusedFloor {
            name: "qwen3.5-9b",
            floor: mib(13_053),
            weights: mib(5_366),
            projector: mib(879),
            draft: mib(5_596),
            reserve: 0,
            host_offload: 0,
            projector_lever: Some(ProjectorLever::Policy),
            pair_charged: false,
            spanning_ranks: None,
            rpc_fleet: false,
            budget: mib(8_188),
        });
        assert!(
            msg.starts_with(
                "qwen3.5-9b: admission floor 12.7 GiB exceeds every GPU budget (largest card \
                 8.0 GiB) even with the box empty - waiting for a slot can never change this."
            ),
            "{msg}"
        );
        assert!(
            msg.contains(
                "weights 5.2 GiB + projector 879 MiB + speculative draft 5.5 GiB + KV floor \
                 512 MiB + spawn overhead 700 MiB"
            ),
            "{msg}"
        );
        assert!(msg.contains("spec = \"off\""), "{msg}");
        assert!(msg.contains("mmproj = \"skip\""), "{msg}");
        assert!(
            msg.contains("blazar fit") && msg.contains("larger card"),
            "{msg}"
        );
        assert!(
            !msg.contains("ctx/slots"),
            "ctx and slots are not in the floor: {msg}"
        );
    }

    #[test]
    #[allow(non_snake_case)]
    fn unit__model_too_large_teaching__dense_sharded_and_pair_variants() {
        let mib = |m: u64| m * 1024 * 1024;
        let dense = RefusedFloor {
            name: "big",
            floor: mib(9_000),
            weights: mib(7_800),
            projector: 0,
            draft: 0,
            reserve: 0,
            host_offload: 0,
            projector_lever: None,
            pair_charged: false,
            spanning_ranks: None,
            rpc_fleet: false,
            budget: mib(8_188),
        };
        let msg = Supervisor::model_too_large_teaching(&dense);
        assert!(
            msg.starts_with(
                "big: admission floor 8.8 GiB exceeds every GPU budget (largest card 8.0 GiB)"
            ),
            "{msg}"
        );
        assert!(
            msg.contains("Floor = weights 7.6 GiB + KV floor 512 MiB + spawn overhead 700 MiB."),
            "{msg}"
        );
        for absent in ["projector", "speculative draft", "spec =", "mmproj"] {
            assert!(
                !msg.contains(absent),
                "no {absent} term or lever for a dense refusal: {msg}"
            );
        }

        let sharded = RefusedFloor {
            floor: mib(18_000),
            spanning_ranks: Some(2),
            budget: mib(16_376),
            ..dense
        };
        let msg = Supervisor::model_too_large_teaching(&sharded);
        assert!(
            msg.contains("exceeds every GPU budget combined (16.0 GiB) even sharded across 2 cards (8.8 GiB per rank)"),
            "{msg}"
        );

        let fleet = RefusedFloor {
            rpc_fleet: true,
            budget: mib(24_376),
            ..sharded
        };
        let msg = Supervisor::model_too_large_teaching(&fleet);
        assert!(
            msg.contains(
                "exceeds every GPU budget combined (23.8 GiB incl. the rpc fleet) even sharded \
                 across 2 cards (8.8 GiB per rank)"
            ),
            "{msg}"
        );

        // PD pair: the first role carries both floors, each already
        // reduced by its host offload.
        let role_standing = mib(7_800 + 512 + 700 + 256);
        let pair = RefusedFloor {
            name: "prefill",
            floor: 2 * (role_standing - 2_000_000_000),
            pair_charged: true,
            host_offload: 2_000_000_000,
            reserve: mib(256),
            ..dense
        };
        let msg = Supervisor::model_too_large_teaching(&pair);
        assert!(
            msg.contains("admission floor 14.4 GiB after 2.0 GB host offload (prefill+decode pair - both roles resident) exceeds"),
            "{msg}"
        );
        assert!(msg.contains("x2"), "{msg}");
        assert!(msg.contains("+ 256 MiB spec verify reserve"), "{msg}");
        assert!(
            msg.contains("drop sglang.disagg_pair for a single instance"),
            "{msg}"
        );
    }

    /// The auto-mode hold is a ledger decision, not a guess: the pair floor
    /// is impossible on the same `impossible_floor` verdict the refusal
    /// uses, and the dense floor that remains is judged by the ordinary
    /// admission loop afterwards.
    #[tokio::test]
    #[allow(non_snake_case)]
    async fn unit__auto_draft_hold__pair_impossible_dense_fits_on_the_real_ledger() {
        let mib = |m: u64| m * 1024 * 1024;
        let (sup, _root) = gpu_sup();
        let model = mib(5_366);
        let draft = mib(5_596);
        let pair = blazar_core::profile::spec_pair_floor_bytes(model, 0, draft);
        let dense = blazar_core::profile::spec_pair_floor_bytes(model, 0, 0);
        assert_eq!(
            sup.impossible_floor("qwen3.5-9b", pair, false, 0),
            Some(mib(8_188)),
            "the pair can never fit an 8 GiB card"
        );
        assert_eq!(
            sup.impossible_floor("qwen3.5-9b", dense, false, 0),
            None,
            "dense fits an empty card"
        );
        assert!(!sup.admission_blocked("qwen3.5-9b", dense, false, 0));
        // A roomy card keeps the pair: nothing to hold.
        let gpus = vec![gpu("RTX 5090", "NVIDIA GeForce RTX 5090", 32_000, 32_000)];
        let (roomy, _root) = gpu_sup_with(gpus, Config::default());
        assert_eq!(roomy.impossible_floor("qwen3.5-9b", pair, false, 0), None);
    }

    #[test]
    #[allow(non_snake_case)]
    fn unit__plan_auto_tp__plannable_bottleneck_and_refusals() {
        let mib = |m: u64| m * 1024 * 1024;
        let card = mib(8_188);
        // Over the best card, per-rank within the bottleneck: shard 2.
        assert_eq!(plan_auto_tp(&[card, card], mib(12_000)), Some(2));
        // Fits one card whole: single-rank placement wins.
        assert_eq!(plan_auto_tp(&[card, card], mib(8_000)), None);
        // Per-rank share crosses the bottleneck card: unplannable.
        assert_eq!(plan_auto_tp(&[card, card], mib(17_500)), None);
        // One card is not a shard pool.
        assert_eq!(plan_auto_tp(&[card], mib(9_000)), None);
        // The SMALLEST card decides (NCCL shards evenly): 17 GiB over a
        // 16+4 GiB pair is per-rank 8.5 GiB - over the 4 GiB rank.
        assert_eq!(plan_auto_tp(&[mib(16_000), mib(4_000)], mib(17_000)), None);
        // Three cards, per-rank fits: full-pool ranks.
        assert_eq!(plan_auto_tp(&[card, card, card], mib(20_000)), Some(3));
    }

    #[test]
    #[allow(non_snake_case)]
    fn unit__plan_mistralrs_sum_span__summed_pool_not_bottleneck() {
        let mib = |m: u64| m * 1024 * 1024;
        let card = mib(8_188);
        // Over the best card, within the summed pool: span (uneven layer
        // split is legal - 12 GiB on 16+4 distributes 9+3 or any mix).
        assert_eq!(
            plan_mistralrs_sum_span(&[mib(16_000), mib(4_000)], mib(17_000)),
            Some(2)
        );
        // Same load as sglang's refusal table: TP would need per-rank
        // 8.5 GiB on a 4 GiB rank, layer mapping just distributes.
        assert_eq!(plan_mistralrs_sum_span(&[card, card], mib(12_000)), Some(2));
        // Fits one card whole: no spanning.
        assert_eq!(plan_mistralrs_sum_span(&[card, card], mib(8_000)), None);
        // Over the summed pool: honestly unplannable.
        assert_eq!(plan_mistralrs_sum_span(&[card, card], mib(17_500)), None);
        // One card is not a span pool.
        assert_eq!(plan_mistralrs_sum_span(&[card], mib(9_000)), None);
        // Three cards sum: ranks follow the pool.
        assert_eq!(
            plan_mistralrs_sum_span(&[card, card, card], mib(20_000)),
            Some(3)
        );
    }

    #[test]
    #[allow(non_snake_case)]
    fn unit__spanning_env_from_probe__atomic_pci_pair_or_fail_open() {
        // Two planned ranks, two probed NVIDIA cards: the pair is atomic
        // and the indices follow the probe's PCI order contract.
        let env = spanning_env_from_probe(Some(2), 2);
        assert_eq!(
            env,
            vec![
                ("CUDA_DEVICE_ORDER".to_string(), "PCI_BUS_ID".to_string()),
                ("CUDA_VISIBLE_DEVICES".to_string(), "0,1".to_string()),
            ]
        );
        // Manual tp pinned below the card count pins a prefix.
        assert_eq!(
            spanning_env_from_probe(Some(2), 5),
            vec![
                ("CUDA_DEVICE_ORDER".to_string(), "PCI_BUS_ID".to_string()),
                ("CUDA_VISIBLE_DEVICES".to_string(), "0,1".to_string()),
            ]
        );
        assert_eq!(
            spanning_env_from_probe(Some(3), 3),
            vec![
                ("CUDA_DEVICE_ORDER".to_string(), "PCI_BUS_ID".to_string()),
                ("CUDA_VISIBLE_DEVICES".to_string(), "0,1,2".to_string()),
            ]
        );
        // Probe short of ranks (mixed vendor / off-box probe): fail open.
        assert_eq!(spanning_env_from_probe(Some(2), 1).len(), 0);
        // Non-spanning, single rank, absent plan: never pinned.
        assert_eq!(spanning_env_from_probe(None, 4).len(), 0);
        assert_eq!(spanning_env_from_probe(Some(1), 4).len(), 0);
    }

    #[test]
    #[allow(non_snake_case)]
    fn unit__spanning_env_from_census__vulkan_priority_cuda_fallback_fail_open() {
        let names = |v: &[&str]| v.iter().map(|s| (*s).to_string()).collect::<Vec<String>>();
        // iGPU at Vulkan0 excluded by the census + two discrete Vulkan
        // cards at 1,2: strict-subset pin (the renumber hazard is void
        // because auto-spanning argv is ratio-only).
        let env = spanning_env_from_census(
            Some(2),
            0,
            &names(&["Vulkan1: AMD Radeon", "Vulkan2: Intel Arc"]),
            true,
            true,
        );
        assert_eq!(
            env,
            vec![("GGML_VK_VISIBLE_DEVICES".to_string(), "1,2".to_string())]
        );
        // Identity census: the unfiltered child already sees exactly the
        // plan's cards - no emission.
        assert_eq!(
            spanning_env_from_census(
                Some(2),
                0,
                &names(&["Vulkan0: AMD Radeon", "Vulkan1: Intel Arc"]),
                true,
                true,
            )
            .len(),
            0
        );
        // CUDA census names never parse as Vulkan: the CUDA pair path
        // takes over (probed count decides).
        assert_eq!(
            spanning_env_from_census(
                Some(2),
                2,
                &names(&["CUDA0: NVIDIA A", "CUDA1: NVIDIA B"]),
                true,
                true,
            ),
            vec![
                ("CUDA_DEVICE_ORDER".to_string(), "PCI_BUS_ID".to_string()),
                ("CUDA_VISIBLE_DEVICES".to_string(), "0,1".to_string()),
            ]
        );
        // Malformed Vulkan tokens fail open to the CUDA path, and with
        // no NVIDIA probe either, the env stays empty.
        assert_eq!(
            spanning_env_from_census(
                Some(2),
                0,
                &names(&["Vulkan: odd build", "Vulkan2: Intel Arc"]),
                true,
                true,
            )
            .len(),
            0
        );
        // Census count short of ranks: never guess partial pins.
        assert_eq!(
            spanning_env_from_census(
                Some(3),
                0,
                &names(&["Vulkan1: A", "Vulkan2: B"]),
                true,
                true,
            )
            .len(),
            0
        );
        // Non-llamacpp lane (sglang/mistral.rs children have no Vulkan
        // backend): Vulkan census is ignored, CUDA pair or nothing.
        assert_eq!(
            spanning_env_from_census(
                Some(2),
                0,
                &names(&["Vulkan1: A", "Vulkan2: B"]),
                false,
                true,
            )
            .len(),
            0
        );
        // Argv carries device ids (manual devices / main-gpu pin): the
        // VK renumber would invalidate them - the Vulkan path stays
        // off. The CUDA pair keeps its shipped probe-count contract
        // (remap_device_argv reconciles its --device entries).
        assert_eq!(
            spanning_env_from_census(
                Some(2),
                2,
                &names(&["Vulkan1: A", "Vulkan2: B"]),
                true,
                false,
            ),
            vec![
                ("CUDA_DEVICE_ORDER".to_string(), "PCI_BUS_ID".to_string()),
                ("CUDA_VISIBLE_DEVICES".to_string(), "0,1".to_string()),
            ]
        );
    }

    #[tokio::test]
    #[allow(non_snake_case)]
    async fn unit__admission_blocked__spanning_bypass_judges_the_summed_pool() {
        let mib = |m: u64| m * 1024 * 1024;
        let (sup, _root) = dual_gpu_sup();
        let (big0, _p0) = placed_gpu_instance(
            "big0",
            mib(100).cast_signed(),
            6_000,
            "GPU0",
            "NVIDIA GeForce RTX 4070",
        );
        sup.instances.insert("big0".to_string(), big0);
        // Single-rank: a 9000 MiB floor fits neither card next to the
        // resident - blocked (per-card question, as before).
        assert!(sup.admission_blocked("other", mib(9_000), false, 0));
        // Sharding spawn: per-card fit is the wrong question; the summed
        // pool (6000 resident + 9000 incoming = 15000 <= 16376) holds.
        assert!(!sup.admission_blocked("other", mib(9_000), true, 0));
        // ...but the aggregate belt still catches a floor that crosses
        // the summed pool even with the resident evicted later.
        assert!(sup.admission_blocked("other", mib(12_000), true, 0));
    }

    #[tokio::test]
    #[allow(non_snake_case)]
    async fn unit__reservation_fits_device__reservation_replaces_incoming_not_adds() {
        let mib = |m: u64| m * 1024 * 1024;
        let (sup, _root) = dual_gpu_sup();
        // The live over-eviction scenario: a 0.7 GiB resident coexists
        // with a 6.6 GiB incoming floor on an 8 GiB card (697 + 6630 =
        // 7327 <= 8188) - under the reservation the load already speaks
        // for the incoming spawn, so the placement fits.
        let (small, _ps) = placed_gpu_instance(
            "small",
            mib(100).cast_signed(),
            697,
            "GPU0",
            "NVIDIA GeForce RTX 4070",
        );
        sup.instances.insert("small".to_string(), small);
        let r = sup.reserve_device("GPU0", mib(6_630));
        assert!(sup.reservation_fits_device("GPU0"));
        // One more resident tips it over (697 + 900 + 6630 > 8188): the
        // re-check must evict, not wave through.
        let (extra, _pe) = placed_gpu_instance(
            "extra",
            mib(100).cast_signed(),
            900,
            "GPU0",
            "NVIDIA GeForce RTX 4070",
        );
        sup.instances.insert("extra".to_string(), extra);
        assert!(!sup.reservation_fits_device("GPU0"));
        drop(r);
        // Unknown device budget fails open (spawn-time probe owns the
        // honest refuse).
        assert!(sup.reservation_fits_device("CUDA9"));
    }

    #[tokio::test]
    #[allow(non_snake_case)]
    async fn unit__device_reservation__blocks_concurrent_second_spawn() {
        let mib = |m: u64| m * 1024 * 1024;
        let (sup, _root) = dual_gpu_sup();
        let (a, _pa) = placed_gpu_instance(
            "a",
            mib(100).cast_signed(),
            6_000,
            "GPU0",
            "NVIDIA GeForce RTX 4070",
        );
        sup.instances.insert("a".to_string(), a);
        let (b, _pb) = placed_gpu_instance(
            "b",
            mib(100).cast_signed(),
            5_000,
            "GPU1",
            "NVIDIA GeForce RTX 5070",
        );
        sup.instances.insert("b".to_string(), b);
        // GPU0 6000+3000 over; GPU1 5000+3000 = 8000 <= 8188 -> fits; the
        // only fitting card is GPU1.
        assert!(!sup.admission_blocked("other", mib(3_000), false, 0));
        // A concurrent spawn holds GPU1's remaining headroom for its
        // pick->insert window (the settling child is not yet a counted
        // resident): 5000 + 200 reserved + 3000 floor > 8188 -> the next
        // admission must see the collision the resident sum alone misses.
        let r = sup.reserve_device("GPU1", mib(200));
        assert!(sup.admission_blocked("other", mib(3_000), false, 0));
        // Releasing the reservation reopens the card - Drop is the only
        // release path, so the guard's lifetime IS the spawn window.
        drop(r);
        assert!(!sup.admission_blocked("other", mib(3_000), false, 0));
    }

    #[tokio::test]
    #[allow(non_snake_case)]
    async fn unit__device_reservation__drop_releases_exact_bytes() {
        let mib = |m: u64| m * 1024 * 1024;
        let (sup, _root) = dual_gpu_sup();
        let baseline = sup.device_load_bytes("GPU0");
        let r = sup.reserve_device("GPU0", mib(1_234));
        assert_eq!(sup.device_load_bytes("GPU0"), baseline + mib(1_234));
        drop(r);
        assert_eq!(sup.device_load_bytes("GPU0"), baseline);
        // Stacked reservations accumulate; releasing the inner one leaves
        // the outer charged (no over-release, no under-release).
        let outer = sup.reserve_device("GPU0", mib(100));
        {
            let inner = sup.reserve_device("GPU0", mib(50));
            assert_eq!(sup.device_load_bytes("GPU0"), baseline + mib(150));
            drop(inner);
            assert_eq!(sup.device_load_bytes("GPU0"), baseline + mib(100));
        }
        drop(outer);
        assert_eq!(sup.device_load_bytes("GPU0"), baseline);
    }

    // ---- unified host-RAM ledger (mirrors the device suite above) ----

    #[tokio::test]
    #[allow(non_snake_case)]
    async fn unit__host_reservation__drop_releases_exact_bytes() {
        let mib = |m: u64| m * 1024 * 1024;
        let (sup, _root) = dual_gpu_sup();
        let baseline = sup.host_reserved_bytes();
        let r = sup.reserve_host(mib(1_234));
        assert_eq!(sup.host_reserved_bytes(), baseline + mib(1_234));
        drop(r);
        assert_eq!(sup.host_reserved_bytes(), baseline);
        // Stacked in-flight spawns accumulate; releasing the inner one
        // leaves the outer charged (no over-release, no under-release)
        // - the guard->insert window may nest across concurrent lanes.
        let outer = sup.reserve_host(mib(100));
        {
            let inner = sup.reserve_host(mib(50));
            assert_eq!(sup.host_reserved_bytes(), baseline + mib(150));
            drop(inner);
            assert_eq!(sup.host_reserved_bytes(), baseline + mib(100));
        }
        drop(outer);
        assert_eq!(sup.host_reserved_bytes(), baseline);
    }

    // ---- adaptive burst slot claims (the sampling vote's reservations) ----

    /// Registers one Ready replica of `m` with four decode slots and
    /// `load` requests seated on it; the caller owns the returned pid.
    fn four_slot_replica(sup: &Supervisor, load: i64) -> u32 {
        let (mut inst, ph) = fake_instance("m", InstanceState::Ready, load);
        Arc::get_mut(&mut inst).expect("sole owner").argv =
            vec!["llama-server".into(), "-np".into(), "4".into()];
        sup.instances.insert("m".into(), inst);
        ph
    }

    #[tokio::test]
    async fn unit__burst_claim__grants_only_what_is_free_beyond_the_seats_in_use() {
        let sup = routing_sup(1);
        let ph = four_slot_replica(&sup, 1);
        // Four slots, one request seated: three are free for bursts.
        assert_eq!(sup.slot_headroom("m"), 3);
        let first = sup.claim_burst_slots("m", 2);
        assert_eq!(first.slots(), 2);
        assert_eq!(sup.held_burst_slots("m"), 2);
        // The reading every other burst is sized against shrinks.
        assert_eq!(sup.slot_headroom("m"), 1);
        let second = sup.claim_burst_slots("m", 3);
        assert_eq!(second.slots(), 1, "only the last free slot is left");
        // Full: a third burst gets nothing and leaves no entry behind.
        let third = sup.claim_burst_slots("m", 1);
        assert_eq!(third.slots(), 0);
        assert_eq!(sup.slot_headroom("m"), 0);
        drop(first);
        assert_eq!(sup.held_burst_slots("m"), 1);
        drop(second);
        assert_eq!(sup.held_burst_slots("m"), 0, "released in any order");
        assert!(
            sup.burst_claims.get("m").is_none(),
            "an empty ledger holds no entry"
        );
        assert_eq!(sup.slot_headroom("m"), 3);
        drop(third);
        kill_all(&[ph]);
    }

    #[tokio::test]
    async fn unit__burst_claim__concurrent_bursts_never_overbook_the_free_slots() {
        let sup = routing_sup(1);
        let ph = four_slot_replica(&sup, 0);
        assert_eq!(sup.slot_headroom("m"), 4);
        // Eight requests each want two extra slots against four free
        // ones, all held at once: exactly four are granted, whichever
        // threads win the race for the entry lock.
        let barrier = std::sync::Barrier::new(8);
        let grants: u32 = std::thread::scope(|scope| {
            let claimants: Vec<_> = (0..8)
                .map(|_| {
                    scope.spawn(|| {
                        let claim = sup.claim_burst_slots("m", 2);
                        let granted = claim.slots();
                        barrier.wait();
                        assert!(
                            sup.held_burst_slots("m") <= 4,
                            "claims never exceed the free slots"
                        );
                        drop(claim);
                        granted
                    })
                })
                .collect();
            claimants
                .into_iter()
                .map(|claimant| claimant.join().expect("claimant thread"))
                .sum()
        });
        assert_eq!(grants, 4);
        assert_eq!(sup.held_burst_slots("m"), 0);
        assert_eq!(sup.slot_headroom("m"), 4);
        kill_all(&[ph]);
    }

    #[tokio::test]
    async fn unit__burst_claim__a_replica_spelling_charges_its_base_model() {
        let sup = routing_sup(1);
        let ph = four_slot_replica(&sup, 0);
        let claim = sup.claim_burst_slots("m#2", 4);
        assert_eq!(claim.slots(), 4);
        assert_eq!(sup.held_burst_slots("m"), 4);
        assert_eq!(sup.slot_headroom("m"), 0);
        kill_all(&[ph]);
    }

    #[tokio::test]
    async fn unit__burst_claim__an_empty_ask_or_a_model_without_slots_gets_nothing() {
        let sup = routing_sup(1);
        let ph = four_slot_replica(&sup, 0);
        let none = sup.claim_burst_slots("m", 0);
        assert_eq!(none.slots(), 0);
        assert!(
            sup.burst_claims.get("m").is_none(),
            "no entry for an empty claim"
        );
        drop(none);
        // A model with no Ready replica has nothing to reserve.
        let absent = sup.claim_burst_slots("elsewhere", 3);
        assert_eq!(absent.slots(), 0);
        assert!(sup.burst_claims.is_empty());
        kill_all(&[ph]);
    }

    #[cfg(feature = "test-util")]
    #[tokio::test]
    async fn unit__host_pressure_pin__holds_the_label_until_released() {
        let (sup, _root) = dual_gpu_sup();
        sup.pin_host_pressure(Some(2));
        assert_eq!(sup.host_pressure_label(), "pressure");
        sup.pin_host_pressure(Some(1));
        assert_eq!(sup.host_pressure_label(), "degraded");
        sup.pin_host_pressure(None);
        assert_eq!(
            sup.host_pressure_label(),
            "normal",
            "a fresh supervisor follows the live state, which is normal"
        );
    }

    #[tokio::test]
    #[allow(non_snake_case)]
    async fn unit__host_reservation__concurrent_spawns_stack_into_committed() {
        let mib = |m: u64| m * 1024 * 1024;
        let (sup, _root) = dual_gpu_sup();
        // No residents: committed is EXACTLY the reservation pool - the
        // supply side the guard subtracts must not invent anything else.
        let a = sup.reserve_host(mib(2_000));
        let b = sup.reserve_host(mib(1_500));
        assert_eq!(sup.host_committed_bytes(), mib(3_500));
        drop(b);
        assert_eq!(sup.host_committed_bytes(), mib(2_000));
        drop(a);
        assert_eq!(sup.host_committed_bytes(), 0);
    }

    #[tokio::test]
    #[allow(non_snake_case)]
    async fn unit__instance_host_charge__mmap_settled_capped_at_weights() {
        let mib = |m: u64| m * 1024 * 1024;
        let (sup, _root) = dual_gpu_sup();
        let (inst, _pid) = gpu_instance("m", mib(4_000).cast_signed(), 0);
        // Measured process-group RSS beyond the file is anonymous and
        // kernel-accounted - the charge caps at the weights size.
        inst.host_rss_mib
            .store(9_000, std::sync::atomic::Ordering::Relaxed);
        sup.instances.insert("m".to_string(), inst);
        assert_eq!(sup.host_committed_bytes(), mib(4_000));
    }

    #[tokio::test]
    #[allow(non_snake_case)]
    async fn unit__instance_host_charge__mmap_unset_uses_half_weights() {
        let mib = |m: u64| m * 1024 * 1024;
        let (sup, _root) = dual_gpu_sup();
        // Unsettled (no settle measurement yet): the same half-weights
        // streaming estimate the floor itself uses.
        let (inst, _pid) = gpu_instance("m", mib(4_000).cast_signed(), 0);
        sup.instances.insert("m".to_string(), inst);
        assert_eq!(sup.host_committed_bytes(), mib(2_000));
    }

    #[tokio::test]
    #[allow(non_snake_case)]
    async fn unit__instance_host_charge__python_lane_charges_zero() {
        let (sup, _root) = dual_gpu_sup();
        let (inst, _pid) = fake_instance_of_kind(
            "sg",
            InstanceState::Ready,
            0,
            Endpoint::Tcp {
                host: "127.0.0.1".into(),
                port: 0,
            },
            blazar_core::engine_kind::EngineKind::Sglang,
        );
        // Python-runtime residents are anonymous pages the kernel
        // already excludes from MemAvailable - charging RSS here would
        // double-count and over-refuse.
        inst.host_rss_mib
            .store(9_000, std::sync::atomic::Ordering::Relaxed);
        sup.instances.insert("sg".to_string(), inst);
        assert_eq!(sup.host_committed_bytes(), 0);
    }

    #[tokio::test]
    #[allow(non_snake_case)]
    async fn unit__host_committed__residents_plus_reservations() {
        let mib = |m: u64| m * 1024 * 1024;
        let (sup, _root) = dual_gpu_sup();
        let (mmap_inst, _p1) = gpu_instance("m", mib(4_000).cast_signed(), 0);
        mmap_inst
            .host_rss_mib
            .store(3_000, std::sync::atomic::Ordering::Relaxed);
        sup.instances.insert("m".to_string(), mmap_inst);
        let (py_inst, _p2) = fake_instance_of_kind(
            "sg",
            InstanceState::Ready,
            0,
            Endpoint::Tcp {
                host: "127.0.0.1".into(),
                port: 0,
            },
            blazar_core::engine_kind::EngineKind::Sglang,
        );
        sup.instances.insert("sg".to_string(), py_inst);
        let r = sup.reserve_host(mib(1_000));
        // min(3000 measured, 4000 weights) mmap charge + 0 python + 1000
        // in-flight reservation.
        assert_eq!(sup.host_committed_bytes(), mib(3_000) + mib(1_000));
        drop(r);
        assert_eq!(sup.host_committed_bytes(), mib(3_000));
    }

    #[tokio::test]
    #[allow(non_snake_case)]
    async fn unit__host_committed__zero_when_empty() {
        // Behavior-preservation invariant: zero residents and zero
        // in-flight spawns = committed 0 = the guard sees the same
        // MemAvailable it did before the ledger existed.
        let (sup, _root) = dual_gpu_sup();
        assert_eq!(sup.host_committed_bytes(), 0);
        assert_eq!(sup.host_reserved_bytes(), 0);
    }

    #[tokio::test]
    #[allow(non_snake_case)]
    async fn unit__host_pressure_tick__arms_escalates_relieves() {
        let (mut sup, _root) = dual_gpu_sup();
        // Arms at degraded: 1500 MiB <= 2048 arm threshold.
        sup.test_mem_available_mib = Some(1_500);
        sup.host_pressure_tick().await;
        assert_eq!(sup.host_pressure_label(), "degraded");
        // Escalates at critical: 500 MiB <= 1024 (no residents to
        // evict - the tick warns and holds state, still pressure).
        sup.test_mem_available_mib = Some(500);
        sup.host_pressure_tick().await;
        assert_eq!(sup.host_pressure_label(), "pressure");
        // Relieves above the hysteresis band: 4000 >= 3072.
        sup.test_mem_available_mib = Some(4_000);
        sup.host_pressure_tick().await;
        assert_eq!(sup.host_pressure_label(), "normal");
        // Inside the hysteresis band (3072 > 2500 > 2048): holds.
        sup.test_mem_available_mib = Some(2_500);
        sup.host_pressure_tick().await;
        assert_eq!(sup.host_pressure_label(), "normal");
    }

    #[tokio::test]
    #[allow(non_snake_case)]
    async fn unit__host_refusal_teaching__names_ledger_numbers() {
        let t = Supervisor::host_refusal_teaching("qwen3:8b", 5_816, 4_100, 1_227, 5_327, 1_907);
        // Every number the decision used is named - the receipt shape
        // the 2026-11-21 Qwen3-8B refusal pinned, now with the ledger
        // committed slice and the effective supply it implies.
        assert!(t.contains("MemAvailable 4100 MiB"));
        assert!(t.contains("1227 MiB held by resident/in-flight loads"));
        assert!(t.contains("2873 MiB effective"));
        assert!(t.contains("5327 MiB floor"));
        assert!(t.contains("spawn_mem_guard = false"));
    }

    #[tokio::test]
    #[allow(non_snake_case)]
    async fn unit__paged_host_refusal_teaching__names_the_pinned_expert_store() {
        // A paged-experts refusal names the page-locked store (the
        // memory the spawn actually pins) and the knobs that shrink it -
        // lowering K helps VRAM, not the pinned store, so the honest
        // levers are the quant, the rollback, and freeing RAM.
        let t = Supervisor::paged_host_refusal_teaching(
            "qwen3-30b-a3b",
            15_500,
            3_000,
            500,
            6_512,
            7_800,
        );
        assert!(t.contains("MemAvailable 3000 MiB"));
        assert!(t.contains("500 MiB held by resident/in-flight loads"));
        assert!(t.contains("2500 MiB effective"));
        assert!(t.contains("6512 MiB floor"));
        assert!(t.contains("7800 MiB page-locked expert store"));
        assert!(t.contains("paged_experts = false"));
        assert!(t.contains("spawn_mem_guard = false"));
    }

    #[tokio::test]
    #[allow(non_snake_case)]
    async fn unit__coresidency__counts_resident_by_backend_id_not_label() {
        let mib = |m: u64| m * 1024 * 1024;
        let (sup, _root) = dual_gpu_sup();
        let (mut big0, _p) = gpu_instance("big0", mib(6_000).cast_signed(), 0);
        if let Some(i) = Arc::get_mut(&mut big0) {
            i.device = Some("NVIDIA GeForce RTX 4070".into());
            i.device_id = Some("GPU0".into());
            i.kv_est_bytes = Some(mib(1_000));
        }
        sup.instances.insert("big0".to_string(), big0);
        // 6000 weights + 1000 KV resident + 1000 weights + 1000 KV
        // candidate = 9000 MiB > 95% of the 8188 card -> downgrade fires.
        assert!(sup.coresidency_needs_kv_quant(Some("GPU0"), mib(1_000), Some(mib(1_000))));
        // Targeting GPU1: the GPU0 resident does not count -> 2000 fits.
        assert!(!sup.coresidency_needs_kv_quant(Some("GPU1"), mib(1_000), Some(mib(1_000))));
    }

    #[tokio::test]
    #[allow(non_snake_case)]
    async fn unit__bytes_admission__measured_resident_refuses_oversubscription() {
        // 2026-09-11 crash shape: the 9B VL model settled at 7302 MiB
        // measured (5800 weights + context/compute/KV working set the
        // weights sum never sees). Weights-only arithmetic admitted the
        // 0.5B sibling (6300 <= 8188 budget) and the card died in an
        // NVRM NO_MEMORY storm; measured-resident + floor-charged
        // admission must refuse that exact pair.
        let mib = |m: u64| m * 1024 * 1024;
        let (sup, _root) = gpu_sup();
        let big_weights = i64::try_from(mib(5800)).expect("weights fit i64");
        let (big, _p1) = gpu_instance("big", big_weights, 7302);
        sup.instances.insert("big".to_string(), big);
        assert_eq!(
            sup.resident_bytes(),
            mib(7302),
            "measured settle delta must win over the weights sum"
        );
        // CPU-placed siblings never count against the VRAM budget.
        let (cpu_sibling, _p2) = fake_instance("cpu-model", InstanceState::Ready, 0);
        cpu_sibling
            .settled_mib
            .store(9999, std::sync::atomic::Ordering::Relaxed);
        sup.instances.insert("cpu-model".to_string(), cpu_sibling);
        assert_eq!(
            sup.resident_bytes(),
            mib(7302),
            "cpu-placed children are excluded from VRAM admission"
        );
        let small_floor = blazar_core::profile::admission_floor_bytes(mib(500), 0);
        assert_eq!(
            small_floor,
            mib(500 + 512 + 700),
            "floor = weights + KV floor + spawn overhead"
        );
        assert!(sup.bytes_admission_active());
        assert!(
            sup.resident_bytes().saturating_add(small_floor) > sup.vram_budget_bytes(),
            "the pair that crashed the 8 GiB card must be refused"
        );
        // And the refusal is NOT the old largest-model heuristic: the
        // weights-only sum would have admitted it (that was the bug).
        assert!(mib(5800) + mib(500) <= sup.vram_budget_bytes());
    }

    /// Fabricated map entry: real child (so teardown paths stay honest),
    /// throwaway argv/profile. Caller owns the pid for cleanup.
    fn fake_instance(key: &str, state: InstanceState, load: i64) -> (Arc<Instance>, u32) {
        fake_instance_at(
            key,
            state,
            load,
            Endpoint::Tcp {
                host: "127.0.0.1".into(),
                port: 0,
            },
        )
    }

    /// Same fabricated child as [`fake_instance`], with a caller-chosen
    /// transport (unix-socket lifecycle tests need `Endpoint::Unix`).
    fn fake_instance_at(
        key: &str,
        state: InstanceState,
        load: i64,
        endpoint: Endpoint,
    ) -> (Arc<Instance>, u32) {
        fake_instance_of_kind(
            key,
            state,
            load,
            endpoint,
            blazar_core::engine_kind::EngineKind::LlamaCpp,
        )
    }

    /// Same fabricated child as [`fake_instance_at`], with a caller-chosen
    /// engine kind (capability-gate tests need non-llama lanes).
    fn fake_instance_of_kind(
        key: &str,
        state: InstanceState,
        load: i64,
        endpoint: Endpoint,
        kind: blazar_core::engine_kind::EngineKind,
    ) -> (Arc<Instance>, u32) {
        let proc = dummy_process();
        let pid = proc.id().expect("fabricated child pid");
        let inst = Instance {
            name: key.to_string(),
            engine_tag: "test-engine".to_string(),
            kind,
            endpoint: endpoint.clone(),
            state: std::sync::RwLock::new(state),
            last_used: std::sync::RwLock::new(Instant::now()),
            in_flight: AtomicI64::new(load),
            keep_until: std::sync::RwLock::new(None),
            bank_dirty: AtomicBool::new(false),
            bank_save_streak: AtomicU32::new(0),
            bank_save_surrendered: AtomicBool::new(false),
            started_at: Instant::now(),
            argv: vec![],
            projector: false,
            model: ModelRow {
                name: model_of_key(key).to_string(),
                repo: String::new(),
                quant: String::new(),
                path: String::new(),
                bytes: 1,
                sha256: None,
                mmproj_path: None,
                components: vec![],
                shards: 1,
                arch: None,
                params: None,
                ctx_train: None,
                pulled_at: 0,
                last_used_at: 0,

                license: None,
            },
            profile_ctx: 8,
            capacity: blazar_core::profile::CapacityStatus::Compiled,
            gpu: "cpu".into(),
            device: None,
            device_id: None,
            kv_est_bytes: None,
            warnings: Vec::new(),
            spec_mode: "off".into(),
            draft: None,
            settled_mib: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
            host_rss_mib: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
            auth: None,
            child: tokio::sync::Mutex::new(ChildHandle::new(endpoint, proc)),
            pid,
        };
        (Arc::new(inst), pid)
    }

    fn dummy_process() -> tokio::process::Child {
        // kill_on_drop: the fabricated pid outlives the helper, but the
        // real process must not - an orphaned child parks tokio's
        // orphan-reaper thread and nextest flags the test as LEAK.
        #[cfg(not(windows))]
        return tokio::process::Command::new("sleep")
            .arg("30")
            .kill_on_drop(true)
            .spawn()
            .expect("spawn sleep");
        #[cfg(windows)]
        // `pause` is EOF-fragile: CI closes stdin, the child dies the
        // moment it starts, and every listener-liveness assertion sees a
        // corpse. `ping -n 31 127.0.0.1` is the canonical ~30 s windows
        // sleeper; its output goes to the null device to keep test logs
        // clean.
        return tokio::process::Command::new("ping")
            .args(["-n", "31", "127.0.0.1"])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .expect("spawn ping");
    }

    /// Fabricated children are real OS processes: reap them so the test
    /// binary never leaks sleepers.
    #[allow(unsafe_code)] // audited libc::kill on fabricated test-child pids
    fn kill_all(pids: &[u32]) {
        for &pid in pids {
            #[cfg(unix)]
            // SAFETY: test-fabricated child pids only; SIGKILL, no group.
            unsafe {
                libc::kill(i32::try_from(pid).unwrap_or(-1), libc::SIGKILL);
            }
            #[cfg(not(unix))]
            {
                // Windows has no posix signal: taskkill /T force-terminates
                // the fabricated child (and any process it owns). Output is
                // nulled - taskkill prints a SUCCESS line per pid that would
                // otherwise flood the test log.
                let _ = std::process::Command::new("taskkill")
                    .args(["/F", "/T", "/PID", &pid.to_string()])
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::null())
                    .status();
            }
        }
    }

    #[tokio::test]
    async fn unit__evict__respawn_during_grace_survives() {
        // F1 pin: a fresh instance inserted under the same name while an
        // evict waits in the child mutex (terminate grace) must survive
        // the evict's cleanup - pre-fix, instances.remove(name) deleted
        // it and the pidfile/apikey went with it.
        let sup = std::sync::Arc::new(routing_sup(1));
        let (old, po) = fake_instance("m", InstanceState::Ready, 0);
        sup.instances.insert("m".to_string(), old.clone());
        std::fs::create_dir_all(sup.dirs.run_dir()).unwrap();
        let pidfile = sup.dirs.run_dir().join("m.pid");
        std::fs::write(&pidfile, b"1").unwrap();
        // Park the evict mid-teardown by holding the child lock.
        let held = old.child.lock().await;
        let task = tokio::spawn({
            let sup = std::sync::Arc::clone(&sup);
            async move { sup.evict("m").await }
        });
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        // Simulate the respawn that won the TOCTOU between the evict's
        // map snapshot and its cleanup (direct insert = a spawn that
        // started before the evicting mark was set).
        let (fresh, pf) = fake_instance("m", InstanceState::Ready, 0);
        sup.instances.insert("m".to_string(), fresh.clone());
        drop(held);
        task.await.unwrap().unwrap();
        let live = sup
            .instances
            .get("m")
            .expect("fresh instance survived")
            .clone();
        assert!(
            std::sync::Arc::ptr_eq(&live, &fresh),
            "evict must not delete a respawned generation"
        );
        assert!(
            pidfile.exists(),
            "pidfile of the fresh generation must not be shredded"
        );
        assert!(
            sup.evicting.lock().await.is_empty(),
            "evicting mark cleared on completion"
        );
        drop(live);
        sup.instances.remove("m");
        kill_all(&[po, pf]);
    }

    #[tokio::test]
    async fn unit__model_of_key__plain_and_replica() {
        assert_eq!(model_of_key("m"), "m");
        assert_eq!(model_of_key("m#3"), "m");
        assert_eq!(model_of_key("m#3#4"), "m"); // first '#' wins
        // @vision suffix (lazy projector respawn key) must never leak
        // into model resolution - evict_model-style filters stay correct
        assert_eq!(model_of_key("m@vision"), "m");
        assert_eq!(model_of_key("m#1@vision"), "m");
        assert_eq!(model_of_key("m@vision#1"), "m"); // '@' stripped first
        // +lora variant keys: stem stripped after '@' and '#N'
        assert_eq!(model_of_key("m+adapter"), "m");
        assert_eq!(model_of_key("m+adapter#2"), "m");
        assert_eq!(model_of_key("m#2+adapter"), "m"); // '#' first if adjacent
        assert_eq!(model_of_key("m+adapter@vision"), "m");
    }

    #[tokio::test]
    async fn unit__key_grammar__lora_suffix_and_display() {
        // Stem extraction mirrors the strip order of model_of_key.
        assert_eq!(lora_suffix_of_key("m+foo"), Some("foo"));
        assert_eq!(lora_suffix_of_key("m+foo#2"), Some("foo"));
        assert_eq!(lora_suffix_of_key("m+foo@vision"), Some("foo"));
        assert_eq!(lora_suffix_of_key("m"), None);
        assert_eq!(lora_suffix_of_key("m#2"), None);
        assert_eq!(lora_suffix_of_key("m@vision"), None);
        assert_eq!(lora_suffix_of_key("m+"), None); // degenerate stays dense
        // Display keeps the variant marker so ps distinguishes children;
        // @vision/#N stay hidden.
        assert_eq!(display_name_of_key("m+foo"), "m+foo");
        assert_eq!(display_name_of_key("m+foo#2"), "m+foo");
        assert_eq!(display_name_of_key("m@vision"), "m");
        assert_eq!(display_name_of_key("m#2"), "m");
    }

    #[test]
    fn unit__resolve_lora_lane__dense_variant_and_teaching() {
        use blazar_core::LoraRow;
        // Rows must point at REAL paths: admission refuses adapters that
        // vanished from disk, so string-only fixtures would trip that
        // check instead of the stem-matching contract under test.
        let root = std::env::temp_dir().join(format!(
            "blazar-lora-lane-{}-{:x}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(root.join("a")).unwrap();
        std::fs::create_dir_all(root.join("b")).unwrap();
        std::fs::write(root.join("rsmma.gguf"), b"adapter").unwrap();
        std::fs::write(root.join("x.gguf"), b"adapter").unwrap();
        std::fs::write(root.join("a/rsmma.gguf"), b"adapter").unwrap();
        std::fs::write(root.join("b/rsmma.gguf"), b"adapter").unwrap();
        let p = |rel: &str| root.join(rel).display().to_string();
        let row = |id: i64, path: String, scale: f64| LoraRow {
            id,
            model_name: "m".into(),
            path,
            scale,
            sha256: None,
        };
        let rows = vec![row(1, p("rsmma.gguf"), 1.0), row(2, p("x.gguf"), 0.5)];
        // Dense lane: every attached row, always-on semantics preserved.
        let dense = Supervisor::resolve_lora_lane(&rows, "m", None).unwrap();
        assert_eq!(dense.len(), 2);
        assert_eq!(dense[1], (p("x.gguf"), 0.5));
        // Variant lane: ONLY the named stem, with its own scale.
        let variant = Supervisor::resolve_lora_lane(&rows, "m", Some("rsmma")).unwrap();
        assert_eq!(variant, vec![(p("rsmma.gguf"), 1.0)]);
        // Unknown stem: teaching error names the model and the command.
        let err = Supervisor::resolve_lora_lane(&[], "m", Some("nope")).unwrap_err();
        let SupervisionError::ModelNotFound(msg) = &err else {
            panic!("unknown stem must be ModelNotFound, got {err:?}");
        };
        assert!(msg.contains("blazar lora add"), "{msg}");
        assert!(msg.contains("m+nope"), "{msg}");
        // Duplicate stems: ambiguity teaching with row ids.
        let dup = vec![
            row(3, p("a/rsmma.gguf"), 1.0),
            row(4, p("b/rsmma.gguf"), 1.0),
        ];
        let err = Supervisor::resolve_lora_lane(&dup, "m", Some("rsmma")).unwrap_err();
        let SupervisionError::ModelNotFound(msg) = &err else {
            panic!("duplicate stems must be ModelNotFound, got {err:?}");
        };
        assert!(
            msg.contains("ambiguous") && msg.contains('3') && msg.contains('4'),
            "{msg}"
        );
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn unit__resolve_lora_lane__missing_disk_refused_dense_and_variant() {
        use blazar_core::LoraRow;
        let root = std::env::temp_dir().join(format!(
            "blazar-lora-missing-{}-{:x}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&root).unwrap();
        let present = root.join("here.gguf");
        std::fs::write(&present, b"adapter").unwrap();
        let gone = root.join("gone.gguf"); // never written: vanished adapter
        let row = |id: i64, path: String| LoraRow {
            id,
            model_name: "m".into(),
            path,
            scale: 1.0,
            sha256: None,
        };
        // Dense arm: one missing row sinks the whole admission with the
        // row id and the repair command - never a silent partial load.
        let dense = vec![
            row(7, present.display().to_string()),
            row(8, gone.display().to_string()),
        ];
        let err = Supervisor::resolve_lora_lane(&dense, "m", None).unwrap_err();
        let SupervisionError::ModelNotFound(msg) = &err else {
            panic!("dense missing disk must be ModelNotFound, got {err:?}");
        };
        assert!(
            msg.contains("missing on disk")
                && msg.contains("#8")
                && msg.contains("blazar lora rm 8"),
            "{msg}"
        );
        // Variant arm: same refusal for the named-stem path.
        let variant = vec![row(9, gone.display().to_string())];
        let err = Supervisor::resolve_lora_lane(&variant, "m", Some("gone")).unwrap_err();
        let SupervisionError::ModelNotFound(msg) = &err else {
            panic!("variant missing disk must be ModelNotFound, got {err:?}");
        };
        assert!(
            msg.contains("missing on disk")
                && msg.contains("#9")
                && msg.contains("blazar lora rm 9"),
            "{msg}"
        );
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn unit__resolve_lora_lane__dotted_full_name_matches() {
        use blazar_core::LoraRow;
        let root = std::env::temp_dir().join(format!(
            "blazar-lora-dotted-{}-{:x}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&root).unwrap();
        // PEFT adapter dirs keep their full dotted name (base-version
        // suffixes like `-1.7b`): the whole name addresses the row, the
        // file_stem shorthand (truncated at the last dot) still does.
        let dir = root.join("anonymizer-qwen3-1.7b");
        std::fs::create_dir_all(&dir).unwrap();
        let rows = vec![LoraRow {
            id: 11,
            model_name: "m".into(),
            path: dir.display().to_string(),
            scale: 0.5,
            sha256: None,
        }];
        let full = Supervisor::resolve_lora_lane(&rows, "m", Some("anonymizer-qwen3-1.7b"))
            .expect("dotted full dir name must resolve");
        assert_eq!(full, vec![(dir.display().to_string(), 0.5)]);
        let stem = Supervisor::resolve_lora_lane(&rows, "m", Some("anonymizer-qwen3-1"))
            .expect("stem shorthand must keep working");
        assert_eq!(stem, full);
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn unit__measured_model_bytes__dir_measured_file_passthrough() {
        use blazar_core::ModelRow;
        let root = std::env::temp_dir().join(format!(
            "blazar-measured-{}-{:x}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("config.json"), "{}").unwrap();
        std::fs::write(root.join("w-00001.safetensors"), vec![0u8; 4096]).unwrap();
        std::fs::write(root.join("w-00002.safetensors"), vec![0u8; 1024]).unwrap();
        let row = |name: &str, path: String, bytes: i64| ModelRow {
            name: name.into(),
            repo: String::new(),
            quant: String::new(),
            path,
            bytes,
            sha256: None,
            mmproj_path: None,
            components: vec![],
            shards: 0,
            arch: None,
            params: None,
            ctx_train: None,
            pulled_at: 0,
            last_used_at: 0,

            license: None,
        };
        // Dir row with a stale frozen size: planning sees the disk truth.
        let dir_row = row("stale.d", root.display().to_string(), 1024);
        assert_eq!(Supervisor::measured_model_bytes(&dir_row), 5120);
        // Dir row already honest: unchanged (no drift path taken).
        let fresh_row = row("fresh.d", root.display().to_string(), 5120);
        assert_eq!(Supervisor::measured_model_bytes(&fresh_row), 5120);
        // File row (GGUF lane): passthrough, never stat-walked.
        let file_row = row("m.gguf", root.join("m.gguf").display().to_string(), 777);
        assert_eq!(Supervisor::measured_model_bytes(&file_row), 777);
        // Dir that lost its weights (re-download in flight): fail-open
        // to the row bytes rather than planning on zero.
        let empty = root.join("empty.d");
        std::fs::create_dir_all(&empty).unwrap();
        let empty_row = row("empty.d", empty.display().to_string(), 2048);
        assert_eq!(Supervisor::measured_model_bytes(&empty_row), 2048);
        std::fs::remove_dir_all(&root).ok();
    }

    #[tokio::test]
    async fn unit__split_replica__parse_and_reject() {
        assert_eq!(split_replica("m"), None);
        assert_eq!(split_replica("m#2"), Some(("m", 2)));
        assert_eq!(split_replica("m#0"), Some(("m", 0)));
        assert_eq!(split_replica("m#x"), None); // non-numeric suffix
        assert_eq!(split_replica("m#"), None); // empty suffix
        // vision keys keep their replica index underneath the suffix
        assert_eq!(split_replica("m#1@vision"), Some(("m", 1)));
        assert_eq!(split_replica("m@vision"), None); // no replica part
    }

    #[tokio::test]
    async fn unit__replica_key__legacy_no_overlay__plain_name() {
        let sup = routing_sup(1);
        assert_eq!(sup.replica_key("m", None), "m");
        assert_eq!(
            sup.replica_key("m", Some(PrefixKey { sys: 7, convo: 7 })),
            "m"
        );
    }

    #[test]
    fn unit__argv_riding_bytes__charges_only_files_the_argv_carries() {
        let tmp = tempfile::tempdir().unwrap();
        let mk = |name: &str, len: u64| {
            let p = tmp.path().join(name);
            std::fs::File::create(&p).unwrap().set_len(len).unwrap();
            p.display().to_string()
        };
        let projector = mk("proj.gguf", 3 * 1024 * 1024);
        let draft = mk("draft.gguf", 5 * 1024 * 1024);
        let argv = |pairs: &[(&str, String)]| -> Vec<String> {
            pairs
                .iter()
                .flat_map(|(flag, val)| vec![(*flag).to_string(), val.clone()])
                .collect()
        };
        // Held back: neither file rides, nothing charges.
        let (p, d) = argv_riding_bytes(&argv(&[]));
        assert_eq!((p, d), (0, 0));
        // Projector rides via -mm, draft via the llama flag.
        let (p, d) = argv_riding_bytes(&argv(&[
            ("-mm", projector.clone()),
            ("--spec-draft-model", draft.clone()),
        ]));
        assert_eq!((p, d), (3 * 1024 * 1024, 5 * 1024 * 1024));
        // sglang's draft flag charges too; a vanished file still reports
        // the argv fact, at 0 bytes (the row says what rode, not what
        // the size was supposed to be).
        let (p, d) = argv_riding_bytes(&argv(&[
            ("--speculative-draft-model-path", draft),
            (
                "--mmproj",
                tmp.path().join("gone.gguf").display().to_string(),
            ),
        ]));
        assert_eq!((p, d), (0, 5 * 1024 * 1024));
    }

    #[test]
    fn unit__argv_spec_posture__reads_the_engaged_posture_off_the_argv() {
        let argv = |pairs: &[(&str, &str)]| -> Vec<String> {
            pairs
                .iter()
                .flat_map(|(flag, val)| vec![(*flag).to_string(), (*val).to_string()])
                .collect()
        };
        // No spec flag at all: the child decodes dense - a posture, not
        // an unknown.
        assert_eq!(argv_spec_posture(&argv(&[])), "dense");
        // llama n-gram self-draft (what `auto` falls back to when the
        // pair can never fit) and its typed variants.
        assert_eq!(
            argv_spec_posture(&argv(&[("--spec-type", "ngram-simple")])),
            "n-gram"
        );
        assert_eq!(
            argv_spec_posture(&argv(&[("--spec-type", "ngram-map-k4v")])),
            "n-gram"
        );
        // Embedded MTP head: rides inside the weights, no draft file.
        assert_eq!(
            argv_spec_posture(&argv(&[("--spec-type", "draft-mtp")])),
            "mtp"
        );
        assert_eq!(
            argv_spec_posture(&argv(&[("--spec-type", "draft-mtp-adaptive")])),
            "mtp"
        );
        // External draft lanes: the posture is "draft"; the file name is
        // already displayed by the row's `draft` field.
        assert_eq!(
            argv_spec_posture(&argv(&[
                ("--spec-type", "draft-eagle3"),
                ("--spec-draft-model", "/models/draft.gguf"),
            ])),
            "draft"
        );
        // sglang: NGRAM (either case) folds to the same posture; other
        // algorithms pass through lowercased; the external draft flag
        // dominates the algorithm label when both ride.
        assert_eq!(
            argv_spec_posture(&argv(&[("--speculative-algorithm", "NGRAM")])),
            "n-gram"
        );
        assert_eq!(
            argv_spec_posture(&argv(&[(
                "--speculative-draft-model-path",
                "/models/draft.safetensors"
            )])),
            "draft"
        );
        // An unknown future spec type reports itself, never a guess.
        assert_eq!(
            argv_spec_posture(&argv(&[("--spec-type", "medusa")])),
            "medusa"
        );
    }

    #[cfg(unix)]
    #[test]
    fn unit__resolve_draft_path__untyped_typed_and_none() {
        // R2-2/R2-3: ONE resolver for serve, router and bench. The
        // untyped auto pair resolves the draft-simple sibling row; the
        // typed eagle3 mode resolves the speculator row; modes that
        // never use an external draft return None without a store hit.
        let (_, root, _) = j2_sup(0);
        let dirs = BlazarDirs {
            config_dir: root.path().join("cfg2"),
            data_dir: root.path().join("data2"),
        };
        let store = Store::open(&dirs).unwrap();
        // Before any pull: family pair resolves but no row exists, and
        // no-pair / self-drafting / off modes never hit the store.
        assert_eq!(resolve_draft_path(&store, "qwen3-14b", "auto"), None);
        assert_eq!(resolve_draft_path(&store, "gemma3-4b", "auto"), None);
        assert_eq!(resolve_draft_path(&store, "qwen3-8b", "off"), None);
        assert_eq!(resolve_draft_path(&store, "qwen3-8b", "mtp"), None);
        assert_eq!(resolve_draft_path(&store, "qwen3-8b", "ngram"), None);
        let row = |name: &str, path: &str| blazar_core::ModelRow {
            name: name.into(),
            repo: name.into(),
            quant: "Q4_0".into(),
            path: path.into(),
            bytes: 1,
            sha256: None,
            mmproj_path: None,
            components: vec![],
            shards: 1,
            arch: None,
            params: None,
            ctx_train: None,
            pulled_at: 0,
            last_used_at: 0,

            license: None,
        };
        store
            .upsert_model(&row("qwen3-0.6b", "/models/qwen3-0.6b-q4_0.gguf"))
            .unwrap();
        store
            .upsert_model(&row(
                "qwen3-8b-eagle3-speculator",
                "/models/qwen3-8b-eagle3-f16.gguf",
            ))
            .unwrap();

        // auto: generic draft-simple pair (catalog precedence).
        assert_eq!(
            resolve_draft_path(&store, "qwen3-8b", "auto").as_deref(),
            Some("/models/qwen3-0.6b-q4_0.gguf")
        );
        // eagle3: the TYPED speculator head, not the generic sibling.
        assert_eq!(
            resolve_draft_path(&store, "qwen3-8b", "eagle3").as_deref(),
            Some("/models/qwen3-8b-eagle3-f16.gguf")
        );
        // Pulled rows reach every family member via the shared prefix.
        assert_eq!(
            resolve_draft_path(&store, "qwen3-14b", "auto").as_deref(),
            Some("/models/qwen3-0.6b-q4_0.gguf")
        );
    }

    #[test]
    fn unit__resolve_spec_mode__queued_beats_overlay_beats_config() {
        use super::resolve_spec_mode as r;
        // The per-request override (`options.spec`) always wins.
        assert_eq!(r(Some("off".into()), Some("eagle3".into()), "auto"), "off");
        // No request: the model overlay wins over the global config.
        assert_eq!(r(None, Some("eagle3".into()), "auto"), "eagle3");
        // Neither: the global config default.
        assert_eq!(r(None, None, "auto"), "auto");
    }

    #[test]
    fn unit__best_measured_spec_mode__gating_argmax_and_mapping() {
        use super::best_measured_spec_mode as best;
        let receipt = |mode: &str, ratio: f64| blazar_core::store::SpecReceiptRow {
            model: "m".into(),
            engine_tag: "e".into(),
            mode: mode.into(),
            tok_per_s: ratio * 40.0,
            dense_tps: 40.0,
            ratio,
            measured_at: 100,
            hw_fingerprint: None,
            spec_params: None,
            tuned: true,
            reps: 1,
        };
        let advertised = ["ngram-simple".to_string(), "draft-simple".to_string()].to_vec();
        // Draft wins on ratio but the pair is not pulled: receipt is
        // gated out, ngram (1.10) takes over - hardware truth, not hope.
        let rows = vec![receipt("ngram", 1.10), receipt("draft", 1.30)];
        assert_eq!(
            best(&rows, &advertised, false, false),
            Some(("ngram", 1.10)),
            "draft receipt without an available pair must not win"
        );
        // With the pair available the draft receipt wins and maps to
        // the "auto" override spelling (planner owns engagement).
        assert_eq!(best(&rows, &advertised, true, false), Some(("auto", 1.30)));
        // Engine that advertises neither spec type: nothing is usable.
        assert_eq!(best(&rows, &[], true, false), None);
        // dflash needs draft-dflash advertised AND the typed pair
        // resolvable: spawn-side compile hard-errors an unpaired
        // dflash, so a receipt for one must never adopt either.
        let dflash_rows = vec![receipt("dflash", 1.50)];
        assert_eq!(best(&dflash_rows, &advertised, true, false), None);
        assert_eq!(
            best(&dflash_rows, &["draft-dflash".to_string()], false, true),
            Some(("dflash", 1.50)),
            "paired + advertised dflash is servable and selects"
        );
        assert_eq!(
            best(&dflash_rows, &["draft-dflash".to_string()], false, false),
            None,
            "unpaired dflash receipt (live bug: adoption picked a mode spawn refuses) \
             must never select"
        );
        // Dense is the baseline, sub-threshold receipts are noise.
        let noise = vec![receipt("dense", 1.0), receipt("ngram", 1.02)];
        assert_eq!(best(&noise, &advertised, true, false), None);
        // Equal ratios: the LATER measurement breaks the tie.
        let tie = vec![
            blazar_core::store::SpecReceiptRow {
                measured_at: 100,
                ..receipt("ngram", 1.20)
            },
            blazar_core::store::SpecReceiptRow {
                measured_at: 200,
                ..receipt("ngram", 1.20)
            },
        ];
        assert_eq!(best(&tie, &advertised, true, false), Some(("ngram", 1.20)));
        // Unknown receipt spellings never select.
        let unknown = vec![receipt("eagle3", 2.0)];
        assert_eq!(best(&unknown, &advertised, true, false), None);
    }

    #[test]
    fn unit__best_measured_spec_mode__untuned_ngram_receipt_is_not_selectable() {
        use super::best_measured_spec_mode as best;
        let receipt = |mode: &str, ratio: f64, tuned: bool| blazar_core::store::SpecReceiptRow {
            model: "m".into(),
            engine_tag: "e".into(),
            mode: mode.into(),
            tok_per_s: ratio * 40.0,
            dense_tps: 40.0,
            ratio,
            measured_at: 100,
            hw_fingerprint: None,
            spec_params: None,
            tuned,
            reps: 1,
        };
        let advertised = ["ngram-simple".to_string()].to_vec();
        // An untuned ngram receipt - even a LOUD winner above every
        // tuned arm - raced engine-default knobs: a default-shape fluke
        // is not adoption-grade evidence, so it must not select. The
        // tuned arm wins on its honest (smaller) ratio.
        let rows = vec![receipt("ngram", 1.50, false), receipt("ngram", 1.12, true)];
        assert_eq!(
            best(&rows, &advertised, false, false),
            Some(("ngram", 1.12)),
            "untuned ngram must lose to the tuned arm despite the higher ratio"
        );
        // Untuned-only evidence: no selection at all - the heuristic
        // auto chain keeps deciding (this is exactly the pre-v19
        // receipt population's shape: default-shape races).
        let untuned_only = vec![receipt("ngram", 1.50, false)];
        assert_eq!(
            best(&untuned_only, &advertised, false, false),
            None,
            "an untuned-only ngram history must not pin the mode"
        );
        // The gate reads ngram only: a "tuned=false" spelling on other
        // modes (never written today, defensive tomorrow) still selects
        // when their real eligibility holds - dflash arms carry the
        // engine's flash decoder by construction.
        let dflash = vec![blazar_core::store::SpecReceiptRow {
            mode: "dflash".into(),
            ratio: 1.40,
            ..receipt("dflash", 1.40, false)
        }];
        assert_eq!(
            best(&dflash, &["draft-dflash".to_string()], false, true),
            Some(("dflash", 1.40))
        );
    }

    #[test]
    fn unit__best_measured_spec_mode__parity_failure_is_not_selectable() {
        use super::best_measured_spec_mode as best;
        let receipt = |ratio: f64, spec_params: &str| blazar_core::store::SpecReceiptRow {
            model: "m".into(),
            engine_tag: "e".into(),
            mode: "ngram".into(),
            tok_per_s: ratio * 40.0,
            dense_tps: 40.0,
            ratio,
            measured_at: 100,
            hw_fingerprint: None,
            spec_params: Some(spec_params.into()),
            tuned: true,
            reps: 1,
        };
        let advertised = ["ngram-simple".to_string()].to_vec();
        // A loud winner whose greedy probes diverged from dense (2 of 3
        // probes matched): the throughput is real but the outputs are
        // not, so the receipt must never adopt.
        let failed = vec![
            receipt(1.50, r#"{"parity_pass":2,"parity_total":3,"n":256}"#),
            receipt(1.12, r#"{"parity_pass":3,"parity_total":3,"n":256}"#),
        ];
        assert_eq!(
            best(&failed, &advertised, false, false),
            Some(("ngram", 1.12)),
            "parity-failed receipt must lose to the clean arm despite the higher ratio"
        );
        // Parity-failed-only evidence: no selection, the heuristic auto
        // chain keeps deciding.
        let failed_only = vec![receipt(1.50, r#"{"parity_pass":0,"parity_total":3}"#)];
        assert_eq!(
            best(&failed_only, &advertised, false, false),
            None,
            "a parity-failed-only history must not pin the mode"
        );
        // Missing keys (manual CLI race receipts), non-numeric shapes
        // and malformed JSON all mean "no parity evidence" - eligible,
        // preserving historical receipt semantics.
        for params in ["{}", r#"{"n":256}"#, r#"{"parity_pass":"2"}"#, "not json"] {
            let legacy = vec![receipt(1.30, params)];
            assert_eq!(
                best(&legacy, &advertised, false, false),
                Some(("ngram", 1.30)),
                "params {params} must stay eligible"
            );
        }
    }

    #[test]
    fn unit__classify_unknown_arch__extracts_quoted_architecture() {
        // Wording from llama.cpp's loader on an unmerged architecture.
        let tail = "llama_model_load: error loading model: unknown model \
                    architecture: 'qwen35'";
        assert_eq!(
            Supervisor::classify_unknown_arch(tail).as_deref(),
            Some("qwen35")
        );
        // Phrase match is case-insensitive across loader versions.
        assert_eq!(
            Supervisor::classify_unknown_arch("Unknown Model Architecture: 'x-arch'").as_deref(),
            Some("x-arch")
        );
        // The excerpt sits mid-tail with later lines after it.
        let noisy = "loading tensors\nunknown model architecture: 'granite4'\nbye";
        assert_eq!(
            Supervisor::classify_unknown_arch(noisy).as_deref(),
            Some("granite4")
        );
    }

    #[test]
    fn unit__classify_unknown_arch__unquoted_or_absent_is_none() {
        // Unquoted (conservative: no guess where the name ends).
        assert_eq!(
            Supervisor::classify_unknown_arch("unknown model architecture: qwen35"),
            None
        );
        // Empty quotes.
        assert_eq!(
            Supervisor::classify_unknown_arch("unknown model architecture: ''"),
            None
        );
        // Unrelated failure tails must never classify.
        for tail in ["failed to create context", "unknown model quant: 'q8'", ""] {
            assert_eq!(Supervisor::classify_unknown_arch(tail), None, "{tail:?}");
        }
    }

    #[test]
    fn unit__classify_unknown_arch__unicode_case_folds_do_not_panic() {
        // Multi-byte case folds change byte positions between the
        // original and lowercased tails (U+0130 grows 2->3 bytes,
        // U+212A shrinks 3->1). The classifier must stay on one string.
        let folds = "\u{0130}\u{212A} loading \u{0130}model\u{212A}";
        let tail = format!("{folds}\nunknown model architecture: 'instella-moe'");
        assert_eq!(
            Supervisor::classify_unknown_arch(&tail).as_deref(),
            Some("instella-moe")
        );
        // A mixed-case architecture name extracts as the lowercase key
        // that advertised lane manifests carry.
        let mixed = format!("{folds}\nunknown model architecture: 'Qwen2'");
        assert_eq!(
            Supervisor::classify_unknown_arch(&mixed).as_deref(),
            Some("qwen2")
        );
    }

    #[test]
    fn unit__classify_rpc_handshake__version_mismatch_and_worker_extraction() {
        // ggml-rpc.cpp fatal shapes; addresses ride into the teaching.
        let teach = Supervisor::classify_rpc_handshake_failure(
            "loading model\nRPC server version mismatch: 6.3.1 != 7.0.0\n",
        )
        .expect("version mismatch classifies");
        assert!(
            teach.contains("different ggml-RPC protocol version"),
            "{teach}"
        );
        let teach = Supervisor::classify_rpc_handshake_failure(
            "RPC handshake failed for 192.168.1.4:50052; closing connection\n",
        )
        .expect("handshake failure classifies");
        assert!(teach.contains("192.168.1.4:50052"), "{teach}");
        let teach = Supervisor::classify_rpc_handshake_failure(
            "GGML_ABORT: Failed to connect to rpc0:50052",
        )
        .expect("connect abort classifies");
        assert!(teach.contains("rpc0:50052"), "{teach}");
        // Every classified tail teaches the same-era remedy.
        assert!(teach.contains("rpc_servers"), "{teach}");
    }

    #[test]
    fn unit__classify_rpc_handshake__unrelated_tails_are_none() {
        // A non-RPC child's generic connect error must never classify
        // (the argv gate at the call site is the second guard, but the
        // classifier itself stays conservative too).
        for tail in [
            "failed to create context",
            "error: failed to connect to model.db",
            "rpc: 0 backends registered",
            "",
        ] {
            assert_eq!(
                Supervisor::classify_rpc_handshake_failure(tail),
                None,
                "{tail:?}"
            );
        }
    }

    /// Engine rows for capability-lane tests: fork rows carry the
    /// architecture set a real build would have mined.
    fn lane_row(tag: &str, archs: &[&str], at: i64) -> blazar_core::EngineRow {
        let fork = !archs.is_empty();
        blazar_core::EngineRow {
            tag: tag.into(),
            asset: if fork {
                "built-fork".into()
            } else {
                "built-cpu".into()
            },
            sha256: "x".into(),
            installed_at: at,
            active: false,
            manifest: serde_json::to_string(&crate::engine::manifest::Manifest {
                tag: tag.into(),
                source: if fork {
                    crate::engine::manifest::EngineSource::Fork
                } else {
                    crate::engine::manifest::EngineSource::Upstream
                },
                architectures: archs.iter().map(|s| (*s).to_string()).collect(),
                ..Default::default()
            })
            .unwrap(),
            kind: blazar_core::engine_kind::EngineKind::LlamaCpp,
        }
    }

    #[test]
    fn unit__advertising_lanes__newest_llamacpp_advertiser_first() {
        let sup = routing_sup(1);
        let store = Store::open(&sup.dirs).unwrap();
        // Routing tests share one store: unique arch + tags so parallel
        // fixtures never leak into each other's snapshots. Two fork
        // lanes advertise adve9 (fork-b newer); the mainstream lane and
        // a same-claim mistral.rs row do not count.
        store
            .upsert_engine(&lane_row("fork-adv-a/llama.cpp-1111-cpu", &["adve9"], 1000))
            .unwrap();
        store
            .upsert_engine(&lane_row("fork-adv-b/llama.cpp-2222-cpu", &["adve9"], 2000))
            .unwrap();
        store
            .upsert_engine(&lane_row("b-adv-main-cpu", &[], 3000))
            .unwrap();
        store
            .upsert_engine(&blazar_core::EngineRow {
                kind: blazar_core::engine_kind::EngineKind::MistralRs,
                ..lane_row("m-adv-1", &["adve9"], 4000)
            })
            .unwrap();

        // list_engines is newest-first: fork-b precedes fork-a.
        let lanes = Supervisor::advertising_lanes("adve9", &store, Some("b-adv-main-cpu"));
        assert_eq!(
            lanes,
            vec![
                "fork-adv-b/llama.cpp-2222-cpu".to_string(),
                "fork-adv-a/llama.cpp-1111-cpu".to_string()
            ]
        );
        // Unknown to every lane.
        assert!(
            Supervisor::advertising_lanes("adve9-nope", &store, None).is_empty(),
            "a fresh store has no advertisers"
        );
    }

    #[test]
    fn unit__advertising_lanes__mainstream_advertiser_beats_newer_fork() {
        let sup = routing_sup(1);
        let store = Store::open(&sup.dirs).unwrap();
        // Same architecture advertised by a binary-mainstream lane
        // (mined set, upstream provenance) and a NEWER fork lane: the
        // mainstream build wins; the fork is the shim for architectures
        // mainline lacks, never the preferred server of an overlap.
        let mainstream = blazar_core::EngineRow {
            tag: "b-advm-main-cpu".into(),
            manifest: serde_json::to_string(&crate::engine::manifest::Manifest {
                tag: "b-advm-main-cpu".into(),
                source: crate::engine::manifest::EngineSource::Upstream,
                architectures: ["advm8"].iter().map(|s| (*s).to_string()).collect(),
                ..Default::default()
            })
            .unwrap(),
            ..lane_row("b-advm-main-cpu", &[], 1000)
        };
        store.upsert_engine(&mainstream).unwrap();
        store
            .upsert_engine(&lane_row(
                "fork-advm-f/llama.cpp-4444-cpu",
                &["advm8"],
                9000,
            ))
            .unwrap();

        let lanes = Supervisor::advertising_lanes("advm8", &store, None);
        assert_eq!(
            lanes,
            vec![
                "b-advm-main-cpu".to_string(),
                "fork-advm-f/llama.cpp-4444-cpu".to_string()
            ]
        );
    }

    #[tokio::test]
    async fn unit__resolve_routed_engine__capability_pin_priority() {
        let sup = routing_sup(1);
        let store = Store::open(&sup.dirs).unwrap();
        // Routing tests share one store: unique tag/arch so parallel
        // fixtures never leak into each other's snapshots.
        let fork_tag = "fork-pinp/llama.cpp-7c81a9f0-cpu";
        // Mainstream lane is NEWER: plain auto-routing prefers it.
        store
            .upsert_engine(&lane_row(fork_tag, &["pinp9"], 1000))
            .unwrap();
        store
            .upsert_engine(&lane_row("b-pinp-cuda", &[], 2000))
            .unwrap();
        let model = blazar_core::ModelRow {
            name: "m".into(),
            repo: "m".into(),
            quant: "Q4_0".into(),
            path: "/models/m-q4_0.gguf".into(),
            bytes: 1,
            sha256: None,
            mmproj_path: None,
            components: vec![],
            shards: 1,
            arch: None,
            params: None,
            ctx_train: None,
            pulled_at: 0,
            last_used_at: 0,

            license: None,
        };
        let overlay = blazar_core::config::ModelOverride::default();

        // Learned pin (no user overlay): routes to the fork lane.
        sup.capability_pins
            .lock()
            .unwrap()
            .insert("m".into(), fork_tag.into());
        let Some((_, tag)) = sup.resolve_routed_engine(&store, &overlay, &model).unwrap() else {
            panic!("capability pin must route");
        };
        assert_eq!(tag, fork_tag);

        // User overlay pin ALWAYS outranks the learned pin.
        let user_pin = blazar_core::config::ModelOverride {
            engine: Some("b-pinp-cuda".into()),
            ..Default::default()
        };
        let Some((_, tag)) = sup
            .resolve_routed_engine(&store, &user_pin, &model)
            .unwrap()
        else {
            panic!("user pin must route");
        };
        assert_eq!(tag, "b-pinp-cuda");

        // Stale pin (lane deleted): dropped, normal routing resumes.
        store.delete_engine(fork_tag).unwrap();
        sup.capability_pins
            .lock()
            .unwrap()
            .insert("m".into(), fork_tag.into());
        let _ = sup.resolve_routed_engine(&store, &overlay, &model).unwrap();
        assert!(
            !sup.capability_pins.lock().unwrap().contains_key("m"),
            "stale pin must be dropped"
        );
    }

    #[tokio::test]
    async fn unit__resolve_routed_engine__superseded_pin_clears_for_mainstream() {
        let sup = routing_sup(1);
        let store = Store::open(&sup.dirs).unwrap();
        // Unique tag/arch: routing tests share one store, so this pin
        // must not feed the advertising-lanes fixtures.
        let fork_tag = "fork-superseded_llama.cpp-abcdef12-cpu";
        // The rescued lane still exists but mainline has since absorbed
        // its architectures: the learned pin must clear and normal
        // auto-routing take over.
        let mut row = lane_row(fork_tag, &["superseded-arch"], 1000);
        let mut m: crate::engine::manifest::Manifest = serde_json::from_str(&row.manifest).unwrap();
        m.superseded_by = Some("b9-mainstream".into());
        row.manifest = serde_json::to_string(&m).unwrap();
        store.upsert_engine(&row).unwrap();
        let model = blazar_core::ModelRow {
            name: "m".into(),
            repo: "m".into(),
            quant: "Q4_0".into(),
            path: "/models/m-q4_0.gguf".into(),
            bytes: 1,
            sha256: None,
            mmproj_path: None,
            components: vec![],
            shards: 1,
            arch: None,
            params: None,
            ctx_train: None,
            pulled_at: 0,
            last_used_at: 0,

            license: None,
        };
        sup.capability_pins
            .lock()
            .unwrap()
            .insert("m".into(), fork_tag.into());

        let overlay = blazar_core::config::ModelOverride::default();
        // Normal auto-routing for this GGUF on a llamacpp-global daemon
        // resolves to the global lane (serving_lane returns None when the
        // routed kind matches the global engine kind) - the pin is gone
        // and the resolver is back on its normal decision path.
        assert!(
            sup.resolve_routed_engine(&store, &overlay, &model)
                .unwrap()
                .is_none()
        );
        assert!(
            !sup.capability_pins.lock().unwrap().contains_key("m"),
            "superseded pin must be dropped"
        );
    }

    #[test]
    fn unit__format_lane_offer__names_the_exact_install_command() {
        let lane = crate::engine::capability_registry::RegistryLane {
            id: "qwen35-fork".into(),
            repo: "acme/llama.cpp".into(),
            ref_sha: "7c81a9f0".repeat(5),
            upstream_pr: Some(18234),
            architectures: std::collections::BTreeSet::from(["qwen35".to_string()]),
            backends: std::collections::BTreeSet::from(["cpu".to_string()]),
            status: crate::engine::capability_registry::LaneStatus::Active,
            note: None,
            added_at: 0,
        };
        assert_eq!(
            Supervisor::format_lane_offer(&lane),
            "curated lane available: `blazar engine install --lane qwen35-fork` \
             (acme/llama.cpp@7c81a9f0, 1 architectures, upstream PR #18234)"
        );
        // No PR on record: the trailing clause disappears cleanly.
        let bare = crate::engine::capability_registry::RegistryLane {
            upstream_pr: None,
            ..lane
        };
        assert_eq!(
            Supervisor::format_lane_offer(&bare),
            "curated lane available: `blazar engine install --lane qwen35-fork` \
             (acme/llama.cpp@7c81a9f0, 1 architectures)"
        );
    }

    #[tokio::test]
    async fn unit__replica_key__router_key__passthrough() {
        let sup = routing_sup(4);
        assert_eq!(
            sup.replica_key(ROUTER_KEY, Some(PrefixKey { sys: 7, convo: 7 })),
            ROUTER_KEY
        );
    }

    #[tokio::test]
    async fn unit__replica_key__cold_start__grows_first_replica() {
        let sup = routing_sup(2);
        assert_eq!(sup.replica_key("m", None), "m#1");
    }

    #[tokio::test]
    async fn unit__replica_key__cold_concurrent__grows_second() {
        let sup = routing_sup(2);
        let (a, pa) = fake_instance("m#1", InstanceState::Loading, 0);
        sup.instances.insert("m#1".into(), a);
        // No live replica yet (#1 loading): scale out.
        assert_eq!(sup.replica_key("m", None), "m#2");
        kill_all(&[pa]);
    }

    #[tokio::test]
    async fn unit__replica_key__idle_live__reused_not_scaled() {
        let sup = routing_sup(2);
        let (a, pa) = fake_instance("m#1", InstanceState::Ready, 0);
        sup.instances.insert("m#1".into(), a);
        assert_eq!(sup.replica_key("m", None), "m#1");
        kill_all(&[pa]);
    }

    #[tokio::test]
    async fn unit__replica_key__busy_live__scales_out() {
        let sup = routing_sup(2);
        let (a, pa) = fake_instance("m#1", InstanceState::Ready, 3);
        sup.instances.insert("m#1".into(), a);
        assert_eq!(sup.replica_key("m", None), "m#2");
        kill_all(&[pa]);
    }

    #[tokio::test]
    async fn unit__victim_key__pinned_never_chosen() {
        // "hot" is pinned (overlay), "cold" is not: pressure falls on
        // "cold" even though it is the hotter cache.
        let sup = routing_sup(1);
        sup.mut_config(|c| {
            c.model_overrides.insert(
                "hot".into(),
                ModelOverride {
                    pin: Some(true),
                    ..Default::default()
                },
            );
        });
        let (hot, ph) = fake_instance("hot", InstanceState::Ready, 0);
        let (cold, pc) = fake_instance("cold", InstanceState::Ready, 0);
        sup.instances.insert("hot".into(), hot);
        sup.instances.insert("cold".into(), cold);
        sup.note_prefix_hit("hot");
        sup.note_prefix_hit("hot");
        assert_eq!(sup.victim_key("incoming"), Some("cold".into()));
        kill_all(&[ph, pc]);
    }

    #[tokio::test]
    async fn unit__victim_key__all_pinned__none() {
        let sup = routing_sup(1);
        sup.mut_config(|c| {
            c.model_overrides.insert(
                "hot".into(),
                ModelOverride {
                    pin: Some(true),
                    ..Default::default()
                },
            );
        });
        let (hot, ph) = fake_instance("hot", InstanceState::Ready, 0);
        sup.instances.insert("hot".into(), hot);
        assert_eq!(sup.victim_key("incoming"), None);
        kill_all(&[ph]);
    }

    #[test]
    fn unit__note_transition__edges_and_self_loops() {
        let sup = routing_sup(1);
        sup.note_transition("a");
        assert!(sup.transitions.is_empty(), "first request has no edge");
        sup.note_transition("b");
        sup.note_transition("b");
        let edge0 = ("a".to_string(), "b".to_string());
        assert_eq!(sup.transitions.get(&edge0).map(|v| *v), Some(1));
        sup.note_transition("a"); // b -> a
        sup.note_transition("b"); // a -> b again
        let edge = ("a".to_string(), "b".to_string());
        assert_eq!(sup.transitions.get(&edge).map(|v| *v), Some(2));
        // Self-loops never create edges.
        sup.note_transition("b");
        sup.note_transition("b");
        assert!(!sup.transitions.contains_key(&("b".into(), "b".into())));
    }

    #[test]
    fn unit__decay_transitions_to__halves_incoming_drops_zeros_leaves_rest() {
        let sup = routing_sup(1);
        for (from, to, n) in [("a", "b", 6u64), ("c", "b", 1), ("b", "a", 4)] {
            sup.transitions
                .insert((from.to_string(), to.to_string()), n);
        }
        sup.decay_transitions_to("b");
        let get = |f: &str, t: &str| {
            sup.transitions
                .get(&(f.to_string(), t.to_string()))
                .map(|v| *v)
        };
        assert_eq!(get("a", "b"), Some(3), "incoming edge halves");
        assert_eq!(get("c", "b"), None, "edge falling to zero is dropped");
        assert_eq!(get("b", "a"), Some(4), "outgoing edge untouched");
    }

    #[test]
    fn unit__note_transition__serve_clears_awaiting_use_flag() {
        let sup = routing_sup(1);
        sup.preload_awaiting_use.insert("b".to_string(), ());
        sup.note_transition("a"); // establish prev so the serve below counts
        sup.note_transition("b");
        assert!(
            !sup.preload_awaiting_use.contains_key("b"),
            "a serve is the prediction coming true - flag must clear"
        );
    }

    #[tokio::test]
    async fn unit__evict__unused_predictive_preload_decays_until_loop_dies() {
        // The live-observed resurrection loop: B preloaded from A->B
        // edges, never serves, idle-evicts - and the stale edges used
        // to re-spawn it on the very next reaper tick, forever. The
        // evict-side decay must break the cycle within two ladders.
        let sup = routing_sup(1);
        for m in ["a", "b", "a", "b", "a", "b", "a", "b", "a", "b", "a", "b"] {
            sup.note_transition(m);
        }
        let edge = ("a".to_string(), "b".to_string());
        assert_eq!(sup.transitions.get(&edge).map(|v| *v), Some(6));
        let mut holders = Vec::new();
        for expected in [3u64, 1] {
            sup.preload_awaiting_use.insert("b".to_string(), ());
            let (inst, ph) = fake_instance("b", InstanceState::Ready, 0);
            sup.instances.insert("b".to_string(), inst);
            holders.push(ph);
            sup.evict("b").await.unwrap();
            assert_eq!(
                sup.transitions.get(&edge).map(|v| *v),
                Some(expected),
                "unused predictive eviction must halve the incoming edge"
            );
            assert!(
                !sup.preload_awaiting_use.contains_key("b"),
                "flag is consumed exactly once"
            );
        }
        assert!(
            sup.transitions.get(&edge).map_or(0, |v| *v) < PRELOAD_MIN_TRANSITIONS,
            "after two unused ladders the edge sits below the preload threshold - no resurrection"
        );
        // A model that DID serve keeps its edges at evict: the serve
        // clears the flag, so the later eviction is organic.
        sup.note_transition("a"); // refresh prev after the decay rounds
        sup.preload_awaiting_use.insert("b".to_string(), ());
        sup.note_transition("b"); // serve: a->b back to 2 AND clears the flag
        let (inst, ph) = fake_instance("b", InstanceState::Ready, 0);
        sup.instances.insert("b".to_string(), inst);
        holders.push(ph);
        sup.evict("b").await.unwrap();
        assert_eq!(
            sup.transitions.get(&edge).map(|v| *v),
            Some(2),
            "served-then-evicted model must not decay"
        );
        kill_all(&holders);
    }

    #[tokio::test]
    async fn unit__adaptive_slots__adopts_after_streak_and_respects_manual() {
        let sup = routing_sup(1);
        sup.mut_config(|c| c.adaptive_slots = true);
        // LC4 bumps SINGLE-slot models; the slots=0 auto default makes it
        // intentionally inert (spawn-time sizing owns that case).
        sup.mut_config(|c| c.slots = 1);
        let (inst, ph) = fake_instance("m", InstanceState::Ready, 2);
        sup.instances.insert("m".into(), inst);
        // Two streams on one slot is demand at 2x capacity (one running,
        // one queued): the burst fast path, not the 60 s window.
        for _ in 0..(SLOTS_FAST_STREAK_TICKS - 1) {
            sup.adaptive_slots_tick();
        }
        assert!(
            sup.adopted_slots.get("m").is_none(),
            "one tick short of the fast threshold"
        );
        sup.adaptive_slots_tick();
        assert_eq!(sup.adopted_slots.get("m").map(|v| *v), Some(2));
        kill_all(&[ph]);

        // Three streams on two slots is demand under 2x capacity: the
        // standard window still applies.
        let sup = routing_sup(1);
        sup.mut_config(|c| c.adaptive_slots = true);
        let (mut inst, ph) = fake_instance("m", InstanceState::Ready, 3);
        Arc::get_mut(&mut inst).expect("sole owner").argv =
            vec!["llama-server".into(), "-np".into(), "2".into()];
        sup.instances.insert("m".into(), inst);
        for _ in 0..(SLOTS_STREAK_TICKS - 1) {
            sup.adaptive_slots_tick();
        }
        assert!(
            sup.adopted_slots.get("m").is_none(),
            "sub-double demand waits for the standard window"
        );
        sup.adaptive_slots_tick();
        assert_eq!(sup.adopted_slots.get("m").map(|v| *v), Some(3));
        kill_all(&[ph]);

        // Manual overlay slots exclude the model entirely.
        let sup = routing_sup(1);
        sup.mut_config(|c| c.adaptive_slots = true);
        sup.mut_config(|c| c.slots = 1);
        sup.mut_config(|c| {
            c.model_overrides.insert(
                "m".into(),
                ModelOverride {
                    slots: Some(1),
                    ..Default::default()
                },
            );
        });
        let (inst, ph) = fake_instance("m", InstanceState::Ready, 2);
        sup.instances.insert("m".into(), inst);
        for _ in 0..(SLOTS_STREAK_TICKS * 2) {
            sup.adaptive_slots_tick();
        }
        assert!(sup.adopted_slots.get("m").is_none());
        kill_all(&[ph]);
    }

    /// The adopted shape may not split the child's context below the
    /// planner's autofit floor: an 8k ctx caps growth at 2 slots however
    /// large the queued burst is.
    #[tokio::test]
    async fn unit__adaptive_slots__growth_stops_at_the_context_floor() {
        let sup = routing_sup(1);
        sup.mut_config(|c| c.adaptive_slots = true);
        let (mut inst, ph) = fake_instance("m", InstanceState::Ready, 4);
        Arc::get_mut(&mut inst).expect("sole owner").argv = vec![
            "llama-server".into(),
            "--ctx-size".into(),
            "8192".into(),
            "-np".into(),
            "1".into(),
        ];
        sup.instances.insert("m".into(), inst);
        sup.note_slot_pressure("m");
        sup.note_slot_pressure("m");
        for _ in 0..SLOTS_FAST_STREAK_TICKS {
            sup.adaptive_slots_tick();
        }
        assert_eq!(
            sup.adopted_slots.get("m").map(|v| *v),
            Some(2),
            "the burst asks for 3 slots; the ctx floor caps the shape at 2"
        );
        kill_all(&[ph]);
    }

    /// Growth is hardware-aware: the added slots cost the per-slot
    /// compute the planner charges, and a card without that much free
    /// VRAM refuses the growth (and teaches) instead of paying a failed
    /// respawn for the same answer.
    #[tokio::test]
    async fn unit__adaptive_slots__growth_needs_the_vram_headroom() {
        let sup = routing_sup(1);
        sup.mut_config(|c| c.adaptive_slots = true);
        let (mut inst, ph) = fake_instance("m", InstanceState::Ready, 4);
        Arc::get_mut(&mut inst).expect("sole owner").argv = vec![
            "llama-server".into(),
            "--ctx-size".into(),
            "32768".into(),
            "-np".into(),
            "1".into(),
        ];
        sup.instances.insert("m".into(), inst);
        // 32k ctx: one extra slot is charged 16k x 24 KiB = 384 MiB.
        assert_eq!(
            growth_mib(&["--ctx-size".to_string(), "32768".to_string()], 1, 2),
            384
        );
        *sup.census_cache.lock().expect("census cache lock") = Some((
            Instant::now(),
            hw_of(vec![gpu("dg", "NVIDIA GeForce RTX 4070", 8_188, 100)]),
        ));
        for _ in 0..(SLOTS_FAST_STREAK_TICKS * 2) {
            sup.adaptive_slots_tick();
        }
        assert!(
            sup.adopted_slots.get("m").is_none(),
            "100 MiB free cannot host the growth"
        );
        *sup.census_cache.lock().expect("census cache lock") = Some((
            Instant::now(),
            hw_of(vec![gpu("dg", "NVIDIA GeForce RTX 4070", 8_188, 6_000)]),
        ));
        for _ in 0..SLOTS_FAST_STREAK_TICKS {
            sup.adaptive_slots_tick();
        }
        assert_eq!(sup.adopted_slots.get("m").map(|v| *v), Some(2));
        kill_all(&[ph]);
    }

    /// Unloading a model parks its adopted shape in the burst memory,
    /// dated from the eviction, instead of leaving an adoption that a
    /// cold spawn hours later would inherit. A sibling that stays
    /// resident keeps the shape in service.
    #[tokio::test]
    async fn unit__evict__adopted_shape_parks_in_the_burst_memory() {
        let sup = routing_sup(1);
        let (mut inst, ph) = fake_instance("m", InstanceState::Ready, 0);
        Arc::get_mut(&mut inst).expect("sole owner").argv =
            vec!["llama-server".into(), "-np".into(), "4".into()];
        sup.instances.insert("m".to_string(), inst);
        sup.adopted_slots.insert("m".to_string(), 4);
        sup.evict("m").await.expect("evict");
        assert_eq!(
            sup.adopted_slots.get("m").map(|v| *v),
            None,
            "the adoption does not outlive the child that earned it"
        );
        assert_eq!(
            sup.burst_shape.get("m").map(|e| e.value().0),
            Some(4),
            "the eviction parks the shape, dated from now"
        );
        let mut overlay = ModelOverride::default();
        sup.seed_slots_from_history("m", &mut overlay);
        assert_eq!(overlay.slots, Some(4), "the next spawn re-seeds it");
        kill_all(&[ph]);

        let (sibling, ph_sibling) = fake_instance("m#1", InstanceState::Ready, 0);
        sup.instances.insert("m#1".to_string(), sibling);
        let (leaving, ph_leaving) = fake_instance("m", InstanceState::Ready, 0);
        sup.instances.insert("m".to_string(), leaving);
        sup.adopted_slots.insert("m".to_string(), 2);
        sup.evict("m").await.expect("evict beside a sibling");
        assert_eq!(
            sup.adopted_slots.get("m").map(|v| *v),
            Some(2),
            "a shape still serving a sibling is not parked"
        );
        sup.burst_shape
            .insert("narrowed".to_string(), (4, Instant::now()));
        let mut narrowed = ModelOverride {
            ctx: Some(8_192),
            ..Default::default()
        };
        sup.seed_slots_from_history("narrowed", &mut narrowed);
        assert_eq!(
            narrowed.slots, None,
            "a ctx lowered since would split below the planner's autofit floor"
        );
        kill_all(&[ph_sibling, ph_leaving]);

        let (reshaping, ph_reshaping) = fake_instance("r", InstanceState::Ready, 0);
        sup.instances.insert("r".to_string(), reshaping);
        sup.adopted_slots.insert("r".to_string(), 3);
        sup.reshape_queue.insert("r".to_string(), "r".to_string());
        sup.evict("r").await.expect("evict inside a reshape");
        assert_eq!(
            sup.adopted_slots.get("r").map(|v| *v),
            Some(3),
            "a reshape evicts its own model to respawn it at the adopted count"
        );
        kill_all(&[ph_reshaping]);
    }

    /// The reshape gate's inert contract: no census (headless), no
    /// resident, or a resident whose row carries no readable metadata
    /// must all judge "proceed" - the defer path needs a derivable
    /// pinned shape and a live census to refuse it. The refusing
    /// arithmetic itself is pinned by the `kv_ladder_fits` matrix in
    /// the gateway's `num_ctx` preflight tests; the defer wiring is
    /// proven live (the lane-a-v4 co-tenancy episode on 2026-11-30:
    /// a resident kept serving while the respawn would have refused).
    #[tokio::test]
    #[allow(non_snake_case)]
    async fn unit__reshape_gate__inert_paths_keep_todays_reshape_behavior() {
        let (sup, _root) = gpu_sup();
        let (resident, ph) = fake_instance("m", InstanceState::Ready, 0);
        sup.instances.insert("m".to_string(), resident);
        // Fabricated row: no metadata file behind `path`, so the shape
        // is not derivable - proceed regardless of census state.
        assert!(
            !sup.reshape_respawn_would_refuse("m", "m"),
            "an underivable shape must not defer the reshape"
        );
        // Nothing resident: there is no healthy child to protect.
        assert!(
            !sup.reshape_respawn_would_refuse("m", "ghost"),
            "a missing resident must not defer the reshape"
        );
        kill_all(&[ph]);
    }

    /// A spawn inside the quiet-decay window starts at the shape the
    /// last burst earned; outside it, or where the user or the policy
    /// owns the shape, history stays out of the way.
    #[tokio::test]
    async fn unit__seed_slots_from_history__starts_at_the_last_burst_shape() {
        let sup = routing_sup(1);
        let window = sup.reaper_interval.saturating_mul(SLOTS_DECAY_TICKS);
        sup.burst_shape
            .insert("fresh".to_string(), (4, Instant::now()));
        let mut fresh = ModelOverride::default();
        sup.seed_slots_from_history("fresh", &mut fresh);
        assert_eq!(fresh.slots, Some(4));
        assert_eq!(
            sup.adopted_slots.get("fresh").map(|v| *v),
            Some(4),
            "a seeded spawn is an adoption: quiet decay owns the way back"
        );
        let mut stale = ModelOverride::default();
        sup.burst_shape.insert(
            "stale".to_string(),
            (
                4,
                Instant::now()
                    .checked_sub(window.saturating_add(Duration::from_secs(1)))
                    .unwrap(),
            ),
        );
        sup.seed_slots_from_history("stale", &mut stale);
        assert_eq!(
            stale.slots, None,
            "a burst older than the decay window is history"
        );
        sup.burst_shape
            .insert("other".to_string(), (4, Instant::now()));
        sup.mut_config(|c| c.slots_policy = blazar_core::config::SlotsPolicy::Capacity);
        let mut capacity = ModelOverride::default();
        sup.seed_slots_from_history("other", &mut capacity);
        assert_eq!(capacity.slots, None);
        sup.mut_config(|c| c.slots_policy = blazar_core::config::SlotsPolicy::Demand);
        sup.mut_config(|c| c.adaptive_slots = false);
        let mut off = ModelOverride::default();
        sup.seed_slots_from_history("other", &mut off);
        assert_eq!(off.slots, None);
        sup.mut_config(|c| c.adaptive_slots = true);
        let mut pinned = ModelOverride {
            slots: Some(2),
            ..Default::default()
        };
        sup.seed_slots_from_history("other", &mut pinned);
        assert_eq!(pinned.slots, Some(2), "a manual pin is sovereign");
    }

    /// Default-on must stay inert without sustained pressure: an idle
    /// `Ready` instance never adopts, even with `adaptive_slots` enabled.
    #[tokio::test]
    async fn unit__adaptive_slots__no_load_pressure_never_adopts() {
        let sup = routing_sup(1); // routing_sup builds Config::default(): adaptive_slots = true
        let (inst, ph) = fake_instance("m", InstanceState::Ready, 2);
        sup.instances.insert("m".into(), inst);
        for _ in 0..(SLOTS_STREAK_TICKS * 2) {
            sup.adaptive_slots_tick();
        }
        assert_eq!(sup.adopted_slots.len(), 0);
        kill_all(&[ph]);
    }

    /// [`slot_cap`] resolution order: adopted > live argv `-np` > explicit
    /// config > modest auto default. A stale hardcoded auto cap would
    /// silently defeat an adopted reshape (live-caught 2026-09-12).
    #[tokio::test]
    async fn unit__slot_cap__adopted_argv_config_default_resolution() {
        let sup = routing_sup(1);
        // No instance, config slots=0 (auto): modest default.
        assert_eq!(sup.slot_cap("m"), 4);
        // Live child argv is the source of truth once spawned.
        let (mut inst, ph) = fake_instance("m", InstanceState::Ready, 0);
        Arc::get_mut(&mut inst).expect("sole owner").argv =
            vec!["llama-server".into(), "-np".into(), "4".into()];
        sup.instances.insert("m".to_string(), inst);
        assert_eq!(sup.slot_cap("m"), 4);
        // Adoption wins over the argv shape (the respawn carries it).
        sup.adopted_slots.insert("m".to_string(), 6);
        assert_eq!(sup.slot_cap("m"), 6);
        // Replica keys of the same model resolve identically.
        assert_eq!(sup.slot_cap("m#1"), 6);
        sup.adopted_slots.remove("m");
        kill_all(&[ph]);
        // A manual overlay pin caps admission even before any child
        // exists (slot-less engines emit no parallel flag): the pin
        // shaped the spawn, so admitting past it would queue requests
        // engine-side where the gateway cannot see them.
        let pinned_sup = {
            let mut s = routing_sup(1);
            let mut config = blazar_core::config::Config::default();
            config.model_overrides.insert(
                "pinned".to_string(),
                ModelOverride {
                    slots: Some(2),
                    ..Default::default()
                },
            );
            s.config = ConfigHandle::new(config);
            s
        };
        assert_eq!(pinned_sup.slot_cap("pinned"), 2);
    }

    /// Decay rule: an adopted shape (np6 over a natural np4) survives
    /// 29 fully-quiet ticks untouched, then the 30th removes the
    /// adoption and queues the reshape back to the natural shape.
    /// Saturation mid-window resets the decay count.
    #[tokio::test]
    async fn unit__adaptive_slots__quiet_decay_restores_natural_shape() {
        let sup = routing_sup(1);
        sup.mut_config(|c| c.adaptive_slots = true);
        sup.adopted_slots.insert("m".to_string(), 6);
        let (mut inst, ph) = fake_instance("m", InstanceState::Ready, 0);
        Arc::get_mut(&mut inst).expect("sole owner").argv =
            vec!["llama-server".into(), "-np".into(), "4".into()];
        sup.instances.insert("m".to_string(), inst);
        for _ in 0..(SLOTS_DECAY_TICKS - 1) {
            sup.adaptive_slots_tick();
        }
        assert!(sup.adopted_slots.get("m").is_some());
        assert!(sup.reshape_queue.get("m").is_none());
        // One more quiet tick crosses the threshold.
        sup.adaptive_slots_tick();
        assert!(sup.adopted_slots.get("m").is_none());
        assert!(sup.reshape_queue.get("m").is_some());
        // Mid-window saturation resets the count: re-adopt, then verify
        // a short quiet stretch does NOT decay again.
        sup.reshape_queue.remove("m");
        sup.adopted_slots.insert("m".to_string(), 6);
        sup.note_slot_pressure("m");
        sup.adaptive_slots_tick();
        sup.slot_pressure.remove("m");
        for _ in 0..10 {
            sup.adaptive_slots_tick();
        }
        assert!(sup.adopted_slots.get("m").is_some());
        kill_all(&[ph]);
    }

    /// 2026-09-12 live-proven: admission caps engine in-flight at the
    /// slot count, so queue-wait pressure (gateway `AllSlotsBusy` reports)
    /// is the reachable saturation signal. The pressure is a GAUGE: two
    /// parked requests stay visible on every tick (no per-tick drain),
    /// six saturated ticks adopt even though `in-flight` never exceeds
    /// the shape, and releasing the gauge resets the streak.
    #[tokio::test]
    async fn unit__adaptive_slots__admission_pressure_adopts_without_inflight_excess() {
        let sup = routing_sup(1);
        sup.mut_config(|c| c.adaptive_slots = true);
        sup.mut_config(|c| c.slots = 0);
        let (mut inst, ph) = fake_instance("m", InstanceState::Ready, 4);
        Arc::get_mut(&mut inst).expect("sole owner").argv =
            vec!["llama-server".into(), "-np".into(), "4".into()];
        sup.instances.insert("m".into(), inst);
        // two requests enter the admission queue and STAY parked
        sup.note_slot_pressure("m");
        sup.note_slot_pressure("m");
        for _ in 0..SLOTS_STREAK_TICKS {
            sup.adaptive_slots_tick();
        }
        // Demand-sized adoption (2026-09-24): the parked-waiter gauge is
        // the step, so two parked requests move the shape 4 -> 6 directly
        // instead of the old fixed +1 (which needed one streak per slot).
        assert_eq!(sup.adopted_slots.get("m").map(|v| *v), Some(6));
        assert_eq!(
            sup.reshape_queue.get("m").map(|v| v.value().clone()),
            Some("m".to_string())
        );
        // gauge release: the queued demand leaving must clear the signal
        sup.note_slot_pressure_release("m");
        sup.note_slot_pressure_release("m");
        assert!(sup.slot_pressure.get("m").is_none());
        kill_all(&[ph]);
    }

    /// Minimal valid GGUF v3 the reshape-respawn path can parse: a
    /// qwen3 text model with the fields the profile builder reads
    /// (same KV set the gateway e2e harness proves against the full
    /// spawn pipeline). Zero tensors, header KVs only.
    fn write_minimal_qwen3_gguf(path: &std::path::Path) {
        let pstr = |s: &str| -> Vec<u8> {
            let mut v = (s.len() as u64).to_le_bytes().to_vec();
            v.extend_from_slice(s.as_bytes());
            v
        };
        let mut b: Vec<u8> = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        let kvs: Vec<(&str, u32, Vec<u8>)> = vec![
            ("general.architecture", 8, pstr("qwen3")),
            ("qwen3.block_count", 4, 28u32.to_le_bytes().to_vec()),
            ("qwen3.context_length", 4, 40_960u32.to_le_bytes().to_vec()),
            ("qwen3.head_count", 4, 16u32.to_le_bytes().to_vec()),
            ("qwen3.head_count_kv", 4, 8u32.to_le_bytes().to_vec()),
            ("qwen3.embedding_length", 4, 1024u32.to_le_bytes().to_vec()),
        ];
        b.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (k, t, v) in kvs {
            b.extend_from_slice(&(k.len() as u64).to_le_bytes());
            b.extend_from_slice(k.as_bytes());
            b.extend_from_slice(&t.to_le_bytes());
            b.extend_from_slice(&v);
        }
        std::fs::write(path, b).expect("write gguf fixture");
    }

    /// 2026-09-24 graceful drain: the reshape must not kill live streams,
    /// but it must also not wait for a GLOBAL idle that sustained load
    /// never produces (live receipt: 20260924-all-engines, flat 39 t/s
    /// at C=8 for the whole campaign because the drain skipped every
    /// tick). Busy tick sets the draining mark (the admission gate then
    /// parks new requests); once in-flight reaches 0 the drain reshapes,
    /// 2026-11-28 drain-bound fix: every busy drain used to overwrite
    /// the parking mark with a fresh instant, so the 90 s starvation
    /// bound could never trip outside a test. The first busy observation
    /// must date the episode.
    #[tokio::test]
    async fn unit__adaptive_slots__busy_drains_keep_the_first_parking_instant() {
        let sup = routing_sup(1);
        let (inst, ph) = fake_instance("m", InstanceState::Ready, 1);
        sup.instances.insert("m".into(), inst);
        sup.reshape_queue.insert("m".to_string(), "m".to_string());
        sup.drain_reshape_queue().await;
        let ReshapeDrain::Parking(first) = *sup.reshape_draining.get("m").expect("parking") else {
            panic!("a busy lane parks");
        };
        tokio::time::sleep(Duration::from_millis(20)).await;
        sup.drain_reshape_queue().await;
        let ReshapeDrain::Parking(again) = *sup.reshape_draining.get("m").expect("parking") else {
            panic!("a busy lane stays parked");
        };
        assert_eq!(
            again, first,
            "a busy drain must not restart the parking clock"
        );
        kill_all(&[ph]);
    }

    /// 2026-11-28 drain-phase fix: once an episode cut over, admissions
    /// are open by decision - a later busy drain must not re-park them.
    #[tokio::test]
    async fn unit__adaptive_slots__cutover_is_never_re_parked() {
        let sup = routing_sup(1);
        let (inst, ph) = fake_instance("m", InstanceState::Ready, 1);
        sup.instances.insert("m".into(), inst);
        sup.reshape_queue.insert("m".to_string(), "m".to_string());
        sup.reshape_draining
            .insert("m".to_string(), ReshapeDrain::Cutover);
        sup.drain_reshape_queue().await;
        assert!(
            matches!(
                *sup.reshape_draining.get("m").expect("drain mark"),
                ReshapeDrain::Cutover
            ),
            "a cut-over episode must stay cut over"
        );
        kill_all(&[ph]);
    }

    /// 2026-11-28 quiesce trigger: the stream that makes a lane idle
    /// nudges the reaper only when a reshape is queued for it.
    #[tokio::test]
    async fn unit__end_request__idle_lane_with_a_queued_reshape_nudges_the_reaper() {
        let quiet = routing_sup(1);
        let (inst, ph) = fake_instance("m", InstanceState::Ready, 1);
        quiet.instances.insert("m".into(), inst);
        quiet.end_request("m");
        assert!(
            tokio::time::timeout(Duration::from_millis(50), quiet.reshape_nudge.notified())
                .await
                .is_err(),
            "nothing is queued, so there is nothing to drain"
        );
        let sup = routing_sup(1);
        let (inst, ph2) = fake_instance("m", InstanceState::Ready, 1);
        sup.instances.insert("m".into(), inst);
        sup.reshape_queue.insert("m".to_string(), "m".to_string());
        sup.end_request("m");
        assert!(
            tokio::time::timeout(Duration::from_millis(50), sup.reshape_nudge.notified())
                .await
                .is_ok(),
            "the lane went idle with a queued reshape: the reaper must wake"
        );
        kill_all(&[ph, ph2]);
    }

    /// 2026-11-28 quiesce timing: with the reaper running, the last live
    /// stream of a model with a queued reshape lands the reshape within
    /// the drain pass instead of waiting for the next 10 s tick. Live
    /// receipt: 8 of the 28 s a parked request waited were that gap.
    #[tokio::test]
    async fn unit__adaptive_slots__idle_stream_nudges_the_reaper_to_reshape_at_quiesce() {
        let sup = Arc::new(routing_sup(1));
        sup.mut_config(|c| c.adaptive_slots = true);
        let model_path = sup.dirs.data_dir.join("models").join("m-q4_0.gguf");
        std::fs::create_dir_all(model_path.parent().unwrap()).unwrap();
        write_minimal_qwen3_gguf(&model_path);
        blazar_core::Store::open(&sup.dirs)
            .unwrap()
            .upsert_model(&blazar_core::ModelRow {
                name: "m".into(),
                repo: "m".into(),
                quant: "Q4_0".into(),
                path: model_path.to_string_lossy().into_owned(),
                bytes: 1,
                sha256: None,
                mmproj_path: None,
                components: vec![],
                shards: 1,
                arch: None,
                params: None,
                ctx_train: None,
                pulled_at: 0,
                last_used_at: 0,
                license: None,
            })
            .unwrap();
        let (mut inst, ph) = fake_instance("m", InstanceState::Ready, 2);
        Arc::get_mut(&mut inst).expect("sole owner").argv =
            vec!["llama-server".into(), "-np".into(), "1".into()];
        sup.instances.insert("m".into(), inst);
        sup.adopted_slots.insert("m".to_string(), 4);
        sup.reshape_queue.insert("m".to_string(), "m".to_string());
        let mut rx = sup.bus.subscribe();
        sup.drain_reshape_queue().await;
        assert!(sup.is_reshaping("m"));
        let reaper = sup.clone().spawn_reaper();
        // Two live streams end back to back; only the second one makes
        // the lane idle.
        sup.end_request("m");
        assert!(
            sup.is_reshaping("m"),
            "a live stream keeps the drain parked"
        );
        sup.end_request("m");
        // The quiesce reshape must beat the reaper tick on unix; windows
        // CI's process control (taskkill plus a cold respawn attempt per
        // drain) runs seconds behind, so the budget widens there while
        // the asserted mechanism - nudge, not tick - stays the same.
        #[cfg(windows)]
        let reshape_budget = Duration::from_secs(30);
        #[cfg(not(windows))]
        let reshape_budget = Duration::from_secs(5);
        let reshaped = tokio::time::timeout(reshape_budget, async {
            loop {
                match rx.try_recv() {
                    Ok(BlazarEvent::SlotsReshaped { .. }) => break,
                    Ok(_) => {}
                    Err(tokio::sync::broadcast::error::TryRecvError::Empty) => {
                        tokio::time::sleep(Duration::from_millis(20)).await;
                    }
                    Err(e) => panic!("event bus: {e}"),
                }
            }
        })
        .await;
        reaper.abort();
        assert!(
            reshaped.is_ok(),
            "the reshape must land at quiesce without waiting for the reaper tick"
        );
        assert!(sup.reshape_queue.get("m").is_none());
        sup.instances
            .get("m")
            .expect("respawned instance")
            .child
            .lock()
            .await
            .kill()
            .await
            .expect("kill respawned child");
        kill_all(&[ph]);
    }

    /// clears the mark, and publishes `SlotsReshaped`.
    #[tokio::test]
    async fn unit__adaptive_slots__drain_holds_while_busy_then_reshapes_at_idle() {
        let sup = routing_sup(1);
        sup.mut_config(|c| c.adaptive_slots = true);
        // The reshape respawns through the real spawn path, which
        // resolves the model row from the store and reads its GGUF
        // metadata (FakeEngine supplies the child itself): seed a
        // minimal valid qwen3 GGUF so read_model_meta parses.
        let model_path = sup.dirs.data_dir.join("models").join("m-q4_0.gguf");
        std::fs::create_dir_all(model_path.parent().unwrap()).unwrap();
        write_minimal_qwen3_gguf(&model_path);
        blazar_core::Store::open(&sup.dirs)
            .unwrap()
            .upsert_model(&blazar_core::ModelRow {
                name: "m".into(),
                repo: "m".into(),
                quant: "Q4_0".into(),
                path: model_path.to_string_lossy().into_owned(),
                bytes: 1,
                sha256: None,
                mmproj_path: None,
                components: vec![],
                shards: 1,
                arch: None,
                params: None,
                ctx_train: None,
                pulled_at: 0,
                last_used_at: 0,

                license: None,
            })
            .unwrap();
        let (mut inst, ph) = fake_instance("m", InstanceState::Ready, 2);
        Arc::get_mut(&mut inst).expect("sole owner").argv =
            vec!["llama-server".into(), "-np".into(), "1".into()];
        sup.instances.insert("m".into(), inst);
        sup.adopted_slots.insert("m".to_string(), 4);
        sup.reshape_queue.insert("m".to_string(), "m".to_string());
        let mut rx = sup.bus.subscribe();
        // busy: hold admissions, keep the queue entry, keep the adoption
        sup.drain_reshape_queue().await;
        assert!(sup.is_reshaping("m"));
        assert!(sup.reshape_queue.get("m").is_some());
        assert_eq!(sup.adopted_slots.get("m").map(|v| *v), Some(4));
        // streams finish: the very next drain tick must reshape
        sup.instances
            .get("m")
            .expect("instance")
            .in_flight
            .store(0, Ordering::SeqCst);
        sup.drain_reshape_queue().await;
        assert!(!sup.is_reshaping("m"));
        assert!(sup.reshape_queue.get("m").is_none());
        assert_eq!(
            sup.adopted_slots.get("m").map(|v| *v),
            Some(4),
            "the drain reshapes; decay still owns un-adopting"
        );
        // evict publishes InstanceStateChanged first; SlotsReshaped follows
        let mut reshaped = None;
        for _ in 0..4 {
            match rx.try_recv() {
                Ok(BlazarEvent::SlotsReshaped { model, slots }) => {
                    reshaped = Some((model, slots));
                    break;
                }
                Ok(_) => {}
                Err(_) => break,
            }
        }
        match reshaped {
            Some((model, slots)) => {
                assert_eq!(model, "m");
                assert_eq!(slots, 4);
            }
            None => panic!("expected SlotsReshaped after the idle drain"),
        }
        // The reshape ran the real respawn path: the live instance now
        // owns a fresh sleeper child. Reap it so the test leaves no
        // orphan behind (kill_all covers only fabricated originals).
        sup.instances
            .get("m")
            .expect("respawned instance")
            .child
            .lock()
            .await
            .kill()
            .await
            .expect("kill respawned child");
        kill_all(&[ph]);
    }

    /// 2026-09-24 anti-thrash: parked waiters hold in-flight at 0 for the
    /// whole drain window, which the pre-guard decay would have read as
    /// sustained quiet and reshaped BACK to the natural shape while the
    /// demand was still queued. With the guard, the quiet streak cannot
    /// fire while the reshape is pending or draining.
    #[tokio::test]
    async fn unit__adaptive_slots__decay_blocked_while_reshape_pending_or_draining() {
        let sup = routing_sup(1);
        sup.mut_config(|c| c.adaptive_slots = true);
        let (inst, ph) = fake_instance("m", InstanceState::Ready, 0);
        sup.instances.insert("m".into(), inst);
        sup.adopted_slots.insert("m".to_string(), 6);
        // pending entry (never drained)
        sup.reshape_queue.insert("m".to_string(), "m".to_string());
        for _ in 0..(SLOTS_DECAY_TICKS + 5) {
            sup.adaptive_slots_tick();
        }
        assert_eq!(
            sup.adopted_slots.get("m").map(|v| *v),
            Some(6),
            "quiet streak must not decay while a reshape is pending"
        );
        // draining mark alone (queue already consumed) blocks too
        sup.reshape_queue.remove("m");
        sup.reshape_draining.insert(
            "m".to_string(),
            ReshapeDrain::Parking(std::time::Instant::now()),
        );
        for _ in 0..(SLOTS_DECAY_TICKS + 5) {
            sup.adaptive_slots_tick();
        }
        assert_eq!(
            sup.adopted_slots.get("m").map(|v| *v),
            Some(6),
            "quiet streak must not decay mid-drain"
        );
        // clear both: a full fresh quiet streak may decay again (the
        // guarded ticks above never entered the decay branch, so the
        // streak counter starts from zero here)
        sup.reshape_draining.remove("m");
        for _ in 0..(SLOTS_DECAY_TICKS + 2) {
            sup.adaptive_slots_tick();
        }
        assert!(sup.adopted_slots.get("m").is_none());
        kill_all(&[ph]);
    }

    /// 2026-09-24 demand sizing: the parked-waiter gauge sizes the
    /// adoption step so one streak reaches the demanded shape (C=8 on a
    /// 1-slot child parks 7) - and the adoption cap bounds it.
    #[tokio::test]
    async fn unit__adaptive_slots__demand_sized_adoption_capped_at_ceiling() {
        let sup = routing_sup(1);
        sup.mut_config(|c| c.adaptive_slots = true);
        sup.mut_config(|c| c.slots = 0);
        let (mut inst, ph) = fake_instance("m", InstanceState::Ready, 1);
        Arc::get_mut(&mut inst).expect("sole owner").argv =
            vec!["llama-server".into(), "-np".into(), "1".into()];
        sup.instances.insert("m".into(), inst);
        for _ in 0..20 {
            sup.note_slot_pressure("m");
        }
        for _ in 0..SLOTS_STREAK_TICKS {
            sup.adaptive_slots_tick();
        }
        assert_eq!(
            sup.adopted_slots.get("m").map(|v| *v),
            Some(SLOTS_ADOPT_CAP),
            "20 parked waiters on a 1-slot child must adopt straight to the cap"
        );
        kill_all(&[ph]);
    }

    /// 2026-09-12 generalization: capacity-shaped auto spawns (child
    /// argv carries `-np 4`, config slots = 0) must earn bumps too -
    /// the old `effective == 1` guard left the default shape inert.
    /// Saturation at in-flight 5 > 4 slots adopts 5 and queues the
    /// reshape respawn.
    #[tokio::test]
    async fn unit__adaptive_slots__auto_shape_saturation_adopts_and_queues() {
        let sup = routing_sup(1);
        sup.mut_config(|c| c.adaptive_slots = true);
        sup.mut_config(|c| c.slots = 0); // auto: the argv is the source of truth
        let (mut inst, ph) = fake_instance("m", InstanceState::Ready, 5);
        Arc::get_mut(&mut inst).expect("sole owner").argv = vec![
            "llama-server".into(),
            "-np".into(),
            "4".into(),
            "--ctx-size".into(),
            "65536".into(),
        ];
        sup.instances.insert("m".into(), inst);
        for _ in 0..SLOTS_STREAK_TICKS {
            sup.adaptive_slots_tick();
        }
        assert_eq!(sup.adopted_slots.get("m").map(|v| *v), Some(5));
        assert_eq!(
            sup.reshape_queue.get("m").map(|v| v.value().clone()),
            Some("m".to_string())
        );
        kill_all(&[ph]);
    }

    /// Live receipt 2026-09-29 (reshape campaign + controlled repro):
    /// under sustained gated 8-stream load the pressure gauge oscillates
    /// at request granularity - sampled across 10s ticks it read
    /// 4,0,4,1,4,0,3,1 - and every dipped tick reset the streak, so a
    /// child pinned at `in_flight` == `slots` NEVER reached 6 consecutive
    /// saturated ticks. The demand latch keeps a capacity-pinned child
    /// saturated while pressure was noted within two tick windows, and
    /// the latched max sizes the adoption step to the window PEAK - a
    /// dip caught at the adoption tick must not shrink the step.
    #[tokio::test]
    async fn unit__adaptive_slots__gauge_dip_does_not_reset_streak() {
        let sup = routing_sup(1);
        sup.mut_config(|c| c.adaptive_slots = true);
        sup.mut_config(|c| c.slots = 0);
        let (mut inst, ph) = fake_instance("m", InstanceState::Ready, 4);
        Arc::get_mut(&mut inst).expect("sole owner").argv =
            vec!["llama-server".into(), "-np".into(), "4".into()];
        sup.instances.insert("m".into(), inst);
        // Even ticks: four waiters park (each park climbs the gauge, so
        // the latch records the peak 4). Odd ticks: completions drain
        // the gauge for a sub-second window before the freed workers'
        // next requests re-park - the 10s sampler catches the dip.
        for i in 0..(SLOTS_STREAK_TICKS - 1) as usize {
            if i % 2 == 0 {
                for _ in 0..4 {
                    sup.note_slot_pressure("m");
                }
            } else {
                for _ in 0..4 {
                    sup.note_slot_pressure_release("m");
                }
            }
            sup.adaptive_slots_tick();
        }
        // Adoption tick catches a dip: only 3 waiters are parked at the
        // sample; the window peak was 4.
        for _ in 0..4 {
            sup.note_slot_pressure_release("m");
        }
        for _ in 0..3 {
            sup.note_slot_pressure("m");
        }
        sup.adaptive_slots_tick();
        assert_eq!(
            sup.adopted_slots.get("m").map(|v| *v),
            Some(8),
            "streak must survive gauge dips; step sizes off the window PEAK (4 + 4, cap 8)"
        );
        kill_all(&[ph]);
    }

    /// D1 burst fast-path: a window peak of >= 2x the effective slots is
    /// demand-attested, so 2 saturated ticks adopt (the 6-tick window
    /// used to outlast sub-minute bursts - C4 0.56x/C8 0.61x queueing,
    /// slot reprovisioning spike, 2026-10-29). The cooldown map records
    /// the fast adoption.
    #[tokio::test]
    async fn unit__adaptive_slots__burst_fast_path_adopts_at_two_ticks() {
        let sup = routing_sup(1);
        sup.mut_config(|c| c.adaptive_slots = true);
        sup.mut_config(|c| c.slots = 0);
        let (mut inst, ph) = fake_instance("m", InstanceState::Ready, 1);
        Arc::get_mut(&mut inst).expect("sole owner").argv =
            vec!["llama-server".into(), "-np".into(), "1".into()];
        sup.instances.insert("m".into(), inst);
        // Two waiters park on a 1-slot child: peak 2 >= 2x1.
        sup.note_slot_pressure("m");
        sup.note_slot_pressure("m");
        sup.adaptive_slots_tick();
        assert!(
            sup.adopted_slots.get("m").is_none(),
            "one tick short of the fast threshold"
        );
        sup.adaptive_slots_tick();
        assert_eq!(
            sup.adopted_slots.get("m").map(|v| *v),
            Some(3),
            "burst peak 2x effective must adopt at tick 2 with a demand-sized step (1 + 2)"
        );
        assert!(
            sup.fast_adopted_at.get("m").is_some(),
            "fast adoption starts the cooldown window"
        );
        kill_all(&[ph]);
    }

    /// D1 anti-flap: inside the cooldown a fresh burst is demoted to the
    /// standard 6-tick streak (the reshape has not landed yet - stacking
    /// a second bump before the first is testable would overshoot).
    #[tokio::test]
    async fn unit__adaptive_slots__fast_path_cooldown_demotes_to_standard_window() {
        let sup = routing_sup(1);
        sup.mut_config(|c| c.adaptive_slots = true);
        sup.mut_config(|c| c.slots = 0);
        let (mut inst, ph) = fake_instance("m", InstanceState::Ready, 1);
        Arc::get_mut(&mut inst).expect("sole owner").argv =
            vec!["llama-server".into(), "-np".into(), "1".into()];
        sup.instances.insert("m".into(), inst);
        // First burst: fast adoption to 3, cooldown armed.
        sup.note_slot_pressure("m");
        sup.note_slot_pressure("m");
        sup.adaptive_slots_tick();
        sup.adaptive_slots_tick();
        assert_eq!(sup.adopted_slots.get("m").map(|v| *v), Some(3));
        // The reshape landed; the same burst keeps queueing. The gauge
        // already sits at 2 - four more parks push the window peak to 6
        // >= 2x3, so ONLY the cooldown can demote this to the standard
        // window (a broken cooldown would adopt 3 + 6 = 9 at tick 2).
        for _ in 0..4 {
            sup.note_slot_pressure("m");
        }
        for _ in 0..SLOTS_FAST_STREAK_TICKS {
            sup.adaptive_slots_tick();
        }
        assert!(
            sup.adopted_slots.get("m").map(|v| *v) == Some(3),
            "cooldown demotes the streak to the standard window - no fast re-adopt"
        );
        assert!(
            sup.busy_streak.get(&"m".to_string()).map(|v| *v.value())
                == Some(SLOTS_FAST_STREAK_TICKS),
            "the standard streak is counting from the demoted threshold"
        );
        kill_all(&[ph]);
    }

    /// D1 boundary: a peak below 2x effective keeps the standard 6-tick
    /// window (the fast path is a burst shortcut, not a lower bar).
    #[tokio::test]
    async fn unit__adaptive_slots__sub_double_peak_keeps_standard_window() {
        let sup = routing_sup(1);
        sup.mut_config(|c| c.adaptive_slots = true);
        sup.mut_config(|c| c.slots = 0);
        let (mut inst, ph) = fake_instance("m", InstanceState::Ready, 0);
        Arc::get_mut(&mut inst).expect("sole owner").argv =
            vec!["llama-server".into(), "-np".into(), "2".into()];
        sup.instances.insert("m".into(), inst);
        // Peak 3 < 2x2: standard path.
        for _ in 0..3 {
            sup.note_slot_pressure("m");
        }
        for _ in 0..SLOTS_FAST_STREAK_TICKS {
            sup.adaptive_slots_tick();
        }
        assert!(
            sup.adopted_slots.get("m").is_none(),
            "peak below 2x effective must NOT take the fast path"
        );
        for _ in 0..(SLOTS_STREAK_TICKS - SLOTS_FAST_STREAK_TICKS) {
            sup.adaptive_slots_tick();
        }
        assert_eq!(
            sup.adopted_slots.get("m").map(|v| *v),
            Some(5),
            "standard window adopts with the demand-sized step (2 + 3)"
        );
        assert!(
            sup.fast_adopted_at.get("m").is_none(),
            "standard adoptions do not arm the fast cooldown"
        );
        kill_all(&[ph]);
    }

    /// D3 starvation bound: a busy instance parks admissions while the
    /// reshape waits for streams to drain - but a parking floor longer
    /// than the bound costs more tail latency than the reshape
    /// recovers. A backdated mark trips the cutover (admissions reopen,
    /// `is_reshaping` goes false), and a LATER larger adoption re-arms a
    /// fresh parking budget for the bigger shape.
    #[tokio::test]
    async fn unit__adaptive_slots__drain_bound_trips_cutover_opens_gate() {
        let sup = routing_sup(1);
        sup.mut_config(|c| c.adaptive_slots = true);
        sup.mut_config(|c| c.slots = 0);
        let (mut inst, ph) = fake_instance("m", InstanceState::Ready, 2);
        Arc::get_mut(&mut inst).expect("sole owner").argv =
            vec!["llama-server".into(), "-np".into(), "1".into()];
        sup.instances.insert("m".into(), inst);
        let mut rx = sup.bus.subscribe();
        // Burst-adopt to 3 (fast path) and queue the reshape.
        sup.note_slot_pressure("m");
        sup.note_slot_pressure("m");
        sup.adaptive_slots_tick();
        sup.adaptive_slots_tick();
        assert_eq!(sup.adopted_slots.get("m").map(|v| *v), Some(3));
        // Busy child: the drain parks admissions instead of reshaping.
        sup.drain_reshape_queue().await;
        assert!(sup.is_reshaping("m"), "first busy drain marks Parking");
        // Backdate the mark past the bound: the next drain must cut over.
        sup.reshape_draining.insert(
            "m".to_string(),
            ReshapeDrain::Parking(
                std::time::Instant::now()
                    .checked_sub(SLOTS_DRAIN_BOUND + Duration::from_secs(1))
                    .expect("backdated mark stays within Instant range"),
            ),
        );
        sup.drain_reshape_queue().await;
        assert!(!sup.is_reshaping("m"), "cutover reopens the admission gate");
        assert!(matches!(
            sup.reshape_draining.get("m").map(|m| *m.value()),
            Some(ReshapeDrain::Cutover)
        ));
        let mut cut_over = None;
        for _ in 0..4 {
            match rx.try_recv() {
                Ok(BlazarEvent::SlotsDrainCutover { model, waited_secs }) => {
                    cut_over = Some((model, waited_secs));
                    break;
                }
                Ok(_) => {}
                Err(_) => break,
            }
        }
        match cut_over {
            Some((model, waited_secs)) => {
                assert_eq!(model, "m");
                assert!(waited_secs >= SLOTS_DRAIN_BOUND.as_secs());
            }
            None => panic!("expected SlotsDrainCutover after the bound trips"),
        }
        // A later larger adoption re-arms the budget: the cutover
        // episode earns a fresh parking window for its bigger shape.
        for _ in 0..4 {
            sup.note_slot_pressure("m");
        }
        for _ in 0..SLOTS_STREAK_TICKS {
            sup.adaptive_slots_tick();
        }
        assert_eq!(
            sup.adopted_slots.get("m").map(|v| *v),
            Some(9),
            "the post-cutover adoption sizes off the window peak (3 + 6)"
        );
        assert!(
            sup.reshape_draining.get("m").is_none(),
            "adoption re-arms the drain budget"
        );
        // The re-armed episode parks fresh on its next busy drain.
        sup.drain_reshape_queue().await;
        assert!(matches!(
            sup.reshape_draining.get("m").map(|m| *m.value()),
            Some(ReshapeDrain::Parking(_))
        ));
        assert!(sup.is_reshaping("m"));
        kill_all(&[ph]);
    }

    /// D5 sampler: notes route by residual concurrency (0 = solo class,
    /// n > 0 = loaded at depth n+1) and the ratio needs BOTH classes
    /// fresh - a half-empty or stale sampler stands the gate down.
    #[test]
    fn unit__decode_scaling__class_routing_and_freshness() {
        let sup = routing_sup(1);
        // Solo sample: 100 t/s with 0 other streams; loaded: 60 t/s with
        // 1 other (depth 2 - the noter itself is the +1; see the router
        // doc and `proxy::others_peak`).
        sup.note_model_throughput("zeta", 100, 1.0, 0);
        sup.note_model_throughput("zeta", 60, 1.0, 1);
        let ratio = sup
            .decode_scaling_ratio("zeta")
            .expect("both classes sampled");
        assert!((ratio - 1.2).abs() < 1e-9, "60*2/100 = 1.2, got {ratio}");
        let (solo, loaded, conc) = sup.decode_scaling_detail("zeta");
        assert!((solo - 100.0).abs() < 1e-9);
        assert!((loaded - 60.0).abs() < 1e-9);
        assert!((conc - 2.0).abs() < 1e-9);
        // Half-empty sampler: solo-only never saw the loaded class.
        sup.note_model_throughput("solo-only", 100, 1.0, 0);
        assert!(sup.decode_scaling_ratio("solo-only").is_none());
        // Stale solo sample: the fresh window expires the evidence.
        sup.note_model_throughput("stale", 100, 1.0, 0);
        sup.note_model_throughput("stale", 60, 1.0, 1);
        let hints = sup.model_hints.get("stale").expect("hints entry");
        if let Ok(mut solo) = hints.scaling.solo.lock() {
            solo.last_seen = Some(
                std::time::Instant::now()
                    .checked_sub(DECODE_FRESH_WINDOW + Duration::from_secs(1))
                    .expect("backdated stamp stays within Instant range"),
            );
        }
        assert!(sup.decode_scaling_ratio("stale").is_none());
    }

    /// D5 gate: when measured aggregate decode barely scales with
    /// concurrency (ratio < `DECODE_SCALE_ADOPT_MIN`), a saturated lane
    /// must NOT pay a reshape for queue relief - it teaches once per
    /// dedup window instead. The kill-switch and a healthy ratio both
    /// restore adoption.
    #[tokio::test]
    async fn unit__adaptive_slots__decode_bound_suppresses_adoption() {
        let sup = routing_sup(1);
        sup.mut_config(|c| c.adaptive_slots = true);
        sup.mut_config(|c| c.slots = 0);
        let (mut inst, ph) = fake_instance("m", InstanceState::Ready, 1);
        Arc::get_mut(&mut inst).expect("sole owner").argv =
            vec!["llama-server".into(), "-np".into(), "1".into()];
        sup.instances.insert("m".into(), inst);
        let mut rx = sup.bus.subscribe();
        // GPU-bound shape: solo 100 t/s, loaded 30 t/s at depth 2
        // (1 other stream) -> ratio 0.6 << 1.25.
        sup.note_model_throughput("m", 100, 1.0, 0);
        sup.note_model_throughput("m", 30, 1.0, 1);
        sup.note_slot_pressure("m");
        sup.note_slot_pressure("m");
        for _ in 0..8 {
            sup.adaptive_slots_tick();
        }
        assert!(
            sup.adopted_slots.get("m").is_none(),
            "decode-bound lane must not adopt"
        );
        assert!(sup.busy_streak.get("m").is_none(), "streak cleared");
        let mut bounds = 0;
        for _ in 0..8 {
            match rx.try_recv() {
                Ok(BlazarEvent::SlotsDecodeBound { .. }) => bounds += 1,
                Ok(_) => {}
                Err(_) => break,
            }
        }
        assert_eq!(bounds, 1, "teach fires once per dedup window");
        // Kill-switch off: the explicit override restores adoption.
        sup.mut_config(|c| c.adaptive_decode_gate = false);
        for _ in 0..SLOTS_STREAK_TICKS {
            sup.adaptive_slots_tick();
        }
        assert_eq!(
            sup.adopted_slots.get("m").map(|v| *v),
            Some(3),
            "kill-switch off adopts off the window peak"
        );
        kill_all(&[ph]);

        // Healthy scaling (ratio 1.6 >= 1.25): adoption proceeds.
        let sup = routing_sup(1);
        sup.mut_config(|c| c.adaptive_slots = true);
        sup.mut_config(|c| c.slots = 0);
        let (mut inst, ph) = fake_instance("m", InstanceState::Ready, 1);
        Arc::get_mut(&mut inst).expect("sole owner").argv =
            vec!["llama-server".into(), "-np".into(), "1".into()];
        sup.instances.insert("m".into(), inst);
        sup.note_model_throughput("m", 100, 1.0, 0);
        sup.note_model_throughput("m", 80, 1.0, 1);
        sup.note_slot_pressure("m");
        sup.note_slot_pressure("m");
        sup.adaptive_slots_tick();
        sup.adaptive_slots_tick();
        assert_eq!(
            sup.adopted_slots.get("m").map(|v| *v),
            Some(3),
            "scaling lane adopts via the fast path"
        );
        kill_all(&[ph]);
    }

    /// Prewarm cutover: an idle reshape spawns the replacement under
    /// `m#warm` first (the old child serves until the swap), then re-keys
    /// the warm instance to `m` - one resident, adopted argv, no warm
    /// residue, `SlotsPrewarmCutover` published.
    #[tokio::test]
    async fn unit__prewarm__cutover_rekeys_and_retires_old() {
        let sup = routing_sup(1);
        sup.mut_config(|c| c.adaptive_slots = true);
        // A prewarm-capable box: the transient double-residency (old +
        // warm) needs room for two concurrent instances - the default
        // no-GPU harness caps at one, and a one-slot box correctly
        // takes the fallback instead.
        sup.mut_config(|c| c.max_loaded_models = 2);
        let model_path = sup.dirs.data_dir.join("models").join("m-q4_0.gguf");
        std::fs::create_dir_all(model_path.parent().unwrap()).unwrap();
        write_minimal_qwen3_gguf(&model_path);
        blazar_core::Store::open(&sup.dirs)
            .unwrap()
            .upsert_model(&blazar_core::ModelRow {
                name: "m".into(),
                repo: "m".into(),
                quant: "Q4_0".into(),
                path: model_path.to_string_lossy().into_owned(),
                bytes: 1,
                sha256: None,
                mmproj_path: None,
                components: vec![],
                shards: 1,
                arch: None,
                params: None,
                ctx_train: None,
                pulled_at: 0,
                last_used_at: 0,

                license: None,
            })
            .unwrap();
        let (mut inst, ph) = fake_instance("m", InstanceState::Ready, 0);
        Arc::get_mut(&mut inst).expect("sole owner").argv =
            vec!["llama-server".into(), "-np".into(), "1".into()];
        sup.instances.insert("m".into(), inst);
        sup.adopted_slots.insert("m".to_string(), 4);
        sup.reshape_queue.insert("m".to_string(), "m".to_string());
        let mut rx = sup.bus.subscribe();
        sup.drain_reshape_queue().await;
        let warm = sup.instances.get("m#warm");
        assert!(warm.is_none(), "warm must be re-keyed, not left behind");
        let respawned = sup.instances.get("m").expect("re-keyed instance under m");
        assert_eq!(respawned.name, "m");
        // (The adopted shape is asserted via the cutover event below -
        // FakeEngine's build_argv is empty, so the spawned argv carries
        // no `-np` pair to check here; the integration test pins the
        // real child argv.)
        assert!(
            sup.reshape_draining.get("m").is_none() && sup.reshape_queue.get("m").is_none(),
            "cutover completes the reshape"
        );
        let mut cut = None;
        let mut reshaped = false;
        for _ in 0..6 {
            match rx.try_recv() {
                Ok(BlazarEvent::SlotsPrewarmCutover { model, slots }) => {
                    cut = Some((model, slots));
                }
                Ok(BlazarEvent::SlotsReshaped { .. }) => reshaped = true,
                Ok(_) => {}
                Err(_) => break,
            }
        }
        match cut {
            Some((model, slots)) => {
                assert_eq!(model, "m");
                assert_eq!(slots, 4);
            }
            None => panic!("expected SlotsPrewarmCutover at the swap"),
        }
        assert!(reshaped, "cutover still completes the reshape contract");
        respawned
            .child
            .lock()
            .await
            .kill()
            .await
            .expect("kill the replacement child");
        kill_all(&[ph]);
    }

    /// Prewarm refusal: when the warm spawn cannot start (unreadable
    /// model metadata here), the drain falls back to the verbatim
    /// evict-then-ensure shape - which also fails on the same metadata,
    /// so the reshape holds (parked) instead of half-installing.
    #[tokio::test]
    async fn unit__prewarm__refused_falls_back_and_holds() {
        let sup = routing_sup(1);
        sup.mut_config(|c| c.adaptive_slots = true);
        let model_path = sup.dirs.data_dir.join("models").join("broken.gguf");
        std::fs::create_dir_all(model_path.parent().unwrap()).unwrap();
        std::fs::write(&model_path, b"not a gguf").unwrap();
        blazar_core::Store::open(&sup.dirs)
            .unwrap()
            .upsert_model(&blazar_core::ModelRow {
                name: "m".into(),
                repo: "m".into(),
                quant: "Q4_0".into(),
                path: model_path.to_string_lossy().into_owned(),
                bytes: 1,
                sha256: None,
                mmproj_path: None,
                components: vec![],
                shards: 1,
                arch: None,
                params: None,
                ctx_train: None,
                pulled_at: 0,
                last_used_at: 0,

                license: None,
            })
            .unwrap();
        let (mut inst, ph) = fake_instance("m", InstanceState::Ready, 0);
        Arc::get_mut(&mut inst).expect("sole owner").argv =
            vec!["llama-server".into(), "-np".into(), "1".into()];
        sup.instances.insert("m".into(), inst);
        sup.adopted_slots.insert("m".to_string(), 4);
        sup.reshape_queue.insert("m".to_string(), "m".to_string());
        sup.drain_reshape_queue().await;
        assert!(
            sup.instances.get("m").is_none() && sup.instances.get("m#warm").is_none(),
            "old evicted by the fallback, nothing half-installed"
        );
        assert!(
            matches!(
                sup.reshape_draining.get("m").map(|m| *m.value()),
                Some(ReshapeDrain::Parking(_))
            ) && sup.reshape_queue.get("m").is_some(),
            "failed reshape holds for the next tick"
        );
        kill_all(&[ph]);
    }

    /// Shape authority handback (live-caught on the rig): a stale
    /// adopted value must stop shadowing a model the moment the model
    /// becomes excluded - a pin (or replicas/deterministic) reclaims
    /// authority, so spawns and `slot_cap` fall back to the pin/argv
    /// instead of a value adaptation no longer owns.
    #[tokio::test]
    async fn unit__adaptive_slots__exclusion_returns_shape_authority() {
        let sup = routing_sup(1);
        sup.mut_config(|c| c.adaptive_slots = true);
        // routing_sup seeds a replicas override; replace it with a pin.
        sup.mut_config(|c| {
            c.model_overrides.insert(
                "m".to_string(),
                blazar_core::ModelOverride {
                    slots: Some(2),
                    ..Default::default()
                },
            );
        });
        let (mut inst, ph) = fake_instance("m", InstanceState::Ready, 0);
        Arc::get_mut(&mut inst).expect("sole owner").argv =
            vec!["llama-server".into(), "-np".into(), "2".into()];
        sup.instances.insert("m".into(), inst);
        // Adoption recorded before the pin landed - now stale.
        sup.adopted_slots.insert("m".to_string(), 6);
        sup.fast_adopted_at
            .insert("m".to_string(), std::time::Instant::now());
        sup.adaptive_slots_tick();
        assert!(
            sup.adopted_slots.get("m").is_none(),
            "excluded model must not keep an adopted shape"
        );
        assert!(sup.fast_adopted_at.get("m").is_none());
        assert_eq!(sup.slot_cap("m"), 2, "slot_cap falls back to the argv pin");
        kill_all(&[ph]);
    }

    /// `ps()` must say WHERE each resident's slot count comes from,
    /// mirroring `slot_cap` precedence: adapted (adaptation owns the
    /// shape - including a delegated pin+override) > pinned (manual
    /// overlay pin) > auto (argv `-np`) > engine (child default). A
    /// replica key records its override against the base model - the
    /// canonicalization `ps()` owes `overlay_for`'s raw lookup.
    #[tokio::test]
    async fn unit__ps__slots_source_reports_precedence() {
        let sup = routing_sup(1);
        // Delegated pin: adaptation owns the shape once it adopted.
        sup.mut_config(|c| {
            c.model_overrides.insert(
                "m".to_string(),
                blazar_core::ModelOverride {
                    slots: Some(2),
                    adaptive_override: Some(true),
                    ..Default::default()
                },
            );
        });
        let (mut inst, ph) = fake_instance("m", InstanceState::Ready, 0);
        Arc::get_mut(&mut inst).expect("sole owner").argv =
            vec!["llama-server".into(), "-np".into(), "2".into()];
        sup.instances.insert("m".into(), inst);
        sup.adopted_slots.insert("m".to_string(), 6);
        // Pin-only lane (no adoption recorded).
        sup.mut_config(|c| {
            c.model_overrides.insert(
                "p".to_string(),
                blazar_core::ModelOverride {
                    slots: Some(3),
                    ..Default::default()
                },
            );
        });
        let (mut pinned, ph2) = fake_instance("p", InstanceState::Ready, 0);
        Arc::get_mut(&mut pinned).expect("sole owner").argv =
            vec!["llama-server".into(), "-np".into(), "3".into()];
        sup.instances.insert("p".into(), pinned);
        // Plain lane: argv carries the shape.
        let (mut plain, ph3) = fake_instance("a", InstanceState::Ready, 0);
        Arc::get_mut(&mut plain).expect("sole owner").argv =
            vec!["llama-server".into(), "-np".into(), "4".into()];
        sup.instances.insert("a".into(), plain);
        // Engine-default lane: argv without -np (mistralrs-style shape).
        let (mut no_np, ph4) = fake_instance("e", InstanceState::Ready, 0);
        Arc::get_mut(&mut no_np).expect("sole owner").argv =
            vec!["mistralrs-server".into(), "--port".into(), "1234".into()];
        sup.instances.insert("e".into(), no_np);
        // Replica of the pinned lane: override applies via base model.
        let (mut rep, ph5) = fake_instance("p#1", InstanceState::Ready, 0);
        Arc::get_mut(&mut rep).expect("sole owner").argv =
            vec!["llama-server".into(), "-np".into(), "3".into()];
        sup.instances.insert("p#1".into(), rep);

        let rows = sup.ps();
        let src = |name: &str| {
            rows.iter()
                .find(|r| r.name == name && r.replica.is_none())
                .unwrap_or_else(|| panic!("no ps row for {name}"))
                .slots_source
        };
        // Replica rows display under the base name; key by replica index.
        let rep_src = rows
            .iter()
            .find(|r| r.name == "p" && r.replica == Some(1))
            .expect("replica row p#1")
            .slots_source;
        assert_eq!(
            src("m"),
            Some("adapted"),
            "adopted shadows the delegated pin"
        );
        assert_eq!(src("p"), Some("pinned"), "pin-only lane reports pinned");
        assert_eq!(rep_src, Some("pinned"), "replica resolves via base model");
        assert_eq!(src("a"), Some("auto"), "argv -np without pin reports auto");
        assert_eq!(src("e"), Some("engine"), "no pin, no -np: engine default");
        kill_all(&[ph, ph2, ph3, ph4, ph5]);
    }

    /// Churn regression (live-repro'd on the rig): a `#warm` child is
    /// invisible to routing, so the adaptive tick must not adopt or
    /// queue a reshape against it - that loop evicted the very warm
    /// child the drain had installed, once per 10s tick.
    #[tokio::test]
    async fn unit__adaptive_slots__warm_transitional_child_ignored() {
        let sup = routing_sup(1);
        sup.mut_config(|c| c.adaptive_slots = true);
        let (mut inst, ph) = fake_instance("m#warm", InstanceState::Ready, 4);
        Arc::get_mut(&mut inst).expect("sole owner").argv =
            vec!["llama-server".into(), "-np".into(), "1".into()];
        sup.instances.insert("m#warm".into(), inst);
        sup.note_slot_pressure("m");
        sup.note_slot_pressure("m");
        for _ in 0..6 {
            sup.adaptive_slots_tick();
        }
        assert!(
            sup.adopted_slots.get("m").is_none(),
            "no adoption against a warm-only instance map"
        );
        assert!(sup.busy_streak.get("m").is_none());
        assert!(
            sup.reshape_queue.iter().count() == 0,
            "no reshape may be queued from the transitional child"
        );
        kill_all(&[ph]);
    }

    /// Churn regression: when a Ready warm child is already waiting, the
    /// drain must consume it (cutover) instead of spawning another -
    /// the old code overwrote `m#warm` every tick, orphaning a live
    /// child each time. Identity of the survivor proves no respawn: the
    /// post-cutover instance under `m` carries the marker planted on
    /// the pre-inserted warm child.
    #[tokio::test]
    async fn unit__prewarm__warm_waiting_skips_respawn() {
        let sup = routing_sup(1);
        sup.mut_config(|c| c.adaptive_slots = true);
        let (mut old, old_ph) = fake_instance("m", InstanceState::Ready, 0);
        Arc::get_mut(&mut old).expect("sole owner").argv =
            vec!["llama-server".into(), "-np".into(), "1".into()];
        sup.instances.insert("m".into(), old);
        let (mut warm, warm_ph) = fake_instance("m#warm", InstanceState::Ready, 0);
        {
            let w = Arc::get_mut(&mut warm).expect("sole owner");
            w.argv = vec!["llama-server".into(), "-np".into(), "4".into()];
            w.warnings = vec!["warm-marker".into()];
        }
        // The drain must end up sole owner of the warm Arc (try_unwrap):
        // our handle is dropped by the insert above, after planting the
        // marker.
        sup.instances.insert("m#warm".into(), warm);
        sup.adopted_slots.insert("m".to_string(), 4);
        sup.reshape_queue.insert("m".to_string(), "m".to_string());
        let mut rx = sup.bus.subscribe();
        sup.drain_reshape_queue().await;
        assert!(
            sup.instances.get("m#warm").is_none(),
            "warm consumed by the cutover"
        );
        let survivor = sup
            .instances
            .get("m")
            .expect("cutover installed the warm child under m");
        assert_eq!(survivor.name, "m");
        assert_eq!(
            survivor.warnings,
            vec!["warm-marker".to_string()],
            "the survivor IS the pre-inserted warm child - no respawn happened"
        );
        assert!(
            sup.reshape_draining.get("m").is_none() && sup.reshape_queue.get("m").is_none(),
            "cutover completes the reshape"
        );
        let mut cut = false;
        for _ in 0..6 {
            match rx.try_recv() {
                Ok(BlazarEvent::SlotsPrewarmCutover { model, slots }) => {
                    assert_eq!((model.as_str(), slots), ("m", 4));
                    cut = true;
                }
                Ok(_) => {}
                Err(_) => break,
            }
        }
        assert!(cut, "cutover - not the fallback - ran");
        kill_all(&[old_ph, warm_ph]);
    }

    /// D2: a manual `slots` pin stays authoritative - sustained pressure
    /// behind it teaches (ONE event per dedup window, never adopts),
    /// and the streak resets as soon as the lane reads unsaturated.
    #[tokio::test]
    async fn unit__pinned_lane__sustained_pressure_teaches_once() {
        let sup = routing_sup(1);
        sup.mut_config(|c| c.adaptive_slots = true);
        sup.mut_config(|c| {
            c.model_overrides.insert(
                "m".into(),
                ModelOverride {
                    slots: Some(2),
                    ..Default::default()
                },
            );
        });
        let (mut inst, ph) = fake_instance("m", InstanceState::Ready, 2);
        Arc::get_mut(&mut inst).expect("sole owner").argv =
            vec!["llama-server".into(), "-np".into(), "2".into()];
        sup.instances.insert("m".into(), inst);
        let mut rx = sup.bus.subscribe();
        sup.note_slot_pressure("m");
        for _ in 0..SLOTS_STREAK_TICKS {
            sup.adaptive_slots_tick();
        }
        assert!(
            sup.pinned_warned_at.get("m").is_some(),
            "six saturated ticks teach once"
        );
        assert!(
            sup.adopted_slots.get("m").is_none(),
            "the pin stays authoritative - no adoption"
        );
        let mut taught = 0;
        while let Ok(ev) = rx.try_recv() {
            if matches!(ev, BlazarEvent::SlotsPinnedPressure { .. }) {
                taught += 1;
            }
        }
        assert_eq!(taught, 1, "exactly one SlotsPinnedPressure event");
        // The dedup window swallows the next streak's teach.
        for _ in 0..SLOTS_STREAK_TICKS {
            sup.adaptive_slots_tick();
        }
        let mut taught_again = 0;
        while let Ok(ev) = rx.try_recv() {
            if matches!(ev, BlazarEvent::SlotsPinnedPressure { .. }) {
                taught_again += 1;
            }
        }
        assert_eq!(taught_again, 0, "dedup window throttles the repeat teach");
        // Unsaturated: the streak entry clears instead of climbing.
        sup.note_slot_pressure_release("m");
        sup.instances
            .get("m")
            .expect("instance")
            .in_flight
            .store(0, Ordering::SeqCst);
        sup.pinned_streak.insert("m".to_string(), 3);
        sup.adaptive_slots_tick();
        assert!(
            sup.pinned_streak.get("m").is_none(),
            "unsaturated tick clears the pinned streak"
        );
        kill_all(&[ph]);
    }

    /// D2 escape hatch: `adaptive_override on` lifts the pin exclusion -
    /// the pinned value becomes the base shape and D1 applies (fast
    /// path at 2 ticks, demand-sized step).
    #[tokio::test]
    async fn unit__pinned_lane__adaptive_override_lifts_exclusion() {
        let sup = routing_sup(1);
        sup.mut_config(|c| c.adaptive_slots = true);
        sup.mut_config(|c| {
            c.model_overrides.insert(
                "m".into(),
                ModelOverride {
                    slots: Some(2),
                    adaptive_override: Some(true),
                    ..Default::default()
                },
            );
        });
        let (mut inst, ph) = fake_instance("m", InstanceState::Ready, 2);
        Arc::get_mut(&mut inst).expect("sole owner").argv =
            vec!["llama-server".into(), "-np".into(), "2".into()];
        sup.instances.insert("m".into(), inst);
        // Window peak 4 >= 2x the pinned 2: the fast path applies.
        for _ in 0..4 {
            sup.note_slot_pressure("m");
        }
        sup.adaptive_slots_tick();
        assert!(sup.adopted_slots.get("m").is_none());
        sup.adaptive_slots_tick();
        assert_eq!(
            sup.adopted_slots.get("m").map(|v| *v),
            Some(6),
            "override lifts the pin: fast adoption 2 + 4 at tick 2"
        );
        assert!(sup.fast_adopted_at.get("m").is_some());
        kill_all(&[ph]);
    }

    /// D4 gauge snapshot: per canonical model (replica keys deduped),
    /// sorted, with adopted -> argv -> config resolution for the
    /// effective cap.
    #[tokio::test]
    async fn unit__slots_gauge_snapshot__dedupes_replica_keys() {
        let sup = routing_sup(1);
        let (mut a, ph) = fake_instance("m", InstanceState::Ready, 0);
        Arc::get_mut(&mut a).expect("sole owner").argv =
            vec!["llama-server".into(), "-np".into(), "2".into()];
        let (mut b, ph2) = fake_instance("m#1", InstanceState::Ready, 0);
        Arc::get_mut(&mut b).expect("sole owner").argv =
            vec!["llama-server".into(), "-np".into(), "2".into()];
        let (mut x, ph3) = fake_instance("x", InstanceState::Ready, 0);
        Arc::get_mut(&mut x).expect("sole owner").argv =
            vec!["llama-server".into(), "-np".into(), "2".into()];
        sup.instances.insert("m".into(), a);
        sup.instances.insert("m#1".into(), b);
        sup.instances.insert("x".into(), x);
        sup.adopted_slots.insert("m".to_string(), 4);
        for _ in 0..3 {
            sup.note_slot_pressure("m");
        }
        let rows = sup.slots_gauge_snapshot();
        assert_eq!(
            rows,
            vec![
                ("m".to_string(), 3, Some(4), 4),
                ("x".to_string(), 0, None, 2),
            ],
            "replica keys collapse to one row; adopted wins the effective cap"
        );
        kill_all(&[ph, ph2, ph3]);
    }

    /// The latch is CONSUMED at adoption: the window after an adoption
    /// must attest its own peak. A fresh 1-waiter episode steps +1 off
    /// the new gauge - inheriting the prior window's max would
    /// overshoot demand on every staggered streak.
    #[tokio::test]
    async fn unit__adaptive_slots__latch_consumed_on_adoption() {
        let sup = routing_sup(1);
        sup.mut_config(|c| c.adaptive_slots = true);
        sup.mut_config(|c| c.slots = 0);
        let (mut inst, ph) = fake_instance("m", InstanceState::Ready, 2);
        Arc::get_mut(&mut inst).expect("sole owner").argv =
            vec!["llama-server".into(), "-np".into(), "2".into()];
        sup.instances.insert("m".to_string(), inst);
        // First window: three waiters park -> adoption 2 + 3 = 5, the
        // latch (max 3) is consumed with it.
        for _ in 0..3 {
            sup.note_slot_pressure("m");
        }
        for _ in 0..SLOTS_STREAK_TICKS {
            sup.adaptive_slots_tick();
        }
        assert_eq!(sup.adopted_slots.get("m").map(|v| *v), Some(5));
        // The reshape respawn landed: the parked waiters were admitted
        // onto the new child (gauge drains), drain done, fresh np-5
        // instance in place.
        sup.reshape_queue.remove("m");
        for _ in 0..3 {
            sup.note_slot_pressure_release("m");
        }
        sup.adopted_slots.insert("m".to_string(), 5);
        let (mut inst5, ph5) = fake_instance("m", InstanceState::Ready, 5);
        Arc::get_mut(&mut inst5).expect("sole owner").argv =
            vec!["llama-server".into(), "-np".into(), "5".into()];
        sup.instances.insert("m".to_string(), inst5);
        // Second window: ONE waiter parks. A stale latch (3) would
        // adopt 5 + 3 = 8; the consumed latch sizes 5 + 1 = 6.
        sup.note_slot_pressure("m");
        for _ in 0..SLOTS_STREAK_TICKS {
            sup.adaptive_slots_tick();
        }
        assert_eq!(
            sup.adopted_slots.get("m").map(|v| *v),
            Some(6),
            "post-adoption window must attest its own peak, not inherit the consumed max"
        );
        kill_all(&[ph, ph5]);
    }

    /// The latch's boundary: a child at full occupancy with NO queued
    /// demand is healthy concurrency, not saturation - it must never
    /// adopt (the demand attestation is what separates the two).
    #[tokio::test]
    async fn unit__adaptive_slots__full_but_unqueued_stays_quiet() {
        let sup = routing_sup(1);
        sup.mut_config(|c| c.adaptive_slots = true);
        sup.mut_config(|c| c.slots = 0);
        let (mut inst, ph) = fake_instance("m", InstanceState::Ready, 4);
        Arc::get_mut(&mut inst).expect("sole owner").argv =
            vec!["llama-server".into(), "-np".into(), "4".into()];
        sup.instances.insert("m".into(), inst);
        for _ in 0..(SLOTS_STREAK_TICKS * 3) {
            sup.adaptive_slots_tick();
        }
        assert!(sup.adopted_slots.get("m").is_none());
        assert_eq!(sup.reshape_queue.len(), 0);
        kill_all(&[ph]);
    }

    /// At the adoption cap the saturation streak must not re-adopt
    /// (to <= from skips) - no event spam, no queue churn.
    #[tokio::test]
    async fn unit__adaptive_slots__at_cap_does_not_adopt() {
        let sup = routing_sup(1);
        sup.mut_config(|c| c.adaptive_slots = true);
        sup.mut_config(|c| c.slots = 0);
        let (mut inst, ph) = fake_instance("m", InstanceState::Ready, 17);
        Arc::get_mut(&mut inst).expect("sole owner").argv =
            vec!["llama-server".into(), "-np".into(), "16".into()];
        sup.instances.insert("m".into(), inst);
        for _ in 0..(SLOTS_STREAK_TICKS * 2) {
            sup.adaptive_slots_tick();
        }
        assert!(sup.adopted_slots.get("m").is_none());
        assert_eq!(sup.reshape_queue.len(), 0);
        kill_all(&[ph]);
    }

    /// `deterministic = true` models are excluded: their spawns pin
    /// slots = 1 by design and adoption would fight the pin every tick.
    #[tokio::test]
    async fn unit__adaptive_slots__deterministic_excluded() {
        let sup = routing_sup(1);
        sup.mut_config(|c| c.adaptive_slots = true);
        sup.mut_config(|c| c.deterministic = true);
        let (inst, ph) = fake_instance("m", InstanceState::Ready, 4);
        sup.instances.insert("m".into(), inst);
        for _ in 0..(SLOTS_STREAK_TICKS * 2) {
            sup.adaptive_slots_tick();
        }
        assert_eq!(sup.adopted_slots.len(), 0);
        kill_all(&[ph]);
    }

    /// Rollback: a spawn failure after an adoption drops the bump (the
    /// capacity answer) instead of crash-looping the adopted shape.
    #[tokio::test]
    async fn unit__adaptive_slots__spawn_failure_rolls_back_adoption() {
        let sup = routing_sup(1);
        sup.adopted_slots.insert("m".into(), 6);
        sup.reshape_queue.insert("m".into(), "m".into());
        sup.note_engine_failure("m");
        assert!(sup.adopted_slots.get("m").is_none());
        assert!(sup.reshape_queue.get("m").is_none());
    }

    /// The 2026-09-08 runtime-freeze pin: `reap_dead_children` must not
    /// hold a `DashMap` iteration across `child.lock().await`. The old
    /// loop parked a shard read-guard on the child mutex; with the mutex
    /// held by a concurrent evict (slow terminate), every write to that
    /// shard parked its worker thread in a sync futex - accept, /health
    /// and the SIGTERM drain all starved. Regression shape: while the
    /// reaper awaits a held child lock, instance-map writes must still
    /// go through.
    #[tokio::test]
    async fn unit__reap_dead_children__does_not_park_shard_guard_across_child_lock() {
        let sup = std::sync::Arc::new(routing_sup(1));
        let (inst, pid) = fake_instance("guard-probe", InstanceState::Ready, 0);
        sup.instances
            .insert("guard-probe".to_string(), inst.clone());

        // Simulate an evict inside terminate_group: hold the child mutex
        // for a while.
        let holder = tokio::spawn({
            let inst = inst.clone();
            async move {
                let _guard = inst.child.lock().await;
                tokio::time::sleep(Duration::from_secs(2)).await;
            }
        });
        tokio::time::sleep(Duration::from_millis(100)).await; // holder has the lock

        let reaper = tokio::spawn({
            let sup = std::sync::Arc::clone(&sup);
            async move { sup.reap_dead_children().await }
        });
        // Parked on the child lock by now; instance-map writes (spawn
        // inserts) must NOT block on a snapshot-based reap.
        tokio::time::sleep(Duration::from_millis(150)).await;
        let inserts = tokio::task::spawn_blocking({
            let sup = std::sync::Arc::clone(&sup);
            let inst = inst.clone();
            move || {
                // 256 keys blanket every shard of the map.
                for i in 0..256 {
                    sup.instances.insert(format!("k{i}"), inst.clone());
                }
            }
        });
        let inserted = tokio::time::timeout(Duration::from_secs(1), inserts).await;
        assert!(
            inserted.is_ok(),
            "instance-map writes stalled while reap awaited the child lock"
        );

        let _ = tokio::time::timeout(Duration::from_secs(4), reaper).await;
        let _ = tokio::time::timeout(Duration::from_secs(4), holder).await;
        kill_all(&[pid]);
    }

    #[tokio::test]
    async fn unit__replica_key__at_capacity__joins_least_loaded() {
        let sup = routing_sup(2);
        let (a, pa) = fake_instance("m#1", InstanceState::Ready, 5);
        let (b, pb) = fake_instance("m#2", InstanceState::Ready, 2);
        sup.instances.insert("m#1".into(), a);
        sup.instances.insert("m#2".into(), b);
        assert_eq!(sup.replica_key("m", None), "m#2");
        kill_all(&[pa, pb]);
    }

    #[tokio::test]
    async fn unit__replica_key__clamp__never_beyond_max() {
        // Overlay asks for 20; routing must clamp to MAX_REPLICAS (8)
        // and never hand out #9.
        let sup = routing_sup(20);
        let mut pids = Vec::new();
        for idx in 1..=MAX_REPLICAS {
            let (a, p) = fake_instance(&format!("m#{idx}"), InstanceState::Ready, 1);
            sup.instances.insert(format!("m#{idx}"), a);
            pids.push(p);
        }
        let picked = sup.replica_key("m", None);
        let (_, idx) = split_replica(&picked).expect("replica key");
        assert!(idx <= MAX_REPLICAS, "picked beyond clamp: {picked}");
        kill_all(&pids);
    }

    #[tokio::test]
    async fn unit__replica_key__affinity_hit__sticky_even_when_idle_other() {
        let sup = routing_sup(2);
        let (a, pa) = fake_instance("m#1", InstanceState::Ready, 0);
        let (b, pb) = fake_instance("m#2", InstanceState::Ready, 0);
        sup.instances.insert("m#1".into(), a);
        sup.instances.insert("m#2".into(), b);
        sup.prefix_affinity.insert(42, "m#2".to_string());
        assert_eq!(
            sup.replica_key("m", Some(PrefixKey { sys: 42, convo: 42 })),
            "m#2"
        );
        kill_all(&[pa, pb]);
    }

    #[tokio::test]
    async fn unit__replica_key__affinity_stale__grows_new_replica() {
        let sup = routing_sup(2);
        let (a, pa) = fake_instance("m#1", InstanceState::Ready, 0);
        sup.instances.insert("m#1".into(), a);
        // Affinity points at an evicted key: the conversation is new to
        // every live replica, so it grows its own cache instead of
        // squatting on m#1's.
        sup.prefix_affinity.insert(42, "m#9".to_string());
        assert_eq!(
            sup.replica_key("m", Some(PrefixKey { sys: 43, convo: 42 })),
            "m#2"
        );
        kill_all(&[pa]);
    }

    #[tokio::test]
    async fn unit__replica_key__same_sys_class__coalesces_onto_warm_replica() {
        let sup = routing_sup(3);
        let (a, pa) = fake_instance("m#1", InstanceState::Ready, 0);
        let (b, pb) = fake_instance("m#2", InstanceState::Ready, 0);
        sup.instances.insert("m#1".into(), a);
        sup.instances.insert("m#2".into(), b);
        // m#1 recently served sys-class 100: a NEW conversation from the
        // same system prompt reuses its warm system-prompt KV instead of
        // growing a cold m#3 (F8 coalesce).
        sup.sys_rings
            .entry("m#1".to_string())
            .or_default()
            .push_back(100);
        let picked = sup.replica_key(
            "m",
            Some(PrefixKey {
                sys: 100,
                convo: 999,
            }),
        );
        assert_eq!(picked, "m#1");
        kill_all(&[pa, pb]);
    }

    #[tokio::test]
    async fn unit__replica_key__unknown_sys_class__grows_per_policy() {
        let sup = routing_sup(3);
        let (a, pa) = fake_instance("m#1", InstanceState::Ready, 0);
        let (b, pb) = fake_instance("m#2", InstanceState::Ready, 0);
        sup.instances.insert("m#1".into(), a);
        sup.instances.insert("m#2".into(), b);
        sup.sys_rings
            .entry("m#1".to_string())
            .or_default()
            .push_back(100);
        // Neither replica has seen sys-class 777: pinned conversation with
        // no ring hit grows its own replica (prefix-aware grow policy).
        let picked = sup.replica_key(
            "m",
            Some(PrefixKey {
                sys: 777,
                convo: 888,
            }),
        );
        assert_eq!(picked, "m#3");
        kill_all(&[pa, pb]);
    }

    #[tokio::test]
    async fn unit__replica_key__other_model_instances__ignored() {
        let sup = routing_sup(2);
        let (other, po) = fake_instance("other#1", InstanceState::Ready, 0);
        sup.instances.insert("other#1".into(), other);
        assert_eq!(sup.replica_key("m", None), "m#1");
        kill_all(&[po]);
    }

    #[tokio::test]
    async fn unit__replica_key__all_loading__joins_least_loaded_queue() {
        let sup = routing_sup(2);
        let (a, pa) = fake_instance("m#1", InstanceState::Loading, 2);
        let (b, pb) = fake_instance("m#2", InstanceState::Loading, 0);
        sup.instances.insert("m#1".into(), a);
        sup.instances.insert("m#2".into(), b);
        assert_eq!(sup.replica_key("m", None), "m#2");
        kill_all(&[pa, pb]);
    }

    #[tokio::test]
    async fn unit__replica_key__full_class_holder__still_takes_the_class() {
        let sup = routing_sup(3);
        let (a, pa) = fake_instance("m#1", InstanceState::Ready, 1);
        let (b, pb) = fake_instance("m#2", InstanceState::Ready, 0);
        sup.instances.insert("m#1".into(), a);
        sup.instances.insert("m#2".into(), b);
        sup.sys_rings
            .entry("m#1".to_string())
            .or_default()
            .push_back(100);
        // The class holder's one decode slot is taken and a sibling idles,
        // yet the conversation stays with the warm holder: measured live
        // on 2026-11-24, the cold sibling's load and uncached prefill cost
        // more than queueing here.
        assert_eq!(
            sup.replica_key(
                "m",
                Some(PrefixKey {
                    sys: 100,
                    convo: 999
                })
            ),
            "m#1"
        );
        kill_all(&[pa, pb]);
    }

    #[tokio::test]
    async fn unit__replica_key__full_class_holder__does_not_grow_a_cold_sibling() {
        let sup = routing_sup(3);
        let (a, pa) = fake_instance("m#1", InstanceState::Ready, 1);
        sup.instances.insert("m#1".into(), a);
        sup.sys_rings
            .entry("m#1".to_string())
            .or_default()
            .push_back(100);
        assert_eq!(
            sup.replica_key(
                "m",
                Some(PrefixKey {
                    sys: 100,
                    convo: 999
                })
            ),
            "m#1"
        );
        kill_all(&[pa]);
    }

    #[tokio::test]
    async fn unit__replica_key__every_replica_full__joins_the_class_holder() {
        let sup = routing_sup(2);
        let (a, pa) = fake_instance("m#1", InstanceState::Ready, 1);
        let (b, pb) = fake_instance("m#2", InstanceState::Ready, 1);
        sup.instances.insert("m#1".into(), a);
        sup.instances.insert("m#2".into(), b);
        sup.sys_rings
            .entry("m#1".to_string())
            .or_default()
            .push_back(100);
        assert_eq!(
            sup.replica_key(
                "m",
                Some(PrefixKey {
                    sys: 100,
                    convo: 999
                })
            ),
            "m#1"
        );
        kill_all(&[pa, pb]);
    }

    #[tokio::test]
    async fn unit__replica_key__holder_room_follows_the_child_slot_count() {
        let sup = routing_sup(2);
        let (mut a, pa) = fake_instance("m#1", InstanceState::Ready, 1);
        Arc::get_mut(&mut a).expect("unique instance handle").argv =
            vec!["llama-server".into(), "-np".into(), "2".into()];
        let (b, pb) = fake_instance("m#2", InstanceState::Ready, 0);
        sup.instances.insert("m#1".into(), a);
        sup.instances.insert("m#2".into(), b);
        sup.sys_rings
            .entry("m#1".to_string())
            .or_default()
            .push_back(100);
        // One of two decode slots busy: the warm system prompt still wins.
        assert_eq!(
            sup.replica_key(
                "m",
                Some(PrefixKey {
                    sys: 100,
                    convo: 999
                })
            ),
            "m#1"
        );
        kill_all(&[pa, pb]);
    }

    #[tokio::test]
    async fn unit__admission_ceiling__single_child_keeps_slot_cap() {
        let sup = routing_sup(1);
        assert_eq!(sup.admission_ceiling("m"), sup.slot_cap("m"));
        kill_all(&[]);
    }

    #[tokio::test]
    async fn unit__admission_ceiling__replicas_multiply_the_ceiling() {
        let sup = routing_sup(2);
        assert_eq!(sup.admission_ceiling("m"), sup.slot_cap("m") * 2);
        assert_eq!(sup.admission_ceiling("m#1"), sup.slot_cap("m") * 2);
        kill_all(&[]);
    }

    #[test]
    fn unit__replica_fallback__only_non_base_replicas_fall_back() {
        assert_eq!(Supervisor::base_replica_key("m#2").as_deref(), Some("m#1"));
        assert_eq!(Supervisor::base_replica_key("m#1"), None);
        assert_eq!(Supervisor::base_replica_key("m"), None);
        for retryable in [
            SupervisionError::ModelTooLarge("card full".into()),
            SupervisionError::AllSlotsBusy,
            SupervisionError::ModelLoadTimeout("m#2".into()),
        ] {
            assert!(Supervisor::replica_may_fall_back(&retryable));
        }
        for identity in [
            SupervisionError::ModelNotFound("m".into()),
            SupervisionError::UnsupportedModel("m".into()),
            SupervisionError::RpcEndpointsUnreachable("worker".into()),
        ] {
            assert!(!Supervisor::replica_may_fall_back(&identity));
        }
    }

    // ---- LC2 discrete-first auto pick + card-scoped pressure ----------

    const MIB: u64 = 1024 * 1024;

    fn gpu(name: &str, desc: &str, total_mib: u64, free_mib: u64) -> blazar_core::GpuInfo {
        blazar_core::GpuInfo {
            name: name.to_string(),
            description: desc.to_string(),
            total_mib,
            free_mib,
        }
    }

    #[test]
    fn unit__pick_gpu__discrete_preferred_over_higher_free_integrated() {
        let igpu = gpu("GPU1", "Intel(R) Graphics (RPL-S)", 16_384, 10_000);
        let dgpu = gpu("GPU0", "NVIDIA GeForce RTX 4070", 8_188, 4_000);
        let (idx, skipped) = pick_gpu(&[igpu, dgpu]).expect("a pick exists");
        assert_eq!(idx, 1, "discrete card wins despite less free VRAM");
        assert!(skipped, "the higher-free integrated card was skipped");
    }

    #[test]
    fn unit__pick_gpu__integrated_only_box_falls_back_to_overall_max() {
        let a = gpu("a", "Intel(R) Iris Xe Graphics", 8_192, 1_000);
        let b = gpu("b", "AMD Radeon(TM) Graphics", 8_192, 2_000);
        let (idx, skipped) = pick_gpu(&[a, b]).expect("a pick exists");
        assert_eq!(idx, 1, "fallback = overall max-free");
        assert!(!skipped);
    }

    #[test]
    fn unit__pick_gpu__empty_gpu_list_is_none() {
        assert!(pick_gpu(&[]).is_none());
    }

    #[test]
    fn unit__card_pressure__same_card_counts_other_card_does_not() {
        let gpus = [
            gpu("ig", "Intel(R) Graphics (RPL-S)", 16_384, 8_000),
            gpu("dg", "NVIDIA GeForce RTX 4070", 8_188, 4_000),
        ];
        let residents = vec![(Some("dg".to_string()), 4_000 * MIB, 0, true)];
        // 4000 resident + 3500 weights + 500 KV = 8000 MiB > 95% of 8188
        let same = card_pressure_exceeds(Some("dg"), &gpus, &residents, 3_500 * MIB, 500 * MIB);
        assert_eq!(same, Some(true));
        // Same residents pinned to the OTHER card: nothing on "dg" -> fits.
        let others = vec![(Some("ig".to_string()), 4_000 * MIB, 0, true)];
        let free = card_pressure_exceeds(Some("dg"), &gpus, &others, 3_500 * MIB, 500 * MIB);
        assert_eq!(free, Some(false));
    }

    #[test]
    fn unit__card_pressure__unknown_placement_counts_conservatively() {
        let gpus = [gpu("dg", "NVIDIA GeForce RTX 4070", 8_188, 4_000)];
        let residents = vec![(None, 4_000 * MIB, 0, true)];
        let press = card_pressure_exceeds(Some("dg"), &gpus, &residents, 3_500 * MIB, 500 * MIB);
        assert_eq!(press, Some(true), "unknown placement must count");
    }

    #[test]
    fn unit__card_pressure__ninety_five_percent_boundary_is_exclusive() {
        let gpus = [gpu("dg", "NVIDIA GeForce RTX 4070", 1_000, 1_000)];
        // Exactly 95% of a 1000 MiB card: NOT over.
        let at = card_pressure_exceeds(Some("dg"), &gpus, &[], 900 * MIB, 50 * MIB);
        assert_eq!(at, Some(false));
        // One byte over: over.
        let over = card_pressure_exceeds(Some("dg"), &gpus, &[], 900 * MIB, 50 * MIB + 1);
        assert_eq!(over, Some(true));
    }

    // ---- #28c auto tensor-split planning --------------------------------

    fn two_discrete() -> Vec<blazar_core::GpuInfo> {
        vec![
            gpu("A", "NVIDIA GeForce RTX 4090", 24_000, 16_000),
            gpu("B", "NVIDIA GeForce RTX 4070", 8_188, 4_000),
        ]
    }

    #[test]
    fn unit__auto_split__fires_when_over_best_but_fits_combined() {
        // 17_000 MiB need > best card's 16_000 free, <= 20_000 combined.
        let ratios = plan_auto_tensor_split(&two_discrete(), 16_000, 1_000);
        assert_eq!(ratios.as_deref(), Some("4,1"), "proportional to free VRAM");
    }

    #[test]
    fn unit__auto_split__none_when_fits_best_card() {
        assert_eq!(plan_auto_tensor_split(&two_discrete(), 15_000, 500), None);
    }

    #[test]
    fn unit__auto_split__none_when_beyond_combined() {
        assert_eq!(plan_auto_tensor_split(&two_discrete(), 20_000, 1_000), None);
    }

    #[test]
    fn unit__auto_split__needs_two_discrete_cards() {
        let one = vec![gpu("A", "NVIDIA GeForce RTX 4090", 24_000, 16_000)];
        assert_eq!(plan_auto_tensor_split(&one, 20_000, 1_000), None);
        assert_eq!(plan_auto_tensor_split(&[], 20_000, 1_000), None);
    }

    #[test]
    fn unit__auto_split__integrated_cards_never_join_the_pool() {
        // iGPU reports huge shared-RAM free; it must not widen the pool
        // nor appear in the ratio string.
        let mut gpus = two_discrete();
        gpus.push(gpu("ig", "Intel(R) Graphics (RPL-S)", 16_384, 12_000));
        let ratios = plan_auto_tensor_split(&gpus, 16_000, 1_000);
        assert_eq!(ratios.as_deref(), Some("4,1"), "discrete-only ratios");
    }

    #[test]
    fn unit__auto_split__ratio_clamps_to_one_for_nearly_full_card() {
        let gpus = vec![
            gpu("A", "NVIDIA GeForce RTX 4090", 24_000, 16_000),
            gpu("B", "NVIDIA GeForce RTX 4070", 8_188, 100),
        ];
        // need 16_050: over A's 16_000 free, within the 16_100 combined.
        // min_free = 100 -> ratios 160:1 (B clamps to >=1).
        let ratios = plan_auto_tensor_split(&gpus, 16_000, 50);
        assert_eq!(ratios.as_deref(), Some("160,1"));
    }

    // ---- #28a settle report ----------------------------------------------

    fn hw_of(gpus: Vec<blazar_core::GpuInfo>) -> Hardware {
        Hardware {
            physical_cores: 8,
            total_ram_mib: 32_000,
            mem_available_mib: None,
            gpus,
        }
    }

    #[test]
    fn unit__settle_report__picked_card_delta_and_used_pct() {
        let pre = hw_of(vec![gpu("dg", "NVIDIA GeForce RTX 4070", 8_188, 6_000)]);
        let post = hw_of(vec![gpu("dg", "NVIDIA GeForce RTX 4070", 8_188, 1_000)]);
        let (card, taken, used_pct) =
            settle_report(&pre, &post, Some("dg")).expect("card present both sides");
        assert_eq!(card, "dg");
        assert_eq!(taken, 5_000, "free delta = what the spawn took");
        assert_eq!(used_pct, (8_188 - 1_000) * 100 / 8_188);
    }

    #[test]
    fn unit__census_cache__ttl_hit_miss_and_freshness_window() {
        // The cache exists so a cold-start burst pays the ~0.25 s census
        // subprocess once, not per step; TTL expiry re-measures, and an
        // empty (invalidated) cache is always a miss.
        use std::sync::Mutex;
        let hw = hw_of(vec![gpu("dg", "NVIDIA GeForce RTX 4070", 8_188, 6_000)]);
        let ttl = Duration::from_secs(10);
        let cache: Mutex<Option<(Instant, Hardware)>> = Mutex::new(None);
        assert!(
            Supervisor::census_from_cache(&cache, ttl).is_none(),
            "empty cache = miss"
        );
        *cache.lock().unwrap() = Some((Instant::now(), hw.clone()));
        assert!(
            Supervisor::census_from_cache(&cache, ttl).is_some(),
            "fresh entry = hit"
        );
        *cache.lock().unwrap() = Some((
            Instant::now().checked_sub(Duration::from_secs(11)).unwrap(),
            hw,
        ));
        assert!(
            Supervisor::census_from_cache(&cache, ttl).is_none(),
            "expired entry = miss"
        );
    }

    #[test]
    fn unit__settle_report__no_pick_falls_back_to_max_free_card() {
        let pre = hw_of(vec![
            gpu("full", "NVIDIA A", 8_000, 7_000),
            gpu("idle", "NVIDIA B", 8_000, 8_000),
        ]);
        let post = hw_of(vec![
            gpu("full", "NVIDIA A", 8_000, 7_000),
            gpu("idle", "NVIDIA B", 8_000, 3_000),
        ]);
        let (card, taken, _) = settle_report(&pre, &post, None).expect("a card exists");
        assert_eq!(card, "idle", "max-free card of the AFTER snapshot");
        assert_eq!(taken, 5_000);
    }

    #[test]
    fn unit__settle_report__missing_card_is_none() {
        let pre = hw_of(vec![gpu("dg", "NVIDIA A", 8_000, 7_000)]);
        let post = hw_of(Vec::new());
        assert!(settle_report(&pre, &post, Some("dg")).is_none());
    }

    #[test]
    fn unit__settle_report__card_missing_from_the_baseline_is_none() {
        // The baseline comes from one census and the after-snapshot from
        // another, and the two may name the same card differently (driver
        // name vs index label). A card the baseline never saw has no
        // free-VRAM delta: reporting zero would read as "this child holds
        // no VRAM" and let the capacity gate over-admit.
        let pre = hw_of(vec![gpu(
            "NVIDIA GeForce RTX 4070 Laptop GPU",
            "NVIDIA GeForce RTX 4070 Laptop GPU",
            8_188,
            6_000,
        )]);
        let post = hw_of(vec![gpu(
            "CUDA0",
            "NVIDIA GeForce RTX 4070 Laptop GPU",
            8_188,
            1_000,
        )]);
        assert!(settle_report(&pre, &post, Some("CUDA0")).is_none());
        assert!(settle_report(&pre, &post, None).is_none());
    }

    #[test]
    fn unit__model_hints__per_model_wins_and_global_fallback() {
        let sup = routing_sup(1);
        assert_eq!(sup.cache_hint_for("m"), None, "nothing measured anywhere");
        sup.cache_hint.set(0.5);
        assert_eq!(sup.cache_hint_for("m"), Some(0.5), "unseen model -> global");
        sup.set_model_hints("m", Some(0.9), None);
        assert_eq!(
            sup.cache_hint_for("m"),
            Some(0.9),
            "measured model -> own hint"
        );
        assert_eq!(
            sup.cache_hint_for("other"),
            Some(0.5),
            "other models keep the global fallback"
        );
        // An entry created by an accept-only write still falls back for
        // cache (that model's cache was never measured).
        sup.set_model_hints("spec-only", None, Some(0.4));
        assert_eq!(sup.cache_hint_for("spec-only"), Some(0.5));
        assert_eq!(sup.accept_hint_for("spec-only"), Some(0.4));
        assert_eq!(
            sup.accept_hint_for("m"),
            None,
            "accept never measured for m"
        );
    }

    #[test]
    fn unit__model_hints__snapshot_sorted_and_shaped() {
        let sup = routing_sup(1);
        sup.set_model_hints("zeta", Some(0.2), Some(0.8));
        sup.set_model_hints("alpha", Some(0.7), None);
        sup.note_model_throughput("zeta", 120, 0.5, 0);
        let rows = sup.model_hint_snapshot();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].0, "alpha", "sorted by model name");
        assert_eq!(rows[0].1, Some(0.7));
        assert_eq!(rows[0].2, None);
        assert_eq!(rows[0].3, None, "alpha never served a completion");
        assert_eq!(rows[1].0, "zeta");
        assert_eq!(rows[1].2, Some(0.8));
        assert_eq!(rows[1].3, Some(240.0), "120 tokens over 0.5s");
    }

    #[test]
    fn unit__model_hints__none_windows_keep_last_value() {
        let sup = routing_sup(1);
        sup.set_model_hints("m", Some(0.9), Some(0.6));
        // Idle/dense window: both None - nothing may zero out.
        sup.set_model_hints("m", None, None);
        assert_eq!(sup.cache_hint_for("m"), Some(0.9));
        assert_eq!(sup.accept_hint_for("m"), Some(0.6));
    }

    #[test]
    fn unit__note_model_throughput__ewma_blends_and_guards() {
        let sup = routing_sup(1);
        // Degenerate observations are dropped, never recorded as zeroes.
        sup.note_model_throughput("m", 0, 1.0, 0);
        sup.note_model_throughput("m", 10, 0.0, 1);
        sup.note_model_throughput("m", 10, f64::NAN, 2);
        assert_eq!(sup.decode_rate_for("m"), None, "no valid observation yet");
        assert_eq!(
            sup.decode_rate_for("unseen"),
            None,
            "decode never falls back across models"
        );
        // Seed: 100 tokens over 1s.
        sup.note_model_throughput("m", 100, 1.0, 0);
        assert_eq!(sup.decode_rate_for("m"), Some(100.0));
        // Blend: 200 tok/s sample -> 0.7*100 + 0.3*200 = 130.
        sup.note_model_throughput("m", 200, 1.0, 1);
        assert_eq!(sup.decode_rate_for("m"), Some(130.0));
    }

    #[test]
    fn unit__route_cost__taxonomy() {
        // Neutral rate: unmeasured model, no pressure, 100 output tokens
        // -> 100/50 = 2.0s exactly, prefill fully cached away.
        let base = route_cost(None, Some(1.0), 0, 4, 1_000, 100);
        assert!((base - 2.0).abs() < 1e-9, "got {base}");
        // Queue depth adds half a second per queued admission.
        let queued = route_cost(None, Some(1.0), 2, 4, 1_000, 100);
        assert!((queued - base - 1.0).abs() < 1e-9, "got {queued}");
        // Zero headroom under demand adds the starved-slot penalty.
        let starved = route_cost(None, Some(1.0), 1, 0, 1_000, 100);
        assert!((starved - base - 0.5 - 1.0).abs() < 1e-9, "got {starved}");
        // Zero headroom alone (no demand) must NOT starve.
        let idle_starve = route_cost(None, Some(1.0), 0, 0, 1_000, 100);
        assert!((idle_starve - base).abs() < 1e-9, "got {idle_starve}");
        // Uncached prefill bills prompt tokens at rate*4 per token.
        let uncached = route_cost(Some(50.0), None, 0, 4, 1_000, 100);
        assert!((uncached - 2.0 - 5.0).abs() < 1e-9, "got {uncached}");
        // A faster model is strictly cheaper for the same ask.
        let faster = route_cost(Some(100.0), None, 0, 4, 1_000, 100);
        assert!(faster < uncached);
        // Monotonic in expected output.
        let longer = route_cost(Some(50.0), None, 0, 4, 1_000, 200);
        assert!(longer > uncached);
    }

    #[allow(non_snake_case)] // suite convention: unit__scenario__expected
    #[tokio::test]
    async fn unit__spec_governor__saturation_streak_parks_and_queues() {
        let sup = routing_sup(1);
        sup.mut_config(|c| c.spec_auto_manage = true);
        let (mut inst, ph) = fake_instance("m", InstanceState::Ready, 5);
        Arc::get_mut(&mut inst).expect("sole owner").argv = vec![
            "llama-server".into(),
            "-np".into(),
            "4".into(),
            "--ctx-size".into(),
            "65536".into(),
        ];
        sup.instances.insert("m".into(), inst);
        // Window 1: streak builds, no action yet.
        sup.spec_governor_window("m", None);
        assert!(sup.spec_override.get("m").is_none());
        assert_eq!(
            sup.spec_governor_snapshot(),
            vec![("m".to_string(), false)],
            "watching after one bad window"
        );
        // Window 2: threshold - parked, reshape queued for the live key.
        sup.spec_governor_window("m", None);
        assert_eq!(
            sup.spec_override.get("m").map(|v| v.value().clone()),
            Some("off".to_string())
        );
        assert_eq!(
            sup.reshape_queue.get("m").map(|v| v.value().clone()),
            Some("m".to_string())
        );
        assert_eq!(sup.spec_governor_snapshot(), vec![("m".to_string(), true)]);
        kill_all(&[ph]);
    }

    #[allow(non_snake_case)] // suite convention: unit__scenario__expected
    #[tokio::test]
    async fn unit__spec_governor__accept_collapse_parks_without_saturation() {
        let sup = routing_sup(1);
        sup.mut_config(|c| c.spec_auto_manage = true);
        // No instances at all: nothing saturated - only the acceptance
        // floor breach can fire (a spec child reporting 0.10).
        sup.spec_governor_window("m", Some(0.10));
        sup.spec_governor_window("m", Some(0.12));
        assert_eq!(
            sup.spec_override.get("m").map(|v| v.value().clone()),
            Some("off".to_string())
        );
        // Healthy acceptance never builds a streak.
        sup.spec_override.remove("m");
        sup.spec_gov.remove("m");
        for _ in 0..5 {
            sup.spec_governor_window("m", Some(0.9));
        }
        assert!(sup.spec_override.get("m").is_none());
        assert_eq!(sup.spec_governor_snapshot().len(), 0);
    }

    #[allow(non_snake_case)] // suite convention: unit__scenario__expected
    #[tokio::test]
    async fn unit__spec_governor__knob_off_is_inert() {
        let sup = routing_sup(1);
        sup.mut_config(|c| c.spec_auto_manage = false); // explicit off: default is on
        let (inst, ph) = fake_instance("m", InstanceState::Ready, 9);
        sup.instances.insert("m".into(), inst);
        for _ in 0..5 {
            sup.spec_governor_window("m", Some(0.01));
        }
        assert!(sup.spec_override.get("m").is_none());
        assert_eq!(sup.spec_governor_snapshot().len(), 0);
        kill_all(&[ph]);
    }

    #[allow(non_snake_case)] // suite convention: unit__scenario__expected
    #[tokio::test]
    async fn unit__spec_governor__default_on_healthy_never_parks() {
        // Defaults ship speculation (spec=auto, ngram fallback) WITH the
        // governor armed. Healthy windows - high acceptance, no queue
        // pressure - must leave both override and streak state empty.
        let sup = routing_sup(1); // defaults: spec_auto_manage = true
        let (inst, ph) = fake_instance("m", InstanceState::Ready, 9);
        sup.instances.insert("m".into(), inst);
        for _ in 0..5 {
            sup.spec_governor_window("m", Some(0.97));
        }
        assert!(sup.spec_override.get("m").is_none());
        assert!(sup.spec_gov.get("m").is_none());
        kill_all(&[ph]);
    }

    #[allow(non_snake_case)] // suite convention: unit__scenario__expected
    #[tokio::test]
    async fn unit__spec_governor__overlay_pin_and_config_off_exempt() {
        // Overlay pin: a user policy statement - never governed.
        let sup = routing_sup(1);
        sup.mut_config(|c| c.spec_auto_manage = true);
        sup.mut_config(|c| {
            c.model_overrides.insert(
                "m".into(),
                ModelOverride {
                    spec: Some("ngram".into()),
                    ..Default::default()
                },
            );
        });
        let (inst, ph) = fake_instance("m", InstanceState::Ready, 9);
        sup.instances.insert("m".into(), inst);
        for _ in 0..3 {
            sup.spec_governor_window("m", Some(0.01));
        }
        assert!(sup.spec_override.get("m").is_none());
        kill_all(&[ph]);

        // Global config already dense: nothing to manage.
        let sup = routing_sup(1);
        sup.mut_config(|c| c.spec_auto_manage = true);
        sup.mut_config(|c| c.spec = "off".into());
        let (inst, ph) = fake_instance("m", InstanceState::Ready, 9);
        sup.instances.insert("m".into(), inst);
        for _ in 0..3 {
            sup.spec_governor_window("m", None);
        }
        assert!(sup.spec_override.get("m").is_none());
        kill_all(&[ph]);
    }

    #[allow(non_snake_case)] // suite convention: unit__scenario__expected
    #[tokio::test]
    async fn unit__spec_governor__recovers_after_quiet_streak_and_resets_on_bad_window() {
        let sup = routing_sup(1);
        sup.mut_config(|c| c.spec_auto_manage = true);
        let (mut inst, ph) = fake_instance("m", InstanceState::Ready, 0);
        Arc::get_mut(&mut inst).expect("sole owner").argv = vec![
            "llama-server".into(),
            "-np".into(),
            "4".into(),
            "--ctx-size".into(),
            "65536".into(),
        ];
        sup.instances.insert("m".into(), inst);
        sup.spec_override.insert("m".into(), "off".into());

        // Parked: one bad window (acceptance collapse) resets the
        // recover streak; then quiet windows rebuild it from zero.
        sup.spec_governor_window("m", Some(0.9)); // quiet: streak = 1
        sup.spec_governor_window("m", Some(0.1)); // bad: reset
        for _ in 0..(SPEC_GOV_RECOVER_STREAK - 1) {
            sup.spec_governor_window("m", Some(0.9));
        }
        assert!(
            sup.spec_override.get("m").is_some(),
            "one window short of recovery"
        );
        sup.spec_governor_window("m", Some(0.9));
        assert!(sup.spec_override.get("m").is_none());
        assert_eq!(
            sup.reshape_queue.get("m").map(|v| v.value().clone()),
            Some("m".to_string()),
            "recovery queues the restore reshape"
        );
        kill_all(&[ph]);
    }

    #[allow(non_snake_case)] // suite convention: unit__scenario__expected
    #[tokio::test]
    async fn unit__spec_governor__re_park_escalates_the_restore_hold() {
        let sup = routing_sup(1);
        sup.mut_config(|c| c.spec_auto_manage = true);
        let (mut inst, ph) = fake_instance("m", InstanceState::Ready, 0);
        Arc::get_mut(&mut inst).expect("sole owner").argv = vec![
            "llama-server".into(),
            "-np".into(),
            "4".into(),
            "--ctx-size".into(),
            "65536".into(),
        ];
        sup.instances.insert("m".into(), inst);

        // First park of the episode: two collapse windows park it, and
        // the baseline quiet streak restores it (today's behavior).
        for _ in 0..SPEC_GOV_OFF_STREAK {
            sup.spec_governor_window("m", Some(0.01));
        }
        assert!(sup.spec_override.get("m").is_some(), "parked first");
        for _ in 0..SPEC_GOV_RECOVER_STREAK {
            sup.spec_governor_window("m", Some(0.9));
        }
        assert!(
            sup.spec_override.get("m").is_none(),
            "first park recovers at the baseline streak"
        );

        // The workload collapses again right after the restore: the
        // re-park must now outlast the first hold-ladder rung.
        for _ in 0..SPEC_GOV_OFF_STREAK {
            sup.spec_governor_window("m", Some(0.01));
        }
        assert!(sup.spec_override.get("m").is_some(), "re-parked");
        for _ in 0..SPEC_GOV_RECOVER_STREAK {
            sup.spec_governor_window("m", Some(0.9));
        }
        assert!(
            sup.spec_override.get("m").is_some(),
            "the baseline streak no longer restores a re-parked model"
        );
        for _ in 0..(SPEC_GOV_HOLD_LADDER[0] - SPEC_GOV_RECOVER_STREAK - 1) {
            sup.spec_governor_window("m", Some(0.9));
        }
        assert!(
            sup.spec_override.get("m").is_some(),
            "one window short of the rung-1 hold"
        );
        sup.spec_governor_window("m", Some(0.9));
        assert!(
            sup.spec_override.get("m").is_none(),
            "outlasting the rung-1 hold restores it"
        );
        kill_all(&[ph]);
    }

    #[allow(non_snake_case)] // suite convention: unit__scenario__expected
    #[tokio::test]
    async fn unit__spec_governor__hold_ladder_caps_at_the_last_rung() {
        let sup = routing_sup(1);
        sup.mut_config(|c| c.spec_auto_manage = true);
        let (mut inst, ph) = fake_instance("m", InstanceState::Ready, 0);
        Arc::get_mut(&mut inst).expect("sole owner").argv = vec![
            "llama-server".into(),
            "-np".into(),
            "4".into(),
            "--ctx-size".into(),
            "65536".into(),
        ];
        sup.instances.insert("m".into(), inst);
        // A far-along episode: five parks already happened. The hold
        // reads the ladder's capped last rung, not an out-of-range
        // index.
        sup.spec_override.insert("m".into(), "off".into());
        sup.spec_re_parks.insert("m".to_string(), 5);

        for _ in 0..(SPEC_GOV_HOLD_LADDER[2] - 1) {
            sup.spec_governor_window("m", Some(0.9));
        }
        assert!(
            sup.spec_override.get("m").is_some(),
            "one window short of the capped hold"
        );
        sup.spec_governor_window("m", Some(0.9));
        assert!(
            sup.spec_override.get("m").is_none(),
            "the capped rung is the deepest hold the ladder asks for"
        );
        kill_all(&[ph]);
    }

    #[allow(non_snake_case)] // suite convention: unit__scenario__expected
    #[tokio::test]
    async fn unit__spec_governor__sustained_health_resets_the_hold_ladder() {
        let sup = routing_sup(1);
        sup.mut_config(|c| c.spec_auto_manage = true);
        let (mut inst, ph) = fake_instance("m", InstanceState::Ready, 0);
        Arc::get_mut(&mut inst).expect("sole owner").argv = vec![
            "llama-server".into(),
            "-np".into(),
            "4".into(),
            "--ctx-size".into(),
            "65536".into(),
        ];
        sup.instances.insert("m".into(), inst);

        // Park once and escalate the ladder with a re-park.
        for _ in 0..SPEC_GOV_OFF_STREAK {
            sup.spec_governor_window("m", Some(0.01));
        }
        for _ in 0..SPEC_GOV_RECOVER_STREAK {
            sup.spec_governor_window("m", Some(0.9));
        }
        assert!(sup.spec_override.get("m").is_none());
        for _ in 0..SPEC_GOV_OFF_STREAK {
            sup.spec_governor_window("m", Some(0.01));
        }
        assert!(sup.spec_override.get("m").is_some(), "re-parked");
        assert!(
            sup.spec_re_parks.get("m").is_some_and(|v| *v.value() >= 2),
            "the episode remembers its re-parks"
        );

        // The restore lands, then the child proves sustained
        // speculation health while watching: a full healthy streak
        // closes the episode.
        for _ in 0..SPEC_GOV_HOLD_LADDER[0] {
            sup.spec_governor_window("m", Some(0.9));
        }
        assert!(sup.spec_override.get("m").is_none(), "restored");
        for _ in 0..SPEC_GOV_RECOVER_STREAK {
            sup.spec_governor_window("m", Some(0.9));
        }
        assert!(
            sup.spec_re_parks.get("m").is_none(),
            "sustained health cleared the ladder"
        );

        // The next park is a fresh episode: the baseline streak
        // restores it again.
        for _ in 0..SPEC_GOV_OFF_STREAK {
            sup.spec_governor_window("m", Some(0.01));
        }
        assert!(sup.spec_override.get("m").is_some(), "fresh episode parked");
        for _ in 0..SPEC_GOV_RECOVER_STREAK {
            sup.spec_governor_window("m", Some(0.9));
        }
        assert!(
            sup.spec_override.get("m").is_none(),
            "a fresh episode recovers at the baseline streak"
        );
        kill_all(&[ph]);
    }

    #[allow(non_snake_case)] // suite convention: unit__scenario__expected
    #[test]
    fn unit__governed_spec_default__override_then_config() {
        let sup = routing_sup(1);
        assert_eq!(sup.governed_spec_default("m"), sup.cfg().spec);
        sup.spec_override.insert("m".into(), "off".into());
        assert_eq!(sup.governed_spec_default("m"), "off");
        assert_eq!(sup.governed_spec_default("other"), sup.cfg().spec);
    }

    #[allow(non_snake_case)] // suite convention: unit__scenario__expected
    #[test]
    fn unit__spec_governor_snapshot__sorted_and_labeled() {
        let sup = routing_sup(1);
        sup.spec_gov
            .insert("zeta".to_string(), SpecGovState::default());
        sup.spec_override
            .insert("alpha".to_string(), "off".to_string());
        // A model with both streak state and an override reports parked
        // once (no duplicate rows).
        sup.spec_gov
            .insert("alpha".to_string(), SpecGovState::default());
        assert_eq!(
            sup.spec_governor_snapshot(),
            vec![("alpha".to_string(), true), ("zeta".to_string(), false),]
        );
    }

    #[allow(non_snake_case)] // suite convention: unit__scenario__expected
    #[tokio::test]
    async fn unit__ubatch_governor__saturation_streak_escalates_rung_by_rung() {
        let sup = routing_sup(1);
        sup.mut_config(|c| c.ubatch_auto = true);
        let (mut inst, ph) = fake_instance("m", InstanceState::Ready, 5);
        Arc::get_mut(&mut inst).expect("sole owner").argv = vec![
            "llama-server".into(),
            "-np".into(),
            "4".into(),
            "--ctx-size".into(),
            "65536".into(),
        ];
        sup.instances.insert("m".into(), inst);
        // Two saturated windows reach rung 1 (1024) and queue a reshape.
        sup.ubatch_governor_window("m");
        assert_eq!(sup.governed_ubatch("m"), None, "streak builds first");
        sup.ubatch_governor_window("m");
        assert_eq!(sup.governed_ubatch("m"), Some(1024));
        assert_eq!(
            sup.reshape_queue.get("m").map(|v| v.value().clone()),
            Some("m".to_string())
        );
        assert_eq!(
            sup.ubatch_governor_snapshot(),
            vec![("m".to_string(), 1024)]
        );
        // Another streak reaches the top rung (2048)...
        sup.ubatch_governor_window("m");
        sup.ubatch_governor_window("m");
        assert_eq!(sup.governed_ubatch("m"), Some(2048));
        // ...and a further streak holds there without looping.
        sup.ubatch_governor_window("m");
        sup.ubatch_governor_window("m");
        assert_eq!(sup.governed_ubatch("m"), Some(2048));
        kill_all(&[ph]);
    }

    #[allow(non_snake_case)] // suite convention: unit__scenario__expected
    #[tokio::test]
    async fn unit__ubatch_governor__knob_off_is_inert() {
        let sup = routing_sup(1); // ubatch_auto defaults false
        let (inst, ph) = fake_instance("m", InstanceState::Ready, 9);
        sup.instances.insert("m".into(), inst);
        for _ in 0..5 {
            sup.ubatch_governor_window("m");
        }
        assert_eq!(sup.governed_ubatch("m"), None);
        assert_eq!(sup.ubatch_governor_snapshot().len(), 0);
        kill_all(&[ph]);
    }

    #[allow(non_snake_case)] // suite convention: unit__scenario__expected
    #[tokio::test]
    async fn unit__ubatch_governor__config_pin_is_exempt() {
        let sup = routing_sup(1);
        sup.mut_config(|c| c.ubatch_auto = true);
        sup.mut_config(|c| c.ubatch_size = 512);
        // A stale override from before the pin is cleared, never acted on.
        sup.ubatch_override.insert("m".into(), 2048);
        let (inst, ph) = fake_instance("m", InstanceState::Ready, 9);
        sup.instances.insert("m".into(), inst);
        for _ in 0..3 {
            sup.ubatch_governor_window("m");
        }
        assert_eq!(sup.governed_ubatch("m"), None, "pin clears stale state");
        assert_eq!(sup.ubatch_governor_snapshot().len(), 0);
        kill_all(&[ph]);
    }

    #[allow(non_snake_case)] // suite convention: unit__scenario__expected
    #[tokio::test]
    async fn unit__ubatch_governor__quiet_streak_steps_down_one_rung() {
        let sup = routing_sup(1);
        sup.mut_config(|c| c.ubatch_auto = true);
        sup.ubatch_override.insert("m".into(), 2048);
        // A live (idle) instance so step-downs have something to reshape;
        // load 0 keeps it unsaturated - every window is quiet.
        let (inst, ph) = fake_instance("m", InstanceState::Ready, 0);
        sup.instances.insert("m".into(), inst);
        for _ in 0..(UBATCH_GOV_RECOVER_STREAK - 1) {
            sup.ubatch_governor_window("m");
        }
        assert_eq!(
            sup.governed_ubatch("m"),
            Some(2048),
            "9 quiet hold the tier"
        );
        sup.ubatch_governor_window("m");
        assert_eq!(
            sup.governed_ubatch("m"),
            Some(1024),
            "10th steps down one rung"
        );
        assert_eq!(
            sup.reshape_queue.get("m").map(|v| v.value().clone()),
            Some("m".to_string()),
            "step-down queues the reshape"
        );
        // A second full streak returns to the engine default.
        for _ in 0..UBATCH_GOV_RECOVER_STREAK {
            sup.ubatch_governor_window("m");
        }
        assert_eq!(sup.governed_ubatch("m"), None);
        assert_eq!(sup.ubatch_governor_snapshot().len(), 0);
        kill_all(&[ph]);
    }

    #[allow(non_snake_case)] // suite convention: unit__scenario__expected
    #[test]
    fn unit__ubatch_governor_snapshot__sorted() {
        let sup = routing_sup(1);
        sup.ubatch_override.insert("zeta".to_string(), 1024);
        sup.ubatch_override.insert("alpha".to_string(), 2048);
        assert_eq!(
            sup.ubatch_governor_snapshot(),
            vec![("alpha".to_string(), 2048), ("zeta".to_string(), 1024)]
        );
    }

    #[allow(non_snake_case)] // suite convention: unit__scenario__expected
    #[test]
    fn unit__prefix_affinity__eviction_does_not_deadlock() {
        let sup = routing_sup(1);
        // Fill to cap; every call past the cap walks the eviction path.
        // Under the old if-let-held-Ref shape the cap-crossing call
        // self-deadlocked on the dashmap shard and this test hung.
        for convo in 0..PREFIX_AFFINITY_CAP as u64 {
            sup.note_prefix_affinity(&PrefixKey { sys: 1, convo }, "m");
        }
        assert_eq!(sup.prefix_affinity.len(), PREFIX_AFFINITY_CAP);
        let (tx, rx) = std::sync::mpsc::channel();
        let handle = std::thread::spawn(move || {
            sup.note_prefix_affinity(
                &PrefixKey {
                    sys: 1,
                    convo: PREFIX_AFFINITY_CAP as u64,
                },
                "m",
            );
            tx.send(()).expect("test channel alive");
        });
        rx.recv_timeout(std::time::Duration::from_secs(10))
            .expect("eviction deadlocked: dashmap Ref held across remove");
        handle.join().expect("affinity thread");
    }

    #[allow(non_snake_case)] // suite convention: unit__scenario__expected
    #[test]
    fn unit__note_transition__cap_eviction_does_not_deadlock() {
        let sup = routing_sup(1);
        // Consecutive distinct names build one edge per pair; CAP calls
        // fill the table and the next call crosses into eviction.
        for i in 0..=TRANSITIONS_CAP {
            sup.note_transition(&format!("m{i}"));
        }
        assert_eq!(sup.transitions.len(), TRANSITIONS_CAP);
        let (tx, rx) = std::sync::mpsc::channel();
        let handle = std::thread::spawn(move || {
            sup.note_transition("final-edge");
            tx.send(()).expect("test channel alive");
        });
        rx.recv_timeout(std::time::Duration::from_secs(10))
            .expect("eviction deadlocked: dashmap Ref held across remove");
        handle.join().expect("transitions thread");
    }

    #[allow(non_snake_case)] // suite convention: unit__scenario__expected
    #[test]
    fn unit__idle_ram_warm__gate_respects_knob_and_load_mode() {
        let mut cfg = Config::default();
        assert!(Supervisor::idle_ram_warm_enabled(&cfg)); // on by default
        cfg.idle_ram_warm = false;
        assert!(!Supervisor::idle_ram_warm_enabled(&cfg));
        cfg.idle_ram_warm = true;
        // direct-io exists to bypass the page cache - warming it would
        // fight the configured policy.
        cfg.load_mode = "direct-io".into();
        assert!(!Supervisor::idle_ram_warm_enabled(&cfg));
        cfg.load_mode = "mlock".into();
        assert!(Supervisor::idle_ram_warm_enabled(&cfg));
    }

    #[allow(non_snake_case)] // suite convention: unit__scenario__expected
    #[test]
    fn unit__repage_file__reads_whole_file_in_chunks() {
        // 9 MiB + change: crosses the 4 MiB warm chunk boundary twice.
        let payload: Vec<u8> = (0..9usize * 1024 * 1024 + 123)
            .map(|i| u8::try_from(i % 251).expect("i % 251 < 256"))
            .collect();
        let tmp = tempfile::NamedTempFile::new().expect("temp file");
        std::fs::write(tmp.path(), &payload).expect("write payload");
        assert_eq!(
            Supervisor::repage_file(tmp.path()).expect("repage ok"),
            payload.len() as u64
        );
        let missing = Supervisor::repage_file(std::path::Path::new("/nonexistent/w.gguf"));
        assert!(missing.is_err());
    }

    #[allow(non_snake_case)] // suite convention: unit__scenario__expected
    #[test]
    fn unit__bank_slot_of__legacy_suffixed_and_foreign() {
        use std::ffi::OsStr;
        // Legacy slot-0 name keeps its meaning: Some(0).
        assert_eq!(
            Supervisor::bank_slot_of(OsStr::new("_auto-16384"), 16384),
            Some(0)
        );
        // Suffixed members map to their slot id.
        assert_eq!(
            Supervisor::bank_slot_of(OsStr::new("_auto-16384-s1"), 16384),
            Some(1)
        );
        assert_eq!(
            Supervisor::bank_slot_of(OsStr::new("_auto-16384-s17"), 16384),
            Some(17)
        );
        // Different ctx, user checkpoints, manifests: not part of the set.
        assert_eq!(
            Supervisor::bank_slot_of(OsStr::new("_auto-8192-s1"), 16384),
            None
        );
        assert_eq!(Supervisor::bank_slot_of(OsStr::new("conv1"), 16384), None);
        assert_eq!(
            Supervisor::bank_slot_of(OsStr::new("_auto-16384.identity.json"), 16384),
            None
        );
    }

    /// Suspend-gap math: the wall-vs-monotonic divergence over one
    /// heartbeat window. Agreement and backward steps report zero;
    /// only a divergence beyond the report threshold yields a gap.
    #[allow(non_snake_case)] // suite convention: unit__scenario__expected
    #[test]
    fn unit__suspend_gap__matrix() {
        use std::time::Duration;
        // Clocks agree: no report.
        assert_eq!(
            Supervisor::suspend_gap_ms(Duration::from_secs(60), Duration::from_secs(60)),
            0
        );
        // Sub-threshold drift: stays silent (the 2 s noise floor).
        assert_eq!(
            Supervisor::suspend_gap_ms(Duration::from_millis(60_001), Duration::from_secs(60)),
            0
        );
        // Wall clock stepped backwards: never a suspend report.
        assert_eq!(
            Supervisor::suspend_gap_ms(Duration::from_secs(10), Duration::from_secs(60)),
            0
        );
        // A 7-hour S3 sleep across a 60 s monotonic window: the full
        // gap minus the threshold is attributed (the 2026-11-29
        // incident shape, scaled down).
        assert_eq!(
            Supervisor::suspend_gap_ms(Duration::from_secs(4_310), Duration::from_secs(70)),
            4_310_000 - 70_000 - 2_000
        );
    }

    /// The suspend counters start at zero on a fresh supervisor (the
    /// metrics gauges must not fire on a clean boot).
    #[allow(non_snake_case)] // suite convention: unit__scenario__expected
    #[test]
    fn unit__suspend_counters__start_at_zero() {
        use std::sync::atomic::Ordering;
        let (sup, _root) = gpu_sup();
        assert_eq!(
            sup.host_suspend_ms_total.load(Ordering::Relaxed),
            0,
            "clean boot reports no suspended time"
        );
        assert_eq!(
            sup.host_suspend_events_total.load(Ordering::Relaxed),
            0,
            "clean boot reports no suspend events"
        );
    }

    /// Capability truth table for the session-bank sweep: only
    /// llama-server speaks `/slots/{id}?action=save|restore`.
    #[allow(non_snake_case)] // suite convention: unit__scenario__expected
    #[test]
    fn unit__bank_capability__only_llama_family_supports_slot_banks() {
        use blazar_core::engine_kind::EngineKind;
        assert!(EngineKind::LlamaCpp.supports_slot_banks());
        for kind in [
            EngineKind::MistralRs,
            EngineKind::Sglang,
            EngineKind::SdCpp,
            EngineKind::Whisper,
            EngineKind::Piper,
            EngineKind::Mlx,
        ] {
            assert!(
                !kind.supports_slot_banks(),
                "{} must not advertise /slots banking",
                kind.as_str()
            );
        }
    }

    /// The capability gate is the first thing `bank_save` checks: a
    /// non-llama instance never dials the endpoint, so eviction on
    /// unsupported lanes costs zero HTTP (previously up to 2 s of
    /// timeout per slot against an endpoint that 404s).
    #[allow(non_snake_case)] // suite convention: unit__scenario__expected
    #[tokio::test]
    async fn unit__bank_capability__unsupported_kind_skips_save() {
        use blazar_core::engine_kind::EngineKind;
        let (sup, _root) = gpu_sup();
        assert!(sup.cfg().session_bank, "default config must bank");
        let server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .respond_with(
                wiremock::ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "n_saved": 5
                })),
            )
            // expect(0) also switches the server into recording mode,
            // which verify() turns into the zero-dial assertion.
            .expect(0)
            .mount(&server)
            .await;
        let endpoint = Endpoint::Tcp {
            host: "127.0.0.1".into(),
            port: server.address().port(),
        };
        let (inst, pid) =
            fake_instance_of_kind("m", InstanceState::Ready, 0, endpoint, EngineKind::Sglang);
        sup.bank_save(&inst).await;
        server.verify().await;
        assert!(
            !sup.bank_file("m", 8).exists(),
            "unsupported kind must not leave bank artifacts"
        );
        kill_all(&[pid]);
    }

    /// The supported lane keeps its contract: a llama instance's save
    /// sweep posts the ctx-scoped slot-0 checkpoint exactly once.
    #[allow(non_snake_case)] // suite convention: unit__scenario__expected
    #[tokio::test]
    async fn unit__bank_capability__supported_kind_saves() {
        let (sup, _root) = gpu_sup();
        let server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/slots/0"))
            .respond_with(
                wiremock::ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "n_saved": 5
                })),
            )
            .expect(1)
            .mount(&server)
            .await;
        let endpoint = Endpoint::Tcp {
            host: "127.0.0.1".into(),
            port: server.address().port(),
        };
        let (inst, pid) = fake_instance_at("m", InstanceState::Ready, 0, endpoint);
        // A completed request since the last bank: the save sweep is
        // armed (the dirty gate below turns a cold save into a no-dial).
        inst.bank_dirty.store(true, Ordering::SeqCst);
        sup.bank_save(&inst).await;
        server.verify().await;
        let hits = server
            .received_requests()
            .await
            .expect("expect() mock keeps recording on");
        let url = hits[0].url.as_str();
        assert!(
            url.contains("action=save") && url.contains("filename=_auto-8"),
            "save must target the ctx-scoped slot-0 checkpoint, got {url}"
        );
        kill_all(&[pid]);
    }

    /// Drain-time banking pins the total wall window across ALL dirty
    /// instances, not per instance: the shutdown itself must stay
    /// bounded (S2) even with a fleet of dirty children. Past the cap
    /// the remaining instances evict cold - whatever bank they already
    /// have on disk still restores on respawn.
    #[tokio::test]
    async fn unit__bank_drain__shutdown_all_banks_dirty_session_before_evict() {
        let (sup, _root) = gpu_sup();
        let server = wiremock::MockServer::start().await;
        // The drain pass must dial the slot save exactly once BEFORE
        // the child is evicted - that is the whole point of the hook
        // (SIGTERM otherwise drops KV the idle ladder never baked).
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/slots/0"))
            .respond_with(
                wiremock::ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "n_saved": 5
                })),
            )
            .expect(1)
            .mount(&server)
            .await;
        let endpoint = Endpoint::Tcp {
            host: "127.0.0.1".into(),
            port: server.address().port(),
        };
        let (inst, pid) = fake_instance_at("m", InstanceState::Ready, 0, endpoint);
        inst.bank_dirty.store(true, Ordering::SeqCst);
        sup.instances.insert("m".into(), inst);
        sup.shutdown_all().await.expect("shutdown_all succeeds");
        server.verify().await;
        assert!(
            sup.instances.get("m").is_none(),
            "instance must be evicted by shutdown_all"
        );
        kill_all(&[pid]);
    }

    /// Live-repro'd 2026-11-03 (F3 happy-path cell): the evict-time
    /// save of an already-banked, sleeping child returns `n_saved: 0`
    /// and the Some(0) branch deleted the GOOD pre-sleep payload. The
    /// sweep must never dial when nothing changed since the last bank.
    #[allow(non_snake_case)] // suite convention: unit__scenario__expected
    #[tokio::test]
    async fn unit__bank_capability__not_dirty_never_dials_and_keeps_existing_payload() {
        let (sup, _root) = gpu_sup();
        let server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/slots/0"))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({ "n_saved": 0 })),
            )
            // Zero dials: a not-dirty instance must not even attempt a
            // save (an attempt against a sleeping child returns 0 and
            // the Some(0) branch would drop the existing checkpoint).
            .expect(0)
            .mount(&server)
            .await;
        let endpoint = Endpoint::Tcp {
            host: "127.0.0.1".into(),
            port: server.address().port(),
        };
        let (inst, pid) = fake_instance_at("m", InstanceState::Sleeping, 0, endpoint);
        // bank_dirty = false: the pre-sleep reaper sweep already banked
        // this instance; a payload sits on disk at the exact path the
        // sweep's Some(0) branch would delete.
        let payload = sup.bank_slot_file("m", inst.profile_ctx, 1);
        if let Some(parent) = payload.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(&payload, vec![0u8; 2048]).unwrap();
        sup.bank_save(&inst).await;
        server.verify().await;
        assert!(
            payload.exists(),
            "not-dirty sweep must leave the existing checkpoint untouched"
        );
        kill_all(&[pid]);
    }

    /// Shared body for the bank-before-sleep reaper pins: one mock
    /// child endpoint, one fabricated llama instance aged `idle_secs`
    /// with a chosen `bank_dirty` state, inserted under key "m".
    async fn bank_reap_fixture(
        config: Config,
        idle_secs: u64,
        dirty: bool,
        kind: blazar_core::engine_kind::EngineKind,
    ) -> (Supervisor, wiremock::MockServer, Arc<Instance>, u32) {
        let (sup, _root) = gpu_sup_with(
            vec![GpuInfo {
                name: "g".into(),
                description: "S".into(),
                total_mib: 8_188,
                free_mib: 8_188,
            }],
            config,
        );
        let server = wiremock::MockServer::start().await;
        let endpoint = Endpoint::Tcp {
            host: "127.0.0.1".into(),
            port: server.address().port(),
        };
        let (inst, pid) = fake_instance_of_kind("m", InstanceState::Ready, 0, endpoint, kind);
        *inst.last_used.write().expect("idle lock") = Instant::now()
            .checked_sub(Duration::from_secs(idle_secs))
            .unwrap();
        inst.bank_dirty.store(dirty, Ordering::SeqCst);
        sup.instances.insert("m".into(), inst.clone());
        (sup, server, inst, pid)
    }

    fn hot_reload_config() -> Config {
        Config::default()
    }

    #[tokio::test]
    async fn unit__reload_config_now__valid_file_swaps_and_publishes() {
        let sup = gpu_sup_with(
            vec![GpuInfo {
                name: "g".into(),
                description: "S".into(),
                total_mib: 8_188,
                free_mib: 8_188,
            }],
            hot_reload_config(),
        )
        .0;
        let mut rx = sup.bus.subscribe();
        std::fs::create_dir_all(sup.dirs.config_file().parent().unwrap()).unwrap();
        std::fs::write(sup.dirs.config_file(), "idle_timeout_secs = 600\n").unwrap();
        let outcome = sup.reload_config_now().expect("valid file must apply");
        assert!(outcome.applied, "first apply of a written file");
        assert!(outcome.cold_only.is_empty(), "idle_timeout_secs is hot");
        assert_eq!(sup.cfg().idle_timeout_secs, 600);
        // Second call is a no-op: the (mtime, size) fingerprint matches.
        let again = sup.reload_config_now().expect("same file, same result");
        assert!(!again.applied, "fingerprint debounce");
        // The swap published ConfigReloaded exactly once per apply.
        let mut saw_reload = 0;
        while let Ok(ev) = rx.try_recv() {
            if matches!(ev, crate::events::BlazarEvent::ConfigReloaded { .. }) {
                saw_reload += 1;
            }
        }
        assert_eq!(saw_reload, 1, "one event for one real apply");
    }

    #[tokio::test]
    async fn unit__reload_config_now__keys_diff_flags_keys_changed() {
        let sup = gpu_sup_with(
            vec![GpuInfo {
                name: "g".into(),
                description: "S".into(),
                total_mib: 8_188,
                free_mib: 8_188,
            }],
            hot_reload_config(),
        )
        .0;
        std::fs::create_dir_all(sup.dirs.config_file().parent().unwrap()).unwrap();
        // Boot config has zero keys; adding one must flag the auth
        // dimension so the caller hot-swaps the live limiter.
        std::fs::write(
            sup.dirs.config_file(),
            "[[keys]]\nname = \"a\"\nkey = \"plm_alpha\"\n",
        )
        .unwrap();
        let outcome = sup.reload_config_now().expect("valid file must apply");
        assert!(outcome.keys_changed, "keys appended -> hot-swap required");
        assert_eq!(sup.cfg().keys.len(), 1);
        // Same file again: debounce, and keys dimension stays quiet.
        let again = sup.reload_config_now().expect("same file, same result");
        assert!(
            !again.applied && !again.keys_changed,
            "fingerprint debounce"
        );
        // Editing the key's scope in place is still a change.
        std::fs::write(
            sup.dirs.config_file(),
            "[[keys]]\nname = \"a\"\nkey = \"plm_alpha\"\nmodels = [\"m\"]\n",
        )
        .unwrap();
        let scoped = sup.reload_config_now().expect("edited file must apply");
        assert!(scoped.keys_changed, "key edited in place -> still a change");
        // Removing every key (back to authless) must flag too - the
        // reverse direction once left a stale limiter enforcing ghosts.
        std::fs::write(sup.dirs.config_file(), "idle_timeout_secs = 600\n").unwrap();
        let emptied = sup.reload_config_now().expect("valid file must apply");
        assert!(emptied.keys_changed, "keys removed -> hot-swap required");
        assert_eq!(sup.cfg().keys, [] as [blazar_core::ApiKey; 0]);
    }

    #[tokio::test]
    async fn unit__reload_config_now__cold_knob_flagged_in_diff() {
        let sup = gpu_sup_with(
            vec![GpuInfo {
                name: "g".into(),
                description: "S".into(),
                total_mib: 8_188,
                free_mib: 8_188,
            }],
            hot_reload_config(),
        )
        .0;
        std::fs::create_dir_all(sup.dirs.config_file().parent().unwrap()).unwrap();
        std::fs::write(sup.dirs.config_file(), "port = 12345\n").unwrap();
        let outcome = sup.reload_config_now().expect("valid file must apply");
        assert_eq!(
            outcome.cold_only,
            vec!["port".to_string()],
            "bind-time knobs are named, not silently ignored"
        );
    }

    #[tokio::test]
    async fn unit__discovery_lifecycle__boot_off_hot_on_hot_off_without_restart() {
        // The responder is a lifecycle task spawned unconditionally: a
        // daemon booted with the beacon OFF must start answering the
        // moment a config hot-reload enables it, and go silent (socket
        // released) the moment a reload disables it - all through the
        // REAL reload machinery (file write + reload_config_now), no
        // restart, no direct config mutation.
        let probe = std::net::UdpSocket::bind(("127.0.0.1", 0)).unwrap();
        let port = probe.local_addr().unwrap().port();
        drop(probe);
        let config = Config {
            discovery_port: port,
            discovery_enabled: false,
            ..Config::default()
        };
        let sup = Arc::new(
            gpu_sup_with(
                vec![GpuInfo {
                    name: "g".into(),
                    description: "S".into(),
                    total_mib: 8_188,
                    free_mib: 8_188,
                }],
                config,
            )
            .0,
        );
        let responder = tokio::spawn(crate::discovery::run_discovery_responder(
            sup.clone(),
            11438,
        ));
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        let silent = crate::discovery::seek_gateway(port, std::time::Duration::from_millis(700))
            .await
            .unwrap();
        assert!(silent.is_none(), "boot-off must keep the beacon silent");
        // Hot ON through the real machinery: file + reload.
        std::fs::create_dir_all(sup.dirs.config_file().parent().unwrap()).unwrap();
        std::fs::write(
            sup.dirs.config_file(),
            format!("discovery_enabled = true\ndiscovery_port = {port}\n"),
        )
        .unwrap();
        sup.reload_config_now().expect("enabling reload must apply");
        let found = crate::discovery::seek_gateways(port, std::time::Duration::from_secs(3))
            .await
            .unwrap();
        assert!(
            !found.is_empty(),
            "flag on must bind and answer without a restart"
        );
        // The beacon answers BOTH the same-host unicast (127.0.0.1) and
        // the LAN broadcast, so WHICH reply lands first is a race the
        // host's interface order decides - assert the deterministic
        // invariant instead: the loopback route carries the served port.
        assert!(
            found
                .iter()
                .any(|(base, _)| base == "http://127.0.0.1:11438"),
            "same-host seeker must see the beacon on loopback (replies: {found:?})"
        );
        // Hot OFF through the same machinery: socket released.
        std::fs::write(
            sup.dirs.config_file(),
            format!("discovery_enabled = false\ndiscovery_port = {port}\n"),
        )
        .unwrap();
        sup.reload_config_now()
            .expect("disabling reload must apply");
        let silent_again =
            crate::discovery::seek_gateway(port, std::time::Duration::from_millis(700))
                .await
                .unwrap();
        assert!(silent_again.is_none(), "flag off must unbind the beacon");
        responder.abort();
    }

    #[tokio::test]
    async fn unit__reload_config_now__invalid_file_keeps_running_config() {
        let sup = gpu_sup_with(
            vec![GpuInfo {
                name: "g".into(),
                description: "S".into(),
                total_mib: 8_188,
                free_mib: 8_188,
            }],
            hot_reload_config(),
        )
        .0;
        let mut rx = sup.bus.subscribe();
        std::fs::create_dir_all(sup.dirs.config_file().parent().unwrap()).unwrap();
        std::fs::write(sup.dirs.config_file(), "%%% this is not toml %%%\n").unwrap();
        let err = sup
            .reload_config_now()
            .expect_err("garbage must be refused");
        assert!(
            err.contains("keeping the running config"),
            "teaching error, got: {err}"
        );
        // Defaults stay out: the pre-reload config is still live.
        assert_eq!(
            sup.cfg().idle_timeout_secs,
            Config::default().idle_timeout_secs
        );
        let mut failed = false;
        while let Ok(ev) = rx.try_recv() {
            if matches!(ev, crate::events::BlazarEvent::ConfigReloadFailed { .. }) {
                failed = true;
            }
            if matches!(ev, crate::events::BlazarEvent::ConfigReloaded { .. }) {
                panic!("a refused reload must never publish success");
            }
        }
        assert!(failed, "failure event published for observability");
    }

    fn bank_reap_config() -> Config {
        // idle_sleep 60 with a 30 s lead-in: the bank threshold sits at
        // 30 s of idle, the (mocked) self-sleep at 60 s.
        Config {
            idle_sleep_secs: 60,
            ..Config::default()
        }
    }

    /// W2: a child whose slot saves keep failing must not be dialed
    /// forever. Six straight failed sweeps surrender the instance
    /// (the reaper stops dialing while the marker stays armed), new
    /// traffic re-arms it, and a succeeding sweep clears the whole
    /// failure epoch. Live shape: the 2026-11-29 suspend-damaged slot
    /// that churned every ~10 s for 60+ sweeps.
    #[allow(non_snake_case)] // suite convention: unit__scenario__expected
    #[tokio::test]
    async fn unit__reaper_bank_churn__failed_sweeps_surrender_then_new_traffic_re_arms() {
        let (sup, server, inst, pid) = bank_reap_fixture(
            bank_reap_config(),
            40,
            true,
            blazar_core::engine_kind::EngineKind::LlamaCpp,
        )
        .await;
        // Every save dials and fails: the child's slot state is broken.
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/slots/0"))
            .respond_with(wiremock::ResponseTemplate::new(500))
            .expect(6)
            .mount(&server)
            .await;
        for _ in 0..6 {
            sup.reap_once().await;
        }
        assert_eq!(
            inst.bank_save_streak.load(Ordering::SeqCst),
            6,
            "six failed sweeps count the streak"
        );
        assert!(
            inst.bank_save_surrendered.load(Ordering::SeqCst),
            "the streak threshold surrenders the sweep"
        );
        assert!(
            inst.bank_dirty.load(Ordering::SeqCst),
            "surrender keeps the marker armed - the KV is still unbanked"
        );
        assert!(
            sup.bank_save_failures_total.load(Ordering::Relaxed) >= 6,
            "lifetime failure gauge counts every failed slot"
        );
        // Surrendered: further reaps must not dial (expect(6) still
        // holds - the mock would fail verification on a 7th hit).
        for _ in 0..3 {
            sup.reap_once().await;
        }
        assert_eq!(
            inst.bank_save_streak.load(Ordering::SeqCst),
            6,
            "a surrendered instance is not dialed, so the streak freezes"
        );
        // New traffic re-arms the epoch: the completed request could
        // have changed KV, and the child gets a fresh chance.
        sup.mark_bank_dirty(&inst);
        assert!(!inst.bank_save_surrendered.load(Ordering::SeqCst));
        assert_eq!(inst.bank_save_streak.load(Ordering::SeqCst), 0);
        // The child recovered: one succeeding sweep banks and clears
        // the whole epoch. Reset the server so only the healthy mock
        // answers from here.
        server.reset().await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/slots/0"))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({"n_saved": 5})),
            )
            .expect(1)
            .mount(&server)
            .await;
        let failures_before = sup.bank_save_failures_total.load(Ordering::Relaxed);
        sup.reap_once().await;
        server.verify().await;
        assert!(
            !inst.bank_dirty.load(Ordering::SeqCst),
            "a succeeding sweep closes the dirty epoch"
        );
        assert_eq!(
            inst.bank_save_streak.load(Ordering::SeqCst),
            0,
            "success resets the failure streak"
        );
        assert_eq!(
            sup.bank_save_failures_total.load(Ordering::Relaxed),
            failures_before,
            "a healthy sweep adds no failures"
        );
        assert_eq!(sup.bank_save_stuck(), 0, "no instance remains stuck");
        kill_all(&[pid]);
    }

    /// W2: the surrender gauge counts only genuinely stuck instances -
    /// an instance that never failed reads zero (clean-fleet sanity).
    #[allow(non_snake_case)] // suite convention: unit__scenario__expected
    #[tokio::test]
    async fn unit__reaper_bank_churn__clean_fleet_reports_not_stuck() {
        let (sup, server, inst, pid) = bank_reap_fixture(
            bank_reap_config(),
            40,
            true,
            blazar_core::engine_kind::EngineKind::LlamaCpp,
        )
        .await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({"n_saved": 5})),
            )
            .expect(1)
            .mount(&server)
            .await;
        sup.reap_once().await;
        server.verify().await;
        assert_eq!(sup.bank_save_stuck(), 0);
        assert!(
            !inst.bank_dirty.load(Ordering::SeqCst),
            "healthy sweep completes"
        );
        kill_all(&[pid]);
    }

    /// F3: llama-server DROPS slot KV when it self-sleeps
    /// (--sleep-idle-seconds), so a bank written at evict time is empty
    /// (live-repro'd 2026-11-03: sleeping children report `n_saved:0` and
    /// write 44-byte header-only files). The reaper must sweep the
    /// checkpoint BEFORE the child reaches its sleep threshold: a dirty
    /// llama instance banks once and clears the marker.
    #[allow(non_snake_case)] // suite convention: unit__scenario__expected
    #[tokio::test]
    async fn unit__reaper_banks_before_sleep__dirty_instance_banks_before_sleep_mark() {
        let (sup, server, inst, pid) = bank_reap_fixture(
            bank_reap_config(),
            40,
            true,
            blazar_core::engine_kind::EngineKind::LlamaCpp,
        )
        .await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/slots/0"))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({"n_saved": 5})),
            )
            .expect(1)
            .mount(&server)
            .await;
        sup.reap_once().await;
        server.verify().await;
        assert!(
            !inst.bank_dirty.load(Ordering::SeqCst),
            "bank sweep must clear the dirty marker"
        );
        kill_all(&[pid]);
    }

    /// A clean instance (no request since the last bank) must not burn
    /// a sweep - the marker, not idle age alone, arms the bank.
    #[allow(non_snake_case)] // suite convention: unit__scenario__expected
    #[tokio::test]
    async fn unit__reaper_banks_before_sleep__clean_instance_skips_banking() {
        let (sup, server, _inst, pid) = bank_reap_fixture(
            bank_reap_config(),
            40,
            false,
            blazar_core::engine_kind::EngineKind::LlamaCpp,
        )
        .await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({"n_saved": 5})),
            )
            .expect(0)
            .mount(&server)
            .await;
        sup.reap_once().await;
        server.verify().await;
        kill_all(&[pid]);
    }

    /// The capability gate rides the same branch: a non-llama child
    /// never dials (its lanes lack /slots - banking them costs timeouts).
    #[allow(non_snake_case)] // suite convention: unit__scenario__expected
    #[tokio::test]
    async fn unit__reaper_banks_before_sleep__non_llama_kind_skips() {
        let (sup, server, _inst, pid) = bank_reap_fixture(
            bank_reap_config(),
            40,
            true,
            blazar_core::engine_kind::EngineKind::Sglang,
        )
        .await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({"n_saved": 5})),
            )
            .expect(0)
            .mount(&server)
            .await;
        sup.reap_once().await;
        server.verify().await;
        kill_all(&[pid]);
    }

    /// Below the lead-in threshold nothing fires: early ticks leave the
    /// bank armed for later (the sweep only matters near sleep).
    #[allow(non_snake_case)] // suite convention: unit__scenario__expected
    #[tokio::test]
    async fn unit__reaper_banks_before_sleep__below_threshold_waits() {
        let (sup, server, inst, pid) = bank_reap_fixture(
            bank_reap_config(),
            20,
            true,
            blazar_core::engine_kind::EngineKind::LlamaCpp,
        )
        .await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({"n_saved": 5})),
            )
            .expect(0)
            .mount(&server)
            .await;
        sup.reap_once().await;
        server.verify().await;
        assert!(
            inst.bank_dirty.load(Ordering::SeqCst),
            "no sweep ran - the marker must stay armed"
        );
        kill_all(&[pid]);
    }

    /// Long-idle encounter (reaper missed the lead-in window): the bank
    /// still runs BEFORE the sleep-mark branch can engage - ordering
    /// inside `reap_once` is the contract, bank first, sleep later.
    #[allow(non_snake_case)] // suite convention: unit__scenario__expected
    #[tokio::test]
    async fn unit__reaper_banks_before_sleep__past_sleep_threshold_banks_before_marking() {
        let (sup, server, inst, pid) = bank_reap_fixture(
            bank_reap_config(),
            120,
            true,
            blazar_core::engine_kind::EngineKind::LlamaCpp,
        )
        .await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/slots/0"))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({"n_saved": 5})),
            )
            .expect(1)
            .mount(&server)
            .await;
        sup.reap_once().await;
        server.verify().await;
        assert!(
            !inst.bank_dirty.load(Ordering::SeqCst),
            "bank ran before the sleep-mark branch"
        );
        assert!(
            *inst.state.read().expect("state lock") == InstanceState::Ready,
            "the same tick must not sleep-mark: banking owns this tick, sleep the next"
        );
        kill_all(&[pid]);
    }

    /// Same gate on the in-spawn restore path: an unsupported kind or
    /// an unverifiable checkpoint (no identity manifest, or no matching
    /// engine/model rows to build the current identity from) stays
    /// cold - no dial. Only a manifest whose identity verifies against
    /// the actual serving engine restores (fail-closed, PR1).
    #[allow(non_snake_case)] // suite convention: unit__scenario__expected
    #[tokio::test]
    async fn unit__bank_capability__restore_gate_by_kind() {
        use blazar_core::engine_kind::EngineKind;
        let (sup, _root) = gpu_sup();
        let file = sup.bank_file("m", 8);
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(&file, b"kv").unwrap();
        let server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .respond_with(
                wiremock::ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "n_restored": 2
                })),
            )
            .expect(1)
            .mount(&server)
            .await;
        let endpoint = Endpoint::Tcp {
            host: "127.0.0.1".into(),
            port: server.address().port(),
        };
        sup.bank_restore_sync("m", &endpoint, 8, None, EngineKind::Sglang, "t", 1)
            .await;
        let hits_so_far = server
            .received_requests()
            .await
            .expect("expect() mock keeps recording on");
        assert_eq!(hits_so_far.len(), 0, "unsupported kind must not restore");
        // Fail-closed: a supported kind with NO identity manifest must
        // also stay cold - the old empty-diff fallback restored it.
        sup.bank_restore_sync("m", &endpoint, 8, None, EngineKind::LlamaCpp, "t", 1)
            .await;
        let hits = server
            .received_requests()
            .await
            .expect("expect() mock keeps recording on");
        assert_eq!(
            hits.len(),
            0,
            "missing manifest must reject the restore (cold start)"
        );
        // Positive leg: register the engine + a hashed model, write a
        // manifest that matches, and the restore proceeds (one dial).
        let store = blazar_core::store::Store::open(&sup.dirs).expect("store");
        store
            .upsert_engine(&blazar_core::store::EngineRow {
                tag: "t".into(),
                asset: "llama-server".into(),
                sha256: "e3b0".into(),
                installed_at: 1,
                active: true,
                manifest: "{}".into(),
                kind: EngineKind::LlamaCpp,
            })
            .expect("engine row");
        store
            .upsert_model(&blazar_core::store::ModelRow {
                name: "m".into(),
                repo: "r".into(),
                quant: "q4".into(),
                path: "/nonexistent/m.gguf".into(),
                bytes: 1,
                sha256: Some("cafe".into()),
                mmproj_path: None,
                components: vec![],
                shards: 1,
                arch: None,
                params: None,
                ctx_train: None,
                pulled_at: 1,
                last_used_at: 1,

                license: None,
            })
            .expect("model row");
        drop(store);
        let id = blazar_core::session_identity::build_for_instance(
            &sup.dirs,
            &sup.cfg(),
            "m",
            "t",
            EngineKind::LlamaCpp,
            8,
            1,
        )
        .expect("identity builds");
        let _ = &argv_slots;
        blazar_core::session_identity::write_manifest(&file, &id).expect("manifest");
        sup.bank_restore_sync("m", &endpoint, 8, None, EngineKind::LlamaCpp, "t", 1)
            .await;
        server.verify().await;
        let hits = server
            .received_requests()
            .await
            .expect("expect() mock keeps recording on");
        assert_eq!(hits.len(), 1, "supported kind restores the bank set");
        let url = hits[0].url.as_str();
        assert!(
            url.contains("action=restore") && url.contains("filename=_auto-8"),
            "restore must target the ctx-scoped checkpoint, got {url}"
        );
    }
}

#[cfg(test)]
mod spawn_failure_tests {
    #![allow(non_snake_case)]
    use super::*;

    #[test]
    fn unit__spawn_failure__rpc_marker_maps_typed_not_internal() {
        // The gateway renders Internal as a 500; a dead rpc fleet member
        // is an infrastructure-down state that must reach the client as
        // a 503-class typed refusal (live finding 2026-11-03: the dead
        // endpoint cell returned blazar_code INTERNAL).
        let marker = crate::engine_impl::RpcEndpointsUnreachable {
            dead: vec!["127.0.0.1:51099 (unreachable)".to_string()],
        };
        let e = SupervisionError::spawn_failure(&anyhow::Error::new(marker));
        let SupervisionError::RpcEndpointsUnreachable(msg) = &e else {
            panic!("marker must map typed, got {e:?}");
        };
        assert!(msg.contains("127.0.0.1:51099"), "{msg}");
        assert!(msg.contains("rpc_servers"), "{msg}");
    }

    #[test]
    fn unit__spawn_failure__ordinary_errors_stay_internal() {
        let e = SupervisionError::spawn_failure(&anyhow::anyhow!("spawn /x: No such file"));
        assert!(
            matches!(e, SupervisionError::Internal(_)),
            "non-rpc spawn errors keep the Internal lane: {e:?}"
        );
    }

    #[test]
    fn unit__clone_load_result__cache_hop_preserves_typed_refusal() {
        // Live-repro'd 2026-11-08: the REPL's background warm took the
        // admission refusal first; the first chat turn then cloned the
        // dedup-cached failure and rendered INTERNAL/500 instead of
        // MODEL_UNSUPPORTED_ENGINE/400. The cache must carry the
        // variant, not the string.
        let cached = map_result(&Err::<EngineRef, _>(SupervisionError::UnsupportedModel(
            "/x/m.d: quant_method 'torchao' is not loadable".to_string(),
        )));
        let back = clone_load_result(&cached, "m1");
        match back {
            Err(SupervisionError::UnsupportedModel(msg)) => {
                assert!(msg.contains("torchao"), "{msg}");
                // attribution suffix is Internal-only; typed messages
                // already name the model
                assert!(!msg.contains("(from"), "{msg}");
            }
            other => panic!("variant must survive the cache hop, got {other:?}"),
        }
    }

    #[test]
    fn unit__clone_load_result__internal_keeps_waiter_attribution() {
        let cached = map_result(&Err::<EngineRef, _>(SupervisionError::Internal(anyhow!(
            "load cancelled before completion (loader dropped mid-spawn)"
        ))));
        let msg = clone_load_result(&cached, "m1")
            .expect_err("cached Internal stays an error")
            .to_string();
        assert!(msg.contains("load cancelled"), "{msg}");
        assert!(msg.contains("(from m1)"), "{msg}");
    }
}

#[cfg(test)]
#[allow(non_snake_case)]
mod prompt_ctx_tests {
    use super::{argv_flag_u32, prompt_ctx_for};

    fn argv(flags: impl IntoIterator<Item = &'static str>) -> Vec<String> {
        flags.into_iter().map(String::from).collect()
    }

    #[test]
    fn unit__prompt_ctx_for__per_slot_children_keep_the_slot_ctx() {
        let split = argv(["-m", "x.gguf", "-c", "32768", "-np", "2"]);
        assert_eq!(prompt_ctx_for(&split, 16384), 16384);
        // The explicit opt-out flag is not the unified layout.
        let opted_out = argv(["-c", "32768", "--no-kv-unified"]);
        assert_eq!(prompt_ctx_for(&opted_out, 16384), 16384);
    }

    #[test]
    fn unit__prompt_ctx_for__unified_children_bound_a_prompt_by_the_pool() {
        let unified = argv(["--ctx-size", "32768", "-np", "2", "--kv-unified"]);
        assert_eq!(prompt_ctx_for(&unified, 16384), 32768);
        let short_form = argv(["-c", "8192", "--kv-unified"]);
        assert_eq!(prompt_ctx_for(&short_form, 4096), 8192);
    }

    #[test]
    fn unit__prompt_ctx_for__per_slot_cap_and_unusable_pool_values() {
        let capped = argv([
            "--ctx-size",
            "65536",
            "--kv-unified",
            "--kv-unified-per-slot",
            "16384",
        ]);
        assert_eq!(prompt_ctx_for(&capped, 16384), 16384);
        // A pool value that names nothing falls back to the compiled ctx.
        let unusable = argv(["--ctx-size", "0", "--kv-unified"]);
        assert_eq!(prompt_ctx_for(&unusable, 16384), 16384);
        let unparsed = argv(["-c", "abc", "--kv-unified"]);
        assert_eq!(prompt_ctx_for(&unparsed, 16384), 16384);
        assert_eq!(argv_flag_u32(&argv(["-np", "4"]), "-np"), Some(4));
        assert_eq!(argv_flag_u32(&argv(["--parallel", "2"]), "-np"), None);
    }
}
