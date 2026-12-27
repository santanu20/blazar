use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::dirs::BlazarDirs;
use crate::error::{CoreError, CoreResult};

/// Engine/app update channel. See `Config::update_channel`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum UpdateChannel {
    /// Newest release including prereleases (llama.cpp nightly b-tags).
    #[default]
    Latest,
    /// Newest non-prerelease (GitHub `/releases/latest`).
    Stable,
}

impl std::fmt::Display for UpdateChannel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            UpdateChannel::Latest => "latest",
            UpdateChannel::Stable => "stable",
        })
    }
}

/// TOML deep-merge of user keys over the serialized defaults: nested
/// tables merge recursively (a user overlay table augments, not
/// replaces, a defaults table); scalars and arrays replace wholesale
/// (TOML has no partial-array semantics). Used by
/// [`Config::deserialize_with_defaults`].
fn merge_user_over_defaults(base: &mut toml::Table, user: &toml::Table) {
    for (key, value) in user {
        match (base.get_mut(key), value) {
            (Some(toml::Value::Table(base_sub)), toml::Value::Table(user_sub)) => {
                merge_user_over_defaults(base_sub, user_sub);
            }
            _ => {
                base.insert(key.clone(), value.clone());
            }
        }
    }
}

/// How `slots = 0` sizes a spawn's parallel slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SlotsPolicy {
    /// Spawn at one slot with the full ctx budget; adaptive slots grow it
    /// on sustained queueing, re-spending that same budget.
    #[default]
    Demand,
    /// Pre-size by capacity at spawn (the throughput-first shape).
    Capacity,
}

/// Tunables exposed in config.toml. One file, one surface: every Blazar
/// knob lives here or in a per-model overlay; the documented `BLAZAR_*`
/// env vars override file values. Secrets (`HF_TOKEN` / `GH_TOKEN`) are env-only
/// and never persisted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
// Flat one-knob-per-line is the product decision here ("every knob in one
// documented config.toml"); grouping the switches into sub-tables would
// churn every user's file for a lint.
#[allow(clippy::struct_excessive_bools)]
pub struct Config {
    pub host: String,
    pub port: u16,
    /// Escape hatch for the serve-time bind guard: binding a
    /// non-loopback host with zero `[[keys]]` refuses to boot (an
    /// unauthenticated gateway reachable from the network is never an
    /// accident worth having). `true` boots anyway - the informed
    /// posture for keyless nodes whose only exposed surface is the
    /// self-gated fleet join routes. Keys are still the better fix.
    #[serde(default)]
    pub allow_unauthenticated_remote: bool,
    /// BLZ-1 strict tenancy: `true` (default) keeps the documented
    /// legacy-sharing posture - durable rows with no owner stamp
    /// (pre-scope legacy or open-gateway artifacts) stay visible to
    /// every caller. `false` quarantines them: null-owner rows answer
    /// as unknown to every keyed caller, so newly separated tenants
    /// never see pre-tenant history. Flip back to `true` to view,
    /// export or re-create legacy rows under a key before re-enabling
    /// strict mode.
    #[serde(default = "default_true")]
    pub legacy_open_records: bool,
    /// Persist pool member operator overrides (drain/pin) across
    /// daemon restarts into the store's `pools_ops` table. `false`
    /// (default) keeps them in-memory: a restart clears every
    /// override, which is the safest posture for transient
    /// maintenance state.
    #[serde(default)]
    pub pools_ops_persist: bool,
    /// Strict token-budget lane for keyed requests. `false` (default)
    /// keeps charge-on-measure semantics: tpm/daily budgets are checked
    /// at admission against already-settled usage and charged when the
    /// response's usage tail is sniffed - concurrent requests can
    /// overshoot a budget between last check and settle. `true` adds a
    /// provisional reservation: each chat-family request reserves its
    /// completion ceiling (the request's `num_predict` / `max_tokens` /
    /// `max_output_tokens`, else `reserve_default_tokens`) against tpm
    /// and daily budgets BEFORE generation starts, is refused 429 early
    /// when headroom is exhausted, and settles the reservation to
    /// measured usage when the stream finishes. Aborted requests
    /// release their reservation. Prompt-side tokens are not estimated
    /// (no tokenizer at this layer) - they settle from measurement.
    #[serde(default)]
    pub reserve_budgets: bool,
    /// Completion-token estimate reserved per request when it carries no
    /// explicit generation ceiling. Only read when `reserve_budgets` is
    /// enabled.
    #[serde(default = "default_reserve_default_tokens")]
    pub reserve_default_tokens: u64,
    pub default_ctx: u32,
    pub idle_sleep_secs: u64,
    pub idle_timeout_secs: u64,
    /// 0 = auto: derived from hardware probe at runtime.
    pub max_loaded_models: u32,
    /// "tcp" (curl-debuggable children) | "unix" (socket files).
    pub child_transport: String,
    /// Per-child bearer auth (`--api-key-file` on every spawned engine
    /// child): None = auto (TCP children authenticated - any local
    /// process could otherwise bypass the gateway's keys by hitting the
    /// child port directly; UDS children already get filesystem
    /// permissions), Some(true) = always, Some(false) = never.
    #[serde(default)]
    pub child_auth: Option<bool>,
    /// Child embedded `WebUI` posture. llama-server ships a browser UI on
    /// its own listener (upstream default: enabled); Blazar fronts every
    /// surface through the gateway, so the child UI is redundant surface
    /// area - default `false` passes `--no-webui`. Manifest-silent: an
    /// engine without the flag keeps its own behavior (nothing emitted,
    /// no warning noise - the child stays loopback + auth'd either way).
    /// `true` leaves it on (engine-side debugging escape hatch).
    #[serde(default)]
    pub child_webui: bool,
    /// Tracing `EnvFilter` directive for the daemon, e.g. `"debug"` or
    /// `"blazar=trace,blazar::engine=debug"`. `None` = built-in default
    /// (`INFO`). The `RUST_LOG` env var always wins when set (escape hatch
    /// for systemd units and one-off debugging).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_level: Option<String>,
    /// Engine/app update channel. `latest` = newest release including
    /// prereleases (llama.cpp nightly b-tags); `stable` = newest
    /// non-prerelease. The channel is a PIN, not a floor: switching
    /// `latest` -> `stable` re-targets (downgrades) to stable's current
    /// release; `blazar engine update`/`blazar upgrade` then move to it.
    #[serde(default)]
    pub update_channel: UpdateChannel,
    /// "auto" or explicit engine asset suffix (e.g. "ubuntu-vulkan-x64").
    pub engine_asset: String,
    /// Parallel byte-range connections used for large model downloads
    /// (>= 32 MiB). 1 = classic single-stream resume lane. Servers that
    /// reject Range get the single-stream lane regardless.
    pub download_connections: u32,
    /// Total download speed cap in MB/s (decimal megabytes), shared
    /// across every connection of a pull - a ceiling on the WHOLE
    /// download, not per connection. 0 = unlimited (default). Low caps
    /// keep a model pull from saturating a shared link (the ollama
    /// "no way to rate-limit downloads" complaint); read timeouts are
    /// idle-gap based, so slow-but-flowing capped pulls never abort.
    pub download_speed_limit_mb: f64,
    /// "auto" (default: opportunistic - embedded MTP head used when the
    /// GGUF carries one, catalog draft pair used when pulled, dense with a
    /// teaching warning otherwise) | "off" | "mtp" | "eagle3" | "dflash" |
    /// "dspark" (explicit modes fail fast when their inputs are missing).
    /// n-gram variants: see ngram-* keys. Default flipped off->auto
    /// 2026-09-11: speculation is verified-lossless (target-side
    /// verification) and MTP measured +50% decode on Qwen3.5-9B; ollama
    /// auto-enables MTP the same way.
    pub spec: String,
    /// Autotune steward posture. `"off"` (default) = no background
    /// optimization work at all; `"advise"` = the daemon periodically
    /// scans stored evidence per model (`optimize --plan` logic) and
    /// logs the findings - still zero mutations; `"scheduled"` = the
    /// daemon additionally runs idle-gated speculative-decoding races
    /// (a bounded, abortable subset of the manual `optimize --run`
    /// pipeline) and lands measured receipts. Adoption of a raced
    /// mode still happens only at spawn through the same receipt
    /// resolver the manual path uses - receipts with parity failures
    /// are recorded but never adopted. See `autotune_schedule_tick`.
    #[serde(default)]
    pub autotune: Option<String>,
    /// Pull a missing draft model on first spawn instead of degrading to
    /// dense (spec = "auto") or failing (explicit modes). Applies to the
    /// per-model ensure lane only - router presets keep their
    /// skip-with-warning semantics. A failed autopull never blocks the
    /// spawn: it falls back to exactly what would have happened with
    /// autopull off. Default false.
    #[serde(default)]
    pub spec_autopull: bool,
    /// When spec = "auto" finds no usable drafter (no catalog pair, pair
    /// not pulled, or the draft does not fit the card), fall back to
    /// n-gram lookup speculation instead of running dense. Self-drafting:
    /// no draft weights, no extra VRAM, and the persisted lookup cache
    /// (`spec_cache`) makes it warm across restarts. Manifest-gated -
    /// engines that do not advertise ngram-simple keep the dense
    /// behavior. Set false (or spec = "off") to stay dense.
    #[serde(default = "default_true")]
    pub spec_auto_ngram: bool,
    /// Let the daemon park speculation for a model when it measurably
    /// hurts: two consecutive 60 s windows of queue saturation or
    /// draft-acceptance collapse (< 0.15) respawn the child dense; a
    /// sustained quiet streak (10 windows) restores it. Per-model, and a
    /// per-request/overlay spec pin always wins. Default false until
    /// bench-backed on the boxes it ships to.
    #[serde(default)]
    pub spec_auto_manage: bool,
    /// `--spec-default`: accept the engine's own default speculation
    /// preset (upstream: a tuned ngram-mod shape) instead of none. Only
    /// meaningful with `spec = "off"` - an engaged Blazar spec mode owns
    /// the draft lane and the two would fight over the same context;
    /// setting both is a config error (see `validate`).
    #[serde(default)]
    pub spec_default: bool,
    /// Adaptive prefill shaping: when a model stays saturated for two
    /// consecutive 60 s windows, raise its micro-batch ceiling one tier
    /// (1024 -> 2048) at the next reshape so prefill chunks drain the
    /// queue faster; a sustained quiet streak (10 windows) steps back
    /// down. Only fills where `ubatch_size` is unset (a config pin
    /// always wins). Default false; llamacpp lanes only (mistral.rs
    /// riders use its own `max_prefill_chunk_tokens` knob).
    #[serde(default)]
    pub ubatch_auto: bool,
    /// On-demand tensor loading (`--lazy-mode`): "auto" (engine default:
    /// on-demand only for tensors > 4 GiB), "on" (all such tensors from
    /// disk via mmap - big-MoE RAM relief), "off" (fully resident).
    pub lazy_mode: String,
    /// EXPERIMENTAL upstream server-side agent tools (`--tools` CSV or
    /// "all"): the engine gains read/grep/exec/write capabilities -
    /// opt-in, never defaulted, engine also limits CORS to localhost
    /// when set. Do not enable in untrusted environments.
    #[serde(default)]
    pub server_tools: Option<String>,
    /// Runtime sandbox for `server_tools` (`--tools-runtime`), one of
    /// docker:<image> | podman:<image> | docker-container:<id> |
    /// podman-container:<id> | ssh:<target>. Passthrough only - blazar
    /// itself never requires docker.
    #[serde(default)]
    pub server_tools_runtime: Option<String>,
    /// Path to a Cursor-compatible JSON of MCP server definitions passed
    /// to the engine (`--mcp-servers-config`). Exclusive with
    /// `mcp_servers_json`. EXPERIMENTAL upstream; untrusted-input risk.
    #[serde(default)]
    pub mcp_servers_config: Option<String>,
    /// Inline JSON form of `mcp_servers_config` (`--mcp-servers-json`).
    #[serde(default)]
    pub mcp_servers_json: Option<String>,
    /// Min chunk size for KV-shift prefix reuse; 0 disables. Default 0:
    /// the engine's native slot prompt-cache already covers identical
    /// and extended prefixes (99.5% of tokens skipped on re-ask,
    /// measured) at zero cost, and the engine force-disables
    /// `--cache-reuse` at load on hybrid-linear archs (qwen35/
    /// qwen3next/qwen4exp: interleaved-rope KV cannot shift - upstream
    /// warns `cache_reuse is not supported by this context`), so the
    /// flag only ever engages on full-attention archs. An earlier
    /// "~0.6s slower cold loads" note (elim sweep 2026-09-12, n=3
    /// fadvise-cold) is retired: not reproducible on the current stack
    /// (measured delta ~0 where the flag engages at all). Opt in for
    /// within-child mid-prompt prefix reuse on full-attention models:
    /// `--cache-reuse N` reuses KV chunks from that child's own slot
    /// cache (per-process; never cross-replica - each replica is a
    /// separate llama-server with its own cache).
    pub cache_reuse: u32,
    /// API keys (virtual keys): empty = no auth (loopback default).
    /// Each entry scopes a bearer key to models + rate/token budgets
    /// (`blazar keys add`). The legacy flat `api_keys` list is gone.
    #[serde(default)]
    pub keys: Vec<ApiKey>,
    /// Comma-separated RPC servers, e.g. "box1:50052,box2:50052".
    pub rpc_servers: String,
    /// Child prompt-cache budget in MiB; 0 = unlimited. The default is a
    /// starting point the profile's adaptive RAM cap (30% of total) may
    /// silently lower on small boxes - a user-set value that gets clamped
    /// is the only case worth a warning.
    pub cache_ram_mb: i64,
    /// CPU affinity range for child threads, "lo-hi" (e.g. "0-15" for the
    /// P-core threads on an 8P+8E hybrid; discover with `lscpu -e`).
    /// Empty = OS default scheduling.
    pub cpu_range: String,
    /// Busy-poll level 0-100 while waiting for child work (0 = off).
    /// >0 trades idle CPU for lower per-token latency (TTFT).
    pub poll: u32,
    /// Child reasoning output format: "none" | "deepseek" | "deepseek-legacy".
    /// Empty = upstream auto (detect from template).
    pub reasoning_format: String,
    /// Server slots (`-np`). 0 = blazar auto (default): capacity-aware
    /// concurrency - the total ctx scales so each slot keeps the resolved
    /// per-slot ctx, and the slot count is clamped by the KV budget and the
    /// model's trained context (up to 4). Concurrent streams then batch on
    /// the GPU instead of queueing (measured ~2.5x system throughput).
    /// 1 = full-speed single client pin; N = manual pin (upstream slices
    /// the resolved ctx across N slots).
    #[serde(default = "default_slots")]
    pub slots: u32,
    /// Deterministic decoding pin: `true` forces slots = 1 for every
    /// model without a per-model override. Multi-slot batches perturb
    /// logits in near-tie positions, so greedy runs under `slots > 1`
    /// do not reproduce token-for-token (measured: auto-slots np=4
    /// flipped 14/20 greedy probes vs the same child at slots = 1).
    /// Costs single-client nothing; concurrent streams queue instead
    /// of batching (~2.5x system throughput left on the table).
    #[serde(default)]
    pub deterministic: bool,
    /// Per-request deterministic isolation (complements `deterministic`):
    /// when `true`, a greedy request (temperature <= 0) that carries an
    /// explicit `seed` is admitted EXCLUSIVELY - the gateway parks every
    /// other request for that model until it finishes, so the child
    /// serves it with a single-shape batch. Keeps multi-slot throughput
    /// for ordinary traffic while giving reproducibility-critical calls
    /// slots=1-class isolation without respawning the child. Default
    /// `false`; a request without a seed never triggers it (no seed, no
    /// reproducibility intent).
    #[serde(default)]
    pub deterministic_isolate: bool,
    /// KV cache quantization: "" = auto ladder (`q8_0` when KV+weights near
    /// VRAM, `q4_0` when still tight), or an explicit type: f32, f16, bf16,
    /// `q8_0`, `q4_0`, `q4_1`, `iq4_nl`, `q5_0`, `q5_1`. Quantized V requires flash
    /// attention (always emitted when the engine supports it).
    #[serde(default)]
    pub cache_type: String,
    /// Per-phase KV cache quantization, K side ("" = none set). When either
    /// side is set it wins over [`Config::cache_type`] for that side; a set
    /// side with the other (and `cache_type`) unset mirrors into both - same
    /// vocabulary as `cache_type`. K precision dominates attention retrieval,
    /// so a split like `q8_0` K + `q4_0` V recovers capacity at better
    /// quality than symmetric `q4_0` (SnapKV/PyramidKV lineage).
    #[serde(default)]
    pub cache_type_k: String,
    /// Per-phase KV cache quantization, V side - see `cache_type_k`.
    #[serde(default)]
    pub cache_type_v: String,
    /// Chat prompt recipe: `child` (default - the engine child renders
    /// its own chat template) or `ollama_compat` (the gateway renders the
    /// full prompt - chatml wrapping plus a JSON tool-call grammar
    /// system block - and drives the child through the raw-completion
    /// lane; the gateway then parses tool calls back out of the text).
    /// `ollama_compat` measurably improves tool-calling on error-path and
    /// multi-turn flows for chatml-family models (A/B pinned live);
    /// image requests always ride the child lane.
    #[serde(default = "default_prompt_recipe")]
    pub prompt_recipe: String,
    /// Decode constraint for tool-bearing generations on the
    /// `ollama_compat` raw lane. `free` (default) lets the model choose
    /// prose or a tool call; `strict` attaches a GBNF grammar that
    /// confines the completion to one-or-more `<tool_call>` envelopes
    /// whose `name` must be one of the request's tools - structurally
    /// valid calls, impossible to hallucinate names or malformed JSON.
    #[serde(default = "default_decode_policy")]
    pub decode_policy: String,
    /// Server-side ceiling on raw-lane (`ollama_compat`) generations,
    /// in tokens. A raw completion without a caller `max_tokens` would
    /// otherwise ramble to the context ceiling (~300s on a 9B-class
    /// model, observed live). The effective cap is
    /// min(caller `max_tokens`, this). 0 disables the ceiling.
    #[serde(default = "default_raw_lane_max_tokens")]
    pub raw_lane_max_tokens: u64,
    /// KV buffer layout: None = engine default (unified when slots are
    /// auto); Some(true) = `--kv-unified` (one shared buffer; K-shift
    /// prefix reuse across sequences - the cheap radix); Some(false) =
    /// `--no-kv-unified` (isolated per-slot buffers). Manifest-gated.
    #[serde(default)]
    pub kv_unified: Option<bool>,
    /// `--kv-unified-per-slot N`: per-slot token budget inside the
    /// unified buffer (0 = off). Manifest-gated.
    #[serde(default)]
    pub kv_unified_per_slot: u32,
    /// `--swa-full`: keep FULL KV for sliding-window layers (quality at
    /// memory cost; SWA models only). Manifest-gated.
    #[serde(default)]
    pub swa_full: bool,
    /// `--ctx-checkpoints N`: rolling context checkpoints for SWA models
    /// (0 = off). Manifest-gated.
    #[serde(default)]
    pub ctx_checkpoints: u32,
    /// `--offline`: llamacpp children run network-isolated (forces local
    /// cache, blocks accidental HF/toolchain fetches). Local-model spawns
    /// never need the network; opt out per model for URL-backed asset
    /// flows. Manifest-gated (older engines skip silently).
    #[serde(default = "default_true")]
    pub offline: bool,
    /// `--moe-cache-mib N`: GPU cache for `MoE` experts whose weights stay
    /// in CPU `RAM` (`--cpu-moe` lanes); 0 = off (engine default).
    /// Manifest-gated.
    #[serde(default)]
    pub moe_cache_mib: u64,
    /// `--moe-cache-cpu-share` `F`: share of `MoE` cache misses the CPU
    /// computes from host experts instead of uploading them to the GPU
    /// once the cache is full (llama.cpp #30966); 0 = off (engine
    /// default). Range 0.0..=1.0. Manifest-gated. To size both knobs
    /// empirically run `blazar tune <model> --moe-cache`; for the
    /// offline upstream simulator set `LLAMA_MOE_CACHE_TRACE` under
    /// `[engine_env]` (passthrough) to record expert selections.
    #[serde(default)]
    pub moe_cache_cpu_share: f32,
    /// `--no-kv-offload`: keep all KV on GPU - fail the load when it
    /// does not fit instead of spilling to CPU (latency determinism).
    #[serde(default)]
    pub no_kv_offload: bool,
    /// `--load-mode`: "" (engine default) | "mmap" | "mlock" | "direct-io".
    #[serde(default)]
    pub load_mode: String,
    /// Refuse model loads when `MemAvailable` is under half the model +
    /// 512 MiB (swap-death prevention; the box would thrash for minutes).
    /// Set false to restore load-anyway behavior.
    #[serde(default = "default_true")]
    pub spawn_mem_guard: bool,
    /// Session bank: checkpoint slot KV to `_auto` on evict and restore
    /// it on the next spawn - agent conversations resume warm after a
    /// capacity cycle instead of re-prefilling from scratch. Banks over
    /// 512 MiB are dropped (not a bank, a hoard).
    #[serde(default = "default_true")]
    pub session_bank: bool,
    /// Automatic fleet membership: accept `blazar rpc worker --join`
    /// announcements on the gateway API and merge the announced workers
    /// into spawn planning (`--rpc`) alongside the static `rpc_servers`
    /// list. Disabling keeps the fleet exactly as configured - manual
    /// endpoints only, join attempts answered 404.
    #[serde(default = "default_true")]
    pub fleet_enabled: bool,
    /// Heartbeat cadence the gateway tells joining workers to use. The
    /// gateway also reads it for its own TTL math, so one knob moves
    /// both sides. Floor 5s: a lost heartbeat must be detectable within
    /// one TTL window even on fast test cells.
    #[serde(default = "default_fleet_heartbeat_secs")]
    pub fleet_heartbeat_secs: u64,
    /// A worker missing this many consecutive heartbeat intervals is
    /// evicted from the registry (the engine preflight still refuses
    /// dead endpoints loudly at spawn - the TTL only prunes planning).
    /// Must be >= 3x the heartbeat so one dropped packet never evicts.
    #[serde(default = "default_fleet_ttl_secs")]
    pub fleet_ttl_secs: u64,
    /// Shared secret workers must present to join from a non-loopback
    /// address. Empty = loopback joins free, remote joins refused.
    #[serde(default)]
    pub fleet_token: String,
    /// Allow ANY remote worker to join without a token. Explicitly
    /// opt-in: exposed GPU capacity on an open port is a compute
    /// hijack surface, so the default stays closed.
    #[serde(default)]
    pub fleet_open: bool,
    /// Contribute THIS daemon's own devices to another gateway's fleet:
    /// at boot the daemon spawns a managed `rpc worker --join <base>`
    /// child (auto-restarted with backoff, killed at shutdown) and
    /// announces itself using the same auto-host rule as the CLI
    /// (`BLAZAR_FLEET_TOKEN` supplies the shared secret when the
    /// gateway sets one). Cold-only: changing it takes a restart.
    /// Loopback bases are refused - a contributor must point at the
    /// GATEWAY box, not back at itself.
    #[serde(default)]
    pub fleet_contribute_join: Option<String>,
    /// LAN autodiscovery: answer `BLAZAR_DISCOVER_V1` UDP probes on
    /// `discovery_port` so `blazar rpc worker --discover` can find this
    /// gateway without static configuration. The reply carries no
    /// secrets (host/port/token-required only). Off by default: an
    /// always-on responder announces the inference API to the whole
    /// LAN, which is only desirable on a trusted network.
    #[serde(default)]
    pub discovery_enabled: bool,
    /// UDP port for the discovery responder. Distinct from the HTTP
    /// port so either surface can be firewalled independently.
    #[serde(default = "default_discovery_port")]
    pub discovery_port: u16,
    /// TCP port for the `blazar agent` invite listener on a DONOR box
    /// (a UDP adopt-beacon shares the same number on a different
    /// protocol). Distinct from every gateway port so a box can be both.
    #[serde(default = "default_agent_port")]
    pub agent_port: u16,
    /// How the donor-side `blazar agent` decides on gateway invites:
    /// `ask-owner` queues every invite until `blazar agent approve` (or
    /// an interactive prompt) says yes; `token` auto-approves invites
    /// that carry the box's own `fleet_token`. Explicit command start is
    /// the opt-in - there is no `agent_enabled` knob to forget.
    #[serde(default = "default_agent_policy")]
    pub agent_policy: String,
    /// Single-flight: identical NON-STREAM chat requests coalesce at the
    /// child-call boundary (the twin awaits the leader, then rides the
    /// warm prefix). 5s bound - long generations never serialize their
    /// duplicates indefinitely.
    ///
    /// OFF by default: measured to serialize parallel duplicates behind
    /// the leader's FULL generation on multi-slot children - a C=8
    /// identical-body ladder lost 23-45% aggregate throughput vs the
    /// direct engine (the follower gains no warmth it would not also
    /// get from the child's own persistent prompt cache when served in
    /// parallel). Enable only for prefill-dominated stampede loads
    /// (many identical short prompts, single-slot children).
    #[serde(default)]
    pub singleflight: bool,
    /// Refuse chat requests whose prompt cannot fit the effective
    /// context (pre-hoc; the alternative is the engine's silent
    /// truncation). Exact /tokenize when the cheap estimate crosses 90%.
    #[serde(default = "default_true")]
    pub prompt_preflight: bool,
    /// Persist the n-gram speculative cache across restarts
    /// (`--lookup-cache-dynamic`, one file per model).
    #[serde(default = "default_true")]
    pub spec_cache: bool,
    /// Spawn warm-peg policy (the `[warm_peg]` table). `default` gates
    /// every engine that benefits; `sglang`/`llamacpp` override it per
    /// engine. Pegged engines fire one tiny single completion (drains
    /// sglang's residual warmup queue) plus a small concurrent burst
    /// (pegs the bs=N batch shapes) right after /health turns 200 - the
    /// JIT cost lands in spawn instead of on a random first request.
    /// sglang pegs blocking (its first request paid ~30 s anyway),
    /// llamacpp pegs detached (near-zero cost). Engines that ship
    /// precompiled kernels or serve eagerly (mistralrs) stay unpegged.
    #[serde(default)]
    pub warm_peg: WarmPeg,

    /// Health-check budget for a spawning engine child (`model_load_timeout`).
    /// When unset, per-kind defaults apply: 180 s (precompiled llamacpp /
    /// mistral.rs loads) and 600 s for sglang, whose first-ever spawn JITs
    /// every triton kernel into a cold cache and can legitimately exceed
    /// 180 s. Setting this value pins ALL lanes to it.
    pub model_load_timeout_secs: Option<u64>,

    /// Per-request engine routing (the `[engine_routing]` table). `manual`
    /// (default) is byte-identical to today: the daemon's active engine
    /// serves everything and format mismatches teach. `auto` routes each
    /// spawn by model format - GGUF to llamacpp (else mistral.rs),
    /// safetensors to sglang (else mistral.rs) - building the routed
    /// engine's adapter for that spawn only; the global active engine is
    /// untouched. Per-model `model_overrides.<name>.engine` pins win over
    /// both modes.
    #[serde(default)]
    pub engine_routing: EngineRouting,
    /// `YaRN` `RoPE` context-extension factor: 0 = off; e.g. 2.0 doubles the
    /// usable context beyond the trained window at some quality cost.
    #[serde(default)]
    pub ctx_extend: f64,
    /// Keep N `MoE` expert tensors on CPU (`--n-cpu-moe`): finer-grained
    /// cousin of the boolean MoE-offload heuristic. 0 = off.
    #[serde(default)]
    pub cpu_moe_n: i32,
    /// Keep the dense `FFN` weights of the first N layers on CPU
    /// (`--n-cpu-ffn`, dense models; the `--n-cpu-moe` analogue for
    /// non-MoE architectures). 0 = off.
    #[serde(default)]
    pub cpu_ffn_n: i32,
    /// Upstream `--override-tensor` entries ("PATTERN=DEVICE", e.g.
    /// `".ffn_.*_exps.=CPU"`); applied per model via overlay.
    #[serde(default)]
    pub override_tensor: Vec<String>,
    /// Enable the child's agent mode (`--agent`): built-in tools + MCP CORS
    /// proxy. WARNING: tools include `exec_shell_command` - only enable on
    /// machines where that is acceptable.
    #[serde(default)]
    pub agent: bool,
    /// Enable session checkpoints (`--slot-save-path`): `blazar session`
    /// save/restore of slot KV state. Harmless when unsupported by the
    /// engine (emission is manifest-gated with a named warning).
    #[serde(default = "default_true")]
    pub sessions: bool,
    /// Router mode: ONE llama-server child serves every pulled model
    /// (upstream `--models-preset` INI generated from the store; the
    /// engine autoloads on request and LRU-evicts at `router_max_models`).
    /// Default false = one child per model.
    #[serde(default)]
    pub router: bool,
    /// Router mode: max concurrently loaded models (`--models-max`).
    /// 0 = upstream default (4).
    #[serde(default)]
    pub router_max_models: u32,
    /// Late chunking (R1): hard cap on total doc tokens a late-chunking
    /// embed request may carry. Beyond it the gateway answers 413 instead
    /// of streaming a per-token embedding matrix through JSON. Applies to
    /// models opted in via `[model_overrides.<name>] late_chunking = true`.
    #[serde(default = "default_late_chunking_max_tokens")]
    pub late_chunking_max_tokens: usize,
    /// Session pins (R3): how long a model stays protected from idle
    /// eviction after a request carrying `x-blazar-session: <name>`.
    /// Each such request refreshes the window; `POST /api/session
    /// {"action":"close","session":name}` releases immediately, and
    /// `blazar stop` / `/api/stop` always wins. 0 disables pinning
    /// entirely (header ignored, zero overhead).
    #[serde(default = "default_session_keep_secs")]
    pub session_keep_secs: u64,
    /// Audio lane (H8): seconds of no transcription traffic before the
    /// lazily-spawned whisper-server child is reaped. The child respawns
    /// on the next request (plus a model load), so this trades a small
    /// warm-up for freeing the CPU/RAM the idle child holds. 0 keeps
    /// the child alive until daemon teardown (the pre-reaper behavior).
    #[serde(default = "default_whisper_idle_secs")]
    pub whisper_idle_secs: u64,
    /// Audio lane streaming (F6): target window per progressive decode
    /// chunk when `stream=true` rides a transcription. The gateway splits
    /// WAV PCM payloads into slices of this length (frame-aligned) and
    /// emits one SSE `chunk.completed` event per decoded slice, so long
    /// recordings surface text every few seconds instead of only at the
    /// end. Non-WAV inputs stream as a single final event (upstream has
    /// no streaming surface to relay). Range `1_000..=120_000` ms.
    #[serde(default = "default_whisper_stream_chunk_ms")]
    pub whisper_stream_chunk_ms: u64,
    /// Audio lane (PR4083 era): Silero VAD model for the whisper-server
    /// child (`--vad --vad-model`), a ggml file the user provides (e.g.
    /// `silero-vad-v5.ggml`). VAD skips silence/noise segments before
    /// decode - faster long-audio runs and fewer hallucinated spans.
    /// Blazar never auto-pulls the VAD model: an unset file that exists
    /// in the whisper engine dir is referenced by name; a missing file
    /// is a teaching error at child spawn, not a silent no-op. Unset =
    /// no VAD (upstream default; behavior unchanged).
    #[serde(default)]
    pub whisper_vad_model: Option<String>,
    /// Engine-boot flag passthrough for the whisper-server child
    /// (e.g. `["--suppress-nst", "--detect-language"]`). Blazar pins
    /// `--host/--port/--model/--vad/--vad-model` and refuses them here;
    /// every other flag must be a flag of the installed whisper build
    /// (validated at child compile against the engine manifest, so an
    /// unknown flag fails with a teaching error instead of dying at
    /// boot). Unset = today's argv, unchanged.
    #[serde(default)]
    pub whisper_extra_args: Option<Vec<String>>,
    /// Beam size for the whisper-server decoder (`--beam-size`).
    /// Upstream default -1 = greedy; a beam (2..5 typical) trades decode
    /// speed for accuracy on noisy audio. Unset = engine default.
    #[serde(default)]
    pub whisper_beam_size: Option<i32>,
    /// Best-of candidates the decoder keeps (`--best-of`, upstream
    /// default 2) when sampling without a beam. Unset = engine default.
    #[serde(default)]
    pub whisper_best_of: Option<i32>,
    /// Decoder entropy threshold (`--entropy-thold`, upstream default
    /// 2.40): segments above it count as failed and trigger the
    /// temperature-fallback ladder. Unset = engine default.
    #[serde(default)]
    pub whisper_entropy_thold: Option<f64>,
    /// Decoder log-prob threshold (`--logprob-thold`, upstream default
    /// -1.00): same fail/fallback role as the entropy threshold, on the
    /// average log-probability axis. Unset = engine default.
    #[serde(default)]
    pub whisper_logprob_thold: Option<f64>,
    /// Word-timestamp probability threshold (`--word-thold`, upstream
    /// default 0.01) for word-level timing output. Unset = engine
    /// default.
    #[serde(default)]
    pub whisper_word_thold: Option<f64>,
    /// Token-level word timing head (`--dtw <model-size>`): arms the
    /// engine's DTW alignment so word timestamps come from forced
    /// alignment instead of the attention heuristic. The value is
    /// derived from the loaded model file (`ggml-base.bin` -> `base`),
    /// so the head always matches the model. A build without the flag
    /// is refused at boot with a teaching error. Off by default: word
    /// timings are still derived from token timestamps without it.
    #[serde(default)]
    pub whisper_dtw: bool,
    /// Stereo speaker diarization (`--diarize`): whisper.cpp separates
    /// speakers only for stereo input recorded with each speaker on
    /// its own channel. Off by default.
    #[serde(default)]
    pub whisper_diarize: bool,
    /// Tiny diarization (`--tinydiarize`, turns on `turn` tokens in the
    /// transcript): requires a `*-tdrz` model file (e.g.
    /// `ggml-tiny.en-tdrz.bin`); the engine errors on mismatched
    /// models. Off by default.
    #[serde(default)]
    pub whisper_tinydiarize: bool,
    /// VAD speech probability threshold (`--vad-threshold`, upstream
    /// default 0.50): higher = fewer, longer segments; lower = more,
    /// shorter segments. Only read when `whisper_vad_model` is set -
    /// a threshold without VAD is a config error, not a silent no-op.
    /// Unset = engine default.
    #[serde(default)]
    pub whisper_vad_threshold: Option<f64>,
    /// VAD minimum speech segment length (`--vad-min-speech-duration-ms`,
    /// upstream default 250): shorter detected speech bursts are
    /// dropped. Requires `whisper_vad_model`. Unset = engine default.
    #[serde(default)]
    pub whisper_vad_min_speech_duration_ms: Option<u32>,
    /// VAD minimum silence that ends a segment
    /// (`--vad-min-silence-duration-ms`, upstream default 100).
    /// Requires `whisper_vad_model`. Unset = engine default.
    #[serde(default)]
    pub whisper_vad_min_silence_duration_ms: Option<u32>,
    /// Capability-lane registry URL (curated fork lanes for GGUF
    /// architectures mainline llama.cpp can't load yet). `None` = the
    /// default registry; `Some("")` disables registry lookups entirely
    /// (offline / air-gapped boxes; the fork-lane build itself keeps
    /// working). The `BLAZAR_CAPABILITY_REGISTRY` env var overrides
    /// the default when this is unset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capability_registry_url: Option<String>,
    /// Allow a failed llama.cpp GGUF load to trigger a background build
    /// of a matching immutable, curator-approved capability lane. On by
    /// default: only active entries in the configured capability registry
    /// are eligible (arbitrary GitHub discovery is never performed), but
    /// this compiles third-party source and can consume substantial CPU,
    /// disk, and build time - set `capability_lane_auto_install = false`
    /// to opt out. Additionally, a registry only feeds auto-install when
    /// its ed25519 signature verifies (see `capability_registry_pubkey`);
    /// unsigned registries offer manual installs only.
    #[serde(default)]
    pub capability_lane_auto_install: bool,
    /// Verification key for the capability registry: base64 of the raw
    /// 32-byte ed25519 public key checked against the signature at
    /// `<registry-url>.sig`. `None` = the compiled-in blazar anchor.
    /// Set this when self-hosting a registry (sign it with your own
    /// key via `blazar registry keygen` / `blazar registry sign`).
    /// A malformed value fails config validation - verification is
    /// never silently skipped for a configured key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capability_registry_pubkey: Option<String>,
    /// Registry fork lanes this many days past supersede are deleted
    /// automatically. Superseded means one mainline lane covers every
    /// architecture AND KV cache grade the fork adds. 0 = never
    /// auto-delete. The active lane and lanes a model pin names are
    /// never deleted; the log line names how to rebuild a retired lane.
    /// Hand-built lanes stay unless `fork_retire_hand_built` opts them in.
    #[serde(default = "default_fork_retire_days")]
    pub fork_retire_days: u64,
    /// Also retire hand-built fork lanes (`engine build --fork`) under
    /// `fork_retire_days`. Off by default: coverage is judged from a
    /// lane's `--help` vocabulary, too weak a signal to delete a lane
    /// the user built. A superseded hand-built lane keeps its stamp and
    /// the log names it with the command that rebuilds it.
    #[serde(default)]
    pub fork_retire_hand_built: bool,
    /// Engine builds retained per kind after an install: the newest N
    /// survive auto-prune, with `local` and the active tag protected on
    /// top. 2 (default) = fresh build plus one rollback anchor;
    /// 1 = an update deletes the previous build once its regression
    /// gate has run (no rollback target for `blazar engine rollback`);
    /// registration itself never deletes the engine it dethrones, so
    /// the gate always has it to compare against. Also governs the whisper/piper
    /// voice-dir retention, which mirrors the engine-lane policy.
    #[serde(default = "default_keep_tags")]
    pub keep_tags: usize,
    /// R4: opt-in semantic cache for non-stream chat responses.
    /// Disabled by default - semantic similarity can serve a near-miss
    /// where an exact match was required; correctness-sensitive lanes
    /// must stay off (per-request `x-blazar-cache: off` escape hatch).
    #[serde(default)]
    pub semantic_cache: SemanticCacheConfig,
    /// BLZ-6 bounds for the filesystem-backed batch/file store. All
    /// quotas default to 0 = unlimited (the long-standing behavior);
    /// the retention sweep is always-on and conservative - terminal
    /// batches and orphaned uploads only, never in-flight work.
    #[serde(default)]
    pub batch: BatchLimits,
    /// Explicit engine device selection (`--device <name>` per entry), for
    /// multi-GPU boxes where auto-pick lands on the wrong card. Names come
    /// from `blazar doctor`'s device list. Empty = engine auto.
    #[serde(default)]
    pub devices: Vec<String>,
    /// How often the daemon checks GitHub for a newer llama.cpp b-release
    /// (0 = off). Never auto-installs: the result surfaces in `doctor`,
    /// `ps`, and the log - `blazar engine update` stays a human action.
    #[serde(default = "default_engine_check_secs")]
    pub engine_check_secs: u64,
    /// mistral.rs paged-attention KV budget as a fraction of GPU memory
    /// (`--gpu-memory-utilization` on v0.9.5+, a share of the memory other
    /// processes leave free; `--pa-memory-fraction` before, a share of the
    /// card): the upstream default (0.90) claims ~90%
    /// of VRAM for KV and hard-fails at load ("Num GPU blocks is 0")
    /// when weights + projector crowd an 8 GB card - lower it for big
    /// vision models. None (default) = derived from the model's KV
    /// geometry and the free VRAM (upstream default only when neither is
    /// known). 0.05..=0.95.
    #[serde(default)]
    pub mistralrs_pa_memory_fraction: Option<f32>,
    /// mistral.rs attention backend override (`--paged-attn on|off`):
    /// None (default) = upstream auto (paged on CUDA). `Some(false)`
    /// sizes the classic KV cache from the context instead of a
    /// VRAM fraction - the only configuration that fits big vision
    /// models (9B + projector) on 8 GB cards, live-proven.
    #[serde(default)]
    pub mistralrs_paged_attn: Option<bool>,
    /// mistral.rs engine tuning knobs (global defaults; per-model
    /// `model_overrides.<name>.mistralrs` replaces this whole struct
    /// when present). Every field maps 1:1 to a `mistralrs serve` flag
    /// and is emitted only when the active engine's capability manifest
    /// advertises it - unknown-on-this-version flags skip with a
    /// warning instead of erroring. The two legacy globals
    /// (`mistralrs_pa_memory_fraction`, `mistralrs_paged_attn`) predate
    /// the struct and keep their names.
    #[serde(default)]
    pub mistralrs: MistralrsTuning,
    /// sglang engine tuning knobs (global defaults; per-model
    /// `model_overrides.<name>.sglang` replaces this whole struct when
    /// present). Every field maps 1:1 to a `python -m sglang.launch_server`
    /// flag and is emitted only when the active engine's capability
    /// manifest advertises it - unknown-on-this-version flags skip with a
    /// warning instead of erroring. The VRAM ladder flags
    /// (`--mem-fraction-static`, `--cpu-offload-gb`, `--kv-cache-dtype`,
    /// `--context-length`) are owned by the profile compiler; the tuning
    /// struct only overrides `mem_fraction_static` and `kv_cache_dtype`
    /// explicitly (explicit user pin always wins over the ladder).
    #[serde(default)]
    pub sglang: SglangTuning,
    /// Cross-engine KV sharing (`[kv]` section)
    #[serde(default)]
    pub kv: KvSection,
    /// mlx engine tuning knobs (global defaults; per-model
    /// `model_overrides.<name>.mlx` replaces this whole struct when
    /// present). Every field maps 1:1 to a `mlx_lm.server` flag and is
    /// emitted only when the active engine's capability manifest
    /// advertises it - unknown-on-this-version flags skip with a
    /// warning instead of erroring.
    #[serde(default)]
    pub mlx: MlxTuning,
    /// vllm engine tuning knobs (global defaults; per-model
    /// `model_overrides.<name>.vllm` replaces this whole struct when
    /// present). Fields map 1:1 to `vllm serve` flags. The profile
    /// compiler owns context/sequence caps from the model rows; this
    /// table carries the memory-fraction pin that keeps vllm honest on
    /// shared GPUs.
    #[serde(default)]
    pub vllm: VllmTuning,
    /// Slot prompt-similarity threshold (`--slot-prompt-similarity`):
    /// how closely a request's prompt must match a slot's cached prompt to
    /// reuse it (prefix affinity at slots > 1). 0 = emit nothing (upstream
    /// default 0.1). Range (0.0..=1.0].
    #[serde(default)]
    pub slot_prompt_similarity: f64,
    /// Sentinel: warn-only response-semantics observation (truncation,
    /// tool-call validity, schema violations, empty replies, stalls).
    /// Never alters request or response bytes; `false` disables every hook.
    #[serde(default = "default_true")]
    pub sentinel: bool,
    /// Sentinel stalled-stream threshold in seconds. 0 disables stall
    /// detection specifically (other detections stay on).
    #[serde(default = "default_stall_secs")]
    pub sentinel_stall_secs: u64,
    /// Cancel-and-replay preemption: `"off"` (default) or `"replay"`.
    /// When on, a request that has waited `preempt_after_ms` in the
    /// admission queue may cancel a running request of lower urgency on
    /// the same model and take its slot. The engine cannot resume an
    /// interrupted generation, so the cancelled request is re-queued and
    /// replayed in place: its client only waits longer and still receives
    /// a complete answer. A request that has already sent a body byte is
    /// never cancelled.
    #[serde(default = "default_preemption")]
    pub preemption: String,
    /// Queue wait in milliseconds after which a waiting request may
    /// preempt a running one (see `preemption`).
    #[serde(default = "default_preempt_after_ms")]
    pub preempt_after_ms: u64,
    /// Ceiling in seconds for awaiting child response HEADERS
    /// (pre-first-byte). A child that accepts a request but never answers
    /// is a live wedge (observed live: a banked-session slot restore
    /// raced traffic and parked one request 300s+ while the child served
    /// every later request) - it gets evicted, the request retries once
    /// in-band on the respawned lane, and a second stall fails 504
    /// instead of parking until the blanket transport ceiling. A
    /// buffered (non-stream) generation emits headers only at completion,
    /// so expiry is a liveness check, not a deadline: slots still
    /// generating means the gateway keeps waiting on the same request;
    /// slots idle means the wedged case above. Sized
    /// above worst legitimate prefill (JIT-class first request ~30s;
    /// 32k-token prefills ~40s on consumer GPUs). 0 disables (blanket
    /// transport ceiling only).
    #[serde(default = "default_child_header_timeout_secs")]
    pub child_header_timeout_secs: u64,
    /// How long an admission evict waits for the victim's in-flight
    /// requests to finish before tearing it down. While it waits, new
    /// requests for the victim park instead of reaching the dying child.
    /// 0 disables (evict at once, as before).
    #[serde(default = "default_admission_drain_secs")]
    pub admission_drain_secs: u64,
    /// Same ceiling, scoped to the sdcpp (diffusion) lane. A diffusion
    /// child sends its first response byte only after the ENTIRE frame
    /// is computed - time-to-headers IS generation time, minutes at
    /// native resolutions on offloaded hardware (a 1024px qwen-image
    /// tour on a streaming-from-RAM posture blew the text-lane 120s
    /// ceiling live and got evicted mid-generation). Video runs longer
    /// still. Default sized for image lanes; raise it for long video
    /// tours. 0 disables (blanket transport ceiling only).
    #[serde(default = "default_sdcpp_child_header_timeout_secs")]
    pub sdcpp_child_header_timeout_secs: u64,
    /// Step-caching strategy for sd-server children (`--cache-mode`):
    /// one of easycache | ucache | dbcache | taylorseer | cache-dit |
    /// spectrum. Adaptive feature reuse across denoising steps - a
    /// large speed lever on `DiT` renders with threshold-controlled
    /// quality drift. None = exact per-step compute (unchanged output).
    #[serde(default)]
    pub sdcpp_cache_mode: Option<String>,
    /// Flash-attention kernels for sd-server children (`--fa`): faster
    /// attention, less VRAM. On by default - measured 25% faster renders
    /// at statistically identical output (seeded A/B, pixel delta 0.46%
    /// of range); the manifest gate degrades to a warning on engines
    /// that lack the flag.
    #[serde(default = "default_true")]
    pub sdcpp_flash_attention: bool,
    /// Tiled VAE decode for sd-server children (`--vae-tiling`): fits
    /// larger-than-VRAM decodes at some speed cost. Off by default.
    #[serde(default)]
    pub sdcpp_vae_tiling: bool,
    /// RPC worker endpoints for sd-server children (`--rpc-servers`,
    /// comma-joined) - the diffusion-lane twin of llamacpp
    /// `rpc_servers`. Empty = local devices only.
    #[serde(default)]
    pub sdcpp_rpc_servers: Vec<String>,
    /// `SageAttention` kernels for sd-server children (`--sage-attn`):
    /// native 8-bit attention, roughly 2x over legacy kernels - but it
    /// hard-requires a patched GGML CUDA backend (CUDA 12+, SM80+) and
    /// the child DIES AT LOAD on other builds (verified live: the Vulkan
    /// backend refuses and the engine exits). Off by default; only
    /// enable on a CUDA engine you know carries the patched backend.
    #[serde(default)]
    pub sdcpp_sage_attn: bool,
    /// Cache tuning for sd-server children (`--cache-option`, upstream
    /// key=value list, e.g. "threshold=0.25,reset=0"): refines
    /// `sdcpp_cache_mode` (thresholds, warmup, window per cache
    /// family). Unset = engine defaults for the active cache mode.
    #[serde(default)]
    pub sdcpp_cache_option: Option<String>,
    /// Per-device VRAM budget for sd-server weight placement
    /// (`--max-vram`, GiB): a single value ("8") or assignments
    /// ("cuda0=8,cuda1=6") bounding auto-fit placement. Unset =
    /// full-device budgets.
    #[serde(default)]
    pub sdcpp_max_vram: Option<String>,
    /// Explicit parameter-backend placement for sd-server children
    /// (`--params-backend`, e.g. "diffusion=disk,clip=cpu"): pins where
    /// weights live and disables auto-fit shuffling. Unset = auto.
    #[serde(default)]
    pub sdcpp_params_backend: Option<String>,
    /// Weight distribution across assigned devices for sd-server
    /// children (`--split-mode`): "row" (matmul row split, CUDA only)
    /// or "layer" (whole transformer blocks per device), or per-module
    /// assignments ("diffusion=row,te=layer"). Unset = layer.
    #[serde(default)]
    pub sdcpp_split_mode: Option<String>,
    /// `Tiny AutoEncoder` path for sd-server children (`--tae`): fast
    /// low-quality VAE decode for previews and iteration. Unset = the
    /// model's full VAE.
    #[serde(default)]
    pub sdcpp_tae: Option<String>,
    /// Cross-request conditioning (prompt-embedding) cache depth for
    /// sd-server children (`--conditioning-cache-size`): repeated or
    /// shared-prefix prompts skip re-encoding. 0 disables. Unset =
    /// engine default (4).
    #[serde(default)]
    pub sdcpp_conditioning_cache_size: Option<u64>,
    /// Qwen-Image-2.1 prefix KV cache strategy for sd-server children:
    /// sets the `qwen_image_2_1_prefix_cache_type` model-arg - `auto`
    /// or a concrete type - enabling early prefix-cache scheduling
    /// (upstream PR2045, master-929+). A large VRAM win on repeated
    /// compositions; older engines ignore the key. Composes into
    /// `sdcpp_model_args`; an explicit user entry for the same key wins
    /// (with a warning). Unset = engine default.
    #[serde(default)]
    pub sdcpp_qwen_prefix_cache_type: Option<String>,
    /// Model-builder arguments for sd-server children (`--model-args`,
    /// upstream key=value list, e.g. `qwen_image_2_1_prefix_cache=true`):
    /// family-specific engine levers ahead of first-class knobs. Unset =
    /// engine defaults.
    #[serde(default)]
    pub sdcpp_model_args: Option<String>,
    /// Engine-boot flag passthrough for sd-server children - the levers
    /// with no first-class knob. Blazar's launch pins and the
    /// first-class component knobs are refused here; flags are
    /// validated against the installed sdcpp engine's probed manifest
    /// at child compile. Merges UNDER per-model
    /// `model_overrides.<m>.extra_args` (an overlay flag wins over the
    /// config-level flag, with a warning). Unset = engine defaults.
    #[serde(default)]
    pub sdcpp_extra_args: Option<Vec<String>>,
    /// Per-tensor quantization overrides for sd-server children
    /// (`--tensor-type-rules`, regex=type list, e.g.
    /// `model.=q6_k,vae.=f16`): quantizes matching weight groups
    /// independently for tighter VRAM budgets. Unset = checkpoint types.
    #[serde(default)]
    pub sdcpp_tensor_type_rules: Option<String>,
    /// Control-Net model path for sd-server children (`--control-net`):
    /// structural conditioning (pose/edges/depth) driven per request by
    /// a `--control-image`. Unset = no control net.
    #[serde(default)]
    pub sdcpp_control_net: Option<String>,
    /// IP-Adapter model path (`--ip-adapter`): image-prompt conditioning
    /// (style/identity transfer from a reference image, per-request
    /// `--ip-adapter-image`). Requires `sdcpp_clip_vision` - config
    /// validation rejects the pair otherwise (upstream hard-requires
    /// it). Unset = no IP-Adapter.
    #[serde(default)]
    pub sdcpp_ip_adapter: Option<String>,
    /// CLIP-vision encoder path (`--clip_vision`): the image encoder
    /// IP-Adapter conditions on. Only meaningful together with
    /// `sdcpp_ip_adapter`. Unset = none.
    #[serde(default)]
    pub sdcpp_clip_vision: Option<String>,
    /// `AnimateDiff` motion module path (`--motion-module`, `SD 1.5`
    /// checkpoints only): turns the image lane into a video lane.
    /// Unset = stills only.
    #[serde(default)]
    pub sdcpp_motion_module: Option<String>,
    /// `PhotoMaker` weights path (`--photo-maker`): identity-preserving
    /// face customization from a reference portrait. Unset = none.
    #[serde(default)]
    pub sdcpp_photo_maker: Option<String>,
    /// `PuLID` weights path (`--pulid-weights`, Flux checkpoints):
    /// identity-consistent generation from an ID embedding. Unset =
    /// none.
    #[serde(default)]
    pub sdcpp_pulid_weights: Option<String>,
    /// Real-ESRGAN upscale model path ((`--upscale-model`)): server-side
    /// hires fix upscaling, sized per request by upscale repeats/tile.
    /// Unset = no upscale stage.
    #[serde(default)]
    pub sdcpp_upscale_model: Option<String>,
    /// `LoRA` directory for sd-server children (`--lora-model-dir`): the
    /// directory the engine scans for per-request `--lora` references
    /// (comma weights supported). Unset = working directory.
    #[serde(default)]
    pub sdcpp_lora_model_dir: Option<String>,
    /// Highres-fix upscaler directory (`--hires-upscalers-dir`): where
    /// the engine looks for upscalers during hires fix. Unset =
    /// working directory.
    #[serde(default)]
    pub sdcpp_hires_upscalers_dir: Option<String>,
    /// Textual-inversion embeddings directory (`--embd-dir`). Unset =
    /// working directory.
    #[serde(default)]
    pub sdcpp_embd_dir: Option<String>,
    /// Audio encoder path (`--audio-encoder`, wav2vec2 for Wan2.2
    /// speech-to-video): sound-conditioned video generation. Unset =
    /// none.
    #[serde(default)]
    pub sdcpp_audio_encoder: Option<String>,
    /// Standalone high-noise diffusion model path
    /// (`--high-noise-diffusion-model`, Ideogram4-class CFG split):
    /// paired with the base model for two-stage guided sampling. Unset =
    /// single-model CFG.
    #[serde(default)]
    pub sdcpp_high_noise_diffusion_model: Option<String>,
    /// Standalone unconditional diffusion model path
    /// (`--uncond-diffusion-model`): the negative-guidance half of the
    /// CFG split. Unset = single-model CFG.
    #[serde(default)]
    pub sdcpp_uncond_diffusion_model: Option<String>,
    /// Per-module runtime backend assignment (`--backend`, e.g. `cpu`
    /// or `clip=cpu,vae=cuda0,diffusion=vulkan0`): overrides the
    /// auto-picked device per component. Unset = automatic placement.
    #[serde(default)]
    pub sdcpp_backend: Option<String>,
    /// Gateway-side wait budget for synchronous and streaming media
    /// jobs (image/video generations polled to completion): after this
    /// many seconds the gateway answers 504 while the engine child may
    /// still be rendering. Long video tours should raise this. 0 means
    /// no gateway cap (the client disconnect or job completion is the
    /// bound). Async handles are never capped - only their holders poll.
    #[serde(default = "default_media_job_wait_secs")]
    pub media_job_wait_secs: u64,
    /// Sentinel enforce: hard violations (invalid tool args, unknown tool
    /// names, schema violations) become 422s on NON-STREAMING chat
    /// requests (streaming bytes are already on the wire - warn-only
    /// there). Per-request `X-Blazar-Enforce: 1|0` overrides.
    #[serde(default)]
    pub sentinel_enforce: bool,
    /// E4 audit log: append one JSON line per GENERATION request
    /// (trace id, key, model, status, latency, priority, queue depth)
    /// to `<data>/log/audit.jsonl`. On by default (one append per
    /// request, rotates at 16 MiB); set `false` to disable the trail.
    #[serde(default = "default_true")]
    pub audit_log: bool,
    /// E4: mount the Gemini `generateContent` translate lane
    /// (`/v1beta/models/{model}:{generateContent|streamGenerateContent}`).
    /// `true` (default) serves the dialect - the kill switch, not an
    /// opt-in: the surface is local-only, admission-gated and
    /// budgeted like the Anthropic lane, so the default posture is
    /// feature-on (the lane appears in the route census and the
    /// engines doc). `false` unmounts every route (404) for boxes
    /// that want the surface absent.
    #[serde(default = "default_true")]
    pub gemini_translate: bool,
    /// TLS: PEM certificate chain path. Empty = plain HTTP. Must be set
    /// together with `tls_key` (both or neither - validated).
    #[serde(default)]
    pub tls_cert: String,
    /// TLS: PEM private key path matching `tls_cert`.
    #[serde(default)]
    pub tls_key: String,
    /// CORS: additional allowed origins, e.g. a single
    /// `https://chat.example` entry. The local set (localhost /
    /// 127.0.0.1 / the IPv6 loopback / 0.0.0.0 on any port, plus desktop webview
    /// schemes) is ALWAYS allowed, so local UIs need zero config.
    /// Entries here are additive on top of that set; the sole entry `*`
    /// = any origin (full opt-out). Never affects non-browser clients.
    #[serde(default)]
    pub cors_origins: Vec<String>,
    /// OTLP trace export: collector base URL (e.g.
    /// "<http://127.0.0.1:4318>"). Empty = off (default). One span per
    /// gateway request, batched, bounded - observability never becomes
    /// backpressure.
    #[serde(default)]
    pub otlp_endpoint: String,
    /// OTLP service.name tag (default "blazar").
    #[serde(default)]
    pub otlp_service: String,
    /// Remote OpenAI-compatible endpoints (`[[remotes]]`); models named
    /// `<remote>:<model>` route there instead of loading locally.
    #[serde(default)]
    pub remotes: Vec<Remote>,
    /// Optional independently hosted process-reward endpoint for Deep
    /// partial-state search. Its API key is read from the named environment
    /// variable and is never persisted. Scores are marked calibrated only
    /// when the response `calibration_id` matches this pinned value.
    #[serde(default)]
    pub reasoning_prm: Option<ReasoningPrmConfig>,
    /// Optional independently hosted answer-verifier endpoint for the
    /// adaptive trusted check. Protocol `blazar-answer-verifier-v1`: the
    /// task text and the candidate answer are sent to the configured URL,
    /// and the verdict (with bounded feedback) comes back. The API key is
    /// read from the named environment variable and is never persisted.
    #[serde(default)]
    pub reasoning_verifier: Option<ReasoningVerifierConfig>,
    /// Optional code-execution checker (`[code_checker]`): runs the
    /// fenced Python blocks an answer carries in an isolated child
    /// process with a wall-clock budget. Section presence arms it; the
    /// default runs nothing.
    #[serde(default)]
    pub code_checker: Option<CodeCheckerConfig>,
    /// Adaptive inference router (`[adaptive]`): server ceilings and
    /// stage switches for spending extra model calls on one request.
    /// The default leaves every lane on its legacy path.
    #[serde(default)]
    pub adaptive: AdaptiveConfig,
    /// Ordered failover chains (`[[failover]]`): a virtual `alias`
    /// served by the first healthy target, escalating on failure with
    /// anti-flap benching. See `FailoverChain`.
    #[serde(default)]
    pub failover: Vec<FailoverChain>,
    /// Adaptive model pools (`[[model_pools]]`): a logical model name
    /// served by the strategy-picked member (local + remote replicas
    /// competing on warm state, queue wait and free VRAM). See
    /// `ModelPool`.
    #[serde(default)]
    pub model_pools: Vec<ModelPool>,
    /// Registered MCP stdio servers (gateway-side tool catalog).
    #[serde(default)]
    pub mcp: Vec<McpServer>,
    /// Default MCP selector applied when a request carries no `mcp` field
    /// and no `x-blazar-mcp` header: `"all"`, a server name, or `"none"`.
    /// Lets stock OpenAI/Anthropic/Ollama clients use the catalog with
    /// zero MCP knowledge. Absent keeps requests MCP-free unless they
    /// opt in per request.
    #[serde(default)]
    pub mcp_default: Option<String>,
    /// Aggregate wall-clock ceiling for ONE gateway-mediated MCP chat:
    /// catalog spawn + every engine round + every tool execution share
    /// this budget, and exceeding it cancels the loop with a 504. The
    /// per-server `timeout_secs` bounds a single call; this bounds the
    /// whole exchange so a multi-round tool loop can never pin a
    /// request (or its worker) indefinitely. Must be >= 1.
    #[serde(default = "default_mcp_max_request_secs")]
    pub mcp_max_request_secs: u64,
    /// Federation fallback: when a requested model is absent from the
    /// local store but a `[[remotes]]` peer lists it (`/v1/models`
    /// presence), the request routes there instead of 404ing. Kill
    /// switch for pure-prefix routing; inert with no remotes.
    #[serde(default = "default_remote_fallback")]
    pub remote_fallback: bool,
    /// Extra env for engine children + probes (e.g. `GGML_BACKEND_PATH` for
    /// a local CUDA build).
    #[serde(default)]
    pub engine_env: BTreeMap<String, String>,
    #[serde(default)]
    pub model_overrides: BTreeMap<String, ModelOverride>,

    // ---- spec-draft placement (draft model CPU/VRAM placement; only
    // meaningful with spec = "auto" or a draft model configured). All
    // default = engine defaults (unset = nothing emitted).
    /// Pin draft-model threads to a "lo-hi" CPU set (P/E hybrid boxes).
    #[serde(default)]
    pub spec_draft_cpu_range: String,
    /// Strict CPU placement for the draft model (upstream: 0|1).
    #[serde(default)]
    pub spec_draft_cpu_strict: bool,
    /// Dedicated device for the draft model (multi-GPU boxes).
    #[serde(default)]
    pub spec_draft_device: String,
    /// Draft-model VRAM layers: exact number, "auto" or "all".
    #[serde(default)]
    pub spec_draft_ngl: String,
    /// Draft-model thread count (0 = engine default).
    #[serde(default)]
    pub spec_draft_threads: u32,
    /// Draft-context physical ubatch ceiling (`--spec-draft-n-ubatch`,
    /// upstream b11785+): a smaller draft batch spares VRAM instead of
    /// mirroring the target's full n-ubatch. 0 = engine default.
    #[serde(default)]
    pub spec_draft_n_ubatch: u32,
    /// Minimum draft tokens per speculation round (`--spec-draft-n-min`,
    /// 0 = engine default): below it the drafter skips the round -
    /// guards against speculation overhead dominating short-prefix
    /// traffic.
    #[serde(default)]
    pub spec_draft_n_min: u32,
    /// Minimum draft probability below which speculation is not verified
    /// (greedy accept). None = engine default (0.0).
    #[serde(default)]
    pub spec_draft_p_min: Option<f64>,
    /// Probability of splitting speculation at a draft token.
    /// None = engine default (0.10).
    #[serde(default)]
    pub spec_draft_p_split: Option<f64>,
    /// Draft-model poll level 0..=100 (None = follows `poll`).
    #[serde(default)]
    pub spec_draft_poll: Option<u32>,
    /// Draft-model process priority -1..=3 (0 = unset).
    #[serde(default)]
    pub spec_draft_prio: i32,
    /// Draft-model batch-thread priority -1..=3 (0 = unset).
    #[serde(default)]
    pub spec_draft_prio_batch: i32,
    /// Poll for draft batch work (None = follows `spec_draft_poll`).
    #[serde(default)]
    pub spec_draft_poll_batch: Option<bool>,
    /// Strict CPU placement for draft batch threads.
    #[serde(default)]
    pub spec_draft_cpu_strict_batch: bool,
    /// Draft-model affinity hex mask (see `cpu_mask`; empty = follows
    /// the target's mask / OS default).
    #[serde(default)]
    pub spec_draft_cpu_mask: String,
    /// Draft-model batch-phase affinity hex mask (empty = follows
    /// `spec_draft_cpu_mask`).
    #[serde(default)]
    pub spec_draft_cpu_mask_batch: String,
    /// Draft-model batch thread count (0 = engine default).
    #[serde(default)]
    pub spec_draft_threads_batch: u32,
    /// Draft-model KV cache type K ("" = engine default).
    #[serde(default)]
    pub spec_draft_type_k: String,
    /// Draft-model KV cache type V ("" = engine default).
    #[serde(default)]
    pub spec_draft_type_v: String,
    /// Draft-model `--override-tensor` entries.
    #[serde(default)]
    pub spec_draft_override_tensor: Vec<String>,
    /// Draft-model `MoE` experts on CPU (count; 0 = off).
    #[serde(default)]
    pub spec_draft_n_cpu_moe: i32,
    /// Draft-model boolean MoE-CPU offload.
    #[serde(default)]
    pub spec_draft_cpu_moe: bool,
    /// Offload draft sampling to the backend (upstream default true).
    #[serde(default = "default_true")]
    pub spec_draft_backend_sampling: bool,
    /// Draft-cache adaptive decay (0 = engine default).
    #[serde(default)]
    pub adaptive_decay: i32,
    /// Draft-cache adaptive target acceptance rate (0 = engine default).
    #[serde(default)]
    pub adaptive_target: f64,

    // ---- n-gram speculation tuning (spec = "ngram" and the typed
    // variants "ngram-map-k" | "ngram-map-k4v" | "ngram-mod"). Upstream
    // b10833 REMOVED the generic --spec-ngram-* forms; these emit the
    // typed --spec-ngram-<family>-* flags. 0 = engine default.
    /// n-gram lookup table size (tokens of context hashed). Applies to
    /// ngram, ngram-map-k and ngram-map-k4v (upstream default 48/48/12).
    #[serde(default)]
    pub ngram_size_m: u32,
    /// n-gram length. Applies to ngram, ngram-map-k and ngram-map-k4v.
    #[serde(default)]
    pub ngram_size_n: u32,
    /// Minimum table hits before a draft is trusted. Same families.
    #[serde(default)]
    pub ngram_min_hits: u32,
    /// ngram-mod only: lookup length. 0 = engine default (24). Range 1..=1024.
    #[serde(default)]
    pub ngram_mod_n_match: u32,
    /// ngram-mod only: max drafted tokens. 0 = engine default (64). Range 0..=1024.
    #[serde(default)]
    pub ngram_mod_n_max: u32,
    /// ngram-mod only: min drafted tokens. 0 = engine default (48). Range 0..=1024.
    #[serde(default)]
    pub ngram_mod_n_min: u32,

    // ---- reasoning control (server-side thinking budget; works on
    // reasoning models, cuts wasted thinking tokens on agent traffic).
    /// Token budget for thinking: -1 = unrestricted (upstream default),
    /// 0 = immediate end, N>0 = budget.
    #[serde(default = "default_reasoning_budget")]
    pub reasoning_budget: i64,
    /// Message injected when the thinking budget is exhausted.
    #[serde(default)]
    pub reasoning_budget_message: String,
    /// Reasoning effort level passed to the chat template:
    /// "" (keep template default) | minimal|low|medium|high|xhigh|max.
    #[serde(default)]
    pub reasoning_effort: String,
    /// Keep reasoning content in responses. None = engine default.
    #[serde(default)]
    pub reasoning_preserve: Option<bool>,
    /// Server-side reasoning switch: "" (engine default) | "on" | "off"
    /// | "auto". Doubles as the think-DEFAULT policy for chat requests
    /// that say nothing about thinking: "off" injects the explicit
    /// think-off kwargs (ollama parity, fastest answers); "on" keeps
    /// model-native thinking always; ""/"auto" is hardware-adaptive -
    /// think-off only on lanes whose offload label says decode runs at
    /// the host-bandwidth multiple ("cpu"/"partial"), native thinking
    /// on full-resident lanes (and quality-first when the lane is
    /// unknown or not yet spawned). Authoritative for templates that
    /// ignore the `thinking`/`enable_thinking` request variables.
    #[serde(default)]
    pub reasoning: String,

    // ---- vision / multimodal tuning (models with an mmproj).
    /// Max tokens per image (dynamic-resolution vision models). 0 = model.
    #[serde(default)]
    pub image_max_tokens: u32,
    /// Min tokens per image. 0 = model.
    #[serde(default)]
    pub image_min_tokens: u32,
    /// Max image tokens per encode batch. 0 = engine default.
    #[serde(default)]
    pub mtmd_batch_max_tokens: u32,
    /// GPU-offload the multimodal projector (upstream default true).
    #[serde(default = "default_true")]
    pub mmproj_offload: bool,
    /// Auto-use a discovered projector (upstream default true).
    #[serde(default = "default_true")]
    pub mmproj_auto: bool,
    /// Dedicated device for the projector ("" = engine default).
    #[serde(default)]
    pub mmproj_device: String,
    /// Directory the child serves local media from (`--media-path`):
    /// multimodal requests may reference files inside it with
    /// `file://<relative>` paths instead of inlining base64. Must exist
    /// at spawn. None = media rides the request body only.
    #[serde(default)]
    pub media_path: Option<String>,
    /// Embeddings L2 normalization: 0 = off (engine), 1 = on.
    #[serde(default)]
    pub embd_normalize: u32,

    // ---- YaRN fine-tuning (independent of ctx_extend; each 0/empty =
    // engine default).
    /// Original trained context (0 = from GGUF).
    #[serde(default)]
    pub yarn_orig_ctx: u32,
    /// Extrapolation mix factor (>= 0.0 to set; upstream default -1).
    #[serde(default = "default_yarn_ext_factor")]
    pub yarn_ext_factor: f64,
    /// Attention scaling factor (0 = engine default).
    #[serde(default)]
    pub yarn_attn_factor: f64,
    /// `YaRN` beta fast (0 = engine default).
    #[serde(default)]
    pub yarn_beta_fast: f64,
    /// `YaRN` beta slow (0 = engine default).
    #[serde(default)]
    pub yarn_beta_slow: f64,

    // ---- RoPE frequency overrides (independent of YaRN; None = take
    // the values baked into the model weights).
    /// `--rope-freq-base`: `RoPE` base frequency (theta), used by
    /// NTK-aware scaling. None = loaded from model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_freq_base: Option<f64>,
    /// `--rope-freq-scale`: `RoPE` frequency scaling factor, expands
    /// context by a factor of 1/N. None = engine default (1.0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_freq_scale: Option<f64>,
    /// `--checkpoint-min-step N`: minimum spacing between rolling
    /// context checkpoints in tokens (upstream default 8192, 0 = no
    /// minimum). None = engine default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_min_step: Option<u32>,

    // ---- scheduling extras (server-level).
    /// CPU affinity hex mask for child threads, e.g. "0xff" (bit N =
    /// CPU N; arbitrarily long upstream - right-truncate to the width
    /// you need). Upstream bills it as complementary to `cpu_range`,
    /// but setting both pins the same affinity twice with unclear
    /// precedence - Blazar refuses the pair. Empty = OS default.
    #[serde(default)]
    pub cpu_mask: String,
    /// Batch-phase affinity hex mask (empty = follows `cpu_mask`).
    #[serde(default)]
    pub cpu_mask_batch: String,
    /// Batch-phase CPU range "lo-hi" (empty = follows `cpu_range`).
    #[serde(default)]
    pub cpu_range_batch: String,
    /// Strict CPU placement for batch threads (upstream: 0|1).
    #[serde(default)]
    pub cpu_strict_batch: bool,
    /// Strict CPU placement for the main model (upstream: 0|1).
    #[serde(default)]
    pub cpu_strict: bool,
    /// Process/thread priority -1..=3 (low..realtime). 0 = unset.
    #[serde(default)]
    pub prio: i32,
    /// Batch-thread priority -1..=3. 0 = unset.
    #[serde(default)]
    pub prio_batch: i32,
    /// Poll while waiting for batch work. None = follows `poll`.
    #[serde(default)]
    pub poll_batch: Option<bool>,
    /// HTTP-server thread count (0 = engine default).
    #[serde(default)]
    pub threads_http: u32,

    // ---- child HTTP server behavior (llama-server lane).
    /// SSE keep-alive ping interval in seconds (-1 = disabled; upstream
    /// default 30). Keeps proxies and clients from idling out a stream
    /// during long generations.
    #[serde(default)]
    pub sse_ping_interval: Option<i64>,
    /// Child server read/write timeout in seconds (upstream default
    /// 3600). Lower values fail stuck connections sooner.
    #[serde(default)]
    pub server_timeout_secs: Option<u64>,
    /// Extra params for the child's JSON chat-template parser, as a JSON
    /// object string (e.g. `{"enable_thinking": false}`). The engine
    /// rejects a non-object string at boot.
    #[serde(default)]
    pub chat_template_kwargs: Option<String>,
    /// Continuous (dynamic) batching (upstream default true). Disabling
    /// serializes slots - useful only for debugging near-tie logits.
    #[serde(default)]
    pub cont_batching: Option<bool>,
    /// Prompt caching (upstream default true). `false` emits
    /// `--no-cache-prompt`: every request re-prefills instead of
    /// reusing the slot's cached prefix - a memory-for-determinism
    /// trade on cache-thrash workloads.
    #[serde(default)]
    pub cache_prompt: Option<bool>,
    /// Prefill an assistant message that ends the prompt (upstream
    /// default true) - continuation-style chat without re-sending the
    /// growing suffix. `false` emits `--no-prefill-assistant`.
    #[serde(default)]
    pub prefill_assistant: Option<bool>,
    /// Force the child's pure content parser even when a Jinja template
    /// is present (`--skip-chat-parsing`; upstream default false).
    /// Reaches the child-side parser directly - the gateway's own
    /// template lanes (`prompt_recipe`) are the usual first tool.
    #[serde(default)]
    pub skip_chat_parsing: Option<bool>,
    /// Flash attention override for the GGML (llama-server) lane.
    /// `true` forces `--flash-attn on`, `false` forces off; absent lets
    /// the profile heuristic decide per model/arch (auto). Other lanes
    /// keep their own switches (`sdcpp_flash_attention`, mistralrs
    /// paged-attn defaults).
    #[serde(default)]
    pub flash_attention: Option<bool>,
    /// `SO_REUSEPORT` on the child listener (upstream default false). Lets
    /// a replacement child bind while the old one drains.
    #[serde(default)]
    pub reuse_port: bool,
    /// Load `LoRA` adapters without applying them at spawn (apply later
    /// per-request). Upstream default false.
    #[serde(default)]
    pub lora_init_without_apply: bool,

    // ---- engine behavior toggles (upstream defaults preserved; the
    // knob exists to disable).
    /// Warmup run at startup (upstream default true).
    #[serde(default = "default_true")]
    pub warmup: bool,

    /// Global projector policy default (None = `lazy`: text-only spawn,
    /// projector attaches on the first vision request via a KV-bank
    /// respawn - measured 2026-09-11: 875 MiB projector costs +3.9 s
    /// cold TTFT + 1126 MiB VRAM on a 9B VL row). Per-model
    /// `model_overrides.<name>.mmproj` wins.
    #[serde(default, deserialize_with = "de_mmproj")]
    pub mmproj_policy: Option<MmprojPolicy>,
    /// Weight repacking for CPU/GPU layout (upstream default true).
    #[serde(default = "default_true")]
    pub repack: bool,
    /// Save idle slots to the prompt cache on new tasks (upstream
    /// default true; requires --cache-ram, which Blazar sets). Disable
    /// to keep idle slots from consuming prompt-cache budget.
    #[serde(default = "default_true")]
    pub cache_idle_slots: bool,
    /// Read-only static prompt-cache file for --lookup-cache-static
    /// (e.g. a system prompt pre-baked with `llama-lookup-save/merge`).
    /// The engine loads it but never updates it.
    #[serde(default)]
    pub lookup_cache_static: Option<String>,
    /// Writable prompt-cache file for --lookup-cache-dynamic; the
    /// engine updates it as generation runs. Both must exist on disk.
    #[serde(default)]
    pub lookup_cache_dynamic: Option<String>,
    /// Predictive pre-loading (LC1): track which model tends to follow
    /// which and pre-spawn the likely next model while the current one
    /// idles, so the switch is warm instead of a cold start. Off by
    /// default - it deliberately spends RAM/VRAM ahead of demand.
    #[serde(default)]
    pub predictive_preload: bool,
    /// Startup preload list (F1): models to spawn right after the
    /// listener binds, one at a time, so the first user request rides
    /// a warm child instead of a cold start. Unknown names warn (with
    /// a `blazar pull` hint) and never fail the daemon.
    #[serde(default)]
    pub preload: Vec<String>,
    /// Warm-on-pull (Wave L): when a model finishes pulling, spawn it in
    /// the background right away so the first request rides a warm child
    /// instead of a cold start. Off by default - it spends RAM/VRAM at
    /// intent time rather than request time. Gated on AC power where
    /// detectable and on the standard spawn admission belts.
    #[serde(default)]
    pub warm_on_pull: bool,
    /// Idle-to-RAM warm (F1): after the idle ladder evicts a model, a
    /// background sequential re-read of its weights refreshes the OS
    /// page cache - the RAM tier between VRAM and disk - so a re-spawn
    /// mmaps warm pages instead of faulting from storage. Holds no
    /// VRAM. Skipped under `load_mode = "direct-io"`. On by default.
    #[serde(default = "default_true")]
    pub idle_ram_warm: bool,
    /// Adaptive slots (LC4): when a single-slot model sustains
    /// concurrent load for ~60s, adopt slots+1 (in-memory, capped at 4;
    /// `tune --slots` remains the permanent path). On by default.
    #[serde(default)]
    pub adaptive_slots: bool,
    /// How `slots = 0` sizes a spawn: `demand` (default) spawns at one
    /// slot with the full ctx budget and lets adaptive slots grow it on
    /// sustained queueing; `capacity` pre-sizes by VRAM/RAM headroom at
    /// spawn (throughput-first, multiplies the ctx budget by the slot
    /// count). An explicit `slots = N` is honored under both.
    #[serde(default)]
    pub slots_policy: SlotsPolicy,
    /// D5 decode-scaling gate on adaptive slots: suppress the slot
    /// adoption when fresh solo + loaded throughput evidence says the
    /// model's aggregate decode barely scales with concurrency
    /// (GPU-bound) - the reshape would pay a transition for queue
    /// relief only, so the lane is taught instead (see
    /// `SlotsDecodeBound`). The gate stands down while either regime
    /// is unsampled, so a fresh model still adapts as before. On by
    /// default; `false` restores pre-D5 always-adopt behavior.
    #[serde(default)]
    pub adaptive_decode_gate: bool,
    /// Bypass host buffer for extra VRAM (upstream default false).
    #[serde(default)]
    pub no_host: bool,
    /// Offload host tensor ops to device (None = engine default true).
    #[serde(default)]
    pub op_offload: Option<bool>,
    /// Tokens kept from the initial prompt on ctx shift (0 = upstream
    /// default, -1 = all).
    #[serde(default)]
    pub keep_tokens: i32,

    // ---- power-user escapes.
    /// `KEY=TYPE:VALUE` GGUF metadata overrides (repeatable). Repairs
    /// broken quant metadata without re-pulling.
    #[serde(default)]
    pub override_kv: Vec<String>,
    /// Control-vector file paths (repeatable).
    #[serde(default)]
    pub control_vectors: Vec<String>,
    /// `FNAME:SCALE` control vectors (repeatable).
    #[serde(default)]
    pub control_vectors_scaled: Vec<String>,
    /// Layer range for control vectors (e.g. "0-10").
    #[serde(default)]
    pub control_vector_layer_range: String,
    /// Named `--override-tensor` preset: "" | "moe-cpu-offload".
    #[serde(default)]
    pub tensor_preset: String,
    /// Redact obvious PII (emails, bearer secrets, IPv4 addresses) from
    /// `why`/`watch` output. On by default - redaction costs nothing
    /// and access logs never carry bodies anyway; set `false` for
    /// verbatim values.
    #[serde(default = "default_true")]
    pub pii_scrub: bool,
    /// Video-in lane: directory containing the ffmpeg binary (models
    /// with video input; "" = engine default discovery).
    #[serde(default)]
    pub video_ffmpeg_dir: String,
    /// Video input sampling FPS (0 = engine default).
    #[serde(default)]
    pub video_fps: f64,
    /// Video timestamp annotation interval seconds (0 = off).
    #[serde(default)]
    pub video_timestamp_interval: f64,
    /// NUMA policy: "" | distribute | isolate (multi-socket boxes).
    #[serde(default)]
    pub numa: String,
    /// Validate tensor data at load (debug; slow).
    #[serde(default)]
    pub check_tensors: bool,
    /// Enable context shift on infinite generation (upstream b10833
    /// default: DISABLED - emits `--context-shift` only when true).
    #[serde(default)]
    pub context_shift: bool,
    /// Default sampler chain, comma-separated (`""` = engine default; e.g.
    /// `"top_k,top_p,typical"`); translated to the upstream `;`-joined
    /// `--samplers` form at argv compile. The char-encoded
    /// `--sampler-seq` alias is deliberately not a knob: it writes the same
    /// upstream param this knob controls.
    #[serde(default)]
    pub samplers: String,
    /// Per-token logit biases, `TOKEN_ID(+/-)BIAS` entries (repeatable,
    /// e.g. `"15043-3"`). Applied at argv level to every request on
    /// every spawned model; per-request bias stays a raw-lane concern.
    #[serde(default)]
    pub logit_bias: Vec<String>,
    /// Never stop at EOS (`--ignore-eos`; upstream implements it as an
    /// EOS `logit_bias` of -inf). Pairs with `raw_lane_max_tokens` -
    /// runaway generations need a ceiling once EOS cannot stop them.
    #[serde(default)]
    pub ignore_eos: bool,

    // ---- compute plumbing / multi-GPU split (0/""/-1 = engine default).
    /// Logical batch size for prompt processing (0 = engine default).
    /// Bench-adopted tuning still wins over this knob.
    #[serde(default)]
    pub batch_size: u32,
    /// Physical micro-batch ceiling for prefill (0 = engine default).
    /// Bench-adopted tuning still wins over this knob.
    #[serde(default)]
    pub ubatch_size: u32,
    /// Batch-phase thread count (0 = follow `threads`).
    #[serde(default)]
    pub threads_batch: u32,
    /// Preferred GPU index for weights/KV in split mode (-1 = engine
    /// default). Only meaningful on multi-GPU boxes with `devices` set.
    #[serde(default = "default_main_gpu")]
    pub main_gpu: i32,
    /// Multi-GPU split strategy: "" | none | layer | row | tensor
    /// ("" = engine default `layer`; `tensor` is upstream-experimental).
    #[serde(default)]
    pub split_mode: String,
    /// Comma-separated per-GPU split ratios ("" = even split; e.g. "3,1"
    /// gives GPU0 three shares per one of GPU1).
    #[serde(default)]
    pub tensor_split: String,
    /// Router-mode model autoload into the child's own LRU (None =
    /// upstream default off). Complements `router` + `router_max_models`.
    #[serde(default)]
    pub models_autoload: Option<bool>,
}

/// The spec-mode vocabulary shared by config validation (global
/// `spec`, `model_overrides.<name>.spec`) and the per-request
/// `options.spec` / `X-Blazar-Spec` override - one list, one teaching
/// error, no drift between the lanes that accept a mode.
#[must_use]
pub fn is_valid_spec_mode(mode: &str) -> bool {
    matches!(
        mode,
        "off"
            | "auto"
            | "ngram"
            | "ngram-map-k"
            | "ngram-map-k4v"
            | "ngram-mod"
            | "ngram-cache"
            | "mtp"
            | "mtp-adaptive"
            | "eagle3"
            | "dflash"
            | "dspark"
            | "dspine"
    )
}

fn default_reasoning_budget() -> i64 {
    -1
}
fn default_main_gpu() -> i32 {
    -1
}
fn default_yarn_ext_factor() -> f64 {
    -1.0
}

/// Named `--override-tensor` presets. Keep the vocabulary tiny and
/// documented; unrecognized names fail validation (never silently no-op).
fn tensor_preset_entries(name: &str) -> Option<&'static [String]> {
    static MOE_CPU_OFFLOAD: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    match name {
        // MoE experts to CPU, attention on GPU: the classic >VRAM MoE
        // split (upstream docs' own example pattern).
        "moe-cpu-offload" => Some(MOE_CPU_OFFLOAD.get_or_init(|| vec!["exps=CPU".to_string()])),
        _ => None,
    }
}

const REASONING_EFFORT_LEVELS: &[&str] = &["minimal", "low", "medium", "high", "xhigh", "max"];

/// Per-model config overlay. Unknown keys are a hard error at parse time -
/// a typo'd knob must never be silently ignored.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelOverride {
    pub ctx: Option<u32>,
    /// Per-model parallel slots (`-np`); overrides the global `slots`
    /// for this model only. 0 keeps upstream auto.
    pub slots: Option<u32>,
    /// Lift the manual-`slots`-pin exclusion from adaptive-slot
    /// adoption for this model only (D2): the pin becomes the base
    /// shape adaptation steps from, not a ceiling. Replicas and
    /// deterministic exclusions stay either way. Default `None`/false -
    /// a pin is policy; sustained pressure behind it surfaces as a
    /// `SlotsPinnedPressure` event with this knob as the remedy.
    #[serde(default)]
    pub adaptive_override: Option<bool>,
    /// Per-model determinism pin (None = inherit the global
    /// `deterministic`). `true` forces slots = 1 for this model.
    #[serde(default)]
    pub deterministic: Option<bool>,
    /// Per-model deterministic isolation (None = inherit the global
    /// `deterministic_isolate`): temp-0 + seeded requests take the
    /// child exclusively instead of pinning the spawn shape.
    #[serde(default)]
    pub deterministic_isolate: Option<bool>,
    pub spec: Option<String>,
    /// Per-model on-demand tensor loading (None = inherit `lazy_mode`).
    pub lazy_mode: Option<String>,
    pub loras: Option<Vec<String>>,
    /// Extra server args for whichever lane serves the model, validated
    /// against that lane's probed flags at profile-compile time (unknown
    /// flag = error). In auto mode a lane whose flags accept them all is
    /// preferred for this model, ahead of the routing policy.
    pub extra_args: Option<Vec<String>>,
    /// Per-model KV cache type ("" or None = inherit the global ladder).
    pub cache_type: Option<String>,
    /// Per-model per-phase K cache type (None = inherit the global `cache_type_k`).
    #[serde(default)]
    pub cache_type_k: Option<String>,
    /// Per-model per-phase V cache type (None = inherit the global `cache_type_v`).
    #[serde(default)]
    pub cache_type_v: Option<String>,
    /// Per-model chat prompt recipe (None = inherit global; see
    /// `Config::prompt_recipe`).
    pub prompt_recipe: Option<String>,
    /// Decode constraint override (`Config::decode_policy`).
    pub decode_policy: Option<String>,
    /// Per-model raw-lane generation ceiling (None = inherit global).
    #[serde(default)]
    pub raw_lane_max_tokens: Option<u64>,
    /// Per-model unified-KV override (None = inherit).
    #[serde(default)]
    pub kv_unified: Option<bool>,
    /// Per-model network-isolation override (None = inherit global).
    #[serde(default)]
    pub offline: Option<bool>,
    /// Per-model `--moe-cache-mib` override (None = inherit global).
    #[serde(default)]
    pub moe_cache_mib: Option<u64>,
    /// Per-model `--moe-cache-cpu-share` override (None = inherit
    /// global).
    #[serde(default)]
    pub moe_cache_cpu_share: Option<f32>,
    /// Per-model `YaRN` context-extension factor (None = inherit global).
    pub ctx_extend: Option<f64>,
    /// Per-model `MoE` expert CPU-offload count (None = inherit global).
    pub cpu_moe_n: Option<i32>,
    /// Per-model dense-`FFN` CPU-offload count (None = inherit global).
    pub cpu_ffn_n: Option<i32>,
    /// Per-model `--override-tensor` entries; replaces (not merges) the
    /// global list for this model.
    pub override_tensor: Option<Vec<String>>,
    /// Per-model GPU devices; replaces the global `devices` list.
    #[serde(default)]
    pub devices: Option<Vec<String>>,
    /// Per-model warmup override (None = inherit global).
    #[serde(default)]
    pub warmup: Option<bool>,
    /// Per-model warm-on-pull override (None = inherit global): spawn
    /// this model in the background as soon as its pull completes.
    #[serde(default)]
    pub warm_on_pull: Option<bool>,
    /// Per-model thinking token budget (None = inherit global).
    #[serde(default)]
    pub reasoning_budget: Option<i64>,
    /// Per-model reasoning effort (None = inherit global).
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    /// Per-model server-side reasoning switch (None = inherit global).
    #[serde(default)]
    pub reasoning: Option<String>,
    /// Per-model replica count (1 = single instance - the default and
    /// the exact pre-replica behavior). >1 enables prefix-affinity
    /// routing across identical children of the same model.
    #[serde(default)]
    pub replicas: Option<u32>,
    /// Pin this model's instances against capacity eviction (A13): the
    /// supervisor's victim filter skips pinned instances entirely. Use
    /// for always-hot models that must not pay a cold reload; capacity
    /// pressure falls on unpinned models instead.
    #[serde(default)]
    pub pin: Option<bool>,
    /// Per-model chat template override (`--chat-template`): a Jinja
    /// template string. Mutually exclusive with `chat_template_file`.
    #[serde(default)]
    pub chat_template: Option<String>,
    /// Per-model chat template file (`--chat-template-file`). Mutually
    /// exclusive with `chat_template`. Must exist at config load.
    #[serde(default)]
    pub chat_template_file: Option<String>,
    /// Per-model `--chat-template-kwargs` override (None = inherit the
    /// global `chat_template_kwargs`). Same JSON-object-string contract,
    /// validated at load: the tool-mode lever for thinking models, e.g.
    /// `"{\"enable_thinking\": false}"` pins one model without
    /// fleet-wide effect.
    #[serde(default)]
    pub chat_template_kwargs: Option<String>,
    /// Per-model launch-global GBNF grammar pin (`--grammar`). Mutually
    /// exclusive with `grammar_file` and with the `json_schema*` pair -
    /// one constraint surface per model. Pins EVERY completion on this
    /// model; per-request structured output still overrides per call
    /// where the engine supports it.
    #[serde(default)]
    pub grammar: Option<String>,
    /// Per-model grammar file (`--grammar-file`). Must exist at config
    /// load. See `grammar`.
    #[serde(default)]
    pub grammar_file: Option<String>,
    /// Per-model launch-global JSON schema pin (`--json-schema`, inline
    /// JSON): the child constrains every completion on this model to
    /// the schema. See `grammar` for the exclusivity contract.
    #[serde(default)]
    pub json_schema: Option<String>,
    /// Per-model JSON schema file (`--json-schema-file`). Must exist at
    /// config load. See `json_schema`.
    #[serde(default)]
    pub json_schema_file: Option<String>,
    /// Per-model sampling defaults, emitted as argv so they apply to
    /// every request that does not override the param in its body.
    #[serde(default)]
    pub sampler_defaults: Option<SamplerDefaults>,
    /// Per-model infill token-order toggle (`--spm-infill`): use
    /// Suffix/Prefix/Middle instead of Prefix/Suffix/Middle for `/infill`.
    /// Some coder models (e.g. `CodeGemma`) require it. None = upstream
    /// default (off).
    #[serde(default)]
    pub spm_infill: Option<bool>,
    /// Late chunking (R1): launch this model's child with `--embeddings
    /// --pooling none` and terminate all embed lanes at the gateway.
    /// List input on `/api/embed` embeds the joined document ONCE and
    /// mean-pools per-chunk token spans (jina late-chunking, arXiv
    /// 2409.04701). Opt-in: normal models keep byte-proxied embeds.
    #[serde(default)]
    pub late_chunking: Option<bool>,
    /// Per-model RPC server list (`--rpc`): comma-separated `host:port`
    /// entries pointing at `llama-server -r` workers. Replaces (not
    /// merges) the global `rpc_servers` list for this model - C6:
    /// different models can lean on different GPU boxes without a
    /// fleet-wide config change. Empty/None = inherit the global.
    #[serde(default)]
    pub rpc_servers: Option<String>,
    /// Per-model `--tensor-split` ratios: comma-separated positive
    /// numbers apportioning weights+KV across devices (local GPUs +
    /// RPC workers, in device order). Replaces (not merges) the
    /// global `tensor_split` for this model - C6: a fleet box with a
    /// idle second card can host one fat model split while the rest
    /// keep whole-device placement. Empty/None = inherit the global.
    #[serde(default)]
    pub tensor_split: Option<String>,
    /// Per-model projector policy (None = the global default, `lazy`).
    /// `true`/`"attach"` spawns with the row's mmproj as before;
    /// `false`/`"skip"` spawns text-only and vision fails loudly;
    /// `"lazy"` spawns text-only for the measured cold-start/VRAM win
    /// (2026-09-11: 875 MiB projector ~ +3.9 s cold TTFT + 1126 MiB VRAM
    /// on a 9B VL row) and RESPAWNS with the projector on the first
    /// vision request - conversation state rides the KV bank across the
    /// respawn, so nothing is lost beyond one warm-cache reload. An
    /// explicit `-mm` in `extra_args` still wins.
    #[serde(default, deserialize_with = "de_mmproj")]
    pub mmproj: Option<MmprojPolicy>,
    /// Per-model sglang tuning; replaces (not merges) the global
    /// `sglang` struct for this model. Only read when the model spawns on
    /// a `sglang` engine - and in auto mode its presence makes the
    /// sglang lane this model's route (no `engine` pin needed).
    #[serde(default)]
    pub sglang: Option<SglangTuning>,
    /// mistral.rs tuning override; replaces the global `[mistralrs]`
    /// struct for this model. Ignored unless the active engine is a
    /// `mistralrs` engine - and in auto mode its presence makes the
    /// mistralrs lane this model's route (no `engine` pin needed).
    #[serde(default)]
    pub mistralrs: Option<MistralrsTuning>,
    /// mlx tuning override; replaces the global `[mlx]` struct for
    /// this model. Ignored unless the active engine is an `mlx`
    /// engine - and in auto mode its presence makes the mlx lane this
    /// model's route (no `engine` pin needed).
    #[serde(default)]
    pub mlx: Option<MlxTuning>,
    /// vllm tuning override; replaces the global `[vllm]` struct for
    /// this model. Ignored unless the active engine is a `vllm`
    /// engine - and in auto mode its presence makes the vllm lane this
    /// model's route (no `engine` pin needed).
    #[serde(default)]
    pub vllm: Option<VllmTuning>,
    /// Pin this model to one engine - an exact engine tag (`b10980-cuda`)
    /// or a kind (`llamacpp` / `sglang` / `mistralrs`). Wins over both
    /// `[engine_routing]` modes; a tag that is not installed fails loudly
    /// at spawn with the roster. Optional: a model with lane tuning (a
    /// nested `<lane>` table, or `extra_args` only one lane accepts)
    /// already routes to that lane's newest installed build without a
    /// pin, and keeps doing so across `engine update`.
    #[serde(default)]
    pub engine: Option<String>,
}

impl ModelOverride {
    /// Kinds this override carries a nested tuning table for, in config
    /// declaration order - the lanes the model was tuned for.
    #[must_use]
    pub fn tuned_kinds(&self) -> Vec<crate::engine_kind::EngineKind> {
        use crate::engine_kind::EngineKind;
        [
            (EngineKind::Sglang, self.sglang.is_some()),
            (EngineKind::MistralRs, self.mistralrs.is_some()),
            (EngineKind::Mlx, self.mlx.is_some()),
            (EngineKind::Vllm, self.vllm.is_some()),
        ]
        .into_iter()
        .filter_map(|(kind, tuned)| tuned.then_some(kind))
        .collect()
    }
}

/// Projector attach policy. Accepts the bool spellings the suppress knob
/// How the donor-side `blazar agent` decides on gateway invites.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AgentPolicy {
    /// Queue every invite until the owner says yes (default).
    AskOwner,
    /// Auto-approve invites carrying this box's own `fleet_token`.
    Token,
}

/// shipped with (`true`/`false`) plus `"attach"` / `"skip"` / `"lazy"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MmprojPolicy {
    Attach,
    Skip,
    Lazy,
}

impl From<bool> for MmprojPolicy {
    fn from(b: bool) -> Self {
        if b { Self::Attach } else { Self::Skip }
    }
}

impl MmprojPolicy {
    /// Resolve the effective policy from the model override + global
    /// default (`None` everywhere = `Lazy`).
    #[must_use]
    pub fn effective(override_: Option<Self>, global: Option<Self>) -> Self {
        override_.or(global).unwrap_or(Self::Lazy)
    }
}

/// sglang `launch_server` tuning knobs. All-`Option` on purpose: `None`
/// never emits a flag (upstream default applies); values are passed
/// through verbatim (validated as flag-gated at profile-compile, so a
/// value this Blazar build does not know still reaches a newer sglang
/// that supports it).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SglangTuning {
    /// `--attention-backend` (triton, fa3, fa4, flashinfer, `trtllm_mha`...).
    pub attention_backend: Option<String>,
    /// `--sampling-backend` (pytorch, flashinfer, ascend).
    pub sampling_backend: Option<String>,
    /// `--tool-call-parser` - a name the installed build admits (`qwen`,
    /// `qwen3_coder`, `mistral`, `llama3`...; sglang 1.0 replaced `qwen25`
    /// with `qwen`). Replaces the detector Blazar derives from the
    /// model's architecture.
    pub tool_call_parser: Option<String>,
    /// `--reasoning-parser` (deepseek-r1, qwen3...).
    pub reasoning_parser: Option<String>,
    /// `--tokenizer-path`: separate tokenizer dir/file.
    pub tokenizer_path: Option<String>,
    /// `--dtype` (auto, half, bfloat16, float...).
    pub dtype: Option<String>,
    /// `--quantization` (awq, gptq, fp8, marlin...) - overrides the
    /// checkpoint's own quantization config.
    pub quantization: Option<String>,
    /// `--kv-cache-dtype` (auto, bf16, `fp8_e5m2`, `fp8_e4m3`...). Explicit
    /// pin wins over the profile compiler's VRAM ladder.
    pub kv_cache_dtype: Option<String>,
    /// `--mem-fraction-static` (0.05..=0.95). Explicit pin wins over the
    /// ladder's derived fraction, but passes reserve governance: it is
    /// clamped to a ceiling that keeps activations, CUDA-graph capture,
    /// and (on spec lanes) the verify/prewarm chain inside the
    /// `(1-frac)` dynamic remainder - the engine bounds only
    /// weights+draft+KV by the fraction.
    pub mem_fraction_static: Option<f32>,
    /// `--cpu-offload-gb`: weights GBs pinned to host RAM (low-VRAM
    /// ladder engages this automatically; an explicit pin wins). The
    /// engine flag is integer-GB - fractional pins round UP at emission
    /// with a teaching warning.
    pub cpu_offload_gb: Option<f32>,
    /// `--enable-paged-experts`: keep only K routed experts per `MoE`
    /// layer resident on the GPU, paging the rest from pinned host
    /// memory on demand (sglang 0.5.23; single GPU; `MoE` checkpoints
    /// whose quant the paged `MoE` runners read - GPTQ/AWQ/FP8/MXFP4/
    /// INT8 families and unquantized). `None` = ladder-auto: engages
    /// only in the low-VRAM tier, only when the checkpoint declares
    /// routed experts the ladder can size, and never beside a host
    /// offload or a spec lane. `true` engages whenever the expert
    /// geometry is readable (a quant outside the supported set warns,
    /// it does not refuse). `false` never pages - the exact
    /// pre-feature behavior.
    pub paged_experts: Option<bool>,
    /// `--paged-experts-num-resident <K>`: manual resident-expert
    /// count. Requires `paged_experts = true`; the compile-time gate
    /// refuses a K below the router top-k or above the expert count
    /// (both are engine startup errors).
    pub paged_experts_num_resident: Option<u64>,
    /// `--page-size` (tokens per KV page).
    pub page_size: Option<u64>,
    /// `--schedule-policy` (lpm, fcfs, dfs-weight...).
    pub schedule_policy: Option<String>,
    /// `--schedule-conservativeness`.
    pub schedule_conservativeness: Option<f64>,
    /// `--chunked-prefill-size` (0.5.19 default 8192; the ladder lowers
    /// it on tight fits).
    pub chunked_prefill_size: Option<u64>,
    /// `--max-prefill-tokens`.
    pub max_prefill_tokens: Option<u64>,
    /// `--stream-interval` (tokens between stream chunks).
    pub stream_interval: Option<u32>,
    /// `--random-seed`.
    pub random_seed: Option<i64>,
    /// `--cuda-graph-max-bs` (0.5.19 default 256 - expensive on small
    /// cards; the ladder lowers it on tight fits).
    pub cuda_graph_max_bs: Option<u32>,
    /// `--enable-hierarchical-cache`: KV hierarchical caching to host
    /// RAM (`HiCache`). Off by default.
    pub hicache_enable: Option<bool>,
    /// `--hicache-ratio` (host:device KV size ratio, default 2.0).
    pub hicache_ratio: Option<f64>,
    /// `--hicache-size` (host KV cache size in GB).
    pub hicache_size: Option<f64>,
    /// `--hicache-storage-backend`: persistent L3 tier below host RAM
    /// (`file`, `mooncake`, `npu_memcache`, `hf3fs`, `nixl`, `aibrix`,
    /// `shm`, `seaweedfs`, `eic`, `mori`, `sim`, `simm`, `tensorcast`,
    /// `dynamic` - upstream 0.5.23 choices). Requires `hicache_enable`.
    pub hicache_storage_backend: Option<String>,
    /// `--hicache-write-policy` (`write_back`, `write_through`,
    /// `write_through_selective`; `write_back` needs a storage backend).
    pub hicache_write_policy: Option<String>,
    /// `--hicache-io-backend` (`direct`, `kernel`, `kernel_ascend`) -
    /// the CPU<->GPU transfer path for hierarchical cache pages.
    pub hicache_io_backend: Option<String>,
    /// `--hicache-host-memory-mode` (`cache`: host RAM is a persistent
    /// tier; `buffer_only`: staging between GPU and the storage backend
    /// - the latter requires `hicache_storage_backend`).
    pub hicache_host_memory_mode: Option<String>,
    /// `--hicache-storage-backend-extra-config`: JSON object string
    /// passed verbatim (backend paths, endpoints, tuning; `dynamic`
    /// backends carry their module/class here).
    pub hicache_storage_extra_config: Option<String>,
    /// Prefill/decode disaggregation (sglang >= 0.5.23 flag family):
    /// run the model as a prefill-only or decode-only worker so long
    /// prompts prefill on one process while another decodes - KV moves
    /// between them over the transfer backend. Blazar's gateway is the
    /// router: a PD-enabled model spawns the pair and dispatches in two
    /// phases (prefill computes and reports bootstrap coordinates, the
    /// gateway re-issues the request to decode with them wired in).
    /// `mode`: `prefill` or `decode` selects the role this entry
    /// compiles as (unset = ordinary single-process lane, untouched).
    pub disagg_mode: Option<String>,
    /// `--disaggregation-transfer-backend`: `mooncake`, `nixl`,
    /// `ascend`, `fake`, `mori` or `mooncake_tcp`. `fake` moves no KV
    /// (the decode worker re-prefills) - it proves the topology wiring
    /// only; the real backends need their packages in the lane venv.
    pub disagg_transfer_backend: Option<String>,
    /// `--disaggregation-bootstrap-port`: the prefill worker's
    /// bootstrap registry socket (default 8998) where decode workers
    /// look up KV locations.
    pub disagg_bootstrap_port: Option<u16>,
    /// `--disaggregation-decode-allocation-policy`: `early` admits a
    /// request to the decode worker before prefill completes,
    /// `prefill_complete` waits for it (lower decode idle, higher
    /// tail latency).
    pub disagg_decode_allocation_policy: Option<String>,
    /// `--disaggregation-decode-enable-radix-cache`: prefix caching on
    /// the decode worker. Upstream rejects it with the `fake` transfer
    /// backend (and with most speculative algorithms).
    pub disagg_decode_radix_cache: Option<bool>,
    /// `--disaggregation-decode-enable-offload-kvcache`: spill decode KV to
    /// host memory when the decode pool runs out. Decode-role workers only.
    pub disagg_decode_offload_kvcache: Option<bool>,
    /// `--disaggregation-decode-extra-slots`: decode-slot headroom over the
    /// admission estimate, for bursty arrivals between prefill completions.
    pub disagg_decode_extra_slots: Option<u32>,
    /// `--disaggregation-decode-polling-interval`: seconds between decode
    /// polling for transferred requests (upstream default 1).
    pub disagg_decode_polling_interval: Option<u32>,
    /// Blazar-side pair switch (no direct sglang flag): when true, the
    /// gateway brings up BOTH roles for this model - a prefill child
    /// (hosting the bootstrap server) and a decode child - and routes
    /// chat through the two-phase PD dispatch. Roles come from the
    /// pair keys, so `disagg_mode` must stay unset here.
    pub disagg_pair: Option<bool>,
    /// `--enable-pdmux` (sglang >= 0.5.23): collocate prefill AND decode
    /// in ONE process on `greenctx` SM partitions instead of the
    /// two-child pair. The partition plan rides the YAML named by
    /// [`Self::pdmux_config_path`] (upstream `PDMuxConfig`: an
    /// `sm_group_num` of three or more, optional `manual_divisions`
    /// rows of `[prefill_sm, decode_sm, decode_bs_threshold]`).
    /// Single-topology lane: mutually exclusive with the `disagg_*`
    /// family.
    pub pdmux_enable: Option<bool>,
    /// `--pdmux-config-path`: the `PDMux` YAML (required when
    /// [`Self::pdmux_enable`] is on; validated like other path knobs at
    /// emission time by the flag-presence gate).
    pub pdmux_config_path: Option<String>,
    /// `--enable-nvidia-megakernel`: fuse decode/verify kernels via the
    /// `sgl-nvidia-mega` plugin package (EXPERIMENTAL upstream; startup
    /// raises a reasons-list error on unsupported stacks - the lane
    /// degrades with a teaching warning on engines lacking the flag).
    /// Mutually exclusive with [`Self::monokernel_enable`].
    pub megakernel_enable: Option<bool>,
    /// `--enable-amd-monokernel`: persistent `ROCm` kernels via the
    /// `sgl-amd-mono` plugin package (EXPERIMENTAL upstream). Mutually
    /// exclusive with [`Self::megakernel_enable`].
    pub monokernel_enable: Option<bool>,
    /// `--is-embedding`: run this `CausalLM` as an embedding model
    /// (decoder pooling, normalized). sglang treats this as a dedicated
    /// posture - that child serves `/v1/embeddings` and refuses
    /// generation - so it belongs on an embedding-specific model entry,
    /// not the main chat lane.
    pub is_embedding: Option<bool>,
    /// `--enable-metrics` (Prometheus /metrics).
    pub metrics: Option<bool>,
    /// `--skip-server-warmup` (faster cold start; first request pays it).
    pub skip_warmup: Option<bool>,
    /// `--enable-torch-compile`.
    pub torch_compile: Option<bool>,
    /// `--tokenizer-mode` (auto, slow).
    pub tokenizer_mode: Option<String>,
    /// `--tokenizer-backend` (huggingface, fastokens).
    pub tokenizer_backend: Option<String>,
    /// `--tokenizer-worker-num`: dedicated tokenizer processes.
    pub tokenizer_worker_num: Option<u32>,
    /// `--detokenizer-worker-num`: dedicated detokenizer processes.
    pub detokenizer_worker_num: Option<u32>,
    /// `--enable-dynamic-batch-tokenizer`: batch encodes concurrent
    /// prompts instead of one-by-one.
    pub dynamic_batch_tokenizer: Option<bool>,
    /// `--dynamic-batch-tokenizer-batch-size`.
    pub dynamic_batch_tokenizer_batch_size: Option<u32>,
    /// `--dynamic-batch-tokenizer-batch-timeout` (seconds).
    pub dynamic_batch_tokenizer_batch_timeout: Option<f64>,
    /// `--grammar-backend` (xgrammar, outlines, llguidance, none) for
    /// structured/JSON output.
    pub grammar_backend: Option<String>,
    /// `--radix-eviction-policy` (lru, lfu, slru, priority) for the
    /// prefix (radix) cache.
    pub radix_eviction_policy: Option<String>,
    /// `--enable-session-radix-cache`: per-session radix cache
    /// isolation (session-aware prefix reuse).
    pub session_radix_cache: Option<bool>,
    /// `--enable-mixed-chunk`: let prefill chunks mix with decode
    /// batches (lower latency under mixed load).
    pub mixed_chunk: Option<bool>,
    /// `--sleep-on-idle`: reduce CPU usage when idle.
    pub sleep_on_idle: Option<bool>,
    /// `--enable-memory-saver`: release weights VRAM while idle
    /// (co-residency hygiene; reload cost on wake).
    pub memory_saver: Option<bool>,
    /// `--watchdog-timeout` (seconds).
    pub watchdog_timeout: Option<f64>,
    /// `--enable-cache-report`: report prefix-cache hits in
    /// `usage.prompt_tokens_details`. Blazar-managed sglang children
    /// default this ON (the report powers `ps` HIT, warm/cold TTFT
    /// splits and per-model metrics); `false` opts out.
    pub cache_report: Option<bool>,
    /// `--batch-notify-size`: asyncio notification batching under high
    /// concurrency (upstream default 16).
    pub batch_notify_size: Option<u32>,
    /// `--scheduler-recv-interval`: scheduler request-poll interval;
    /// > 1 reduces CPU overhead at a latency cost.
    pub scheduler_recv_interval: Option<u32>,
    /// `--cuda-graph-bs`: explicit capture list of decode batch sizes
    /// (e.g. `[1, 2, 4]`). Overrides the ladder's derived
    /// cuda-graph-max-bs on tight fits.
    pub cuda_graph_bs: Option<Vec<u32>>,
    /// `--cuda-graph-backend-decode`: decode-phase graph capture backend -
    /// `breakable`, `full` or `disabled` (the retired `tc_piecewise` is
    /// rejected by current lanes). Unset = engine default.
    pub cuda_graph_backend_decode: Option<String>,
    /// `--cuda-graph-backend-prefill`: prefill-graph capture strategy -
    /// `full`, `breakable` (upstream default), or
    /// `disabled`. On some hybrid-GPU laptops the 42-shape breakable
    /// prefill capture deadlocks at 0% (live-proven with an AWQ model);
    /// `disabled` skips it while decode graphs stay captured.
    pub cuda_graph_backend_prefill: Option<String>,
    /// `--max-total-tokens`: hard cap on KV tokens (ctx * capacity).
    pub max_total_tokens: Option<u64>,
    /// `--tp-size`: tensor parallelism. Emits only when > 1.
    pub tp_size: Option<u32>,
    /// `--dp-size`: data parallelism. Emits only when > 1.
    pub dp_size: Option<u32>,
    /// `--pp-size`: pipeline parallelism. Emits only when > 1.
    pub pp_size: Option<u32>,
    /// `--ep-size`: expert parallelism (`MoE` models). Emits only when > 1.
    pub ep_size: Option<u32>,
    /// `--attn-dp-size`: data-parallel attention groups inside the TP
    /// group - each group runs its own scheduler over the attention
    /// slices while the FFN stays tensor-parallel; total schedulers
    /// become `dp_size` * `attn_dp_size`. Meaningful for `DeepSeek`-class
    /// long-context serving. Upstream deprecated the old
    /// `--dp-size N --enable-dp-attention` spelling in favor of this
    /// flag; Blazar types only the new one. Emits only when > 1.
    pub attn_dp_size: Option<u32>,
    /// `--cp-size`: context parallelism - splits long prompts (128K+)
    /// across ranks so prefill no longer serializes over sequence
    /// length. Emits only when > 1.
    pub cp_size: Option<u32>,
    /// `--attn-cp-size`: attention-side context parallelism for
    /// `MLA`-class models; upstream derives `attn_dcp_size` as
    /// `max(attn_cp_size, dcp_size)`. Emits only when > 1.
    pub attn_cp_size: Option<u32>,
    /// `--dcp-size`: decode context parallelism - decode-side context
    /// splitting for very long generations under PD deployments.
    /// Emits only when > 1.
    pub dcp_size: Option<u32>,
    /// `--cp-strategy`: sharding layout for prefill context parallelism -
    /// `zigzag` (each rank one early + one late sequence block) or
    /// `interleave` (token indices modulo the CP size). Needs `cp_size`
    /// (or `enable_prefill_cp`) to mean anything.
    pub cp_strategy: Option<String>,
    /// `--enable-prefill-cp`: run context parallelism through the prefill
    /// phase too (layout picked by `cp_strategy`). Emits only when true.
    pub enable_prefill_cp: Option<bool>,
    /// `--dcp-comm-backend`: collective for the DCP attention reduction -
    /// `ag_rs` (`AllGather` plus `ReduceScatter`), `a2a` (one All-to-All of
    /// output+LSE then a local LSE combine) or `fi_a2a` (`FlashInfer` MNNVL
    /// All-to-All; Blackwell + single MNNVL domain only). Unset lets the
    /// runtime resolve per platform. Needs `dcp_size`.
    pub dcp_comm_backend: Option<String>,
    /// `--max-lora-rank`: rank ceiling for served `LoRA` adapters.
    pub max_lora_rank: Option<u32>,
    /// `--lora-backend` (pytorch, flashinfer).
    pub lora_backend: Option<String>,
    /// `--speculative-algorithm` ("ngram" -> NGRAM): prompt-based
    /// draft-free self-speculation - the drafter is the context itself
    /// (n-gram lookup), so there are no draft weights to pull and no
    /// admission charge beyond verify-KV. DFLASH is deliberately not
    /// offered: sglang 0.5.21 hard-requires --speculative-draft-model-path
    /// for it (2026-10-09 live receipt: `ValueError` at spawn), which puts
    /// it in the draft-pair lane, not the knob lane.
    /// Verified output stays distribution-identical to dense decode
    /// (rejection sampling); bench before adopting at scale -
    /// verification overhead can regress non-repetitive workloads and
    /// C >= 2 aggregate throughput. 2026-10-09 live receipts
    /// (qwen3-1.7b, RTX 4070): ngram lost to dense at every concurrency
    /// (-16% C1, -44% C8, +12s cold), so the default stays off - this
    /// knob is opt-in. Sampling is unconstrained: the 2026-10-09
    /// greedy-only caveat (non-greedy verify sampling drove a
    /// flashinfer JIT whose floating CUDA compiler trio mismatched
    /// the torch wheels - "Ninja build failed") was root-caused and
    /// fixed by pinning the venv's compiler trio to torch's line at
    /// install; 2026-10-17 live receipts (qwen3-1.7b, NGRAM engaged,
    /// fixed toolchain): temperature 0.7-1.0 requests complete on
    /// both sampling backends (`pytorch` default and a
    /// `sampling_backend = "flashinfer"` pin), coherent output, zero
    /// JIT failures. The `attention_backend = "triton"` pairing note
    /// retires with it - flashinfer backends work when pinned; the
    /// global portability default still emits triton for toolchain-
    /// less boxes. The EAGLE family rides the
    /// draft-pair lane (`spec = "eagle3"` + a pulled safetensors
    /// draft), not this knob. `"dflash"` (0.5.21+) additionally
    /// requires `spec_draft_path` - a safetensors draft dir the
    /// engine loads via `--speculative-draft-model-path`.
    pub spec_algorithm: Option<String>,
    /// `--speculative-draft-model-path`: a safetensors draft dir for
    /// draft-model algorithms on the knob lane (`spec_algorithm =
    /// "dflash"`). The engine hard-requires it for DFLASH (2026-10-09
    /// live receipt: `ValueError` at spawn without it) - DFLASH rides
    /// the EAGLE-family draft machinery, so an EAGLE3-class head dir
    /// is the artifact. GGUF drafts are llama.cpp-lane-only: sglang's
    /// loader treats unknown paths as HF repo ids and dies in
    /// `download_weights_from_hf` (2026-09-30 receipt).
    pub spec_draft_path: Option<String>,
    /// `--speculative-num-steps`: draft tokens proposed per verify
    /// round.
    pub spec_num_steps: Option<u32>,
    /// `--speculative-num-draft-tokens`: token slots verified per
    /// round; upstream relates it to `num_steps` per algorithm and
    /// enforces its own grammar at spawn.
    pub spec_num_draft_tokens: Option<u32>,
    /// `--speculative-eagle-topk`: EAGLE-family draft-tree fanout -
    /// how many candidate heads the draft step expands per level.
    /// Depth knob for the EAGLE3 draft-pair lane (and any future
    /// draft-model algorithm); meaningless without speculation
    /// engaged, which the profile compiler guarantees by emitting it
    /// only alongside `--speculative-algorithm`.
    pub speculative_eagle_topk: Option<u32>,
    /// `--speculative-accept-threshold-single` (0.0..=1.0): accept a
    /// draft token when its target probability clears the bar.
    /// Lower = more aggressive acceptance (faster, drifts further
    /// from the dense distribution in expectation; rejection
    /// sampling keeps it lossless only at the upstream defaults).
    pub speculative_accept_threshold_single: Option<f64>,
    /// `--speculative-accept-threshold-acc` (0.0..=1.0): raises a
    /// draft token's accept probability from p to min(1, p / t) -
    /// the cumulative counterpart of the single-token threshold.
    pub speculative_accept_threshold_acc: Option<f64>,
    /// `--speculative-dflash-block-size`: DFLASH block size in tokens.
    /// Emitted only when the DFLASH algorithm engages via
    /// `spec_algorithm = "dflash"` + `spec_draft_path`.
    pub speculative_dflash_block_size: Option<u64>,
    /// `--mm-attention-backend`: multimodal attention backend. No
    /// blazar-side choice list - the upstream enum is long,
    /// hardware-specific, and still growing; the engine's own
    /// argparse rejects typos at spawn (fail fast, no silent pass).
    pub mm_attention_backend: Option<String>,
    /// `--retraction-policy` (`length` / `priority`): which requests
    /// give back decode slots when the KV cache runs full under
    /// saturation. `priority` honors per-request scheduling
    /// priority; `length` retracts the longest sequences first
    /// (upstream default).
    pub retraction_policy: Option<String>,
    /// `--enable-two-batch-overlap`: overlap the compute of
    /// consecutive micro-batches (TBO) to hide communication under
    /// tensor/pipeline parallelism. Payoff grows with tp/pp > 1;
    /// on a single 8 GB card it mostly adds capture-time memory.
    pub enable_two_batch_overlap: Option<bool>,
    /// `--enable-tf32-matmul`: allow TF32 (19-bit mantissa math) for
    /// float32 matmuls on Ampere+ - faster fp32 paths, bitwise
    /// different from strict fp32. Off keeps strict fp32.
    pub enable_tf32_matmul: Option<bool>,
    /// `--enable-priority-scheduling`: schedule by request priority
    /// instead of arrival order. Required companion of
    /// `retraction_policy = "priority"` - sglang 0.5.21 refuses the
    /// pair at spawn otherwise (2026-10-10 live receipt: engine dies
    /// during load with "retraction-policy priority requires
    /// enable-priority-scheduling"); `validate` enforces it here so
    /// the config fails fast before any spawn.
    pub enable_priority_scheduling: Option<bool>,
    /// Cross-engine KV sharing opt-in for this lane (requires
    /// `[kv.lmcache] enabled`)
    #[serde(default)]
    pub lmcache: SglangLmcache,
}

/// vllm `serve` tuning knobs. All-`Option` on purpose: `None` never
/// emits a flag (upstream default applies); values are passed through
/// verbatim (flag-gated at profile-compile, so a value this Blazar
/// build does not know still reaches a newer vllm that supports it).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VllmTuning {
    /// `--gpu-memory-utilization` (0.05..=0.95): fraction of GPU memory
    /// vllm may claim for weights + KV + activations. The profile
    /// compiler ALWAYS emits this flag - vllm's own default (0.9)
    /// silently claims nearly the whole card and starves co-tenant
    /// processes on shared GPUs; an explicit pin wins over the
    /// compiler's 0.85 default.
    pub gpu_memory_utilization: Option<f32>,
    /// Persistent KV offloading (opt-in). See [`VllmKvOffload`].
    #[serde(default)]
    pub kv_offload: VllmKvOffload,
    /// `--tool-call-parser` + `--enable-auto-tool-choice`: the parser
    /// name rides the spawn verbatim (flag-gated at profile-compile).
    /// When unset, the profile compiler auto-detects from the model
    /// family (Qwen -> `hermes`, Llama-3 -> `llama3_json`, ...) and
    /// emits the pair; families without a stable parser spawn without
    /// it and `tools` requests keep the engine's explicit 400 instead
    /// of a wrong parser corrupting calls. An explicit pin always wins.
    pub tool_call_parser: Option<String>,
    /// `--spec-method`: speculative decoding family for the vllm lane.
    /// The draft-free speculators (`suffix`, `ngram`) need no second
    /// model - they propose continuations from the request stream
    /// itself (`SuffixDecoding`: longest-suffix match plus a
    /// device-resident cross-request corpus), so a plain model spawn
    /// can turn them on. Draft-model families (`eagle`, `draft_model`)
    /// are refused at validation: they need `--spec-model`, which
    /// stays in `extra_args` for users who hand-assemble that plan.
    /// When unset, the profile compiler emits no speculative flags.
    pub spec_method: Option<String>,
    /// `--spec-tokens`: how many tokens the speculator proposes ahead
    /// per step. Must stay strictly below the compiled
    /// `--max-model-len` (vllm refuses `spec_tokens + 1 > max_len`);
    /// when unset, the compiler pairs the method with a small default
    /// (4) instead of vllm's own `min(8, tree_depth)` deep default,
    /// which costs throughput at high concurrency.
    pub spec_num_tokens: Option<u64>,
}

/// `[vllm.kv_offload]`: persistent KV reuse for the vllm lane.
///
/// vLLM's built-in `OffloadingConnector` tiers completed KV blocks into a
/// pinned CPU buffer plus a content-addressed filesystem store, so a
/// restarted child reloads matching prompt prefixes instead of
/// recomputing them (observed as `cached_tokens` in usage, which feeds
/// the gateway's warm/cold TTFT split). The store keys blocks by a
/// digest of the run configuration - a different model or layout writes
/// a different tree and reads nothing back, so a mismatch fails cold,
/// never with wrong reuse.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VllmKvOffload {
    /// Master switch. `false` (the default) emits no KV offload flags;
    /// the child keeps only its in-GPU prefix cache.
    #[serde(default)]
    pub enabled: bool,
    /// Host memory reserved for the CPU tier, in GiB, total across
    /// workers (not per-worker).
    #[serde(default = "default_vllm_kv_cpu_gib")]
    pub cpu_bytes_gib: u32,
    /// Filesystem-tier root directory. Defaults to
    /// `<data_dir>/kv/vllm` so the store survives engine reinstalls
    /// (the per-engine cache directory does not).
    pub root_dir: Option<std::path::PathBuf>,
    /// Which connector the offload talks to: vLLM's built-in
    /// `OffloadingConnector` (`offload`, the default) or the shared
    /// `LMCache` daemon (`lmcache`). The `lmcache` choice is currently
    /// refused at validation - upstream ships no cross-layout
    /// converter for the vllm lane yet (see `VllmKvOffload::validate`).
    #[serde(default)]
    pub connector: KvConnectorChoice,
}

/// Which backend a vLLM lane's KV offload talks to: the engine's
/// built-in connector (digest-keyed filesystem store, `offload`) or
/// the shared `LMCache` daemon (`lmcache`). The choice is per-spawn
/// exclusive - the compiler emits exactly one connector's flags.
/// `lmcache` is refused for now: `LMCache` cannot serve the vllm lane
/// correctly (no cross-layout converter; stores are
/// eviction-triggered), so validation teaches the default instead.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvConnectorChoice {
    /// vLLM's built-in `OffloadingConnector` (the default).
    #[default]
    Offload,
    /// `LMCache`'s multi-process connector against the shared daemon
    /// (currently refused - see `VllmKvOffload::validate`).
    Lmcache,
}

/// `[kv]`: cross-engine KV-sharing domain configuration.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KvSection {
    /// The shared `LMCache` daemon every `LMCache`-enabled lane dials.
    #[serde(default)]
    pub lmcache: LmcacheDaemon,
    /// Layout-translation policy: which built-in KV layout converters
    /// may be admitted when two lanes lay the same model's cache out
    /// differently. Off by default - `Exact`-match sharing only.
    #[serde(default)]
    pub translation: TranslationSection,
}

/// `[kv.translation]`: KV layout-converter admission. The converters
/// are typed built-ins (never plugins): each carries a proven
/// eligibility predicate, and the verdict layer composes at most two
/// of them. `allow = []` (the default) admits EVERY built-in when
/// `enabled = true` - the list exists to narrow, not to enumerate.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TranslationSection {
    /// Master switch: `false` (the default) keeps the converter
    /// registry empty, so cross-layout pairs report `Incompatible`
    /// with a pointer here instead of a silent maybe.
    #[serde(default)]
    pub enabled: bool,
    /// Built-in converter ids to admit (`defuse`, `repage`). Empty
    /// (the default) admits all; unknown ids fail validation with the
    /// known set spelled out.
    #[serde(default)]
    pub allow: Vec<String>,
}

impl TranslationSection {
    /// Validate against the built-in converter contract: every id in
    /// `allow` must name a built-in converter.
    pub fn validate(&self) -> Result<(), String> {
        for id in &self.allow {
            if !crate::kv::KV_TRANSLATION_CONVERTERS.contains(&id.as_str()) {
                return Err(format!(
                    "kv.translation.allow: unknown converter {id:?} - known built-ins: {}",
                    crate::kv::KV_TRANSLATION_CONVERTERS.join(", ")
                ));
            }
        }
        Ok(())
    }
}

/// The standalone `lmcache server` owning the shared KV store: one
/// daemon, many engines - a prefix computed by one engine restores
/// into another whenever the model identity matches. Supervised as a
/// lazy child by the runtime when any lane opts in.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LmcacheDaemon {
    /// Master switch: `false` (the default) keeps the whole shared
    /// domain off; lane-level `LMCache` opt-ins then fail validation.
    #[serde(default)]
    pub enabled: bool,
    /// Daemon listen host - also the host lanes dial.
    #[serde(default = "default_lmcache_host")]
    pub host: String,
    /// Daemon listen port - also the port lanes dial.
    #[serde(default = "default_lmcache_port")]
    pub port: u16,
    /// Health/API frontend port (`--http-host` is pinned to loopback:
    /// only the supervisor healthcheck dials it; engines ride the MP
    /// port above). Distinct knob from `port` because the HTTP
    /// frontend is a different listener with a different lifecycle.
    #[serde(default = "default_lmcache_http_port")]
    pub http_port: u16,
    /// Daemon L1 (CPU) pool size in GiB.
    #[serde(default = "default_lmcache_l1_gb")]
    pub l1_size_gb: u32,
    /// Daemon eviction policy name.
    #[serde(default = "default_lmcache_eviction")]
    pub eviction_policy: String,
}

fn default_lmcache_host() -> String {
    "127.0.0.1".into()
}

fn default_lmcache_port() -> u16 {
    5556
}

fn default_lmcache_http_port() -> u16 {
    8765
}

fn default_lmcache_l1_gb() -> u32 {
    4
}

fn default_lmcache_eviction() -> String {
    "LRU".into()
}

impl Default for LmcacheDaemon {
    fn default() -> Self {
        Self {
            enabled: false,
            host: default_lmcache_host(),
            port: default_lmcache_port(),
            http_port: default_lmcache_http_port(),
            l1_size_gb: default_lmcache_l1_gb(),
            eviction_policy: default_lmcache_eviction(),
        }
    }
}

impl LmcacheDaemon {
    /// Eviction policies the daemon CLI accepts (`--eviction-policy`
    /// choices, lmcache 0.5.7): a typo would kill the daemon at boot
    /// with an argparse error, so it dies here with the fix instead.
    pub const EVICTION_POLICIES: [&str; 4] = ["LRU", "ARC", "IsolatedLRU", "noop"];

    /// Local sanity checks; cross-section gating (lane opt-ins require
    /// `enabled`) lives in [`Config::validate`] where both sections are
    /// visible.
    pub fn validate(&self, where_: &str) -> Result<(), CoreError> {
        if self.host.trim().is_empty() {
            return Err(CoreError::Config(format!(
                "{where_}.host must not be empty - it is both the daemon bind \
                 and the host every LMCache lane dials"
            )));
        }
        if self.port == 0 {
            return Err(CoreError::Config(format!(
                "{where_}.port must be a real port (1..=65535), not 0 - the \
                 daemon cannot report an OS-assigned port back to blazar"
            )));
        }
        if self.http_port == 0 {
            return Err(CoreError::Config(format!(
                "{where_}.http_port must be a real port (1..=65535), not 0 - \
                 the healthcheck frontend cannot report an OS-assigned port \
                 back to blazar"
            )));
        }
        if !(1..=64).contains(&self.l1_size_gb) {
            return Err(CoreError::Config(format!(
                "{where_}.l1_size_gb must be 1..=64 (GiB), got {}",
                self.l1_size_gb
            )));
        }
        if !Self::EVICTION_POLICIES.contains(&self.eviction_policy.as_str()) {
            return Err(CoreError::Config(format!(
                "{where_}.eviction_policy must be one of {} (daemon \
                 --eviction-policy choices), got {:?}",
                Self::EVICTION_POLICIES.join(", "),
                self.eviction_policy
            )));
        }
        Ok(())
    }
}

/// `[sglang.lmcache]`: per-lane opt-in to the shared cross-engine KV
/// domain. Emits `--enable-lmcache --lmcache-config-file <yaml>` with a
/// generated config pointing at the `[kv.lmcache]` daemon.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SglangLmcache {
    /// Master switch for this lane's `LMCache` integration.
    #[serde(default)]
    pub enabled: bool,
}

fn default_vllm_kv_cpu_gib() -> u32 {
    2
}

impl Default for VllmKvOffload {
    fn default() -> Self {
        Self {
            enabled: false,
            cpu_bytes_gib: default_vllm_kv_cpu_gib(),
            root_dir: None,
            connector: KvConnectorChoice::default(),
        }
    }
}

impl VllmKvOffload {
    fn validate(&self, where_: &str) -> Result<(), CoreError> {
        // The vllm lane cannot ride the shared daemon yet. LMCache
        // (verified on 0.5.8rc1 + vllm 0.34.0) ships no cross-layout
        // converter: vllm would reuse sglang-layout blocks as garbage
        // (56 token-major layer tensors vs 28 fused page-64 groups),
        // and vllm-side stores only fire under eviction pressure. The
        // choice is refused on every leg (global + model_overrides)
        // until upstream closes the gap; the built-in
        // `OffloadingConnector` stays the lane's persistent tier.
        if self.enabled && self.connector == KvConnectorChoice::Lmcache {
            return Err(CoreError::Config(format!(
                "{where_}.connector = \"lmcache\" is not available on the vllm lane yet - \
                 the backing daemon ships no cross-layout converter (reused blocks read as \
                 garbage) and vllm-side stores are eviction-triggered; keep the default \
                 \"offload\" connector (built-in persistent tier)"
            )));
        }
        if !(1..=64).contains(&self.cpu_bytes_gib) {
            return Err(CoreError::Config(format!(
                "{where_}.cpu_bytes_gib must be 1..=64 (GiB), got {}",
                self.cpu_bytes_gib
            )));
        }
        Ok(())
    }
}

impl VllmTuning {
    /// Per-model resolution: override replaces global (not merges),
    /// mirroring `override_tensor` semantics.
    #[must_use]
    pub fn effective(override_: Option<&VllmTuning>, global: &VllmTuning) -> VllmTuning {
        override_.cloned().unwrap_or_else(|| global.clone())
    }

    fn validate(&self, where_: &str) -> Result<(), CoreError> {
        const DRAFT_FREE: [&str; 2] = ["suffix", "ngram"];
        if let Some(frac) = self.gpu_memory_utilization
            && !(0.05..=0.95).contains(&frac)
        {
            return Err(CoreError::Config(format!(
                "{where_}.gpu_memory_utilization must be 0.05..=0.95, got {frac}"
            )));
        }
        self.kv_offload.validate(&format!("{where_}.kv_offload"))?;
        // Speculative decoding (vllm 0.34) gates: only the draft-free
        // speculators are first-class knobs - a draft-method pin here
        // would strand `--spec-model` in the same struct's blind spot
        // and the child dies at argv parse. A token count without a
        // method is a knob the engine would never see, and zero
        // proposals per step is not speculation at all.
        if let Some(method) = &self.spec_method
            && !DRAFT_FREE.contains(&method.as_str())
        {
            return Err(CoreError::Config(format!(
                "{where_}.spec_method must be one of {} (draft-free speculators); \
                 draft-model families need --spec-model via extra_args",
                DRAFT_FREE.join(", ")
            )));
        }
        if self.spec_num_tokens.is_some() && self.spec_method.is_none() {
            return Err(CoreError::Config(format!(
                "{where_}.spec_num_tokens needs {where_}.spec_method - a \
                 token count without a speculator is a knob the engine \
                 would silently ignore"
            )));
        }
        if let Some(k) = self.spec_num_tokens
            && k == 0
        {
            return Err(CoreError::Config(format!(
                "{where_}.spec_num_tokens must be >= 1, got {k}"
            )));
        }
        Ok(())
    }
}

impl SglangTuning {
    /// Per-model resolution: override replaces global (not merges),
    /// mirroring `override_tensor` semantics.
    #[must_use]
    pub fn effective(override_: Option<&SglangTuning>, global: &SglangTuning) -> SglangTuning {
        override_.cloned().unwrap_or_else(|| global.clone())
    }

    /// True when ANY parallel size (tp/dp/pp/ep) is pinned above 1 -
    /// the user is orchestrating sharding themselves, so the
    /// supervisor's auto tensor-parallel plan must stand down.
    #[must_use]
    pub fn parallel_pinned(&self) -> bool {
        [self.tp_size, self.dp_size, self.pp_size, self.ep_size]
            .iter()
            .any(|v| v.is_some_and(|n| n > 1))
    }

    fn validate(&self, where_: &str) -> Result<(), CoreError> {
        self.validate_scalar_ranges(where_)?;
        self.validate_choice_fields(where_)?;
        self.validate_count_floors(where_)?;
        // Engine-level exclusivity (sglang 0.5.23 memory args):
        // --enable-lmcache and --enable-hierarchical-cache are mutually
        // exclusive flags - the child dies at argv parse. Both live in
        // this struct so the gate covers the global section and every
        // model_overrides leg through the same `validate`.
        if self.lmcache.enabled && self.hicache_enable == Some(true) {
            return Err(CoreError::Config(format!(
                "{where_}.lmcache.enabled and {where_}.hicache_enable are \
                 mutually exclusive - sglang accepts --enable-lmcache XOR \
                 --enable-hierarchical-cache, never both"
            )));
        }
        // Paged experts (sglang 0.5.23) exclusivity, refused at parse so
        // no spawn reaches the ladder with two host-memory plans: the
        // expert host store and a weights host offload both draw on the
        // same RAM; a sharded spawn cannot page (upstream single-GPU
        // constraint); a resident pin without the enable flag is a knob
        // the engine would silently ignore.
        // A zero offload is the plan switched off, not a second host
        // plan competing for the same RAM, so it stays allowed here.
        if self.paged_experts == Some(true) && self.cpu_offload_gb.is_some_and(|gb| gb > 0.0) {
            return Err(CoreError::Config(format!(
                "{where_}.paged_experts and {where_}.cpu_offload_gb are \
                 mutually exclusive - sglang pages routed experts from a pinned \
                 host store and never combines that with a weights host offload; \
                 pick one host-memory plan"
            )));
        }
        if self.paged_experts == Some(true) && self.parallel_pinned() {
            return Err(CoreError::Config(format!(
                "{where_}.paged_experts is single-GPU in sglang 0.5.23 (TP/DP/PP/EP \
                 are refused with paging engaged) - unset the parallel size pins or \
                 the paged knob"
            )));
        }
        if self.paged_experts_num_resident.is_some() && self.paged_experts != Some(true) {
            return Err(CoreError::Config(format!(
                "{where_}.paged_experts_num_resident needs \
                 {where_}.paged_experts = true - a resident count without the \
                 enable flag is a knob the engine would silently ignore"
            )));
        }
        Ok(())
    }

    /// Numeric envelopes for knobs the engine would only reject
    /// (or silently misbehave with) at spawn time.
    fn validate_scalar_ranges(&self, where_: &str) -> Result<(), CoreError> {
        if let Some(frac) = self.mem_fraction_static
            && !(0.05..=0.95).contains(&frac)
        {
            return Err(CoreError::Config(format!(
                "{where_}.mem_fraction_static must be 0.05..=0.95, got {frac}"
            )));
        }
        if let Some(gb) = self.cpu_offload_gb
            && gb < 0.0
        {
            return Err(CoreError::Config(format!(
                "{where_}.cpu_offload_gb must be >= 0, got {gb}"
            )));
        }
        if let Some(r) = self.hicache_ratio
            && r <= 0.0
        {
            return Err(CoreError::Config(format!(
                "{where_}.hicache_ratio must be > 0, got {r}"
            )));
        }
        // L3 knobs follow the optional-string family convention:
        // `""` counts as unset (same as quantization/lora_backend), so
        // hint blocks and user configs can carry empty placeholders.
        self.validate_hicache_l3_family(where_)?;
        if let Some(t) = self.watchdog_timeout
            && t <= 0.0
        {
            return Err(CoreError::Config(format!(
                "{where_}.watchdog_timeout must be > 0, got {t}"
            )));
        }
        // Prefill/decode disaggregation family. Empty strings count as
        // unset (knob-hint placeholders), same convention as the
        // hicache tier above.
        self.validate_disagg_family(where_)?;
        if let Some(t) = self.dynamic_batch_tokenizer_batch_timeout
            && t <= 0.0
        {
            return Err(CoreError::Config(format!(
                "{where_}.dynamic_batch_tokenizer_batch_timeout must be > 0, got {t}"
            )));
        }
        if let Some(t) = self.max_total_tokens
            && t == 0
        {
            return Err(CoreError::Config(format!(
                "{where_}.max_total_tokens must be >= 1, got 0"
            )));
        }
        if let Some(t) = self.speculative_accept_threshold_single
            && !(0.0..=1.0).contains(&t)
        {
            return Err(CoreError::Config(format!(
                "{where_}.speculative_accept_threshold_single must be 0.0..=1.0, got {t}"
            )));
        }
        if let Some(t) = self.speculative_accept_threshold_acc
            && !(0.0..=1.0).contains(&t)
        {
            return Err(CoreError::Config(format!(
                "{where_}.speculative_accept_threshold_acc must be 0.0..=1.0, got {t}"
            )));
        }
        Ok(())
    }

    /// Hierarchical-cache L3 (storage tier) vocabulary and dependency
    /// checks, split out of [`Self::validate_scalar_ranges`] to keep
    /// that fn under the size lint. Empty strings count as unset.
    fn validate_hicache_l3_family(&self, where_: &str) -> Result<(), CoreError> {
        const HICACHE_STORAGE_BACKENDS: &[&str] = &[
            "file",
            "sim",
            "mooncake",
            "npu_memcache",
            "hf3fs",
            "nixl",
            "aibrix",
            "dynamic",
            "eic",
            "simm",
            "mori",
            "shm",
            "tensorcast",
            "seaweedfs",
        ];
        let storage = self
            .hicache_storage_backend
            .as_deref()
            .filter(|s| !s.is_empty());
        let write_policy = self
            .hicache_write_policy
            .as_deref()
            .filter(|s| !s.is_empty());
        let io_backend = self.hicache_io_backend.as_deref().filter(|s| !s.is_empty());
        let host_mode = self
            .hicache_host_memory_mode
            .as_deref()
            .filter(|s| !s.is_empty());
        let extra_config = self
            .hicache_storage_extra_config
            .as_deref()
            .filter(|s| !s.is_empty());
        if let Some(b) = storage {
            if !HICACHE_STORAGE_BACKENDS.contains(&b) {
                return Err(CoreError::Config(format!(
                    "{where_}.hicache_storage_backend must be one of {} (upstream choices), \
                     got {b:?}",
                    HICACHE_STORAGE_BACKENDS.join(", ")
                )));
            }
            if self.hicache_enable != Some(true) {
                return Err(CoreError::Config(format!(
                    "{where_}.hicache_storage_backend requires {where_}.hicache_enable = true - \
                     the L3 tier rides the hierarchical cache"
                )));
            }
        }
        if let Some(p) = write_policy {
            if !matches!(
                p,
                "write_back" | "write_through" | "write_through_selective"
            ) {
                return Err(CoreError::Config(format!(
                    "{where_}.hicache_write_policy must be write_back | write_through | \
                     write_through_selective, got {p:?}"
                )));
            }
            if p == "write_back" && storage.is_none() {
                return Err(CoreError::Config(format!(
                    "{where_}.hicache_write_policy = \"write_back\" needs \
                     {where_}.hicache_storage_backend - write-back only exists below the \
                     host tier"
                )));
            }
        }
        if let Some(io) = io_backend
            && !matches!(io, "direct" | "kernel" | "kernel_ascend")
        {
            return Err(CoreError::Config(format!(
                "{where_}.hicache_io_backend must be direct | kernel | kernel_ascend, \
                 got {io:?}"
            )));
        }
        if let Some(m) = host_mode {
            if !matches!(m, "cache" | "buffer_only") {
                return Err(CoreError::Config(format!(
                    "{where_}.hicache_host_memory_mode must be cache | buffer_only, got {m:?}"
                )));
            }
            if m == "buffer_only" && storage.is_none() {
                return Err(CoreError::Config(format!(
                    "{where_}.hicache_host_memory_mode = \"buffer_only\" needs \
                     {where_}.hicache_storage_backend - staging without a destination is \
                     not a configuration"
                )));
            }
        }
        if let Some(c) = extra_config
            && !serde_json::from_str::<serde_json::Value>(c).is_ok_and(|v| v.is_object())
        {
            return Err(CoreError::Config(format!(
                "{where_}.hicache_storage_extra_config must be a JSON object string \
                 (upstream parses it with json.loads), got {c:?}"
            )));
        }
        Ok(())
    }

    /// Prefill/decode disaggregation vocabulary and role-dependency
    /// checks, split out of [`Self::validate_scalar_ranges`] to keep
    /// that fn under the size lint. Empty strings count as unset.
    fn validate_disagg_family(&self, where_: &str) -> Result<(), CoreError> {
        let dmode = self.disagg_mode.as_deref().filter(|s| !s.is_empty());
        let dbackend = self
            .disagg_transfer_backend
            .as_deref()
            .filter(|s| !s.is_empty());
        let dpolicy = self
            .disagg_decode_allocation_policy
            .as_deref()
            .filter(|s| !s.is_empty());
        if let Some(m) = dmode
            && !matches!(m, "prefill" | "decode")
        {
            return Err(CoreError::Config(format!(
                "{where_}.disagg_mode must be prefill | decode, got {m:?} \
                 (unset = ordinary single-process lane)"
            )));
        }
        if let Some(b) = dbackend
            && !matches!(
                b,
                "mooncake" | "nixl" | "ascend" | "fake" | "mori" | "mooncake_tcp"
            )
        {
            return Err(CoreError::Config(format!(
                "{where_}.disagg_transfer_backend must be mooncake | nixl | ascend | fake | \
                 mori | mooncake_tcp, got {b:?} (the lane venv must ship the backend's \
                 package for anything but fake)"
            )));
        }
        if let Some(p) = dpolicy
            && !matches!(p, "early" | "prefill_complete")
        {
            return Err(CoreError::Config(format!(
                "{where_}.disagg_decode_allocation_policy must be early | prefill_complete, \
                 got {p:?}"
            )));
        }
        if dpolicy.is_some() && dmode != Some("decode") {
            return Err(CoreError::Config(format!(
                "{where_}.disagg_decode_allocation_policy tunes the decode scheduler: set \
                 {where_}.disagg_mode = \"decode\" first (got {dmode:?})"
            )));
        }
        if self.disagg_decode_radix_cache == Some(true)
            && dbackend.is_none_or(|b| b == "fake")
            && dmode.is_some_and(|m| m == "decode")
        {
            return Err(CoreError::Config(format!(
                "{where_}.disagg_decode_radix_cache = true is rejected with the fake \
                 transfer backend (upstream hard-errors the pair); it also wants a \
                 non-speculative lane"
            )));
        }
        if self.disagg_pair == Some(true) && dmode.is_some() {
            return Err(CoreError::Config(format!(
                "{where_}.disagg_pair = true spawns both roles from the pair keys - a \
                 manual {where_}.disagg_mode would be ambiguous. Unset disagg_mode (the \
                 transfer backend and bootstrap-port knobs still apply to the pair)"
            )));
        }
        let pdmux = self.pdmux_enable == Some(true);
        let pdmux_path = self.pdmux_config_path.as_deref().filter(|s| !s.is_empty());
        if pdmux && pdmux_path.is_none() {
            return Err(CoreError::Config(format!(
                "{where_}.pdmux_enable = true needs {where_}.pdmux_config_path - upstream's \
                 PDMux refuses to start without the greenctx partition plan (sm_group_num, \
                 optional manual_divisions)"
            )));
        }
        if pdmux_path.is_some() && !pdmux {
            return Err(CoreError::Config(format!(
                "{where_}.pdmux_config_path is set without {where_}.pdmux_enable = true - the \
                 plan file only compiles under the multiplexed topology"
            )));
        }
        if pdmux
            && (dmode.is_some()
                || self.disagg_pair == Some(true)
                || self.disagg_transfer_backend.is_some()
                || self.disagg_bootstrap_port.is_some())
        {
            return Err(CoreError::Config(format!(
                "{where_}.pdmux_enable collocates both roles in ONE process - the two-child \
                 disagg family (disagg_mode / disagg_pair / transfer backend / bootstrap \
                 port) picks a different topology. Keep exactly one per lane"
            )));
        }
        self.validate_topology_combinations(where_)?;
        Ok(())
    }

    /// Cross-field topology rules that need more than one knob in scope.
    /// Split from [`Self::validate_scalar_ranges`] to stay under the size
    /// lint; each rule cites the upstream behavior that motivates it.
    fn validate_topology_combinations(&self, where_: &str) -> Result<(), CoreError> {
        if self.megakernel_enable == Some(true) && self.monokernel_enable == Some(true) {
            return Err(CoreError::Config(format!(
                "{where_}.megakernel_enable and {where_}.monokernel_enable name different \
                 vendor plugin stacks (NVIDIA sgl-nvidia-mega vs AMD sgl-amd-mono) - pick one"
            )));
        }
        // Upstream asserts `tp_size % attn_dp_size == 0` at startup
        // (sglang parallel_hook.py); a non-dividing pair dies at spawn
        // with a bare AssertionError - refuse it here with the rule
        // spelled out instead.
        if let (Some(tp), Some(attn_dp)) = (self.tp_size, self.attn_dp_size)
            && tp > 1
            && attn_dp > 1
            && tp % attn_dp != 0
        {
            return Err(CoreError::Config(format!(
                "{where_}.attn_dp_size must divide {where_}.tp_size (upstream asserts \
                 tp_size %% attn_dp_size == 0; e.g. tp 4 admits attn_dp 2 or 4)"
            )));
        }
        // Prefill-CP layout only composes with an actual CP setting;
        // upstream applies --cp-strategy under context parallelism.
        if let Some(strategy) = self.cp_strategy.as_deref().filter(|s| !s.is_empty()) {
            if !["zigzag", "interleave"].contains(&strategy) {
                return Err(CoreError::Config(format!(
                    "{where_}.cp_strategy must be zigzag or interleave, got {strategy:?}"
                )));
            }
            if self.cp_size.unwrap_or(1) < 2 && self.enable_prefill_cp != Some(true) {
                return Err(CoreError::Config(format!(
                    "{where_}.cp_strategy needs context parallelism to shard - set \
                     {where_}.cp_size >= 2 or {where_}.enable_prefill_cp = true"
                )));
            }
        }
        if self.enable_prefill_cp == Some(true) && self.cp_size.unwrap_or(1) < 2 {
            return Err(CoreError::Config(format!(
                "{where_}.enable_prefill_cp without {where_}.cp_size >= 2 does nothing - \
                 prefill CP rides the context-parallel group"
            )));
        }
        if let Some(backend) = self.dcp_comm_backend.as_deref().filter(|s| !s.is_empty()) {
            if !["ag_rs", "a2a", "fi_a2a"].contains(&backend) {
                return Err(CoreError::Config(format!(
                    "{where_}.dcp_comm_backend must be ag_rs, a2a or fi_a2a, got {backend:?}"
                )));
            }
            if self.dcp_size.unwrap_or(1) < 2 {
                return Err(CoreError::Config(format!(
                    "{where_}.dcp_comm_backend needs {where_}.dcp_size >= 2 - the reduction \
                     backend only exists under decode context parallelism"
                )));
            }
        }
        if let Some(interval) = self.disagg_decode_polling_interval
            && interval < 1
        {
            return Err(CoreError::Config(format!(
                "{where_}.disagg_decode_polling_interval must be >= 1 second (upstream \
                 default 1; 0 busy-loops the decode poller)"
            )));
        }
        Ok(())
    }

    /// Choice lists mirror the installed sglang 0.5.19 `--help`
    /// grammar - rejecting at config-write time beats an opaque
    /// argparse death at spawn.
    fn validate_choice_fields(&self, where_: &str) -> Result<(), CoreError> {
        let choice = |field: &str, v: &Option<String>, allowed: &[&str]| -> Option<CoreError> {
            let s = v.as_ref()?;
            if allowed.contains(&s.as_str()) {
                None
            } else {
                Some(CoreError::Config(format!(
                    "{where_}.{field} must be one of {allowed:?}, got {s:?}"
                )))
            }
        };
        if let Some(e) = choice("tokenizer_mode", &self.tokenizer_mode, &["auto", "slow"]) {
            return Err(e);
        }
        if let Some(e) = choice(
            "tokenizer_backend",
            &self.tokenizer_backend,
            &["huggingface", "fastokens"],
        ) {
            return Err(e);
        }
        if let Some(e) = choice(
            "grammar_backend",
            &self.grammar_backend,
            &["xgrammar", "outlines", "llguidance", "none"],
        ) {
            return Err(e);
        }
        if let Some(e) = choice(
            "radix_eviction_policy",
            &self.radix_eviction_policy,
            &["lru", "lfu", "slru", "priority"],
        ) {
            return Err(e);
        }
        if let Some(e) = choice(
            "cuda_graph_backend_decode",
            &self.cuda_graph_backend_decode,
            &["breakable", "full", "disabled"],
        ) {
            return Err(e);
        }
        if let Some(e) = choice(
            "cuda_graph_backend_prefill",
            &self.cuda_graph_backend_prefill,
            // tc_piecewise was retired upstream (current lanes reject it
            // at parse); disabled unsticks laptop prefill capture.
            &["full", "breakable", "disabled"],
        ) {
            return Err(e);
        }
        if let Some(e) = choice(
            "spec_algorithm",
            &self.spec_algorithm,
            &["ngram", "dflash", "dspark", "dspine"],
        ) {
            return Err(e);
        }
        // Every draft-model algorithm shares the same hard requirement:
        // dflash rides the EAGLE-family draft machinery, DSpark is its
        // block-diffusion successor, and DSpine is a trained parallel
        // drafter - all are useless (and crash at spawn) without the
        // draft weights on disk.
        if matches!(
            self.spec_algorithm.as_deref(),
            Some("dflash" | "dspark" | "dspine")
        ) && self.spec_draft_path.as_deref().is_none_or(str::is_empty)
        {
            let alg = self.spec_algorithm.as_deref().unwrap_or_default();
            return Err(CoreError::Config(format!(
                "sglang.spec_algorithm {alg:?} needs sglang.spec_draft_path - a \
                 safetensors draft dir (sglang hard-requires the draft model; \
                 2026-10-09 live receipt)"
            )));
        }
        if let Some(e) = choice(
            "retraction_policy",
            &self.retraction_policy,
            &["length", "priority"],
        ) {
            return Err(e);
        }
        // Cross-field dependency verified live on 0.5.21: the engine
        // refuses `--retraction-policy priority` without
        // `--enable-priority-scheduling` during load; catch it here so
        // the config fails fast instead of a spawn-time crash.
        if self.retraction_policy.as_deref() == Some("priority")
            && self.enable_priority_scheduling != Some(true)
        {
            return Err(CoreError::Config(format!(
                "{where_}.retraction_policy = \"priority\" requires {where_}.enable_priority_scheduling = true (engine prerequisite)"
            )));
        }
        Ok(())
    }

    /// `>= 1` floors for worker counts, batch sizes, parallel degrees,
    /// plus the cuda-graph capture list shape.
    fn validate_count_floors(&self, where_: &str) -> Result<(), CoreError> {
        let min_one_u32 = |field: &str, v: Option<u32>| -> Option<CoreError> {
            v.filter(|n| *n == 0)
                .map(|_| CoreError::Config(format!("{where_}.{field} must be >= 1, got 0")))
        };
        for (field, v) in [
            ("tokenizer_worker_num", self.tokenizer_worker_num),
            ("detokenizer_worker_num", self.detokenizer_worker_num),
            (
                "dynamic_batch_tokenizer_batch_size",
                self.dynamic_batch_tokenizer_batch_size,
            ),
            ("batch_notify_size", self.batch_notify_size),
            ("scheduler_recv_interval", self.scheduler_recv_interval),
            ("tp_size", self.tp_size),
            ("dp_size", self.dp_size),
            ("pp_size", self.pp_size),
            ("ep_size", self.ep_size),
            ("attn_dp_size", self.attn_dp_size),
            ("cp_size", self.cp_size),
            ("attn_cp_size", self.attn_cp_size),
            ("dcp_size", self.dcp_size),
            ("max_lora_rank", self.max_lora_rank),
            ("spec_num_steps", self.spec_num_steps),
            ("spec_num_draft_tokens", self.spec_num_draft_tokens),
            ("speculative_eagle_topk", self.speculative_eagle_topk),
        ] {
            if let Some(e) = min_one_u32(field, v) {
                return Err(e);
            }
        }
        if let Some(list) = &self.cuda_graph_bs {
            if list.is_empty() {
                return Err(CoreError::Config(format!(
                    "{where_}.cuda_graph_bs must list at least one batch size, got []"
                )));
            }
            if let Some(bad) = list.iter().find(|bs| **bs == 0) {
                return Err(CoreError::Config(format!(
                    "{where_}.cuda_graph_bs batch sizes must be >= 1, got {bad}"
                )));
            }
        }
        Ok(())
    }
}

/// mlx-lm server tuning knobs. All-`Option` on purpose: `None` never
/// emits a flag (upstream default applies); emission is
/// manifest-flag-gated at profile-compile with the usual warn-skip.
/// Grammar mirrors the installed mlx-lm 0.32.0 `--help`. Sampling
/// defaults (`--temp` and friends) are deliberately not here: the
/// gateway owns sampling per request, same as the llama lane.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MlxTuning {
    /// `--draft-model`: path to a smaller MLX model that drafts tokens
    /// for speculative decoding (the target model verifies). The draft
    /// must share the target's tokenizer; pull it like any other model
    /// and point this at its directory.
    pub draft_model: Option<String>,
    /// `--num-draft-tokens`: how many tokens the draft proposes per
    /// verify round. Only meaningful with `draft_model`.
    pub num_draft_tokens: Option<u32>,
    /// `--kv-bits`: KV cache quantization width (e.g. 4 or 8) -
    /// shrinks memory so longer contexts fit in unified memory.
    /// Trade-off straight from upstream help: this DISABLES BATCHING
    /// (the server serves one request at a time).
    pub kv_bits: Option<u32>,
    /// `--kv-group-size`: number of KV head groups sharing one
    /// quantization scale. Only meaningful with `kv_bits`.
    pub kv_group_size: Option<u32>,
    /// `--quantized-kv-start`: layer index where KV quantization
    /// begins (earlier layers stay full precision). Only meaningful
    /// with `kv_bits`.
    pub quantized_kv_start: Option<u32>,
    /// `--prefill-step-size`: tokens per prefill chunk (upstream
    /// default 2048). Smaller steps cut peak memory and first-token
    /// latency on long prompts.
    pub prefill_step_size: Option<u32>,
    /// `--prompt-cache-size`: maximum number of distinct KV caches the
    /// server keeps for prompt reuse; oldest evict.
    pub prompt_cache_size: Option<u32>,
    /// `--prompt-cache-bytes`: byte ceiling for the prompt cache pool.
    pub prompt_cache_bytes: Option<u64>,
    /// `--decode-concurrency`: concurrent decode workers.
    pub decode_concurrency: Option<u32>,
    /// `--prompt-concurrency`: concurrent prefill workers.
    pub prompt_concurrency: Option<u32>,
    /// `--chat-template`: name of a non-default chat template, or a
    /// path to one.
    pub chat_template: Option<String>,
    /// `--chat-template-args`: JSON kwargs passed to the chat
    /// template renderer.
    pub chat_template_args: Option<String>,
    /// `--use-default-chat-template`: force the model's own default
    /// template over the server's builtin.
    pub use_default_chat_template: Option<bool>,
    /// `--trust-remote-code`: allow models with custom Python code.
    pub trust_remote_code: Option<bool>,
    /// `--adapter-path`: `LoRA` adapter directory applied at spawn.
    pub adapter_path: Option<String>,
}

impl MlxTuning {
    /// Per-model resolution: override replaces global (not merges),
    /// mirroring the sglang/mistralrs tuning structs.
    #[must_use]
    pub fn effective(override_: Option<&MlxTuning>, global: &MlxTuning) -> MlxTuning {
        override_.cloned().unwrap_or_else(|| global.clone())
    }

    /// `>= 1` floors for counts and sizes; catches zero typos at
    /// config-write time instead of an opaque server death at spawn.
    fn validate(&self, where_: &str) -> Result<(), CoreError> {
        let min_one_u32 = |field: &str, v: Option<u32>| -> Option<CoreError> {
            v.filter(|n| *n == 0)
                .map(|_| CoreError::Config(format!("{where_}.{field} must be >= 1, got 0")))
        };
        for (field, v) in [
            ("kv_bits", self.kv_bits),
            ("kv_group_size", self.kv_group_size),
            ("prefill_step_size", self.prefill_step_size),
            ("prompt_cache_size", self.prompt_cache_size),
            ("decode_concurrency", self.decode_concurrency),
            ("prompt_concurrency", self.prompt_concurrency),
        ] {
            if let Some(e) = min_one_u32(field, v) {
                return Err(e);
            }
        }
        // num_draft_tokens and quantized_kv_start legitimately accept 0
        // upstream: the request validator floors num_draft_tokens at 0
        // (0 = propose nothing, speculation off while the draft model
        // stays loaded), and quantized-kv-start is a token POSITION with
        // default 5000 (0 = quantize from the first token).
        if let Some(b) = self.prompt_cache_bytes
            && b == 0
        {
            return Err(CoreError::Config(format!(
                "{where_}.prompt_cache_bytes must be >= 1, got 0"
            )));
        }
        Ok(())
    }
}

/// mistral.rs `serve` tuning knobs. All-`Option` on purpose: `None`
/// never emits a flag (upstream default applies); emission is
/// manifest-flag-gated at profile-compile with the usual warn-skip.
/// Grammar mirrors the installed v0.9.4 `mistralrs serve --help`
/// (verified live: every translator flag exists on bare `serve`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MistralrsTuning {
    /// `--max-batch-size`: max batch for automatic device mapping
    /// (upstream default 1).
    pub max_batch_size: Option<u64>,
    /// `--max-prefill-chunk-tokens`: CUDA prompt-token quantum while
    /// decode is resident (upstream default 512).
    pub max_prefill_chunk_tokens: Option<u64>,
    /// `--max-decode-steps-before-prefill`: decode steps admitted
    /// before a waiting prefill batch (upstream default 8; higher
    /// favors token throughput, lower favors TTFT).
    pub max_decode_steps_before_prefill: Option<u64>,
    /// `--prefix-cache-n`: prefix cache entries (0 disables; upstream
    /// default 16).
    pub prefix_cache_n: Option<u64>,
    /// `--pa-block-size`: tokens per paged-KV block (upstream default
    /// 32 on CUDA).
    pub pa_block_size: Option<u32>,
    /// `--pa-cache-type`: paged KV quantization (upstream default
    /// `auto`; accepted values `auto`, `f8e4m3` on current builds).
    pub pa_cache_type: Option<String>,
    /// `--pa-context-len`: allocate paged KV for this context length
    /// instead of a VRAM fraction.
    pub pa_context_len: Option<u64>,
    /// `--pa-memory-mb` (v0.9.4): absolute paged-KV pool in MiB instead
    /// of the VRAM-fraction derive - the pin to reach for when the GPU
    /// is shared with non-inference residents and a fraction would
    /// overcommit.
    pub pa_memory_mb: Option<u64>,
    /// `--enable-lora`: enable dynamic `LoRA` serving without preloading
    /// an adapter. `LoRA` runtime limits only take effect with this or a
    /// preloaded adapter (upstream rejects bare limits).
    pub enable_lora: Option<bool>,
    /// `--lora-max-rank`: rank ceiling for served `LoRA` adapters
    /// (upstream default 256).
    pub lora_max_rank: Option<u32>,
    /// `--lora-max-adapters`: loaded `LoRA` aliases and resident adapter
    /// generations (upstream default 16).
    pub lora_max_adapters: Option<u32>,
    /// `--lora-max-bytes`: memory cap for loaded adapters (upstream
    /// default 8 GiB).
    pub lora_max_bytes: Option<u64>,
    /// `--mtp`: MTP speculative decoding with the head built into the
    /// checkpoint (qwen3.5-class MTP rows).
    pub mtp: Option<bool>,
    /// `--mtp-model`: MTP assistant model id or path (external head).
    pub mtp_model: Option<String>,
    /// `--mtp-n-predict`: draft tokens proposed per target step.
    pub mtp_n_predict: Option<u32>,
    /// `--mtp-draft-sampling` (auto, greedy, probabilistic).
    pub mtp_draft_sampling: Option<String>,
    /// `--encoder-cache-memory-mb`: MiB cap for the multimodal encoder
    /// cache.
    pub encoder_cache_memory_mb: Option<u64>,
    /// `--max-num-images`: images per request.
    pub max_num_images: Option<u32>,
    /// `--max-image-length`: max image dimension for device mapping.
    pub max_image_length: Option<u32>,
    /// `--disable-metrics`: turn the child's Prometheus recorder off
    /// (default on upstream).
    pub disable_metrics: Option<bool>,
    /// `--disable-access-log`: turn the child's HTTP access log off.
    pub disable_access_log: Option<bool>,
    /// `--chat-template` (v0.9.4): override the checkpoint's chat
    /// template. Blazar's `model_overrides` `chat_template` XOR
    /// `chat_template_file` grammar stays llamacpp-dialect; this knob
    /// is the mistralrs-lane equivalent for template-name pins.
    pub chat_template: Option<String>,
    /// `--isq`: in-situ quantization target applied while weights load
    /// (numeric level `2..8` or a quant name like `q4k`, `q8_0`).
    /// Shrinks the resident model below its on-disk size, so blazar's
    /// admission (which charges the checkpoint bytes) stays
    /// conservative - the fit ladder over-reserves rather than
    /// under-reserving. Engine-owned vocabulary: an unknown level fails
    /// loudly at spawn with upstream's own error.
    pub isq: Option<String>,
    /// `--imatrix`: importance-matrix file that steers `isq`
    /// quantization toward lower-loss weight groups. Unset = plain ISQ.
    pub imatrix: Option<String>,
    /// `--calibration-file`: calibration data for imatrix generation.
    /// Unset = none.
    pub calibration_file: Option<String>,
    /// `--isq-organization`: ISQ layout strategy - `default` or `moqe`.
    pub isq_organization: Option<String>,
    /// `--device-layers`: layer mapping `ORD:NUM;...` (e.g.
    /// `0:10;1:20`). Single-GPU boxes get a teaching warning.
    pub device_layers: Option<String>,
}

impl MistralrsTuning {
    /// Per-model resolution: override replaces global (not merges),
    /// mirroring `SglangTuning::effective`.
    #[must_use]
    pub fn effective(
        override_: Option<&MistralrsTuning>,
        global: &MistralrsTuning,
    ) -> MistralrsTuning {
        override_.cloned().unwrap_or_else(|| global.clone())
    }

    fn validate(&self, where_: &str) -> Result<(), CoreError> {
        let min_one = |field: &str, zero: bool| -> Option<CoreError> {
            zero.then(|| CoreError::Config(format!("{where_}.{field} must be >= 1, got 0")))
        };
        for (field, zero) in [
            ("max_batch_size", self.max_batch_size == Some(0)),
            (
                "max_prefill_chunk_tokens",
                self.max_prefill_chunk_tokens == Some(0),
            ),
            (
                "max_decode_steps_before_prefill",
                self.max_decode_steps_before_prefill == Some(0),
            ),
            ("pa_block_size", self.pa_block_size == Some(0)),
            ("pa_context_len", self.pa_context_len == Some(0)),
            ("pa_memory_mb", self.pa_memory_mb == Some(0)),
            ("lora_max_rank", self.lora_max_rank == Some(0)),
            ("lora_max_adapters", self.lora_max_adapters == Some(0)),
            ("lora_max_bytes", self.lora_max_bytes == Some(0)),
            ("mtp_n_predict", self.mtp_n_predict == Some(0)),
            (
                "encoder_cache_memory_mb",
                self.encoder_cache_memory_mb == Some(0),
            ),
            ("max_num_images", self.max_num_images == Some(0)),
            ("max_image_length", self.max_image_length == Some(0)),
        ] {
            if let Some(e) = min_one(field, zero) {
                return Err(e);
            }
        }
        // prefix_cache_n: 0 is a valid "disable" - only negative is
        // impossible in u64, so no floor check.
        if let Some(s) = &self.mtp_draft_sampling
            && !["auto", "greedy", "probabilistic"].contains(&s.as_str())
        {
            return Err(CoreError::Config(format!(
                "{where_}.mtp_draft_sampling must be one of [\"auto\", \"greedy\", \"probabilistic\"], got {s:?}"
            )));
        }
        // Mirrors the installed mistral.rs `--pa-cache-type` grammar -
        // rejecting at config-write time beats an opaque engine death at
        // spawn (the 502 still teaches the accepted values if a future
        // engine build widens the set before this list catches up).
        if let Some(s) = &self.pa_cache_type
            && !["auto", "f8e4m3"].contains(&s.as_str())
        {
            return Err(CoreError::Config(format!(
                "{where_}.pa_cache_type must be one of [\"auto\", \"f8e4m3\"], got {s:?}"
            )));
        }
        // ISQ layout strategy: engine-owned quant levels (`isq`) stay
        // unvalidated on purpose (the accepted set widens with engine
        // builds); the organization switch is a fixed two-value enum.
        if let Some(s) = &self.isq_organization
            && !["default", "moqe"].contains(&s.as_str())
        {
            return Err(CoreError::Config(format!(
                "{where_}.isq_organization must be one of [\"default\", \"moqe\"], got {s:?}"
            )));
        }
        if let Some(layers) = &self.device_layers {
            let pair = |p: &str| -> bool {
                let mut parts = p.split(':');
                match (parts.next(), parts.next(), parts.next()) {
                    (Some(a), Some(b), None) => {
                        let digits =
                            |s: &str| !s.is_empty() && s.chars().all(|c| c.is_ascii_digit());
                        digits(a) && digits(b)
                    }
                    _ => false,
                }
            };
            if layers.is_empty() || !layers.split(';').all(pair) {
                return Err(CoreError::Config(format!(
                    "{where_}.device_layers must be ORD:NUM pairs joined by ';' (e.g. \"0:10;1:20\"), got {layers:?}"
                )));
            }
        }
        if self.mtp_model.is_some() && self.mtp != Some(true) {
            // Not an error: the model pin is inert without --mtp -
            // surface as a config-time footgun catch.
            return Err(CoreError::Config(format!(
                "{where_}.mtp_model set but mtp is not true - the MTP head stays inactive; set mtp = true or drop mtp_model"
            )));
        }
        Ok(())
    }
}

/// Deserializes `MmprojPolicy` from either the bool spellings the
/// suppress knob shipped with (`mmproj = false`) or the string forms
/// (`"attach"` / `"skip"` / `"lazy"`).
fn de_mmproj<'de, D>(deserializer: D) -> Result<Option<MmprojPolicy>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::Deserialize;
    #[derive(serde::Deserialize)]
    #[serde(untagged)]
    enum Raw {
        Bool(bool),
        Word(MmprojPolicy),
    }
    match Option::<Raw>::deserialize(deserializer)? {
        None => Ok(None),
        Some(Raw::Bool(b)) => Ok(Some(MmprojPolicy::from(b))),
        Some(Raw::Word(p)) => Ok(Some(p)),
    }
}

/// Model-level sampling defaults, compiled to `--temp`, `--top-k`, ...
/// argv flags. Body params still win per request: these are defaults,
/// not caps. Field names follow the OpenAI/ollama spelling users know.
/// `mirostat` accepts 0 (off), 1, or 2. No mirostat tau/eta: the engine
/// server manifest does not expose those flags.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SamplerDefaults {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_n_sigma: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub typical_p: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repeat_penalty: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repeat_last_n: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dry_multiplier: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dry_base: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dry_allowed_length: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dry_penalty_last_n: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xtc_probability: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xtc_threshold: Option<f64>,
    /// 0 = off, 1 = Mirostat, 2 = Mirostat 2.0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mirostat: Option<i32>,
    /// -1 = random seed each request (upstream default).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
}

impl SamplerDefaults {
    /// Range checks mirroring upstream sampler semantics: probabilities
    /// within [0,1], temperatures/multipliers finite and non-negative,
    /// 1|1|1
    /// frequency penalties accept negative values (they reward rather
    /// than penalize), so only finiteness is checked there.
    pub fn validate(&self, ctx: &str) -> CoreResult<()> {
        let prob = |field: &str, v: f64| -> CoreResult<()> {
            if v.is_nan() || !(0.0..=1.0).contains(&v) {
                Err(CoreError::Config(format!(
                    "{ctx}.{field} must be within [0.0, 1.0], got {v}"
                )))
            } else {
                Ok(())
            }
        };
        let nonneg = |field: &str, v: f64| -> CoreResult<()> {
            if v.is_nan() || v < 0.0 {
                Err(CoreError::Config(format!(
                    "{ctx}.{field} must be >= 0.0, got {v}"
                )))
            } else {
                Ok(())
            }
        };
        let count = |field: &str, v: i32| -> CoreResult<()> {
            if v < 0 {
                Err(CoreError::Config(format!(
                    "{ctx}.{field} must be >= 0, got {v}"
                )))
            } else {
                Ok(())
            }
        };
        if let Some(v) = self.temperature {
            nonneg("temperature", v)?;
        }
        if let Some(v) = self.top_k {
            count("top_k", v)?;
        }
        if let Some(v) = self.top_p {
            prob("top_p", v)?;
        }
        if let Some(v) = self.min_p {
            prob("min_p", v)?;
        }
        if let Some(v) = self.top_n_sigma {
            nonneg("top_n_sigma", v)?;
        }
        if let Some(v) = self.typical_p {
            prob("typical_p", v)?;
        }
        if let Some(v) = self.repeat_penalty {
            nonneg("repeat_penalty", v)?;
        }
        if let Some(v) = self.repeat_last_n {
            count("repeat_last_n", v)?;
        }
        for field in ["presence_penalty", "frequency_penalty"] {
            let v = if field == "presence_penalty" {
                self.presence_penalty
            } else {
                self.frequency_penalty
            };
            if let Some(v) = v
                && !v.is_finite()
            {
                return Err(CoreError::Config(format!(
                    "{ctx}.{field} must be finite, got {v}"
                )));
            }
        }
        if let Some(v) = self.dry_multiplier {
            nonneg("dry_multiplier", v)?;
        }
        if let Some(v) = self.dry_base
            && (v.is_nan() || v <= 1.0)
        {
            return Err(CoreError::Config(format!(
                "{ctx}.dry_base must be > 1.0, got {v}"
            )));
        }
        if let Some(v) = self.dry_allowed_length {
            count("dry_allowed_length", v)?;
        }
        if let Some(v) = self.dry_penalty_last_n {
            count("dry_penalty_last_n", v)?;
        }
        if let Some(v) = self.xtc_probability {
            prob("xtc_probability", v)?;
        }
        if let Some(v) = self.xtc_threshold {
            nonneg("xtc_threshold", v)?;
        }
        if let Some(v) = self.mirostat
            && !(0..=2).contains(&v)
        {
            return Err(CoreError::Config(format!(
                "{ctx}.mirostat must be 0 (off), 1 or 2, got {v}"
            )));
        }
        Ok(())
    }
}

/// Optional external process-reward service for scoring partial
/// reasoning states. Protocol: POST JSON to url with
/// `{protocol, task, partial_state}`; response JSON is
/// `{score, uncertainty, calibration_id}`. A score is marked calibrated
/// only when the returned `calibration_id` matches the configured pin.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ReasoningPrmConfig {
    /// Absolute HTTPS endpoint or loopback HTTP endpoint.
    pub url: String,
    /// Environment variable name holding the bearer key; the key itself is
    /// never stored in config.toml.
    pub api_key_env: Option<String>,
    /// Expected evaluator calibration identity. Omit to treat all scores as
    /// uncalibrated, even when the endpoint responds successfully.
    pub calibration_id: Option<String>,
    /// Per-evaluation timeout in milliseconds. Must be in 100..=5000.
    pub timeout_ms: u64,
}

impl Default for ReasoningPrmConfig {
    fn default() -> Self {
        Self {
            url: String::new(),
            api_key_env: None,
            calibration_id: None,
            timeout_ms: 750,
        }
    }
}

/// Optional external answer-verification service for the adaptive
/// trusted check. Protocol: POST JSON to url with
/// `{protocol, task, answer}`; response JSON is
/// `{verdict: "pass"|"fail", feedback?: string}`. A transport error, a
/// non-200 status or an open circuit breaker reads as "unavailable",
/// never as a failed answer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ReasoningVerifierConfig {
    /// Absolute HTTPS endpoint or loopback HTTP endpoint.
    pub url: String,
    /// Environment variable name holding the bearer key; the key itself is
    /// never stored in config.toml.
    pub api_key_env: Option<String>,
    /// Per-verification timeout in milliseconds. Must be in 100..=5000.
    pub timeout_ms: u64,
}

impl Default for ReasoningVerifierConfig {
    fn default() -> Self {
        Self {
            url: String::new(),
            api_key_env: None,
            timeout_ms: 750,
        }
    }
}

/// `[code_checker]`: the trusted check that runs the fenced Python
/// blocks an answer carries in an isolated child process and fails the
/// answer when any block exits non-zero or outruns the budget. Section
/// presence arms the check; without it no code is ever executed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CodeCheckerConfig {
    /// Interpreter invoked as `<interpreter> -I -B -`. An absolute path
    /// or a bare name resolved from `PATH`; a name the host cannot
    /// resolve leaves the check abstaining, never failing.
    #[serde(default = "CodeCheckerConfig::default_interpreter")]
    pub interpreter: String,
    /// Wall-clock budget per fenced block, in milliseconds.
    #[serde(default = "CodeCheckerConfig::default_timeout_ms")]
    pub timeout_ms: u64,
}

impl CodeCheckerConfig {
    fn default_interpreter() -> String {
        "python3".into()
    }

    fn default_timeout_ms() -> u64 {
        5_000
    }
}

impl Default for CodeCheckerConfig {
    fn default() -> Self {
        Self {
            interpreter: Self::default_interpreter(),
            timeout_ms: Self::default_timeout_ms(),
        }
    }
}

/// `[adaptive]` `mode`: the router switch for every chat request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdaptiveMode {
    /// Every request takes its legacy path unless its own
    /// `X-Blazar-Adaptive` header says otherwise.
    #[default]
    Off,
    /// Extra model calls only when a trusted check fails or the input
    /// does not fit.
    Auto,
    /// `auto` plus consensus sampling, the thinking re-ask and
    /// decomposition.
    Deep,
}

impl AdaptiveMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Auto => "auto",
            Self::Deep => "deep",
        }
    }
}

/// `[adaptive]` `decompose_mode`: the decomposition that runs for an
/// input that does not fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecomposeMode {
    /// The router chooses per request (the default): the agent loop
    /// when the call budget cannot extract every chunk and the model
    /// can call tools, map-reduce otherwise, and the one whose answers
    /// stood more often once both are measured for the model and task
    /// family.
    #[default]
    Auto,
    /// One sub-call per chunk of the offloaded text, then one reduce
    /// call; needs no tool calling.
    MapReduce,
    /// An orchestrator loop over gateway-built tools; needs a model
    /// that can call tools.
    Agent,
}

impl DecomposeMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::MapReduce => "map_reduce",
            Self::Agent => "agent",
        }
    }
}

/// `[adaptive]` `reasoning_search`: when the tree search - a PUCT over
/// the model's own step proposals - may join the ladder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchPolicy {
    /// Only in `deep` mode, when something can score a candidate (a
    /// verifier, a calibrated process reward model or a requested
    /// schema), and while the pair's own record shows the search pays
    /// off.
    #[default]
    Auto,
    /// In `deep` mode under a trusted check, with or without a value
    /// signal and whatever the record shows.
    On,
    /// Never.
    Off,
}

/// `[adaptive]`: server ceilings and stage switches for the adaptive
/// router. They bound what one request may spend; a request still runs
/// the stages only when it opted in (its header, an explicit `mode`,
/// or the local-lane default an unset `mode` resolves to).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
// One switch per stage is the product surface, not an accident to pack
// into a bitfield.
#[allow(clippy::struct_excessive_bools)]
pub struct AdaptiveConfig {
    /// Router switch for every chat request. Unset follows the lane:
    /// local chat runs `auto`, remote lanes stay off (their extra calls
    /// are paid tokens). An explicit value is honored on every lane.
    pub mode: Option<AdaptiveMode>,
    /// Model calls the router may add to one request.
    pub max_extra_calls: u32,
    /// Ceiling on concurrent samples in one burst.
    pub max_parallel: u32,
    /// Wall-clock ceiling for one request.
    pub deadline_secs: u64,
    /// Allow the targeted-repair stage.
    pub repair: bool,
    /// Allow sampling, consensus and map-reduce.
    pub parallel: bool,
    /// Allow one thinking-enabled re-ask (local lanes).
    pub think: bool,
    /// Extra completion room granted to a thinking re-ask.
    pub think_max_tokens: u32,
    /// Allow decomposition of inputs that do not fit.
    pub decompose: bool,
    /// Which decomposition runs; `auto` lets the router choose.
    pub decompose_mode: DecomposeMode,
    /// When the tree search may join the ladder.
    pub reasoning_search: SearchPolicy,
    /// Model to hand a checker-failing ask to, once, when that model's
    /// lane is already warm. A cold target is skipped (spawning it
    /// mid-request would cost more than the ask); `blazar warm` arms the
    /// ladder. `None` leaves the ladder as it is.
    pub escalate_to: Option<String>,
    /// Model the decompose stage's search may borrow for its semantic
    /// leg, hybrid-ranked with the lexical one by reciprocal-rank
    /// fusion. Used only when that lane is already live - a cold
    /// embedder is skipped rather than spawned mid-request, exactly
    /// like `escalate_to`; the stage then ranks lexically only.
    /// `None` keeps the search purely lexical.
    pub decompose_embedder: Option<String>,
    /// Stream a trusted-checked request optimistically: the lane's own
    /// live stream starts at once (role and reasoning frames forward
    /// as they arrive) while the answer's content is held from its
    /// first token, judged at stream end, and either released verbatim
    /// or repaired in the tail. `false` (the default) answers the
    /// whole round buffered and delivers one synthesized stream, so
    /// time-to-first-token equals the answer's latency.
    pub optimistic_stream: bool,
}

impl Default for AdaptiveConfig {
    fn default() -> Self {
        Self {
            mode: None,
            max_extra_calls: 6,
            max_parallel: 4,
            deadline_secs: 120,
            repair: true,
            parallel: true,
            think: true,
            think_max_tokens: 2048,
            decompose: true,
            decompose_mode: DecomposeMode::Auto,
            reasoning_search: SearchPolicy::Auto,
            escalate_to: None,
            decompose_embedder: None,
            optimistic_stream: false,
        }
    }
}

/// One external OpenAI-compatible server (another blazar, vLLM, MLX
/// server, llamactl - anything speaking `/v1/*`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Remote {
    /// Routing prefix: `name:model` requests land here.
    pub name: String,
    /// Base URL, e.g. "<http://10.0.0.4:8000>".
    pub url: String,
    /// Optional bearer key for the remote (empty = none).
    #[serde(default)]
    pub key: String,
    /// Escape hatch for the scheme ladder: a cleartext-HTTP remote that
    /// is not loopback is refused at boot by default. Setting this makes
    /// it a loud warning instead - for labs that genuinely must talk to
    /// a public HTTP endpoint. Prefer https:// or an IP literal.
    #[serde(default)]
    pub allow_insecure_http: bool,
}

/// Transport-safety verdict for one `[[remotes]]` URL, enforced in
/// `Config::validate`. Computed without DNS (validation stays offline
/// and instant): any hostname other than `localhost` counts as public.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RemoteSchemePolicy {
    /// `https://` - encrypted on any network.
    HttpsOk,
    /// `http://` to a loopback address - never leaves the machine.
    LoopbackHttpOk,
    /// `http://` to a private/link-local address - the bearer key
    /// travels in cleartext on the LAN.
    LanHttpWarn,
    /// `http://` to anything else (or a non-http(s) URL) - refused.
    InsecureHttpRefused,
}

/// Classify a remote URL into the scheme ladder. Total: anything it
/// cannot parse lands on the refused rung; `Config::validate` turns
/// that into a teaching error.
#[must_use]
pub fn remote_scheme_policy(url: &str) -> RemoteSchemePolicy {
    let Some((scheme, rest)) = url.split_once("://") else {
        return RemoteSchemePolicy::InsecureHttpRefused;
    };
    if scheme.eq_ignore_ascii_case("https") {
        return RemoteSchemePolicy::HttpsOk;
    }
    if !scheme.eq_ignore_ascii_case("http") {
        return RemoteSchemePolicy::InsecureHttpRefused;
    }
    let Some(host) = remote_host(rest) else {
        return RemoteSchemePolicy::InsecureHttpRefused;
    };
    if host.eq_ignore_ascii_case("localhost") {
        return RemoteSchemePolicy::LoopbackHttpOk;
    }
    match host.parse::<std::net::IpAddr>() {
        Ok(std::net::IpAddr::V4(ip)) => {
            if ip.is_loopback() {
                RemoteSchemePolicy::LoopbackHttpOk
            } else if ip.is_private() || ip.is_link_local() {
                RemoteSchemePolicy::LanHttpWarn
            } else {
                RemoteSchemePolicy::InsecureHttpRefused
            }
        }
        Ok(std::net::IpAddr::V6(ip)) => {
            let seg = ip.segments()[0];
            let unique_local = (seg & 0xfe00) == 0xfc00; // fc00::/7
            let link_local = (seg & 0xffc0) == 0xfe80; // fe80::/10
            if ip.is_loopback() {
                RemoteSchemePolicy::LoopbackHttpOk
            } else if unique_local || link_local {
                RemoteSchemePolicy::LanHttpWarn
            } else {
                RemoteSchemePolicy::InsecureHttpRefused
            }
        }
        // Not an IP and not localhost: without DNS we must assume public.
        Err(_) => RemoteSchemePolicy::InsecureHttpRefused,
    }
}

/// Extract the host from everything after `scheme://`, handling
/// userinfo, ports, `[IPv6]:port` (with zone-id), and trailing
/// path/query. Empty hosts return `None` (refused rung).
fn remote_host(after_scheme: &str) -> Option<&str> {
    let authority = after_scheme.split(['/', '?']).next().unwrap_or("");
    let authority = authority.rsplit('@').next().unwrap_or("");
    let host = if let Some(rest) = authority.strip_prefix('[') {
        let end = rest.find(']')?;
        // Drop any IPv6 zone-id (`[fe80::1%eth0]`).
        rest[..end].split('%').next().unwrap_or("")
    } else if authority.matches(':').count() > 1 {
        // Bare IPv6 literal without brackets (e.g. a pasted `::1`).
        authority
    } else {
        authority.split(':').next().unwrap_or("")
    };
    if host.is_empty() { None } else { Some(host) }
}

/// One hop of a failover chain: either a locally served model or a
/// `[[remotes]]` entry (which itself carries the URL/key). Chains are
/// tried in order; a failed hop is benched for the chain's
/// `min_residence_secs` before it is eligible again (anti-flap).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FailoverTarget {
    /// Name of a `[[remotes]]` entry; absent = local model.
    #[serde(default)]
    pub remote: Option<String>,
    /// Model the hop serves (local model name, or the remote's model).
    pub model: String,
}

/// An ordered failover chain exposed under a virtual model `alias`:
/// requests for the alias land on the first healthy target and escalate
/// on failure (unknown model, load/spawn errors, 5xx). Availability
/// first, flap safety via benching.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FailoverChain {
    /// Unique chain name (surfaced in `/api/failover` + event stream).
    pub name: String,
    /// Virtual model name requests use to enter the chain.
    pub alias: String,
    /// Ordered targets; index 0 is the primary.
    pub targets: Vec<FailoverTarget>,
    /// How long a failed target stays benched before re-entering
    /// rotation (anti-flap). Default 30s.
    #[serde(default = "default_failover_min_residence_secs")]
    pub min_residence_secs: u64,
}

fn default_failover_min_residence_secs() -> u64 {
    30
}

/// How a [`ModelPool`] picks the member that serves each request.
/// `Ordered` mirrors failover-chain posture (first healthy member in
/// declaration order); the score-aware strategies compete members on
/// the peer-ranking signals (`PeerScore` semantics: warm/cold/unknown
/// tier, estimated queue wait, free VRAM).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields, rename_all = "snake_case")]
pub enum PoolStrategy {
    /// First healthy member in declaration order (failover-like; the
    /// migration-safe default).
    #[default]
    Ordered,
    /// Minimum estimated queue wait, ignoring warm/cold tier.
    LeastWait,
    /// Warm tier first, then estimated wait, then free VRAM.
    WarmFirst,
    /// Least expected completion time. With today's signals this
    /// equals [`PoolStrategy::WarmFirst`]; it becomes distinct as
    /// per-member service-time telemetry lands (design doc P2).
    Adaptive,
}

/// One serving member of a [`ModelPool`]: the local instance of
/// `model`, or that model on a configured `[[remotes]]` peer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PoolMember {
    /// `local` for the local serving lane, else a `[[remotes]]` label.
    pub peer: String,
    /// Concrete model row on that member (never the pool name).
    pub model: String,
}

/// An adaptive multi-member model identity (design doc
/// `docs/research/2026-11-16-replica-pools-design.md`): requests for
/// `name` route to the member the strategy picks - local instance and
/// remote replicas competing in one ranked list. Direct model names
/// keep today's behavior (local ownership wins, pins authoritative);
/// escalation on failure stays with `[[failover]]` (a pool member may
/// itself be a chain alias).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelPool {
    /// Logical service identity clients address; must not collide with
    /// a local model row (refused at boot with a teaching error).
    pub name: String,
    /// Member-selection rule; defaults to `ordered`.
    #[serde(default)]
    pub strategy: PoolStrategy,
    /// Serving members; declaration order is the `ordered` priority.
    pub members: Vec<PoolMember>,
}

/// A local MCP (Model Context Protocol) server the gateway can pull
/// tools from. Tools are injected into chat requests that opt in via
/// the `mcp` body field or `x-blazar-mcp` header; the gateway executes
/// the calls the model makes and feeds results back - every engine
/// lane gets tool use, no child-side MCP support required.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct McpServer {
    /// Unique server name; tools are namespaced `mcp__<name>__<tool>`.
    pub name: String,
    /// Command line that starts the stdio MCP server, e.g.
    /// `["uvx", "mcp-server-fetch"]`. Exactly one of `command` / `url`.
    #[serde(default)]
    pub command: Vec<String>,
    /// Streamable-HTTP MCP endpoint, e.g. `http://127.0.0.1:8808/mcp`.
    /// Exactly one of `command` / `url`.
    #[serde(default)]
    pub url: Option<String>,
    /// Extra environment variables for the child process (stdio only).
    #[serde(default)]
    pub env: std::collections::HashMap<String, String>,
    /// Per `tools/call` timeout in seconds (1..=600). Default 30.
    #[serde(default = "default_mcp_timeout_secs")]
    pub timeout_secs: u64,
    /// Security boundary (stdio only): start the child from an EMPTY
    /// environment instead of inheriting the daemon's. Tri-state -
    /// absent means scrub (the secure default for stdio children);
    /// explicit `false` opts back into the legacy inherit-everything
    /// behavior; explicit `true` is the same scrub spelled out (and is
    /// refused on url servers, where sandbox options are meaningless).
    /// The child sees only what `env` sets below, what `allowed_env`
    /// re-inherits, and nothing else.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub env_clear: Option<bool>,
    /// Parent variables an `env_clear` server may re-inherit, e.g.
    /// `["PATH", "HOME"]`. Meaningful only together with `env_clear`;
    /// names not set in the parent are skipped. Explicit `env` entries
    /// always win over an inherited variable of the same name.
    #[serde(default)]
    pub allowed_env: Vec<String>,
    /// Pin the child's working directory (stdio only). The spawn refuses
    /// with a teaching error when the directory does not exist.
    #[serde(default)]
    pub cwd: Option<String>,
    /// Cap on a single stdout protocol message in bytes (stdio only),
    /// guarding against a runaway server streaming an unbounded line
    /// into gateway memory. Minimum 1024; unset = uncapped (today's
    /// behavior).
    #[serde(default)]
    pub max_output_bytes: Option<u64>,
    /// Follow HTTP redirects on the Streamable-HTTP transport. Off by
    /// default: an MCP endpoint answering 3xx would otherwise silently
    /// carry the Authorization-adjacent session headers to an arbitrary
    /// destination an attacker controlling the endpoint chooses. Turn it
    /// on only when every hop of the redirect chain is trusted.
    #[serde(default)]
    pub follow_redirects: bool,
    /// Validate `tools/call` arguments against the tool's advertised
    /// `inputSchema` before execution (the JSON-Schema subset the
    /// gateway understands: type, required, properties, enum, items).
    /// A positively-detected violation refuses the call; constructs
    /// outside the subset are passed through untouched. Disable only for
    /// servers that advertise broken schemas.
    #[serde(default = "default_true")]
    pub validate_args: bool,
}

fn default_mcp_timeout_secs() -> u64 {
    30
}

fn default_mcp_max_request_secs() -> u64 {
    120
}

/// Federation fallback defaults ON: with remotes configured, a bare
/// model name absent locally but present on a peer routes there.
fn default_remote_fallback() -> bool {
    true
}

/// One virtual API key: bearer identity + optional model scope and
/// rate/token budgets. 0-valued budgets are unlimited; an empty `models`
/// list means every model (admin semantics - such keys also manage the
/// key list itself via `/api/keys`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ApiKey {
    /// Human label (`blazar keys add NAME`).
    pub name: String,
    /// The bearer secret itself (`plm_...`, shown once at creation). The
    /// prefix dates to the project's earlier name (pallama) and is kept
    /// for identifier stability: existing issued tokens must keep
    /// validating across renames.
    pub key: String,
    /// Model allowlist; empty = all models.
    #[serde(default)]
    pub models: Vec<String>,
    /// MCP server allowlist; empty = every configured `[[mcp]]` server.
    /// Entries match exactly or by trailing-`*` prefix (`"fs*"` admits
    /// `fs-read` and `fs-write`), the same semantics as `models`.
    /// Model-emitted tool calls naming an unlisted server are refused
    /// before execution, and unlisted servers' tools are never injected
    /// into the prompt in the first place.
    #[serde(default)]
    pub mcp_servers: Vec<String>,
    /// MCP TOOL allowlist; empty = every tool of the servers already
    /// permitted by `mcp_servers`. Entries are `<server>:<tool>`
    /// selectors where either side matches exactly or by trailing-`*`
    /// prefix (`"fs:read*"` admits `fs`'s `read_file` but not its
    /// `write_file`; `"web*:*"` admits every tool of every `web*`
    /// server); a bare entry with no colon names every tool of that
    /// server. A tool listed here on an unlisted SERVER is still
    /// refused - the server gate runs first. Forbidden tools are never
    /// injected into the prompt, and a model-emitted call naming one is
    /// refused before execution.
    #[serde(default)]
    pub mcp_tools: Vec<String>,
    /// MCP access posture for this key. `"tools"` (or absent) = the
    /// default full semantics above; `"catalog"` = servers spawn and
    /// tool definitions are injected (an auditor can see what exists)
    /// but every execution is refused, with the refusal text riding the
    /// tool result back into the reply; `"off"` = MCP never engages for
    /// this key - any selector (including the config default) is
    /// refused up front. Deliberately not a "read-only" preset: tool
    /// names carry no mutation semantics a gateway could trust.
    #[serde(default)]
    pub mcp_access: Option<String>,
    /// Requests per minute cap; 0 = unlimited.
    #[serde(default)]
    pub rpm: u32,
    /// Tokens per minute cap (prompt+completion, chat-family routes);
    /// 0 = unlimited.
    #[serde(default)]
    pub tpm: u64,
    /// Total tokens per UTC day; 0 = unlimited.
    #[serde(default)]
    pub daily_tokens: u64,
    /// Simultaneous in-flight requests cap; 0 = unlimited. The slot is
    /// leased at auth time and held until the response body finishes
    /// streaming (or the connection drops) - a held SSE stream IS the
    /// resource being bounded.
    #[serde(default)]
    pub max_concurrent: u32,
    /// Scheduling weight under contention (B5): when requests from
    /// multiple keys queue for the same slot class, admission share is
    /// proportional to weight. 1 = default fair share; 0 is invalid
    /// (treated as 1); 10 = ~10x the admission rate of a weight-1 key
    /// in the same priority class. Rate limits still apply on top.
    #[serde(default)]
    pub weight: u32,
}

impl ApiKey {
    /// Scheduling weight clamped to >= 1 (B5): an unset or 0 weight is
    /// a plain fair share, never a division-by-zero footgun.
    #[must_use]
    pub fn effective_weight(&self) -> u32 {
        self.weight.max(1)
    }
}

fn default_late_chunking_max_tokens() -> usize {
    8192
}

fn default_session_keep_secs() -> u64 {
    900
}

fn default_whisper_idle_secs() -> u64 {
    900
}

fn default_whisper_stream_chunk_ms() -> u64 {
    30_000
}

fn default_fork_retire_days() -> u64 {
    7
}

/// Built-in engine retention (per kind) when the config knob is absent.
/// blazar-runtime re-exports this as `engine::KEEP_TAGS` - one source of
/// truth for the default across both crates.
pub const DEFAULT_KEEP_TAGS: usize = 2;

fn default_keep_tags() -> usize {
    DEFAULT_KEEP_TAGS
}

fn default_semantic_ttl_secs() -> u64 {
    600
}

fn default_semantic_threshold() -> f64 {
    0.90
}

fn default_semantic_max_entries() -> usize {
    256
}

/// `[semantic_cache]` - opt-in semantic response cache (R4). The `model`
/// is a registered embedding-capable model used to embed prompts; the
/// cache stores L2-normalized prompt vectors and serves stored responses
/// when cosine similarity meets `threshold` for the same chat model and
/// API key on the same lane.
/// Spawn warm-peg policy - the `[warm_peg]` table. `default` gates every
/// engine that benefits; `sglang`/`llamacpp` override it per engine
/// (`blazar config set warm_peg.sglang false`). Engines outside the
/// pegged set are never pegged regardless of `default`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WarmPeg {
    /// Gate for every engine with a peg lane when no per-engine override
    /// is pinned.
    #[serde(default = "default_true")]
    pub default: bool,
    /// sglang override (its peg blocks spawn by design - set false to
    /// publish Ready as soon as /health flips and let the first request
    /// pay the residual warmup).
    pub sglang: Option<bool>,
    /// llamacpp override (its peg is detached and near-free).
    pub llamacpp: Option<bool>,
    /// mlx override (same JIT class as sglang: the warm peg absorbs
    /// the python cold-boot - set false to publish Ready on /health).
    pub mlx: Option<bool>,
}

impl Default for WarmPeg {
    fn default() -> Self {
        Self {
            default: true,
            sglang: None,
            llamacpp: None,
            mlx: None,
        }
    }
}

impl WarmPeg {
    /// Per-engine resolution: override wins over `default`; engines
    /// without a peg lane are always false.
    #[must_use]
    pub fn enabled_for(&self, kind: &crate::engine_kind::EngineKind) -> bool {
        use crate::engine_kind::EngineKind;
        match kind {
            EngineKind::Sglang => self.sglang.unwrap_or(self.default),
            EngineKind::LlamaCpp => self.llamacpp.unwrap_or(self.default),
            EngineKind::Mlx => self.mlx.unwrap_or(self.default),
            // No peg lane exists for these servers: readiness publishes
            // when the health probe flips (mistralrs), /v1/models first
            // answers (sdcpp, openaihost - the shared serve child's own
            // readiness surface), or the lazy child first boots (whisper -
            // never supervised at all). Piper synthesizes one-shot per
            // request through the CLI and Kokoro's lazy python child is
            // never supervised - nothing stays up to peg on either.
            EngineKind::MistralRs
            | EngineKind::Vllm
            | EngineKind::SdCpp
            | EngineKind::OpenAiHost
            | EngineKind::Whisper
            | EngineKind::Piper
            | EngineKind::Kokoro
            | EngineKind::SpeechCpp => false,
        }
    }
}

/// Per-request engine routing - the `[engine_routing]` table. `manual`
/// (default) keeps today's single-active-engine behavior byte-identical;
/// `auto` picks the serving engine per model at spawn time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EngineRouting {
    /// `auto` (default): each model's spawn routes by format (GGUF ->
    /// llamacpp, safetensors -> sglang/mistral.rs per `policy`) so a
    /// freshly pulled model never hits the wrong-lane 400 out of the
    /// box; `manual`: the daemon's active engine serves everything;
    /// format mismatches keep their teaching error. `auto`: route each
    /// spawn by model format (GGUF -> llamacpp-else-mistral.rs,
    /// safetensors -> sglang-else-mistral.rs).
    #[serde(default)]
    pub mode: RoutingMode,
    /// Route ordering when engines overlap. `quality`/`throughput`
    /// prefer sglang on safetensors (0.612-vs-0.575 quality, 752-vs-509
    /// tok/s conc4); `latency` prefers mistral.rs there (26-vs-73 ms warm
    /// TTFT, 8-vs-92 s cold boot). GGUF stays on llamacpp quant kernels
    /// under every policy until a quant-matched mistral.rs GGUF matrix
    /// row exists. Default `quality` - the same routing the format table
    /// shipped with.
    #[serde(default)]
    pub policy: RoutingPolicy,
    /// Workload-aware policy derivation (default on): when a model's
    /// recorded traffic mix (per-model workload kinds, 30d window) is
    /// strong enough - at least 20 classified requests and one class
    /// holding >= 60% of signalled traffic - the spawn path derives
    /// `latency` for interactive/tool-dominant models and `throughput`
    /// for long-prefill/batch-dominant ones instead of the static
    /// `policy` above. Thin or mixed evidence keeps `policy` (the
    /// derivation never guesses). `false` restores pure static policy
    /// for every model at once. Per-model `engine` pins still win over
    /// any policy, derived or configured.
    #[serde(default = "default_workload_aware")]
    pub workload_aware: bool,
}

impl Default for EngineRouting {
    fn default() -> Self {
        Self {
            mode: RoutingMode::Auto,
            policy: RoutingPolicy::Quality,
            workload_aware: default_workload_aware(),
        }
    }
}

/// `engine_routing.workload_aware` default: ON - the adaptive runtime
/// mandate. Opt-out is the explicit `false` in config.toml.
const fn default_workload_aware() -> bool {
    true
}

/// `[engine_routing]` `mode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum RoutingMode {
    /// Active engine serves everything (byte-identical to pre-router
    /// Blazar) - opt back in with `mode = "manual"`.
    Manual,
    /// Route each spawn by model format - the default: the wrong-lane
    /// 400 on a freshly pulled safetensors model should never happen
    /// out of the box.
    #[default]
    Auto,
}

/// `[batch]` - BLZ-6 disk bounds for the batch/file store. Quotas are
/// opt-in (0 = unlimited, the historical behavior); the retention sweep
/// defaults to the advertised 24h window and only removes terminal
/// batches and orphaned uploads.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BatchLimits {
    /// Stored-bytes cap per key (uploads + outputs; 0 = unlimited).
    /// Open-gateway callers share no principal, so only the global cap
    /// applies when no key is presented.
    #[serde(default)]
    pub max_store_bytes_per_key: u64,
    /// Fleet-wide stored-bytes cap across every key (0 = unlimited).
    #[serde(default)]
    pub max_store_bytes_total: u64,
    /// Per-key cap on non-terminal batches (0 = unlimited).
    #[serde(default)]
    pub max_active_batches_per_key: u32,
    /// Cumulative output-bytes cap per batch (0 = unlimited). The worker
    /// aborts the batch as `failed` once its results file crosses the
    /// cap - a runaway response body can otherwise balloon a modest
    /// input into unbounded disk use.
    #[serde(default)]
    pub max_output_bytes_per_batch: u64,
    /// Seconds a terminal batch (or orphaned upload) survives before
    /// the sweep removes it. Default 24h, matching the advertised
    /// Anthropic retention window.
    #[serde(default = "default_batch_retention_secs")]
    pub retention_secs: u64,
}

impl Default for BatchLimits {
    fn default() -> Self {
        Self {
            max_store_bytes_per_key: 0,
            max_store_bytes_total: 0,
            max_active_batches_per_key: 0,
            max_output_bytes_per_batch: 0,
            retention_secs: default_batch_retention_secs(),
        }
    }
}

fn default_batch_retention_secs() -> u64 {
    24 * 60 * 60
}

/// `[engine_routing]` `policy` - which engine wins when the format
/// overlaps (safetensors is the only weighted fork in v1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum RoutingPolicy {
    /// sglang on safetensors (quality + conc4 evidence); the default.
    #[default]
    Quality,
    /// mistral.rs on safetensors (TTFT + cold-boot evidence).
    Latency,
    Throughput,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SemanticCacheConfig {
    /// Master switch. Never default-on (correctness risk).
    #[serde(default)]
    pub enabled: bool,
    /// Registered model used to embed prompts (must spawn `--embeddings`,
    /// e.g. an embedding GGUF or a `late_chunking` override). Required
    /// when enabled.
    pub model: Option<String>,
    /// Entry lifetime in seconds (per-request `x-blazar-cache-ttl`
    /// overrides, 1..=86400).
    #[serde(default = "default_semantic_ttl_secs")]
    pub ttl_secs: u64,
    /// Cosine similarity gate in (0, 1] (per-request
    /// `x-blazar-cache-threshold` overrides).
    #[serde(default = "default_semantic_threshold")]
    pub threshold: f64,
    /// Maximum entries (LRU eviction past the cap).
    #[serde(default = "default_semantic_max_entries")]
    pub max_entries: usize,
}

impl Default for SemanticCacheConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            model: None,
            ttl_secs: default_semantic_ttl_secs(),
            threshold: default_semantic_threshold(),
            max_entries: default_semantic_max_entries(),
        }
    }
}

/// Shipped `cache_ram_mb` default. Shared with the profile compiler so it
/// can tell "the default met the adaptive cap" (silent auto-tuning) from
/// "a user-pinned budget got clamped" (worth a warning).
pub const DEFAULT_CACHE_RAM_MB: i64 = 8192;

impl Default for Config {
    // A flat literal of every knob's default: one line each beats
    // splitting across helper fns that hide the table.
    #[allow(clippy::too_many_lines)]
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 11435,
            allow_unauthenticated_remote: false,
            legacy_open_records: true,
            pools_ops_persist: false,
            reserve_budgets: false,
            reserve_default_tokens: 1024,
            gemini_translate: true,
            default_ctx: 16384,
            idle_sleep_secs: 300,
            cpu_range: String::new(),
            cpu_mask: String::new(),
            cpu_mask_batch: String::new(),
            cpu_range_batch: String::new(),
            cpu_strict_batch: false,
            poll: 0,
            reasoning_format: String::new(),
            idle_timeout_secs: 1800,
            max_loaded_models: 0,
            child_transport: "tcp".to_string(),
            child_auth: None,
            child_webui: false,
            autotune: None,
            log_level: None,
            update_channel: UpdateChannel::default(),
            engine_asset: "auto".to_string(),
            download_connections: 8,
            download_speed_limit_mb: 0.0,
            router_max_models: 0,
            late_chunking_max_tokens: default_late_chunking_max_tokens(),
            session_keep_secs: default_session_keep_secs(),
            whisper_idle_secs: default_whisper_idle_secs(),
            whisper_stream_chunk_ms: default_whisper_stream_chunk_ms(),
            whisper_vad_model: None,
            whisper_extra_args: None,
            whisper_beam_size: None,
            whisper_best_of: None,
            whisper_entropy_thold: None,
            whisper_logprob_thold: None,
            whisper_word_thold: None,
            whisper_dtw: false,
            whisper_diarize: false,
            whisper_tinydiarize: false,
            whisper_vad_threshold: None,
            whisper_vad_min_speech_duration_ms: None,
            whisper_vad_min_silence_duration_ms: None,
            sdcpp_qwen_prefix_cache_type: None,
            capability_registry_url: None,
            capability_registry_pubkey: None,
            capability_lane_auto_install: true,
            fork_retire_days: default_fork_retire_days(),
            fork_retire_hand_built: false,
            keep_tags: default_keep_tags(),
            semantic_cache: SemanticCacheConfig::default(),
            batch: BatchLimits::default(),
            remote_fallback: default_remote_fallback(),
            devices: Vec::new(),
            engine_check_secs: default_engine_check_secs(),
            mistralrs_pa_memory_fraction: None,
            mistralrs_paged_attn: None,
            mistralrs: MistralrsTuning::default(),
            sglang: SglangTuning::default(),
            mlx: MlxTuning::default(),
            vllm: VllmTuning::default(),
            kv: KvSection::default(),
            spec: "auto".to_string(),
            spec_autopull: false,
            spec_auto_ngram: true,
            spec_auto_manage: true,
            spec_default: false,
            ubatch_auto: false,
            lazy_mode: "auto".to_string(),
            server_tools: None,
            server_tools_runtime: None,
            mcp_servers_config: None,
            mcp_servers_json: None,
            cache_reuse: 0,
            keys: Vec::new(),
            failover: Vec::new(),
            model_pools: Vec::new(),
            mcp: Vec::new(),
            mcp_default: None,
            mcp_max_request_secs: default_mcp_max_request_secs(),
            rpc_servers: String::new(),
            cache_ram_mb: DEFAULT_CACHE_RAM_MB,
            slots: default_slots(),
            deterministic: false,
            deterministic_isolate: false,
            slot_prompt_similarity: 0.0,
            sentinel: true,
            preemption: default_preemption(),
            preempt_after_ms: default_preempt_after_ms(),
            sentinel_stall_secs: 30,
            child_header_timeout_secs: 120,
            admission_drain_secs: 30,
            sdcpp_child_header_timeout_secs: 900,
            sdcpp_cache_mode: None,
            sdcpp_flash_attention: true,
            sdcpp_vae_tiling: false,
            sdcpp_rpc_servers: Vec::new(),
            sdcpp_sage_attn: false,
            sdcpp_cache_option: None,
            sdcpp_max_vram: None,
            sdcpp_params_backend: None,
            sdcpp_split_mode: None,
            sdcpp_tae: None,
            sdcpp_conditioning_cache_size: None,
            sdcpp_model_args: None,
            sdcpp_extra_args: None,
            sdcpp_tensor_type_rules: None,
            sdcpp_control_net: None,
            sdcpp_ip_adapter: None,
            sdcpp_clip_vision: None,
            sdcpp_motion_module: None,
            sdcpp_photo_maker: None,
            sdcpp_pulid_weights: None,
            sdcpp_upscale_model: None,
            sdcpp_lora_model_dir: None,
            sdcpp_hires_upscalers_dir: None,
            sdcpp_embd_dir: None,
            sdcpp_audio_encoder: None,
            sdcpp_high_noise_diffusion_model: None,
            sdcpp_uncond_diffusion_model: None,
            sdcpp_backend: None,
            media_job_wait_secs: 900,
            sentinel_enforce: false,
            audit_log: true,
            tls_cert: String::new(),
            tls_key: String::new(),
            cors_origins: Vec::new(),
            otlp_endpoint: String::new(),
            otlp_service: String::new(),
            remotes: Vec::new(),
            reasoning_prm: None,
            reasoning_verifier: None,
            code_checker: None,
            adaptive: AdaptiveConfig::default(),
            cache_type: String::new(),
            cache_type_k: String::new(),
            cache_type_v: String::new(),
            prompt_recipe: default_prompt_recipe(),
            decode_policy: default_decode_policy(),
            raw_lane_max_tokens: 2048,
            kv_unified: None,
            kv_unified_per_slot: 0,
            swa_full: false,
            ctx_checkpoints: 0,
            offline: true,
            moe_cache_mib: 0,
            moe_cache_cpu_share: 0.0,
            no_kv_offload: false,
            load_mode: String::new(),
            spawn_mem_guard: true,
            session_bank: true,
            fleet_enabled: true,
            fleet_heartbeat_secs: 15,
            fleet_ttl_secs: 45,
            fleet_token: String::new(),
            fleet_open: false,
            fleet_contribute_join: None,
            discovery_enabled: false,
            discovery_port: default_discovery_port(),
            agent_port: default_agent_port(),
            agent_policy: default_agent_policy(),
            singleflight: false,
            prompt_preflight: true,
            spec_cache: true,
            warm_peg: WarmPeg::default(),
            engine_routing: EngineRouting::default(),
            model_load_timeout_secs: None,
            ctx_extend: 0.0,
            cpu_moe_n: 0,
            cpu_ffn_n: 0,
            override_tensor: Vec::new(),
            agent: false,
            model_overrides: BTreeMap::new(),
            engine_env: BTreeMap::new(),
            sessions: true,
            router: false,
            spec_draft_cpu_range: String::new(),
            spec_draft_cpu_strict: false,
            spec_draft_device: String::new(),
            spec_draft_ngl: String::new(),
            spec_draft_threads: 0,
            spec_draft_n_ubatch: 0,
            spec_draft_n_min: 0,
            spec_draft_p_min: None,
            spec_draft_p_split: None,
            spec_draft_poll: None,
            spec_draft_prio: 0,
            spec_draft_prio_batch: 0,
            spec_draft_poll_batch: None,
            spec_draft_cpu_strict_batch: false,
            spec_draft_cpu_mask: String::new(),
            spec_draft_cpu_mask_batch: String::new(),
            spec_draft_threads_batch: 0,
            spec_draft_type_k: String::new(),
            spec_draft_type_v: String::new(),
            spec_draft_override_tensor: Vec::new(),
            spec_draft_n_cpu_moe: 0,
            spec_draft_cpu_moe: false,
            spec_draft_backend_sampling: true,
            adaptive_decay: 0,
            adaptive_target: 0.0,
            ngram_size_m: 0,
            ngram_size_n: 0,
            ngram_min_hits: 0,
            ngram_mod_n_match: 0,
            ngram_mod_n_max: 0,
            ngram_mod_n_min: 0,
            reasoning_budget: default_reasoning_budget(),
            reasoning_budget_message: String::new(),
            reasoning_effort: String::new(),
            reasoning: String::new(),
            reasoning_preserve: None,
            image_max_tokens: 0,
            image_min_tokens: 0,
            mtmd_batch_max_tokens: 0,
            mmproj_offload: true,
            mmproj_auto: true,
            mmproj_device: String::new(),
            media_path: None,
            embd_normalize: 0,
            yarn_orig_ctx: 0,
            yarn_ext_factor: default_yarn_ext_factor(),
            yarn_attn_factor: 0.0,
            yarn_beta_fast: 0.0,
            yarn_beta_slow: 0.0,
            rope_freq_base: None,
            rope_freq_scale: None,
            checkpoint_min_step: None,
            cpu_strict: false,
            prio: 0,
            prio_batch: 0,
            poll_batch: None,
            threads_http: 0,
            sse_ping_interval: None,
            server_timeout_secs: None,
            chat_template_kwargs: None,
            cont_batching: None,
            cache_prompt: None,
            prefill_assistant: None,
            skip_chat_parsing: None,
            flash_attention: None,
            reuse_port: false,
            lora_init_without_apply: false,
            warmup: true,
            mmproj_policy: None,
            repack: true,
            cache_idle_slots: true,
            lookup_cache_static: None,
            lookup_cache_dynamic: None,
            predictive_preload: false,
            preload: Vec::new(),
            warm_on_pull: false,
            idle_ram_warm: true,
            adaptive_slots: true,
            slots_policy: SlotsPolicy::Demand,
            adaptive_decode_gate: true,
            no_host: false,
            op_offload: None,
            keep_tokens: 0,
            override_kv: Vec::new(),
            control_vectors: Vec::new(),
            control_vectors_scaled: Vec::new(),
            control_vector_layer_range: String::new(),
            tensor_preset: String::new(),
            pii_scrub: true,
            video_ffmpeg_dir: String::new(),
            video_fps: 0.0,
            video_timestamp_interval: 0.0,
            numa: String::new(),
            check_tensors: false,
            context_shift: false,
            samplers: String::new(),
            logit_bias: Vec::new(),
            ignore_eos: false,
            batch_size: 0,
            ubatch_size: 0,
            threads_batch: 0,
            main_gpu: -1,
            split_mode: String::new(),
            tensor_split: String::new(),
            models_autoload: None,
        }
    }
}

impl fmt::Display for Config {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}",
            toml::to_string_pretty(self).map_err(|_| fmt::Error)?
        )
    }
}

/// Persist a `config.toml` body safely. Every config write path routes
/// through here so nothing can lose user settings silently:
/// - previous file backed up to `config.toml.bak-<unix-ms>` (5 newest
///   kept, older pruned) - an uninstall/reinstall cycle or operator
///   mistake is recoverable;
/// - write is temp-file + atomic rename (a crash mid-write never leaves
///   a truncated config behind);
/// - the temp name is unique per writer, so concurrent writers (CLI vs
///   daemon, parallel CLIs) never steal each other's rename;
/// - copy and rename retry on Windows sharing violations: a concurrent
///   writer, antivirus, or the search indexer can briefly hold the file
///   open, and unlike POSIX rename, Windows refuses the replace while
///   that lasts (live case: 8 parallel writers on windows-latest CI).
pub fn persist_config(path: &std::path::Path, body: &str) -> CoreResult<()> {
    static WRITE_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = WRITE_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if path.exists() {
        let ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_millis());
        if let Some(dir) = path.parent() {
            let mut baks: Vec<_> = std::fs::read_dir(dir)?
                .filter_map(std::result::Result::ok)
                .filter(|e| {
                    e.file_name()
                        .to_string_lossy()
                        .starts_with("config.toml.bak-")
                })
                .collect();
            // Timestamp names sort lexically = chronologically.
            baks.sort_by_key(std::fs::DirEntry::file_name);
            while baks.len() >= 5 {
                let _ = std::fs::remove_file(baks.remove(0).path());
            }
        }
        // Backup name is unique per writer: two writers inside the same
        // millisecond would otherwise copy into the SAME backup path and
        // the loser dies with a Windows sharing violation on the open.
        let bak = path.with_file_name(format!("config.toml.bak-{ms}.{}.{seq}", std::process::id()));
        if let Err(e) = retry_on_transient_fs(|| std::fs::copy(path, &bak)) {
            // Two distinct benign outcomes, both observed on loaded CI:
            //  (1) APFS lookup race - copyfile re-resolves the source path
            //      internally; a concurrent atomic rename(tmp -> path)
            //      inside that window fails with ENOENT while the path
            //      exists both before and after. Retrying above resolves
            //      it; only a NotFound that SURVIVES the bounded retries
            //      can be a real vanish.
            //  (2) genuine vanish - concurrent rotation retired the source
            //      for good. The body write below is the authoritative
            //      operation and recreates the target, so a vanished-source
            //      backup is vacuous - same philosophy as the armor guard
            //      below. Anything else is a real failure.
            if e.kind() == std::io::ErrorKind::NotFound && !path.exists() {
                // vacuous: source rotated away; skip the backup
            } else {
                return Err(std::io::Error::new(
                    e.kind(),
                    format!(
                        "config backup copy {} -> {}: {e}",
                        path.display(),
                        bak.display()
                    ),
                )
                .into());
            }
        }
        // fs::copy duplicates the permission bits, so a backup of a
        // previously-loose config would keep the loose mode (BLZ-4):
        // re-armor every backup explicitly. A concurrent writer's prune
        // may remove THIS backup first - a stalled writer's timestamp
        // makes it sort oldest - and a pruned backup has nothing left
        // to armor: NotFound there is vacuous completion, not failure.
        if let Err(e) = restrict_to_owner(&bak)
            && bak.exists()
        {
            return Err(e);
        }
    }
    // Unique-per-writer temp name. A FIXED name makes two concurrent
    // writers race on write+rename - the loser's rename finds the temp
    // already consumed and dies with a spurious io ENOENT (live case:
    // three parallel `blazar upgrade` CLIs creating the config on a
    // fresh HOME, e.g. CI; also CLI-vs-daemon key rotation). The pid
    // separates processes, the counter separates writers inside one.
    // A crashed writer can orphan its temp; the residue is bounded and
    // a later same-pid writer harmlessly overwrites it.
    let name = path
        .file_name()
        .map_or_else(|| "config".into(), |n| n.to_string_lossy().into_owned());
    let tmp = path.with_file_name(format!("{name}.tmp-write.{}.{seq}", std::process::id()));
    std::fs::write(&tmp, body).map_err(|e| {
        std::io::Error::new(e.kind(), format!("config write {}: {e}", tmp.display()))
    })?;
    // The persisted TOML carries `[[keys]]` bearer secrets: the temp is
    // armed owner-only BEFORE the rename so the final inode (rename
    // preserves the temp's mode) never depends on umask (BLZ-4).
    restrict_to_owner(&tmp)?;
    retry_on_sharing_violation(|| std::fs::rename(&tmp, path)).map_err(|e| {
        std::io::Error::new(
            e.kind(),
            format!("config rename {} -> {}: {e}", tmp.display(), path.display()),
        )
    })?;
    Ok(())
}

/// Owner-only (0600) permission for credential-bearing files (BLZ-4).
/// Unix-only and fallible on purpose: a silent chmod failure would be a
/// hidden privacy regression on the secrets file, so callers propagate
/// it. Windows relies on user-profile ACLs and takes the no-op.
#[cfg(unix)]
fn restrict_to_owner(path: &std::path::Path) -> CoreResult<()> {
    use std::os::unix::fs::PermissionsExt;
    let mut perms = std::fs::metadata(path)?.permissions();
    perms.set_mode(0o600);
    std::fs::set_permissions(path, perms)?;
    Ok(())
}

// Unix-less builds have no mode bits to strip, so this arm is always
// `Ok` (clippy would flag the wrapper as unnecessary); the uniform
// `CoreResult` keeps every call site platform-agnostic.
#[cfg(not(unix))]
#[cfg_attr(not(unix), allow(clippy::unnecessary_wraps))]
fn restrict_to_owner(_path: &std::path::Path) -> CoreResult<()> {
    Ok(())
}

/// Windows refuses to replace or copy a file that another holder (a
/// concurrent writer, antivirus, search indexer) still has open,
/// reporting `ERROR_SHARING_VIOLATION`. On every other OS error code 32
/// means something else entirely (EPIPE on Linux) and must not be
/// retried, so the check only ever matches on Windows.
fn is_sharing_violation(err: &std::io::Error) -> bool {
    #[cfg(windows)]
    {
        err.raw_os_error() == Some(32)
    }
    #[cfg(not(windows))]
    {
        let _ = err;
        false
    }
}

/// Bounded retry for transient filesystem states: Windows sharing locks
/// (antivirus/indexer/concurrent writers hold the file open) plus ENOENT
/// lookup races on copy-style syscalls under concurrent atomic replaces
/// (observed on APFS CI). At most 8 attempts with linear backoff (10ms
/// step, ~360ms total worst case), then the last error surfaces
/// unchanged - loud, never a silent give-up.
fn retry_on_transient_fs<T>(mut op: impl FnMut() -> std::io::Result<T>) -> std::io::Result<T> {
    const MAX_ATTEMPTS: u32 = 8;
    let mut attempt = 0;
    loop {
        attempt += 1;
        match op() {
            Ok(v) => return Ok(v),
            Err(e) => {
                let transient =
                    is_sharing_violation(&e) || e.kind() == std::io::ErrorKind::NotFound;
                if transient && attempt < MAX_ATTEMPTS {
                    std::thread::sleep(std::time::Duration::from_millis(10 * u64::from(attempt)));
                } else {
                    return Err(e);
                }
            }
        }
    }
}

/// Bounded retry for transient Windows sharing locks: at most 8 attempts
/// with linear backoff (10ms step, ~360ms total worst case), then the
/// last error surfaces unchanged - loud, never a silent give-up.
fn retry_on_sharing_violation<T>(mut op: impl FnMut() -> std::io::Result<T>) -> std::io::Result<T> {
    const MAX_ATTEMPTS: u32 = 8;
    let mut attempt = 0;
    loop {
        attempt += 1;
        match op() {
            Ok(v) => return Ok(v),
            Err(e) if is_sharing_violation(&e) && attempt < MAX_ATTEMPTS => {
                std::thread::sleep(std::time::Duration::from_millis(10 * u64::from(attempt)));
            }
            Err(e) => return Err(e),
        }
    }
}

/// Optional hierarchy: config sections that alias flat root keys. A config
/// may group keys under these tables (`[gateway]` ...) instead of the flat
/// root; the loader hoists them back to root before deserializing, so the
/// flat spelling stays the canonical form (`to_toml` always writes flat).
/// Membership is an exact allowlist - a key under a section that is not
/// listed here fails loud with the section's members, instead of silently
/// ignoring the typo.
const SECTION_FIELDS: &[(&str, &[&str])] = &[
    (
        "gateway",
        &[
            "host",
            "port",
            "allow_unauthenticated_remote",
            "legacy_open_records",
            "pools_ops_persist",
            "reserve_budgets",
            "reserve_default_tokens",
            "log_level",
            "no_host",
            "cors_origins",
            "tls_cert",
            "tls_key",
            "sse_ping_interval",
            "server_timeout_secs",
            "audit_log",
            "gemini_translate",
        ],
    ),
    (
        "routing",
        &[
            "engine_routing",
            "router",
            "router_max_models",
            "failover",
            "remote_fallback",
            "cache_reuse",
        ],
    ),
    (
        "resources",
        &[
            "default_ctx",
            "max_loaded_models",
            "idle_sleep_secs",
            "idle_timeout_secs",
            "cache_ram_mb",
            "cpu_range",
            "numa",
        ],
    ),
    (
        "speculative",
        &[
            "spec",
            "spec_autopull",
            "spec_auto_ngram",
            "spec_auto_manage",
            "spec_draft_cpu_range",
            "spec_draft_cpu_strict",
            "spec_draft_cpu_strict_batch",
            "spec_draft_device",
            "spec_draft_ngl",
            "spec_draft_n_ubatch",
            "spec_draft_threads",
            "spec_draft_threads_batch",
            "spec_draft_p_min",
            "spec_draft_p_split",
            "spec_draft_poll",
            "spec_draft_poll_batch",
            "spec_draft_prio",
            "spec_draft_prio_batch",
            "spec_draft_type_k",
            "spec_draft_type_v",
            "spec_draft_override_tensor",
            "spec_draft_n_cpu_moe",
            "spec_draft_cpu_moe",
            "spec_draft_backend_sampling",
        ],
    ),
    (
        "diffusion",
        &[
            "sdcpp_child_header_timeout_secs",
            "sdcpp_audio_encoder",
            "sdcpp_backend",
            "sdcpp_cache_mode",
            "sdcpp_cache_option",
            "sdcpp_clip_vision",
            "sdcpp_conditioning_cache_size",
            "sdcpp_control_net",
            "sdcpp_embd_dir",
            "sdcpp_extra_args",
            "sdcpp_flash_attention",
            "sdcpp_high_noise_diffusion_model",
            "sdcpp_hires_upscalers_dir",
            "sdcpp_ip_adapter",
            "sdcpp_lora_model_dir",
            "sdcpp_max_vram",
            "sdcpp_model_args",
            "sdcpp_motion_module",
            "sdcpp_params_backend",
            "sdcpp_photo_maker",
            "sdcpp_pulid_weights",
            "sdcpp_qwen_prefix_cache_type",
            "sdcpp_rpc_servers",
            "sdcpp_sage_attn",
            "sdcpp_split_mode",
            "sdcpp_tae",
            "sdcpp_tensor_type_rules",
            "sdcpp_uncond_diffusion_model",
            "sdcpp_upscale_model",
            "sdcpp_vae_tiling",
        ],
    ),
    (
        "whisper",
        &[
            "whisper_idle_secs",
            "whisper_stream_chunk_ms",
            "whisper_vad_model",
            "whisper_extra_args",
            "whisper_beam_size",
            "whisper_best_of",
            "whisper_entropy_thold",
            "whisper_logprob_thold",
            "whisper_word_thold",
            "whisper_dtw",
            "whisper_diarize",
            "whisper_tinydiarize",
            "whisper_vad_threshold",
            "whisper_vad_min_speech_duration_ms",
            "whisper_vad_min_silence_duration_ms",
        ],
    ),
    (
        "vision",
        &[
            "image_max_tokens",
            "image_min_tokens",
            "mtmd_batch_max_tokens",
            "mmproj_auto",
            "mmproj_device",
            "mmproj_offload",
            "mmproj_policy",
        ],
    ),
    (
        "yarn",
        &[
            "yarn_orig_ctx",
            "yarn_ext_factor",
            "yarn_attn_factor",
            "yarn_beta_fast",
            "yarn_beta_slow",
        ],
    ),
    (
        "reasoning",
        &[
            "reasoning",
            "reasoning_format",
            "reasoning_budget",
            "reasoning_budget_message",
            "reasoning_effort",
            "reasoning_preserve",
        ],
    ),
    ("observability", &["otlp_endpoint", "otlp_service"]),
];

/// Hoist known section tables (see [`SECTION_FIELDS`]) to their flat root
/// keys. Unknown tables pass through untouched; a non-table value under a
/// known section name is likewise left for the deserializer to judge. The
/// same key at root AND inside its section is ambiguous and refused;
/// sections are removed once hoisted, so the pass is idempotent.
fn flatten_hierarchy(table: &mut toml::Table) -> CoreResult<()> {
    for (section, members) in SECTION_FIELDS {
        // Only a table under a known section name participates; anything
        // else (missing, scalar, array) is left for the deserializer to
        // judge under the existing rules.
        if !table.get(*section).is_some_and(toml::Value::is_table) {
            continue;
        }
        let Some(entries) = table.remove(*section).and_then(|v| v.as_table().cloned()) else {
            continue;
        };
        for (key, value) in entries {
            if !members.contains(&key.as_str()) {
                let home = SECTION_FIELDS
                    .iter()
                    .find(|(_, ms)| ms.contains(&key.as_str()))
                    .map(|(s, _)| format!(" (it belongs to [{s}])"))
                    .unwrap_or_default();
                let listed = members.join(", ");
                return Err(CoreError::Config(format!(
                    "[{section}] does not accept {key:?}{home} - members: {listed}"
                )));
            }
            if table.contains_key(&key) {
                return Err(CoreError::Config(format!(
                    "{key} is set both at the root and inside [{section}] - keep one spelling"
                )));
            }
            table.insert(key, value);
        }
    }
    Ok(())
}

impl Config {
    /// Whether the daemon's background autotune scan (`advise` posture)
    /// is on. `off`/unset = no background optimization work at all.
    #[must_use]
    pub fn autotune_advise(&self) -> bool {
        self.autotune.as_deref() == Some("advise")
    }

    /// Whether the daemon's scheduled spec-race loop is on. Implies the
    /// advise scan too - racing without recording findings would hide
    /// half the loop's value. The race itself is idle-gated and
    /// aborts mid-flight when real traffic returns.
    #[must_use]
    pub fn autotune_scheduled(&self) -> bool {
        self.autotune.as_deref() == Some("scheduled")
    }

    /// Load config from `<config_dir>/config.toml`, creating it with defaults
    /// if absent. Then apply `BLAZAR_*` env overrides.
    pub fn load(dirs: &BlazarDirs) -> CoreResult<Self> {
        let path = dirs.config_file();
        let cfg = if path.exists() {
            let raw = std::fs::read_to_string(&path)?;
            Self::from_toml(&raw)?
        } else {
            let cfg = Self::default();
            std::fs::create_dir_all(&dirs.config_dir)?;
            persist_config(&path, &cfg.to_toml()?)?;
            cfg
        };
        cfg.with_env_overrides()
    }

    pub fn from_toml(raw: &str) -> CoreResult<Self> {
        // One-click upgrade: the removed flat `api_keys` list migrates
        // IN MEMORY (no file write - side-effect-free load), loudly.
        // `blazar migrate` persists the canonical form; installers and
        // self-upgrade call it. Every entry keeps its secret as an
        // unscoped admin key: same bearer power, nothing silently lost.
        let probe: toml::Table =
            toml::from_str(raw).map_err(|e| CoreError::Config(format!("parse: {e}")))?;
        let migrating = probe.contains_key("api_keys");
        let user_table = if migrating {
            let legacy = probe
                .get("api_keys")
                .and_then(|v| v.as_array())
                .cloned()
                .unwrap_or_default();
            let mut table = probe.clone();
            table.remove("api_keys");
            flatten_hierarchy(&mut table)?;
            let mut cfg = Self::deserialize_with_defaults(&table)?;
            cfg.keys = legacy
                .iter()
                .enumerate()
                .filter_map(|(i, v)| {
                    v.as_str().map(str::to_string).map(|key| ApiKey {
                        name: format!("migrated-{i}"),
                        key,
                        ..ApiKey::default()
                    })
                })
                .collect();
            tracing::warn!(
                target: "blazar::config",
                "legacy api_keys migrated to [[keys]] ({} key(s), in memory) - persist with `blazar migrate`",
                cfg.keys.len()
            );
            return cfg.validate().map(|()| cfg);
        } else {
            // Removed knobs strip IN MEMORY (same contract as the
            // api_keys migration above): an old config line must never
            // lock the whole daemon out with an unknown-field error
            // after an upgrade - while genuinely-unknown keys (typos)
            // still fail loud.
            let stripped = Self::strip_removed_knobs(raw)?;
            let mut user_table =
                toml::from_str(&stripped).map_err(|e| CoreError::Config(format!("parse: {e}")))?;
            flatten_hierarchy(&mut user_table)?;
            user_table
        };
        let cfg = Self::deserialize_with_defaults(&user_table)?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Deserialize a user table onto the documented defaults: keys the
    /// user wrote win; keys they omitted inherit `Config::default()` -
    /// never a serde zero-value. The struct carries field-level plain
    /// `#[serde(default)]` (needed so `deny_unknown_fields` tolerates
    /// partial files), but a plain field default silently overrides the
    /// container-level `#[serde(default)]` with `false`/`0`/`None` -
    /// live receipt 2026-09-29: a minimal `port = N` sandbox config ran
    /// the whole daemon with `adaptive_slots` silently OFF (reshape
    /// campaign, zero adoptions under 8-stream load). Merging over the
    /// serialized default restores the documented semantics for every
    /// omitted key at once and stays correct as fields are added.
    fn deserialize_with_defaults(user: &toml::Table) -> CoreResult<Self> {
        let mut base = toml::Value::try_from(Config::default())
            .map_err(|e| CoreError::Config(format!("serialize defaults: {e}")))?;
        let base_table = base
            .as_table_mut()
            .ok_or_else(|| CoreError::Config("defaults must serialize to a table".into()))?;
        merge_user_over_defaults(base_table, user);
        let cfg: Config = base
            .try_into()
            .map_err(|e| CoreError::Config(format!("parse: {e}")))?;
        Ok(cfg)
    }

    /// Config knobs deleted by policy (removed outright, no compatibility shims). Each entry
    /// is stripped at load with a warning instead of hard-failing the whole
    /// config - an upgraded binary must never lock the daemon out over a
    /// line the user never touched. Unknown keys NOT in this list stay hard
    /// errors (typo catching).
    const REMOVED_KNOBS: &[&str] = &["auto_restart_engine_switch"];

    /// Strip [`REMOVED_KNOBS`] from a raw config document, warning once per
    /// stripped key PER PROCESS (a REPL turn loads the config more than
    /// once - daemon base + profile - and the user must not see the same
    /// hygiene line twice at the prompt). Parse errors still surface (the
    /// document must be valid TOML before stripping).
    fn strip_removed_knobs(raw: &str) -> CoreResult<String> {
        static WARNED: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
        let mut table: toml::Table =
            toml::from_str(raw).map_err(|e| CoreError::Config(format!("parse: {e}")))?;
        let mut removed: Vec<&str> = Vec::new();
        for knob in Self::REMOVED_KNOBS {
            if table.remove(*knob).is_some() {
                removed.push(knob);
            }
        }
        if removed.is_empty() {
            return Ok(raw.to_string());
        }
        let mut warned = WARNED
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let fresh: Vec<&str> = removed
            .iter()
            .filter(|k| !warned.iter().any(|w| w == *k))
            .copied()
            .collect();
        if !fresh.is_empty() {
            tracing::warn!(
                target: "blazar::config",
                "removed knob(s) ignored: {} - deleted in this version; persist the canonical form with `blazar migrate`",
                fresh.join(", ")
            );
            warned.extend(fresh.iter().map(|k| (*k).to_string()));
        }
        toml::to_string(&table).map_err(|e| CoreError::Config(format!("serialize: {e}")))
    }

    pub fn to_toml(&self) -> CoreResult<String> {
        toml::to_string_pretty(self).map_err(|e| CoreError::Config(format!("serialize: {e}")))
    }

    /// Overlay for a model: exact name match only. Overlays are validated at
    /// parse time (`deny_unknown_fields`), so no re-validation here.
    #[must_use]
    pub fn overlay_for(&self, model: &str) -> ModelOverride {
        self.model_overrides.get(model).cloned().unwrap_or_default()
    }

    /// Effective ctx for a model: overlay wins over global default.
    #[must_use]
    pub fn effective_ctx(&self, model: &str) -> u32 {
        let o = self.overlay_for(model);
        o.ctx.unwrap_or(self.default_ctx)
    }

    /// Effective late-chunking mode for a model: overlay wins (default off).
    #[must_use]
    pub fn effective_late_chunking(&self, model: &str) -> bool {
        self.overlay_for(model).late_chunking.unwrap_or(false)
    }

    /// Effective `--rpc` server list for a model (C6): a non-empty
    /// overlay replaces the global list; empty/absent inherits it.
    #[must_use]
    pub fn effective_rpc_servers(&self, model: &str) -> &str {
        // Borrow the stored overlay (overlay_for returns an owned clone -
        // borrowing that temporary would dangle).
        let overlay = self
            .model_overrides
            .get(model)
            .and_then(|o| o.rpc_servers.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        overlay.unwrap_or(self.rpc_servers.trim())
    }

    /// Knobs a hot reload CANNOT apply to a running daemon, by name.
    ///
    /// Two classes land here:
    /// 1. bind-time knobs consumed once at startup (`host`, `port`,
    ///    `tls_cert`, `tls_key`, `log_level` - the tracing filter is
    ///    installed before the runtime exists);
    /// 2. knobs baked into long-lived objects at construction
    ///    (`child_transport` decides each child's endpoint style at
    ///    spawn-planning time, `failover`/`mcp`/`sentinel`/`audit_log`
    ///    build registries and background tasks in `AppState::new`).
    ///
    /// Everything else is read per-request/per-spawn, so swapping the
    /// config live applies it at the next read. The reload surface
    /// reports this list verbatim so an operator knows exactly what
    /// still needs a restart - never a silent partial apply.
    #[must_use]
    /// Parsed `agent_policy` (validated at load, so this never misses).
    pub fn agent_policy(&self) -> AgentPolicy {
        if self.agent_policy == "token" {
            AgentPolicy::Token
        } else {
            AgentPolicy::AskOwner
        }
    }

    #[must_use]
    pub fn cold_only_diff(old: &Config, new: &Config) -> Vec<String> {
        let mut cold = Vec::new();
        let mut push_if = |differs: bool, knob: &str| {
            if differs {
                cold.push(knob.to_string());
            }
        };
        push_if(old.host != new.host, "host");
        push_if(old.port != new.port, "port");
        push_if(old.tls_cert != new.tls_cert, "tls_cert");
        push_if(old.tls_key != new.tls_key, "tls_key");
        push_if(old.log_level != new.log_level, "log_level");
        push_if(
            old.child_transport != new.child_transport,
            "child_transport",
        );
        push_if(old.failover != new.failover, "failover");
        push_if(old.mcp != new.mcp, "mcp");
        push_if(old.mcp_default != new.mcp_default, "mcp_default");
        push_if(
            old.mcp_max_request_secs != new.mcp_max_request_secs,
            "mcp_max_request_secs",
        );
        push_if(old.sentinel != new.sentinel, "sentinel");
        push_if(old.preemption != new.preemption, "preemption");
        push_if(
            old.preempt_after_ms != new.preempt_after_ms,
            "preempt_after_ms",
        );
        push_if(
            old.sentinel_stall_secs != new.sentinel_stall_secs,
            "sentinel_stall_secs",
        );
        push_if(old.audit_log != new.audit_log, "audit_log");
        push_if(
            old.fleet_contribute_join != new.fleet_contribute_join,
            "fleet_contribute_join",
        );
        cold
    }

    /// Effective `--tensor-split` ratios for a model (C6): a non-empty
    /// overlay replaces the global value; empty/absent inherits it.
    #[must_use]
    pub fn effective_tensor_split(&self, model: &str) -> &str {
        // Same borrow discipline as effective_rpc_servers: borrow the
        // stored overlay, not overlay_for's owned clone.
        let overlay = self
            .model_overrides
            .get(model)
            .and_then(|o| o.tensor_split.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        overlay.unwrap_or(self.tensor_split.trim())
    }

    /// True when the RAW text still carries legacy `api_keys` (needs
    /// `blazar migrate` to persist the canonical form).
    #[must_use]
    pub fn raw_has_legacy_keys(raw: &str) -> bool {
        toml::from_str::<toml::Table>(raw).is_ok_and(|t| t.contains_key("api_keys"))
    }

    /// Config pins whose value mirrors a RETIRED default: the file was
    /// written when the old value was the default, the default has
    /// since changed, and the pin now silently keeps the old behavior.
    /// Returns one human-readable line per offending pin (empty = none)
    /// for `blazar doctor` to surface as a WARN - a deliberate pin is
    /// legitimate, the point is visibility.
    ///
    /// MAINTENANCE CONTRACT: whenever a default value changes, add a
    /// check here naming the knob, the retired value and the new
    /// default (both global and `model_overrides` spellings when the
    /// knob has an overlay field).
    #[must_use]
    pub fn retired_default_pins(&self) -> Vec<String> {
        let mut pins = Vec::new();
        if self.cache_reuse == 256 {
            pins.push("cache_reuse = 256 (a retired default; current default: 0)".to_string());
        }
        if self.spec == "off" {
            pins.push("spec = \"off\" (a retired default; current default: \"auto\")".to_string());
        }
        for (model, overlay) in &self.model_overrides {
            if overlay.spec.as_deref() == Some("off") {
                pins.push(format!(
                    "model_overrides.\"{model}\".spec = \"off\" (a retired default; current default: \"auto\")"
                ));
            }
        }
        pins
    }

    fn validate_keys(&self) -> CoreResult<()> {
        for (i, k) in self.keys.iter().enumerate() {
            if k.name.trim().is_empty() {
                return Err(CoreError::Config(format!(
                    "keys[{i}]: name must not be empty"
                )));
            }
            if k.key.trim().is_empty() {
                return Err(CoreError::Config(format!(
                    "keys[{}]: key secret must not be empty (generate with `blazar keys add {}`)",
                    i, k.name
                )));
            }
        }
        let mut names: Vec<&str> = self.keys.iter().map(|k| k.name.as_str()).collect();
        let n = names.len();
        names.sort_unstable();
        names.dedup();
        if names.len() != n {
            return Err(CoreError::Config(
                "keys: duplicate name - each key needs a unique name".to_string(),
            ));
        }
        let mut secrets: Vec<&str> = self.keys.iter().map(|k| k.key.as_str()).collect();
        let s = secrets.len();
        secrets.sort_unstable();
        secrets.dedup();
        if secrets.len() != s {
            return Err(CoreError::Config(
                "keys: duplicate key secret - regenerate one of them".to_string(),
            ));
        }
        Ok(())
    }

    /// Effective `kv_unified`: overlay beats global; None = engine default.
    #[must_use]
    pub fn effective_kv_unified(&self, model: &str) -> Option<bool> {
        self.model_overrides
            .get(model)
            .and_then(|o| o.kv_unified)
            .or(self.kv_unified)
    }

    /// Effective `offline`: overlay beats global. The gateway pins
    /// local-model children network-isolated unless explicitly opted
    /// out - a child that never needs the network cannot leak through
    /// one that does.
    #[must_use]
    pub fn effective_offline(&self, model: &str) -> bool {
        self.model_overrides
            .get(model)
            .and_then(|o| o.offline)
            .unwrap_or(self.offline)
    }

    /// Effective `--moe-cache-mib` expert-cache budget (0 = off).
    #[must_use]
    pub fn effective_moe_cache_mib(&self, model: &str) -> u64 {
        self.model_overrides
            .get(model)
            .and_then(|o| o.moe_cache_mib)
            .unwrap_or(self.moe_cache_mib)
    }

    /// Effective `--moe-cache-cpu-share` (0.0 = off, engine default).
    #[must_use]
    pub fn effective_moe_cache_cpu_share(&self, model: &str) -> f32 {
        self.model_overrides
            .get(model)
            .and_then(|o| o.moe_cache_cpu_share)
            .unwrap_or(self.moe_cache_cpu_share)
    }

    /// Effective `--chat-template-kwargs` payload: explicit overlay beats
    /// explicit global; `None` emits nothing (upstream template default).
    #[must_use]
    pub fn effective_chat_template_kwargs(&self, model: &str) -> Option<&str> {
        self.model_overrides
            .get(model)
            .and_then(|o| o.chat_template_kwargs.as_deref())
            .or(self.chat_template_kwargs.as_deref())
    }

    /// Effective KV cache type: "" = auto ladder; explicit overlay beats
    /// explicit global beats auto.
    #[must_use]
    pub fn effective_cache_type(&self, model: &str) -> &str {
        if let Some(s) = self
            .model_overrides
            .get(model)
            .and_then(|o| o.cache_type.as_deref())
            .filter(|s| !s.is_empty())
        {
            return s;
        }
        self.cache_type.as_str()
    }

    /// Effective per-phase KV cache types (K, V) for a model. Each side:
    /// explicit overlay beats explicit global; a set side whose counterpart
    /// (and the legacy `cache_type`) is unset mirrors into both. Both unset
    /// resolves to the legacy symmetric value ("" = auto ladder).
    #[must_use]
    pub fn effective_cache_type_kv(&self, model: &str) -> (String, String) {
        let overlay = self.model_overrides.get(model);
        let legacy = self.effective_cache_type(model);
        let k = overlay
            .and_then(|o| o.cache_type_k.as_deref())
            .filter(|s| !s.is_empty())
            .or_else(|| (!self.cache_type_k.is_empty()).then_some(self.cache_type_k.as_str()));
        let v = overlay
            .and_then(|o| o.cache_type_v.as_deref())
            .filter(|s| !s.is_empty())
            .or_else(|| (!self.cache_type_v.is_empty()).then_some(self.cache_type_v.as_str()));
        match (k, v) {
            (Some(k), Some(v)) => (k.to_string(), v.to_string()),
            (Some(k), None) => {
                let v = if legacy.is_empty() { k } else { legacy };
                (k.to_string(), v.to_string())
            }
            (None, Some(v)) => {
                let k = if legacy.is_empty() { v } else { legacy };
                (k.to_string(), v.to_string())
            }
            (None, None) => (legacy.to_string(), legacy.to_string()),
        }
    }

    /// Effective chat prompt recipe for a model; overlay wins over the
    /// global. Anything unrecognized resolves to the default `child`
    /// (validation rejects unknown values at load time; this accessor
    /// stays total for callers handling hand-built configs).
    #[must_use]
    /// Effective raw-lane generation ceiling for a model (overlay wins
    /// over global; 0 = no ceiling).
    pub fn effective_raw_lane_max_tokens(&self, model: &str) -> u64 {
        self.model_overrides
            .get(model)
            .and_then(|o| o.raw_lane_max_tokens)
            .unwrap_or(self.raw_lane_max_tokens)
    }

    #[must_use]
    pub fn effective_prompt_recipe(&self, model: &str) -> &str {
        let recipe = self
            .model_overrides
            .get(model)
            .and_then(|o| o.prompt_recipe.as_deref())
            .filter(|s| !s.is_empty())
            .unwrap_or(self.prompt_recipe.as_str());
        if recipe == "ollama_compat" {
            "ollama_compat"
        } else {
            "child"
        }
    }
    /// Overlay-wins decode constraint (`free` unless pinned).
    #[must_use]
    pub fn effective_decode_policy(&self, model: &str) -> &str {
        self.model_overrides
            .get(model)
            .and_then(|o| o.decode_policy.as_deref())
            .filter(|s| !s.is_empty())
            .unwrap_or(self.decode_policy.as_str())
    }

    /// Effective `YaRN` context-extension factor; overlay wins over global.
    #[must_use]
    pub fn effective_ctx_extend(&self, model: &str) -> f64 {
        let o = self.overlay_for(model);
        // F114: Some(0.0) is a VALID explicit off (validate teaches
        // "0 (off)") - it must override the global, not fall through it.
        o.ctx_extend.unwrap_or(self.ctx_extend)
    }

    /// Effective `MoE` CPU-offload expert count; overlay wins over global.
    #[must_use]
    pub fn effective_cpu_moe_n(&self, model: &str) -> i32 {
        let o = self.overlay_for(model);
        // F114: Some(0) is a VALID explicit off - override, not inherit.
        o.cpu_moe_n.unwrap_or(self.cpu_moe_n)
    }

    /// Effective dense-`FFN` CPU-offload layer count; overlay wins over
    /// global.
    #[must_use]
    pub fn effective_cpu_ffn_n(&self, model: &str) -> i32 {
        let o = self.overlay_for(model);
        // F114: Some(0) is a VALID explicit off - override, not inherit.
        o.cpu_ffn_n.unwrap_or(self.cpu_ffn_n)
    }

    /// Effective `--override-tensor` entries; overlay list replaces the
    /// global list when present. A named `tensor_preset` (global or
    /// overlay) expands to its entries and is replaced by any explicit
    /// list.
    #[must_use]
    pub fn effective_override_tensor(&self, model: &str) -> &[String] {
        if let Some(list) = self
            .model_overrides
            .get(model)
            .and_then(|o| o.override_tensor.as_ref())
        {
            return list.as_slice();
        }
        if !self.tensor_preset.is_empty()
            && let Some(entries) = tensor_preset_entries(&self.tensor_preset)
        {
            return entries;
        }
        self.override_tensor.as_slice()
    }
    /// Effective device list; overlay replaces global (matches
    /// `override_tensor` semantics).
    #[must_use]
    pub fn effective_devices(&self, model: &str) -> &[String] {
        if let Some(list) = self
            .model_overrides
            .get(model)
            .and_then(|o| o.devices.as_ref())
        {
            return list.as_slice();
        }
        self.devices.as_slice()
    }

    /// Effective warmup: overlay beats global.
    #[must_use]
    pub fn effective_warmup(&self, model: &str) -> bool {
        self.model_overrides
            .get(model)
            .and_then(|o| o.warmup)
            .unwrap_or(self.warmup)
    }

    /// Effective thinking budget: overlay beats global.
    #[must_use]
    pub fn effective_reasoning_budget(&self, model: &str) -> i64 {
        self.model_overrides
            .get(model)
            .and_then(|o| o.reasoning_budget)
            .unwrap_or(self.reasoning_budget)
    }

    /// Effective reasoning effort: overlay beats global.
    #[must_use]
    pub fn effective_reasoning_effort(&self, model: &str) -> &str {
        self.model_overrides
            .get(model)
            .and_then(|o| o.reasoning_effort.as_deref())
            .unwrap_or(self.reasoning_effort.as_str())
    }

    /// Effective server-side reasoning switch: overlay beats global.
    #[must_use]
    pub fn effective_reasoning(&self, model: &str) -> &str {
        self.model_overrides
            .get(model)
            .and_then(|o| o.reasoning.as_deref())
            .unwrap_or(self.reasoning.as_str())
    }

    /// Cross-field sanity. Violations are config errors, not warnings:
    /// fail fast rather than run with contradictory knobs.
    #[allow(clippy::too_many_lines)] // flat one-check-per-knob by design
    pub fn validate(&self) -> CoreResult<()> {
        if let Some(base) = self.fleet_contribute_join.as_deref() {
            // Shape: http(s)://host:port - the worker child has to hit
            // its /api/fleet/* endpoints there. Refuse loopback bases:
            // a contributor pointing at itself would announce its own
            // devices back to its own gateway for no effect (and trip
            // the self-join loops the fleet guard exists to prevent).
            let bad_shape = || {
                CoreError::Config(format!(
                    "fleet_contribute_join must be an http(s)://host:port gateway base, got {base:?}"
                ))
            };
            let rest = base
                .strip_prefix("http://")
                .or_else(|| base.strip_prefix("https://"))
                .ok_or_else(bad_shape)?
                .trim_start_matches('/') // tolerate a trailing slash
                .trim_end_matches('/');
            let host_port = rest.split('/').next().unwrap_or("");
            let Some((host_raw, port_raw)) = host_port.rsplit_once(':') else {
                return Err(bad_shape());
            };
            // Bracketed IPv6 literals keep their brackets off the port split.
            let host = host_raw.trim_start_matches('[').trim_end_matches(']');
            if host.is_empty() {
                return Err(bad_shape());
            }
            let port: u16 = port_raw.parse().map_err(|_| bad_shape())?;
            if port == 0 {
                return Err(bad_shape());
            }
            if matches!(host, "127.0.0.1" | "localhost" | "::1") || host.starts_with("127.") {
                return Err(CoreError::Config(format!(
                    "fleet_contribute_join points back at this daemon ({base:?}) - set it to the GATEWAY box's base"
                )));
            }
        }
        let mut names = std::collections::HashSet::new();
        for srv in &self.mcp {
            if srv.name.is_empty() {
                return Err(CoreError::Config(
                    "mcp server name must be non-empty".into(),
                ));
            }
            if !names.insert(srv.name.clone()) {
                return Err(CoreError::Config(format!(
                    "duplicate mcp server name '{}'",
                    srv.name
                )));
            }
            let has_command = !srv.command.is_empty();
            let has_url = srv.url.is_some();
            if has_command == has_url {
                return Err(CoreError::Config(format!(
                    "mcp server '{}' must set exactly one of command (stdio) or url (streamable HTTP)",
                    srv.name
                )));
            }
            if has_command && srv.command.iter().any(String::is_empty) {
                return Err(CoreError::Config(format!(
                    "mcp server '{}' command must be a non-empty argv list",
                    srv.name
                )));
            }
            if let Some(url) = &srv.url {
                let rest = url
                    .strip_prefix("http://")
                    .or_else(|| url.strip_prefix("https://"))
                    .filter(|r| !r.is_empty() && !r.starts_with('/'));
                if rest.is_none() {
                    return Err(CoreError::Config(format!(
                        "mcp server '{}' url must be an absolute http(s) endpoint, e.g. http://127.0.0.1:8808/mcp",
                        srv.name
                    )));
                }
            }
            if !(1..=600).contains(&srv.timeout_secs) {
                return Err(CoreError::Config(format!(
                    "mcp server '{}' timeout_secs must be in 1..=600",
                    srv.name
                )));
            }
            if srv.env_clear == Some(true) && srv.url.is_some() {
                return Err(CoreError::Config(format!(
                    "mcp server '{}' sets env_clear on a url server: the sandbox options (env_clear, allowed_env, cwd, max_output_bytes) are stdio-only",
                    srv.name
                )));
            }
            if srv.env_clear == Some(false) && !srv.allowed_env.is_empty() {
                return Err(CoreError::Config(format!(
                    "mcp server '{}' lists allowed_env without env_clear: allowed_env only takes effect when env_clear scrubs the inherited environment first",
                    srv.name
                )));
            }
            if let Some(cwd) = &srv.cwd
                && cwd.trim().is_empty()
            {
                return Err(CoreError::Config(format!(
                    "mcp server '{}' cwd must be a non-empty directory path",
                    srv.name
                )));
            }
            if let Some(cap) = srv.max_output_bytes
                && cap < 1024
            {
                return Err(CoreError::Config(format!(
                    "mcp server '{}' max_output_bytes must be >= 1024 (got {})",
                    srv.name, cap
                )));
            }
        }
        if let Some(d) = &self.mcp_default
            && d != "all"
            && d != "none"
            && !self.mcp.iter().any(|srv| &srv.name == d)
        {
            let known: Vec<&str> = self.mcp.iter().map(|srv| srv.name.as_str()).collect();
            return Err(CoreError::Config(format!(
                "mcp_default '{}' matches no configured mcp server (known: [{}] - or use \"all\"/\"none\")",
                d,
                known.join(", ")
            )));
        }
        // 0 would 504 every mediated request at once - there is no
        // "unbounded" reading of an aggregate deadline, refuse it.
        if self.mcp_max_request_secs == 0 {
            return Err(CoreError::Config(
                "mcp_max_request_secs must be >= 1 (got 0) - the aggregate deadline bounds the \
                 whole mediated tool loop, not a single call"
                    .into(),
            ));
        }
        for k in &self.keys {
            if let Some(access) = &k.mcp_access
                && !matches!(access.as_str(), "tools" | "catalog" | "off")
            {
                return Err(CoreError::Config(format!(
                    "key '{}' mcp_access must be one of \"tools\", \"catalog\", \"off\" (got \
                     '{access}')",
                    k.name
                )));
            }
        }
        // Scheme ladder: the bearer `key` must never travel in
        // cleartext off-machine. Loopback HTTP is fine (never leaves
        // the host), LAN HTTP earns a warning, public HTTP is refused
        // unless the operator explicitly opts in per remote.
        for remote in &self.remotes {
            match remote_scheme_policy(&remote.url) {
                RemoteSchemePolicy::HttpsOk | RemoteSchemePolicy::LoopbackHttpOk => {}
                RemoteSchemePolicy::LanHttpWarn => {
                    tracing::warn!(
                        target: "blazar::config",
                        "remote '{}' uses cleartext HTTP on a private address ({}): its bearer key travels unencrypted on the LAN - prefer https://",
                        remote.name,
                        remote.url
                    );
                }
                RemoteSchemePolicy::InsecureHttpRefused => {
                    if remote.allow_insecure_http {
                        tracing::warn!(
                            target: "blazar::config",
                            "remote '{}' allows insecure cleartext HTTP to a non-private address ({}): its bearer key is visible on the network path - remove allow_insecure_http and use https://",
                            remote.name,
                            remote.url
                        );
                    } else {
                        return Err(CoreError::Config(format!(
                            "remote '{}' url ({}) sends its bearer key in cleartext to a non-private address - use https://, target a loopback/private IP literal, or set that remote's allow_insecure_http = true to accept the risk",
                            remote.name, remote.url
                        )));
                    }
                }
            }
        }
        if let Some(prm) = &self.reasoning_prm {
            if prm.url.trim().is_empty() {
                return Err(CoreError::Config(
                    "reasoning_prm.url must be a non-empty absolute endpoint".into(),
                ));
            }
            if !matches!(
                remote_scheme_policy(&prm.url),
                RemoteSchemePolicy::HttpsOk | RemoteSchemePolicy::LoopbackHttpOk
            ) {
                return Err(CoreError::Config(
                    "reasoning_prm.url must use HTTPS or loopback HTTP; cleartext LAN/public endpoints are refused"
                        .into(),
                ));
            }
            let authority = prm
                .url
                .split_once("://")
                .map(|(_, rest)| rest.split('/').next().unwrap_or_default())
                .unwrap_or_default();
            if authority.contains('@') {
                return Err(CoreError::Config(
                    "reasoning_prm.url must not embed credentials; use api_key_env".into(),
                ));
            }
            if !(100..=5_000).contains(&prm.timeout_ms) {
                return Err(CoreError::Config(
                    "reasoning_prm.timeout_ms must be in 100..=5000".into(),
                ));
            }
            if let Some(env_name) = prm.api_key_env.as_deref() {
                let mut chars = env_name.chars();
                let first_is_valid = chars
                    .next()
                    .is_some_and(|ch| ch.is_ascii_uppercase() || ch == '_');
                if env_name.len() > 128
                    || !first_is_valid
                    || !chars.all(|ch| ch.is_ascii_uppercase() || ch.is_ascii_digit() || ch == '_')
                {
                    return Err(CoreError::Config(
                        "reasoning_prm.api_key_env must be an environment-variable name (A-Z, 0-9, _)"
                            .into(),
                    ));
                }
            }
            if let Some(calibration_id) = prm.calibration_id.as_deref()
                && (calibration_id.is_empty()
                    || calibration_id.len() > 128
                    || !calibration_id
                        .chars()
                        .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | '.')))
            {
                return Err(CoreError::Config(
                    "reasoning_prm.calibration_id must be 1..=128 ASCII letters, digits, _, - or ."
                        .into(),
                ));
            }
        }
        if let Some(verifier) = &self.reasoning_verifier {
            // Same transport-safety rules as the PRM: an answer verifier
            // receives task text, so its endpoint must not leak over
            // cleartext LAN links and its key must come from the
            // environment, never from the config file.
            if verifier.url.trim().is_empty() {
                return Err(CoreError::Config(
                    "reasoning_verifier.url must be a non-empty absolute endpoint".into(),
                ));
            }
            if !matches!(
                remote_scheme_policy(&verifier.url),
                RemoteSchemePolicy::HttpsOk | RemoteSchemePolicy::LoopbackHttpOk
            ) {
                return Err(CoreError::Config(
                    "reasoning_verifier.url must use HTTPS or loopback HTTP; cleartext LAN/public endpoints are refused"
                        .into(),
                ));
            }
            let authority = verifier
                .url
                .split_once("://")
                .map(|(_, rest)| rest.split('/').next().unwrap_or_default())
                .unwrap_or_default();
            if authority.contains('@') {
                return Err(CoreError::Config(
                    "reasoning_verifier.url must not embed credentials; use api_key_env".into(),
                ));
            }
            if !(100..=5_000).contains(&verifier.timeout_ms) {
                return Err(CoreError::Config(
                    "reasoning_verifier.timeout_ms must be in 100..=5000".into(),
                ));
            }
            if let Some(env_name) = verifier.api_key_env.as_deref() {
                let mut chars = env_name.chars();
                let first_is_valid = chars
                    .next()
                    .is_some_and(|ch| ch.is_ascii_uppercase() || ch == '_');
                if env_name.len() > 128
                    || !first_is_valid
                    || !chars.all(|ch| ch.is_ascii_uppercase() || ch.is_ascii_digit() || ch == '_')
                {
                    return Err(CoreError::Config(
                        "reasoning_verifier.api_key_env must be an environment-variable name (A-Z, 0-9, _)"
                            .into(),
                    ));
                }
            }
        }
        if let Some(checker) = &self.code_checker {
            if checker.interpreter.trim().is_empty() {
                return Err(CoreError::Config(
                    "code_checker.interpreter must be a non-empty interpreter path or name".into(),
                ));
            }
            if !(100..=30_000).contains(&checker.timeout_ms) {
                return Err(CoreError::Config(
                    "code_checker.timeout_ms must be in 100..=30000".into(),
                ));
            }
        }
        let adaptive = &self.adaptive;
        if adaptive.max_extra_calls > 32 {
            return Err(CoreError::Config(format!(
                "adaptive.max_extra_calls must be in 0..=32, got {}",
                adaptive.max_extra_calls
            )));
        }
        if !(1..=16).contains(&adaptive.max_parallel) {
            return Err(CoreError::Config(format!(
                "adaptive.max_parallel must be in 1..=16, got {}",
                adaptive.max_parallel
            )));
        }
        if !(1..=600).contains(&adaptive.deadline_secs) {
            return Err(CoreError::Config(format!(
                "adaptive.deadline_secs must be in 1..=600, got {}",
                adaptive.deadline_secs
            )));
        }
        if !(64..=32_768).contains(&adaptive.think_max_tokens) {
            return Err(CoreError::Config(format!(
                "adaptive.think_max_tokens must be in 64..=32768, got {}",
                adaptive.think_max_tokens
            )));
        }
        // Model pools: labels must be unique, members must name a real
        // lane (`local` or a configured remote) and a concrete model -
        // a typo'd peer label would silently never receive traffic.
        let mut pool_names = std::collections::HashSet::new();
        for pool in &self.model_pools {
            if pool.name.is_empty() {
                return Err(CoreError::Config(
                    "model pool name must be non-empty".into(),
                ));
            }
            if !pool_names.insert(pool.name.clone()) {
                return Err(CoreError::Config(format!(
                    "duplicate model pool name '{}'",
                    pool.name
                )));
            }
            if pool.members.is_empty() {
                return Err(CoreError::Config(format!(
                    "model pool '{}' needs at least one [[model_pools.members]] entry",
                    pool.name
                )));
            }
            for member in &pool.members {
                if member.peer != "local" && !self.remotes.iter().any(|r| r.name == member.peer) {
                    let known: Vec<&str> = std::iter::once("local")
                        .chain(self.remotes.iter().map(|r| r.name.as_str()))
                        .collect();
                    return Err(CoreError::Config(format!(
                        "model pool '{}' member peer {:?} matches no serving lane (known: [{}])",
                        pool.name,
                        member.peer,
                        known.join(", ")
                    )));
                }
                if member.model.is_empty() {
                    return Err(CoreError::Config(format!(
                        "model pool '{}' has a member with an empty model",
                        pool.name
                    )));
                }
            }
        }
        if self.default_ctx == 0 {
            return Err(CoreError::Config("default_ctx must be > 0".into()));
        }
        if self.model_load_timeout_secs == Some(0) {
            return Err(CoreError::Config(
                "model_load_timeout_secs must be > 0 when set".into(),
            ));
        }
        self.validate_keys()?;
        let sc = &self.semantic_cache;
        if sc.enabled && sc.model.as_deref().unwrap_or_default().is_empty() {
            return Err(CoreError::Config(
                "semantic_cache.enabled requires semantic_cache.model (a registered embedding-capable model)"
                    .into(),
            ));
        }
        // F115: 0.0 must be rejected - the header path enforces
        // 0.01..=1.0 and 0.0 would make nearly everything a "hit".
        if sc.enabled && !(sc.threshold > 0.0 && sc.threshold <= 1.0) {
            return Err(CoreError::Config(format!(
                "semantic_cache.threshold must be in (0, 1], got {}",
                sc.threshold
            )));
        }
        if sc.enabled && sc.ttl_secs == 0 {
            return Err(CoreError::Config(
                "semantic_cache.ttl_secs must be > 0 when enabled".into(),
            ));
        }
        if !LOAD_MODES.contains(&self.load_mode.as_str()) {
            return Err(CoreError::Config(format!(
                "load_mode must be one of mmap|mlock|direct-io (or empty), got {:?}",
                self.load_mode
            )));
        }
        match (self.tls_cert.is_empty(), self.tls_key.is_empty()) {
            (false, true) => {
                return Err(CoreError::Config(
                    "tls_cert set without tls_key - provide the matching PEM key or clear both"
                        .into(),
                ));
            }
            (true, false) => {
                return Err(CoreError::Config(
                    "tls_key set without tls_cert - provide the PEM chain or clear both".into(),
                ));
            }
            _ => {}
        }
        if self.idle_timeout_secs < self.idle_sleep_secs {
            return Err(CoreError::Config(format!(
                "idle_timeout_secs ({}) must be >= idle_sleep_secs ({}) - eviction must not fire before sleep",
                self.idle_timeout_secs, self.idle_sleep_secs
            )));
        }
        if self.fleet_heartbeat_secs < 5 {
            return Err(CoreError::Config(format!(
                "fleet_heartbeat_secs must be >= 5 (fast heartbeats flood the gateway for no TTL gain), got {}",
                self.fleet_heartbeat_secs
            )));
        }
        if self.fleet_ttl_secs > 3600 {
            return Err(CoreError::Config(format!(
                "fleet_ttl_secs must be <= 3600 (an hour-stale worker is dead weight in planning), got {}",
                self.fleet_ttl_secs
            )));
        }
        if self.fleet_ttl_secs < self.fleet_heartbeat_secs.saturating_mul(3) {
            return Err(CoreError::Config(format!(
                "fleet_ttl_secs ({}) must be >= 3x fleet_heartbeat_secs ({}) - one lost heartbeat must never evict a live worker",
                self.fleet_ttl_secs, self.fleet_heartbeat_secs
            )));
        }
        if self.discovery_enabled && self.discovery_port == self.port {
            return Err(CoreError::Config(format!(
                "discovery_port ({}) must differ from the HTTP port ({}) - UDP and TCP may share a number only by accident, and the responder would answer probes meant for the API",
                self.discovery_port, self.port
            )));
        }
        if !matches!(self.agent_policy.as_str(), "ask-owner" | "token") {
            return Err(CoreError::Config(format!(
                "agent_policy must be \"ask-owner\" or \"token\", got {:?}",
                self.agent_policy
            )));
        }
        if !(1..=32).contains(&self.download_connections) {
            return Err(CoreError::Config(format!(
                "download_connections must be within 1..=32 (1 = single-stream resume), got {}",
                self.download_connections
            )));
        }
        if !self.download_speed_limit_mb.is_finite() || self.download_speed_limit_mb < 0.0 {
            return Err(CoreError::Config(format!(
                "download_speed_limit_mb must be a finite number >= 0 (0 = unlimited), got {}",
                self.download_speed_limit_mb
            )));
        }
        if !(1_000..=120_000).contains(&self.whisper_stream_chunk_ms) {
            return Err(CoreError::Config(format!(
                "whisper_stream_chunk_ms must be 1000..=120000 (milliseconds per progressive \
                 decode window), got {}",
                self.whisper_stream_chunk_ms
            )));
        }
        match self.child_transport.as_str() {
            "tcp" => {}
            // F35 lifted: the unix lane is implemented end-to-end
            // (llama.cpp children via --host <sock>, reqwest unix_socket
            // dialing, evict-time socket unlink). Non-llama engines
            // reject unix endpoints at their own spawn guards.
            "unix" => {
                #[cfg(not(unix))]
                {
                    return Err(CoreError::Config(
                        "child_transport = \"unix\" requires a unix platform - use \"tcp\""
                            .to_string(),
                    ));
                }
                #[cfg(unix)]
                {
                    // Implemented end-to-end; nothing further to check.
                }
            }
            other => {
                return Err(CoreError::Config(format!(
                    "child_transport must be \"tcp\" or \"unix\", got {other:?}"
                )));
            }
        }
        if !is_valid_spec_mode(&self.spec) {
            return Err(CoreError::Config(format!(
                "spec must be \"off\", \"auto\", \"ngram\", \"ngram-map-k\", \"ngram-map-k4v\", \"ngram-mod\", \"ngram-cache\", \"mtp\", \"eagle3\", \"dflash\", \"dspark\" or \"dspine\", got {:?}",
                self.spec
            )));
        }
        if !matches!(self.lazy_mode.as_str(), "auto" | "on" | "off") {
            return Err(CoreError::Config(format!(
                "lazy_mode must be \"auto\", \"on\" or \"off\", got {:?}",
                self.lazy_mode
            )));
        }
        // Staged autonomy
        // (docs/research/2026-10-31-recursive-self-improvement-research.md,
        // section 7.6): advise scans, scheduled races. The scheduled posture
        // is deliberately narrow - it runs the same spec-race the manual
        // `optimize --run` path runs, gated on idle lanes and aborting the
        // moment traffic returns. Anything outside the vocabulary is still
        // a plain error.
        match self.autotune.as_deref() {
            None | Some("off" | "advise" | "scheduled") => {}
            Some(other) => {
                return Err(CoreError::Config(format!(
                    "autotune must be one of \"off\", \"advise\" or \"scheduled\", got {other:?}"
                )));
            }
        }
        match self.preemption.as_str() {
            "off" | "replay" => {}
            other => {
                return Err(CoreError::Config(format!(
                    "preemption must be one of \"off\", \"replay\", got {other:?}"
                )));
            }
        }
        // Experimental upstream agent-tooling surface. Global-only by
        // design: a security posture must not vary silently per model.
        if let Some(rt) = &self.server_tools_runtime {
            let ok = [
                "docker:",
                "podman:",
                "docker-container:",
                "podman-container:",
                "ssh:",
            ]
            .iter()
            .any(|p| rt.starts_with(p) && rt.len() > p.len());
            if !ok {
                return Err(CoreError::Config(format!(
                    "server_tools_runtime must be docker:<image>, podman:<image>, \
                     docker-container:<id>, podman-container:<id> or ssh:<target>, got {rt:?}"
                )));
            }
            if self.server_tools.is_none() {
                return Err(CoreError::Config(
                    "server_tools_runtime is set but server_tools is not - a runtime \
                     without tools is meaningless; set server_tools (or drop the runtime)"
                        .into(),
                ));
            }
        }
        if let Some(json) = &self.mcp_servers_json
            && serde_json::from_str::<serde_json::Value>(json).is_err()
        {
            return Err(CoreError::Config(
                "mcp_servers_json must be valid JSON (Cursor-compatible MCP \
                     server definitions), parse failed"
                    .into(),
            ));
        }
        if self.mcp_servers_config.is_some() && self.mcp_servers_json.is_some() {
            return Err(CoreError::Config(
                "mcp_servers_config and mcp_servers_json are mutually exclusive - \
                 pick the file path or the inline JSON"
                    .into(),
            ));
        }
        if !self.cpu_range.is_empty() && !valid_cpu_range(&self.cpu_range) {
            return Err(CoreError::Config(format!(
                "cpu_range must be \"lo-hi\" with lo <= hi (e.g. \"0-15\"), got {:?}",
                self.cpu_range
            )));
        }
        for (label, mask) in [
            ("cpu_mask", &self.cpu_mask),
            ("cpu_mask_batch", &self.cpu_mask_batch),
            ("spec_draft_cpu_mask", &self.spec_draft_cpu_mask),
            ("spec_draft_cpu_mask_batch", &self.spec_draft_cpu_mask_batch),
        ] {
            if !mask.is_empty() && !valid_cpu_mask(mask) {
                return Err(CoreError::Config(format!(
                    "{label} must be a hex mask (e.g. \"0xff\", bit N = CPU N), got {mask:?}"
                )));
            }
        }
        for (range, mask, range_label, mask_label) in [
            (&self.cpu_range, &self.cpu_mask, "cpu_range", "cpu_mask"),
            (
                &self.cpu_range_batch,
                &self.cpu_mask_batch,
                "cpu_range_batch",
                "cpu_mask_batch",
            ),
            (
                &self.spec_draft_cpu_range,
                &self.spec_draft_cpu_mask,
                "spec_draft_cpu_range",
                "spec_draft_cpu_mask",
            ),
        ] {
            if !range.is_empty() && !mask.is_empty() {
                return Err(CoreError::Config(format!(
                    "set only one of {range_label} or {mask_label} - both pin the same \
                     CPU affinity and the overlap is ambiguous"
                )));
            }
        }
        if !self.cpu_range_batch.is_empty() && !valid_cpu_range(&self.cpu_range_batch) {
            return Err(CoreError::Config(format!(
                "cpu_range_batch must be \"lo-hi\" with lo <= hi, got {:?}",
                self.cpu_range_batch
            )));
        }
        if self.spec_default && self.spec != "off" {
            return Err(CoreError::Config(format!(
                "spec_default needs spec = \"off\" - spec = {:?} is engaged and owns the \
                 draft lane (the engine preset would fight it)",
                self.spec
            )));
        }
        if self.poll > 100 {
            return Err(CoreError::Config(format!(
                "poll must be 0..=100, got {}",
                self.poll
            )));
        }
        match self.reasoning_format.as_str() {
            "" | "none" | "deepseek" | "deepseek-legacy" => {}
            other => {
                return Err(CoreError::Config(format!(
                    "reasoning_format must be \"none\", \"deepseek\" or \"deepseek-legacy\", got {other:?}"
                )));
            }
        }
        match self.reasoning.as_str() {
            "" | "on" | "off" | "auto" => {}
            other => {
                return Err(CoreError::Config(format!(
                    "reasoning must be \"on\", \"off\" or \"auto\", got {other:?}"
                )));
            }
        }
        if let Some(frac) = self.mistralrs_pa_memory_fraction
            && !(0.05..=0.95).contains(&frac)
        {
            return Err(CoreError::Config(format!(
                "mistralrs_pa_memory_fraction must be 0.05..=0.95, got {frac}"
            )));
        }
        self.sglang.validate("sglang")?;
        self.mistralrs.validate("mistralrs")?;
        self.mlx.validate("mlx")?;
        self.vllm.validate("vllm")?;
        self.kv.lmcache.validate("kv.lmcache")?;
        self.kv.translation.validate().map_err(CoreError::Config)?;
        // The sglang LMCache opt-in is only meaningful when the shared
        // daemon exists - reject it at parse time with the fix in the
        // message instead of at spawn time. (The vllm connector choice
        // is refused inside VllmKvOffload::validate regardless of the
        // daemon: upstream has no cross-layout converter yet.)
        if !self.kv.lmcache.enabled && self.sglang.lmcache.enabled {
            return Err(CoreError::Config(
                "sglang.lmcache.enabled requires [kv.lmcache] enabled - the shared daemon owns the store"
                    .into(),
            ));
        }
        // Early shape gate for the registry verification key: base64 of
        // a raw 32-byte ed25519 public key is exactly 44 standard-base64
        // chars with one trailing '='. The cryptographic decode happens
        // at the fetch site (runtime) - this catches config typos at
        // load time with the expected shape spelled out.
        if let Some(key) = &self.capability_registry_pubkey {
            let k = key.trim();
            let shape = k.len() == 44
                && k.ends_with('=')
                && !k[..43].ends_with('=')
                && k[..43]
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'+' || b == b'/');
            if !shape {
                return Err(CoreError::Config(
                    "capability_registry_pubkey must be base64 of a raw 32-byte ed25519 public key \
                     (44 chars, one trailing '='; generate one with `blazar registry keygen`)"
                        .into(),
                ));
            }
        }
        for (name, o) in &self.model_overrides {
            if let Some(t) = &o.sglang {
                t.validate(&format!("model_overrides.{name}.sglang"))?;
                // Same daemon gate as the global sglang leg: an overlay
                // cannot smuggle an LMCache lane in while the shared
                // daemon is off.
                if t.lmcache.enabled && !self.kv.lmcache.enabled {
                    return Err(CoreError::Config(format!(
                        "model_overrides.{name}.sglang.lmcache.enabled requires \
                         [kv.lmcache] enabled - the shared daemon owns the store"
                    )));
                }
            }
            if let Some(t) = &o.mistralrs {
                t.validate(&format!("model_overrides.{name}.mistralrs"))?;
            }
            if let Some(t) = &o.vllm {
                t.validate(&format!("model_overrides.{name}.vllm"))?;
            }
        }
        // Child HTTP server behavior knobs.
        if let Some(p) = self.sse_ping_interval
            && p < -1
        {
            return Err(CoreError::Config(format!(
                "sse_ping_interval must be >= -1 (-1 disables), got {p}"
            )));
        }
        if let Some(t) = self.server_timeout_secs
            && t == 0
        {
            return Err(CoreError::Config(
                "server_timeout_secs must be >= 1, got 0".into(),
            ));
        }
        if let Some(kwargs) = &self.chat_template_kwargs {
            let trimmed = kwargs.trim();
            if trimmed.is_empty() {
                return Err(CoreError::Config(
                    "chat_template_kwargs must be a JSON object string, got \"\"".into(),
                ));
            }
            if !trimmed.starts_with('{') || !trimmed.ends_with('}') {
                return Err(CoreError::Config(format!(
                    "chat_template_kwargs must be a JSON object string (e.g. \"{{\\\"enable_thinking\\\": false}}\"), got {kwargs:?}"
                )));
            }
        }
        if self.host.trim().is_empty() {
            return Err(CoreError::Config("host must not be empty".into()));
        }
        self.validate_new_knobs()?;
        self.validate_wire_knobs()?;
        for (name, o) in &self.model_overrides {
            if let Some(spec) = &o.spec
                && !is_valid_spec_mode(spec)
            {
                return Err(CoreError::Config(format!(
                    "model_overrides.{name}.spec must be \"off\", \"auto\", \"ngram\", \"ngram-map-k\", \"ngram-map-k4v\", \"ngram-mod\", \"ngram-cache\", \"mtp\", \"eagle3\", \"dflash\" or \"dspark\", got {spec:?}"
                )));
            }
            if let Some(lm) = &o.lazy_mode
                && !matches!(lm.as_str(), "auto" | "on" | "off")
            {
                return Err(CoreError::Config(format!(
                    "model_overrides.{name}.lazy_mode must be \"auto\", \"on\" or \"off\", got {lm:?}"
                )));
            }
            if let Some(kwargs) = &o.chat_template_kwargs {
                let trimmed = kwargs.trim();
                if trimmed.is_empty() || !trimmed.starts_with('{') || !trimmed.ends_with('}') {
                    return Err(CoreError::Config(format!(
                        "model_overrides.{name}.chat_template_kwargs must be a JSON object string (e.g. \"{{\\\"enable_thinking\\\": false}}\"), got {kwargs:?}"
                    )));
                }
            }
            if let Some(ctx) = o.ctx
                && ctx == 0
            {
                return Err(CoreError::Config(format!(
                    "model_overrides.{name}.ctx must be > 0"
                )));
            }
            if let Some(ct) = &o.cache_type
                && !valid_cache_type(ct)
            {
                return Err(CoreError::Config(format!(
                    "model_overrides.{name}.cache_type must be one of {} (or empty), got {ct:?}",
                    CACHE_TYPES.join(", ")
                )));
            }
            if let Some(ce) = o.ctx_extend
                && ce != 0.0
                && !(1.0 < ce && ce <= 32.0)
            {
                return Err(CoreError::Config(format!(
                    "model_overrides.{name}.ctx_extend must be 0 (off) or within (1.0..=32.0], got {ce}"
                )));
            }
            if let Some(n) = o.cpu_moe_n
                && n < 0
            {
                return Err(CoreError::Config(format!(
                    "model_overrides.{name}.cpu_moe_n must be >= 0, got {n}"
                )));
            }
            if let Some(n) = o.cpu_ffn_n
                && n < 0
            {
                return Err(CoreError::Config(format!(
                    "model_overrides.{name}.cpu_ffn_n must be >= 0, got {n}"
                )));
            }
            if let Some(ots) = &o.override_tensor {
                for ot in ots {
                    if !valid_override_tensor(ot) {
                        return Err(CoreError::Config(format!(
                            "model_overrides.{name}.override_tensor entries must be PATTERN=DEVICE, got {ot:?}"
                        )));
                    }
                }
            }
            if o.chat_template.is_some() && o.chat_template_file.is_some() {
                return Err(CoreError::Config(format!(
                    "model_overrides.{name}: set only one of chat_template or chat_template_file"
                )));
            }
            if let Some(f) = &o.chat_template_file
                && !std::path::Path::new(f).exists()
            {
                return Err(CoreError::Config(format!(
                    "model_overrides.{name}.chat_template_file not found: {f:?}"
                )));
            }
            let grammar_inline = o.grammar.as_deref().is_some_and(|g| !g.is_empty());
            let grammar_file = o.grammar_file.as_deref().is_some_and(|f| !f.is_empty());
            let json_inline = o.json_schema.as_deref().is_some_and(|s| !s.is_empty());
            let json_file = o.json_schema_file.as_deref().is_some_and(|f| !f.is_empty());
            if grammar_inline && grammar_file {
                return Err(CoreError::Config(format!(
                    "model_overrides.{name}: set only one of grammar or grammar_file"
                )));
            }
            if json_inline && json_file {
                return Err(CoreError::Config(format!(
                    "model_overrides.{name}: set only one of json_schema or json_schema_file"
                )));
            }
            if (grammar_inline || grammar_file) && (json_inline || json_file) {
                return Err(CoreError::Config(format!(
                    "model_overrides.{name}: grammar* and json_schema* are mutually \
                     exclusive - one launch-global constraint surface per model"
                )));
            }
            // Grammar-constrained decode terminates by accepting EOS; a
            // launch-global ignore_eos biases EOS to -inf, so the grammar
            // stack empties mid-generation and every serving route fails
            // (verified llama-server b12360: "Unexpected empty grammar
            // stack"). Refuse the pairing up front instead of shipping a
            // child that 500s; per-request grammars (response_format) are
            // unaffected.
            if (grammar_inline || grammar_file || json_inline || json_file) && self.ignore_eos {
                return Err(CoreError::Config(format!(
                    "model_overrides.{name}: a launch-global grammar/json_schema \
                     constraint cannot pair with ignore_eos = true - the grammar \
                     finishes by emitting EOS and ignore_eos forbids that, so \
                     generation dead-ends. Unset ignore_eos or drop the constraint"
                )));
            }
            if let Some(g) = &o.grammar
                && grammar_inline
                && g.trim().is_empty()
            {
                return Err(CoreError::Config(format!(
                    "model_overrides.{name}.grammar must be a non-empty GBNF grammar"
                )));
            }
            if let Some(js) = &o.json_schema
                && json_inline
                && serde_json::from_str::<serde_json::Value>(js).is_err()
            {
                return Err(CoreError::Config(format!(
                    "model_overrides.{name}.json_schema must be valid JSON, parse failed"
                )));
            }
            for (field, path) in [
                ("grammar_file", o.grammar_file.as_deref()),
                ("json_schema_file", o.json_schema_file.as_deref()),
            ] {
                if let Some(f) = path
                    && !f.is_empty()
                    && !std::path::Path::new(f).is_file()
                {
                    return Err(CoreError::Config(format!(
                        "model_overrides.{name}.{field} not found: {f:?}"
                    )));
                }
            }
            if let Some(sd) = &o.sampler_defaults {
                sd.validate(&format!("model_overrides.{name}.sampler_defaults"))?;
            }
        }
        Ok(())
    }

    /// Time-bound knobs share one shape of rule - 0 disables, else a
    /// documented band - and one home, extracted from
    /// `validate_new_knobs` to stay under its line budget. The diffusion
    /// header ceiling gets a taller band than text lanes: its
    /// time-to-headers IS full generation time.
    fn validate_time_bounds(&self) -> CoreResult<()> {
        if self.sentinel
            && self.sentinel_stall_secs != 0
            && !(5..=600).contains(&self.sentinel_stall_secs)
        {
            return Err(CoreError::Config(format!(
                "sentinel_stall_secs must be 0 (off) or 5..=600, got {}",
                self.sentinel_stall_secs
            )));
        }
        if self.child_header_timeout_secs != 0
            && !(5..=600).contains(&self.child_header_timeout_secs)
        {
            return Err(CoreError::Config(format!(
                "child_header_timeout_secs must be 0 (off) or 5..=600, got {}",
                self.child_header_timeout_secs
            )));
        }
        if self.admission_drain_secs > 300 {
            return Err(CoreError::Config(format!(
                "admission_drain_secs must be 0..=300, got {}",
                self.admission_drain_secs
            )));
        }
        if self.sdcpp_child_header_timeout_secs != 0
            && !(5..=3600).contains(&self.sdcpp_child_header_timeout_secs)
        {
            return Err(CoreError::Config(format!(
                "sdcpp_child_header_timeout_secs must be 0 (off) or 5..=3600, got {}",
                self.sdcpp_child_header_timeout_secs
            )));
        }
        self.validate_sdcpp_tuning()?;
        self.validate_whisper_tuning()?;
        if self.media_job_wait_secs != 0 && !(5..=86_400).contains(&self.media_job_wait_secs) {
            return Err(CoreError::Config(format!(
                "media_job_wait_secs must be 0 (no cap) or 5..=86400, got {}",
                self.media_job_wait_secs
            )));
        }
        Ok(())
    }

    /// Whisper decode/VAD knobs: floors mirror the upstream defaults'
    /// own valid ranges (-1 beam = greedy sentinel, so a SET beam must
    /// be a real beam >= 1); VAD thresholds are probabilities; the VAD
    /// tuning knobs are hard errors without a VAD model - a silent
    /// no-op would hide that half the configuration is inert.
    fn validate_whisper_tuning(&self) -> CoreResult<()> {
        if self.whisper_beam_size == Some(0) {
            return Err(CoreError::Config(
                "whisper_beam_size must be >= 1 (unset = engine greedy default)".into(),
            ));
        }
        if self.whisper_best_of.is_some_and(|n| n < 1) {
            return Err(CoreError::Config(
                "whisper_best_of must be >= 1, got a smaller value".into(),
            ));
        }
        for (field, value) in [
            ("whisper_vad_threshold", self.whisper_vad_threshold),
            (
                "whisper_vad_min_speech_duration_ms",
                self.whisper_vad_min_speech_duration_ms.map(f64::from),
            ),
            (
                "whisper_vad_min_silence_duration_ms",
                self.whisper_vad_min_silence_duration_ms.map(f64::from),
            ),
        ] {
            if value.is_some_and(|v| !v.is_finite() || v < 0.0) {
                return Err(CoreError::Config(format!(
                    "{field} must be a finite non-negative number"
                )));
            }
        }
        if self
            .whisper_vad_threshold
            .is_some_and(|t| !(0.0..=1.0).contains(&t))
        {
            return Err(CoreError::Config(
                "whisper_vad_threshold must be within 0.0..=1.0".into(),
            ));
        }
        let vad_on = self
            .whisper_vad_model
            .as_deref()
            .is_some_and(|m| !m.trim().is_empty());
        let vad_knob_set = self.whisper_vad_threshold.is_some()
            || self.whisper_vad_min_speech_duration_ms.is_some()
            || self.whisper_vad_min_silence_duration_ms.is_some();
        if vad_knob_set && !vad_on {
            return Err(CoreError::Config(
                "whisper_vad_threshold / whisper_vad_min_speech_duration_ms / \
                 whisper_vad_min_silence_duration_ms require whisper_vad_model - \
                 set the Silero VAD model or drop the VAD tuning knobs"
                    .into(),
            ));
        }
        Ok(())
    }

    /// sd-server tuning knobs share one home, extracted from
    /// `validate_time_bounds` to stay under its line budget: cache
    /// mode/option shapes, per-device VRAM budgets, weight-placement
    /// vocabularies, and the conditioning-cache bound.
    fn validate_sdcpp_tuning(&self) -> CoreResult<()> {
        // IP-Adapter conditioning is meaningless without its CLIP-vision
        // encoder - upstream refuses the pair at boot; refusing at
        // config-write time teaches the fix in the error itself.
        if self.sdcpp_ip_adapter.is_some() && self.sdcpp_clip_vision.is_none() {
            return Err(CoreError::Config(
                "sdcpp_ip_adapter requires sdcpp_clip_vision (the IP-Adapter \
                 conditions on CLIP-vision image embeddings) - set both or drop \
                 sdcpp_ip_adapter"
                    .into(),
            ));
        }
        let sdcpp_cache_modes: &[&str] = &[
            "easycache",
            "ucache",
            "dbcache",
            "taylorseer",
            "cache-dit",
            "spectrum",
        ];
        if let Some(mode) = self.sdcpp_cache_mode.as_deref()
            && !sdcpp_cache_modes.contains(&mode)
        {
            return Err(CoreError::Config(format!(
                "sdcpp_cache_mode must be one of {} (or unset), got {mode:?}",
                sdcpp_cache_modes.join(" | ")
            )));
        }
        for endpoint in &self.sdcpp_rpc_servers {
            if endpoint.is_empty() || !endpoint.contains(':') {
                return Err(CoreError::Config(format!(
                    "sdcpp_rpc_servers entries must be host:port, got {endpoint:?}"
                )));
            }
        }
        self.validate_sdcpp_kv_tokens()?;
        self.validate_boot_extra_args()?;
        if let Some(vram) = self.sdcpp_max_vram.as_deref() {
            let bad = vram.split(',').find(|t| {
                let t = t.trim();
                let val = t.split('=').next_back().unwrap_or("");
                t.is_empty()
                    || t.contains(char::is_whitespace)
                    || !val.chars().all(|c| c.is_ascii_digit() || c == '.')
                    || val.parse::<f64>().map_or(true, |v| v <= 0.0)
            });
            if let Some(t) = bad {
                return Err(CoreError::Config(format!(
                    "sdcpp_max_vram must be GiB values or device=GiB assignments (e.g. \"8\" or \"cuda0=8,cuda1=6\"), got {t:?}"
                )));
            }
        }
        for (key, value, allowed) in [
            (
                "sdcpp_params_backend",
                self.sdcpp_params_backend.as_deref(),
                ["disk", "cpu"].as_slice(),
            ),
            (
                "sdcpp_split_mode",
                self.sdcpp_split_mode.as_deref(),
                ["layer", "row"].as_slice(),
            ),
        ] {
            let Some(value) = value else { continue };
            let bad = value.split(',').find(|t| {
                let t = t.trim();
                match t.split_once('=') {
                    Some((module, mode)) => module.is_empty() || !allowed.contains(&mode),
                    None => !allowed.contains(&t),
                }
            });
            if let Some(t) = bad {
                return Err(CoreError::Config(format!(
                    "{key} must be {} or module assignments (e.g. \"diffusion={}\"), got {t:?}",
                    allowed.join("/"),
                    allowed[0]
                )));
            }
        }
        if let Some(tae) = self.sdcpp_tae.as_deref()
            && tae.trim().is_empty()
        {
            return Err(CoreError::Config(
                "sdcpp_tae must be a Tiny AutoEncoder model path, got \"\"".into(),
            ));
        }
        if let Some(n) = self.sdcpp_conditioning_cache_size
            && n > 1024
        {
            return Err(CoreError::Config(format!(
                "sdcpp_conditioning_cache_size must be 0 (disable) ..= 1024, got {n}"
            )));
        }
        Ok(())
    }

    /// Comma-separated key=value token lists (cache options, model
    /// builder args, tensor-type rules) share one shape: non-empty
    /// tokens, one `=` each, no whitespace.
    fn validate_sdcpp_kv_tokens(&self) -> CoreResult<()> {
        for (key, value, example) in [
            (
                "sdcpp_cache_option",
                self.sdcpp_cache_option.as_deref(),
                "threshold=0.25,reset=0",
            ),
            (
                "sdcpp_model_args",
                self.sdcpp_model_args.as_deref(),
                "qwen_image_2_1_prefix_cache=true",
            ),
            (
                "sdcpp_tensor_type_rules",
                self.sdcpp_tensor_type_rules.as_deref(),
                "model.=q6_k,vae.=f16",
            ),
        ] {
            let Some(value) = value else { continue };
            let bad = value.split(',').find(|t| {
                let t = t.trim();
                t.is_empty() || !t.contains('=') || t.contains(char::is_whitespace)
            });
            if let Some(t) = bad {
                return Err(CoreError::Config(format!(
                    "{key} must be comma-separated key=value tokens (e.g. \"{example}\"), got {t:?}"
                )));
            }
        }
        Ok(())
    }

    /// Structural validation for the engine-boot flag passthrough lists
    /// (`sdcpp_extra_args`, `whisper_extra_args`): trimmed tokens must be
    /// non-empty and the first token must be a flag (a bare leading value
    /// has no flag to ride). Engine-pin refusal and per-build manifest
    /// gating live at child compile (profile dialects) - one authority
    /// per concern, no duplicated reserved lists.
    fn validate_boot_extra_args(&self) -> CoreResult<()> {
        for (key, list) in [
            ("sdcpp_extra_args", self.sdcpp_extra_args.as_deref()),
            ("whisper_extra_args", self.whisper_extra_args.as_deref()),
        ] {
            let Some(list) = list else { continue };
            if let Some(t) = list.iter().find(|t| t.trim().is_empty()) {
                return Err(CoreError::Config(format!(
                    "{key} tokens must be non-empty after trimming, got {t:?}"
                )));
            }
            if let Some(first) = list.first()
                && !first.starts_with('-')
            {
                return Err(CoreError::Config(format!(
                    "{key} must start with a flag token, got {first:?} - values ride their preceding flag"
                )));
            }
        }
        Ok(())
    }

    /// Validation for the capacity/steering knobs added in the
    /// beat-ollama wave: `cache_type` vocabulary, `ctx_extend` range,
    /// expert counts, override-tensor shapes. Kept separate from `validate`
    /// to stay under the line budget with the base checks.
    /// Cache-type vocabulary for the legacy symmetric knob, the per-phase
    /// k/v knobs, and their per-model overlay counterparts. Empty global
    /// strings mean unset; overlay `None`/empty inherits.
    fn validate_cache_type_vocab(&self) -> CoreResult<()> {
        if !valid_cache_type(&self.cache_type) {
            return Err(CoreError::Config(format!(
                "cache_type must be one of {} (or empty for auto), got {:?}",
                CACHE_TYPES.join(", "),
                self.cache_type
            )));
        }
        for (key, val) in [
            ("cache_type_k", &self.cache_type_k),
            ("cache_type_v", &self.cache_type_v),
        ] {
            if !valid_cache_type(val) {
                return Err(CoreError::Config(format!(
                    "{key} must be one of {} (or empty to unset), got {val:?}",
                    CACHE_TYPES.join(", ")
                )));
            }
        }
        for (name, o) in &self.model_overrides {
            for (key, val) in [
                ("cache_type_k", &o.cache_type_k),
                ("cache_type_v", &o.cache_type_v),
            ] {
                if let Some(t) = val
                    && !t.is_empty()
                    && !valid_cache_type(t)
                {
                    return Err(CoreError::Config(format!(
                        "model_overrides.{name}.{key} must be one of {}, got {t:?}",
                        CACHE_TYPES.join(", ")
                    )));
                }
            }
        }
        Ok(())
    }

    fn validate_new_knobs(&self) -> CoreResult<()> {
        self.validate_time_bounds()?;
        // 0 would starve the active lane's rollback target while the
        // active tag itself stays protected - a confusing no-win setting.
        if self.keep_tags == 0 {
            return Err(CoreError::Config(
                "keep_tags must be >= 1 (1 = no rollback anchor, 2 = fresh build + one anchor), got 0"
                    .to_string(),
            ));
        }
        if self.raw_lane_max_tokens != 0 && !(256..=100_000).contains(&self.raw_lane_max_tokens) {
            return Err(CoreError::Config(format!(
                "raw_lane_max_tokens must be 0 (off) or 256..=100000, got {}",
                self.raw_lane_max_tokens
            )));
        }
        if self.prompt_recipe != "child" && self.prompt_recipe != "ollama_compat" {
            return Err(CoreError::Config(format!(
                "prompt_recipe must be \"child\" or \"ollama_compat\", got {:?}",
                self.prompt_recipe
            )));
        }
        if self.decode_policy != "free" && self.decode_policy != "strict" {
            return Err(CoreError::Config(format!(
                "decode_policy must be \"free\" or \"strict\", got {:?}",
                self.decode_policy
            )));
        }
        for (name, o) in &self.model_overrides {
            if let Some(r) = &o.prompt_recipe
                && r != "child"
                && r != "ollama_compat"
            {
                return Err(CoreError::Config(format!(
                    "model_overrides.{name}.prompt_recipe must be \"child\" or \"ollama_compat\", got {r:?}"
                )));
            }
            if let Some(d) = &o.decode_policy
                && d != "free"
                && d != "strict"
            {
                return Err(CoreError::Config(format!(
                    "model_overrides.{name}.decode_policy must be \"free\" or \"strict\", got {d:?}"
                )));
            }
        }
        self.validate_cache_type_vocab()?;
        if self.devices.iter().any(|d| d.trim().is_empty()) {
            return Err(CoreError::Config(
                "devices entries must be non-empty device names (see `blazar doctor` for the list)"
                    .to_string(),
            ));
        }
        // 1.0 exactly is a no-op (yarn scale 1 = no extension): reject it
        // so a meaningless value can't masquerade as configured behavior.
        if self.ctx_extend != 0.0 && !(1.0 < self.ctx_extend && self.ctx_extend <= 32.0) {
            return Err(CoreError::Config(format!(
                "ctx_extend must be 0 (off) or within (1.0..=32.0], got {}",
                self.ctx_extend
            )));
        }
        if self.cpu_moe_n < 0 {
            return Err(CoreError::Config(format!(
                "cpu_moe_n must be >= 0, got {}",
                self.cpu_moe_n
            )));
        }
        if self.cpu_ffn_n < 0 {
            return Err(CoreError::Config(format!(
                "cpu_ffn_n must be >= 0, got {}",
                self.cpu_ffn_n
            )));
        }
        for ot in &self.override_tensor {
            if !valid_override_tensor(ot) {
                return Err(CoreError::Config(format!(
                    "override_tensor entries must be PATTERN=DEVICE (e.g. \".ffn_.*_exps.=CPU\"), got {ot:?}"
                )));
            }
        }
        if !(0.0..=1.0).contains(&self.slot_prompt_similarity) {
            return Err(CoreError::Config(format!(
                "slot_prompt_similarity must be within 0.0..=1.0 (0 = upstream default), got {}",
                self.slot_prompt_similarity
            )));
        }
        if !self.moe_cache_cpu_share.is_finite() || !(0.0..=1.0).contains(&self.moe_cache_cpu_share)
        {
            return Err(CoreError::Config(format!(
                "moe_cache_cpu_share must be within 0.0..=1.0 (0 = engine default), got {}",
                self.moe_cache_cpu_share
            )));
        }
        Ok(())
    }

    /// Validation for the wire-everything knob wave: enums, ranges and
    /// cross-field sanity for spec-draft placement, ngram tuning,
    /// reasoning, vision, `YaRN`, scheduling and power-user escapes.
    /// One flat check per knob, fail-fast on contradiction.
    #[allow(clippy::too_many_lines)] // flat one-check-per-knob by design
    fn validate_wire_knobs(&self) -> CoreResult<()> {
        for (field, path) in [
            ("lookup_cache_static", &self.lookup_cache_static),
            ("lookup_cache_dynamic", &self.lookup_cache_dynamic),
        ] {
            if let Some(p) = path
                && !std::path::Path::new(p).is_file()
            {
                return Err(CoreError::Config(format!(
                    "{field} must point at an existing cache file, got {p:?}"
                )));
            }
        }
        if !self.spec_draft_cpu_range.is_empty() && !valid_cpu_range(&self.spec_draft_cpu_range) {
            return Err(CoreError::Config(format!(
                "spec_draft_cpu_range must be \"lo-hi\" with lo <= hi, got {:?}",
                self.spec_draft_cpu_range
            )));
        }
        if !self.spec_draft_ngl.is_empty()
            && self.spec_draft_ngl != "auto"
            && self.spec_draft_ngl != "all"
            && !self.spec_draft_ngl.chars().all(|c| c.is_ascii_digit())
        {
            return Err(CoreError::Config(format!(
                "spec_draft_ngl must be an exact layer count, \"auto\" or \"all\", got {:?}",
                self.spec_draft_ngl
            )));
        }
        if let Some(p) = self.spec_draft_p_min
            && !(0.0..=1.0).contains(&p)
        {
            return Err(CoreError::Config(format!(
                "spec_draft_p_min must be within 0.0..=1.0, got {p}"
            )));
        }
        if let Some(p) = self.spec_draft_p_split
            && !(0.0..=1.0).contains(&p)
        {
            return Err(CoreError::Config(format!(
                "spec_draft_p_split must be within 0.0..=1.0, got {p}"
            )));
        }
        if let Some(p) = self.spec_draft_poll
            && p > 100
        {
            return Err(CoreError::Config(format!(
                "spec_draft_poll must be 0..=100, got {p}"
            )));
        }
        if !(-1..=3).contains(&self.spec_draft_prio) {
            return Err(CoreError::Config(format!(
                "spec_draft_prio must be -1..=3 (low..realtime), got {}",
                self.spec_draft_prio
            )));
        }
        if !(-1..=3).contains(&self.spec_draft_prio_batch) {
            return Err(CoreError::Config(format!(
                "spec_draft_prio_batch must be -1..=3, got {}",
                self.spec_draft_prio_batch
            )));
        }
        for (label, t) in [
            ("spec_draft_type_k", &self.spec_draft_type_k),
            ("spec_draft_type_v", &self.spec_draft_type_v),
        ] {
            if !t.is_empty() && !valid_cache_type(t) {
                return Err(CoreError::Config(format!(
                    "{label} must be one of {} (or empty), got {t:?}",
                    CACHE_TYPES.join(", ")
                )));
            }
        }
        for ot in &self.spec_draft_override_tensor {
            if !valid_override_tensor(ot) {
                return Err(CoreError::Config(format!(
                    "spec_draft_override_tensor entries must be PATTERN=DEVICE, got {ot:?}"
                )));
            }
        }
        if !self.numa.is_empty() && !matches!(self.numa.as_str(), "distribute" | "isolate") {
            return Err(CoreError::Config(format!(
                "numa must be \"distribute\" or \"isolate\" (or empty), got {:?}",
                self.numa
            )));
        }
        for lb in &self.logit_bias {
            if !valid_logit_bias(lb) {
                return Err(CoreError::Config(format!(
                    "logit_bias entries must be TOKEN_ID(+/-)BIAS (token id, one +/- \
                     sign, bias magnitude; e.g. \"15043-3\"), got {lb:?}"
                )));
            }
        }
        if let Some(p) = &self.media_path
            && !std::path::Path::new(p).is_dir()
        {
            return Err(CoreError::Config(format!(
                "media_path must be an existing directory (the child serves media files \
                 from it), got {p:?}"
            )));
        }
        if !self.samplers.is_empty()
            && !self.samplers.split(',').all(|s| {
                let s = s.trim();
                !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
            })
        {
            return Err(CoreError::Config(format!(
                "samplers must be comma-separated sampler names (e.g. \"top_k,top_p,typical,min_p\"), got {:?}",
                self.samplers
            )));
        }
        if self.adaptive_target != 0.0 && !(0.0..=1.0).contains(&self.adaptive_target) {
            return Err(CoreError::Config(format!(
                "adaptive_target must be within 0.0..=1.0 (0 = off), got {}",
                self.adaptive_target
            )));
        }
        // Upstream clamps ngram-mod knobs to [0,1024] and rejects a zero
        // lookup length (arg.cpp: n_min/n_max 0..=1024, n_match 1..=1024).
        if self.ngram_mod_n_match > 1024 {
            return Err(CoreError::Config(format!(
                "ngram_mod_n_match must be 0 (engine default) or 1..=1024, got {}",
                self.ngram_mod_n_match
            )));
        }
        if self.ngram_mod_n_max > 1024 {
            return Err(CoreError::Config(format!(
                "ngram_mod_n_max must be 0 (engine default) or within 0..=1024, got {}",
                self.ngram_mod_n_max
            )));
        }
        if self.ngram_mod_n_min > 1024 {
            return Err(CoreError::Config(format!(
                "ngram_mod_n_min must be 0 (engine default) or within 0..=1024, got {}",
                self.ngram_mod_n_min
            )));
        }
        // Same draft-family bound as the ngram knobs (arg.cpp: 0..=1024);
        // the paired n-max is derived per path (e.g. MTP layer count), so
        // only the absolute ceiling is checkable at load time.
        if self.spec_draft_n_min > 1024 {
            return Err(CoreError::Config(format!(
                "spec_draft_n_min must be 0 (engine default) or within 0..=1024, got {}",
                self.spec_draft_n_min
            )));
        }
        if self.main_gpu < -1 {
            return Err(CoreError::Config(format!(
                "main_gpu must be >= -1 (-1 = engine default), got {}",
                self.main_gpu
            )));
        }
        if !self.split_mode.is_empty()
            && !matches!(
                self.split_mode.as_str(),
                "none" | "layer" | "row" | "tensor"
            )
        {
            return Err(CoreError::Config(format!(
                "split_mode must be one of none|layer|row|tensor (or empty), got {:?}",
                self.split_mode
            )));
        }
        if !self.tensor_split.is_empty() {
            validate_tensor_split(&self.tensor_split, "tensor_split")?;
        }
        for (model, overlay) in &self.model_overrides {
            if let Some(ts) = &overlay.tensor_split {
                validate_tensor_split(ts, &format!("model_overrides.{model:?}.tensor_split"))?;
            }
        }
        let effort = self.reasoning_effort.trim();
        if !effort.is_empty() && !REASONING_EFFORT_LEVELS.contains(&effort) {
            return Err(CoreError::Config(format!(
                "reasoning_effort must be one of {} (or empty), got {:?}",
                REASONING_EFFORT_LEVELS.join("|"),
                self.reasoning_effort
            )));
        }
        if self.image_max_tokens > 0
            && self.image_min_tokens > 0
            && self.image_max_tokens < self.image_min_tokens
        {
            return Err(CoreError::Config(format!(
                "image_max_tokens ({}) must be >= image_min_tokens ({})",
                self.image_max_tokens, self.image_min_tokens
            )));
        }
        // -1.0 exactly = engine default sentinel; any other negative is
        // invalid. Margin guards the float compare.
        if (self.yarn_ext_factor - default_yarn_ext_factor()).abs() > f64::EPSILON
            && self.yarn_ext_factor.is_sign_negative()
        {
            return Err(CoreError::Config(format!(
                "yarn_ext_factor must be >= 0.0 (or -1 = engine default), got {}",
                self.yarn_ext_factor
            )));
        }
        if self.yarn_attn_factor < 0.0 || self.yarn_beta_fast < 0.0 || self.yarn_beta_slow < 0.0 {
            return Err(CoreError::Config(
                "yarn_attn_factor/yarn_beta_fast/yarn_beta_slow must be >= 0.0 (0 = engine default)"
                    .into(),
            ));
        }
        if !(-1..=3).contains(&self.prio) {
            return Err(CoreError::Config(format!(
                "prio must be -1..=3 (low..realtime), got {}",
                self.prio
            )));
        }
        if !(-1..=3).contains(&self.prio_batch) {
            return Err(CoreError::Config(format!(
                "prio_batch must be -1..=3, got {}",
                self.prio_batch
            )));
        }
        for kv in &self.override_kv {
            // KEY=TYPE:VALUE with TYPE in int|float|bool|str (upstream spec).
            let shape = kv.contains('=') && kv.contains(':');
            let type_ok = ["int:", "float:", "bool:", "str:"]
                .iter()
                .any(|t| kv.contains(t));
            if !shape || !type_ok {
                return Err(CoreError::Config(format!(
                    "override_kv entries must be KEY=TYPE:VALUE with TYPE int|float|bool|str (e.g. \"tokenizer.ggml.add_bos_token=bool:false\"), got {kv:?}"
                )));
            }
        }
        for cv in self
            .control_vectors_scaled
            .iter()
            .chain(&self.control_vectors)
        {
            if cv.trim().is_empty() {
                return Err(CoreError::Config(
                    "control_vectors/control_vectors_scaled entries must be non-empty paths".into(),
                ));
            }
        }
        if !self.control_vector_layer_range.is_empty()
            && !valid_cpu_range(&self.control_vector_layer_range)
        {
            return Err(CoreError::Config(format!(
                "control_vector_layer_range must be \"lo-hi\" with lo <= hi, got {:?}",
                self.control_vector_layer_range
            )));
        }
        if !self.tensor_preset.is_empty() && tensor_preset_entries(&self.tensor_preset).is_none() {
            return Err(CoreError::Config(format!(
                "tensor_preset must be one of moe-cpu-offload (or empty), got {:?}",
                self.tensor_preset
            )));
        }
        for (name, o) in &self.model_overrides {
            if let Some(e) = o.reasoning_effort.as_deref() {
                let e = e.trim();
                if !e.is_empty() && !REASONING_EFFORT_LEVELS.contains(&e) {
                    return Err(CoreError::Config(format!(
                        "model_overrides.{name}.reasoning_effort must be one of {} (or empty), got {e:?}",
                        REASONING_EFFORT_LEVELS.join("|")
                    )));
                }
            }
            if let Some(r) = o.reasoning.as_deref() {
                let r = r.trim();
                if !matches!(r, "on" | "off" | "auto" | "") {
                    return Err(CoreError::Config(format!(
                        "model_overrides.{name}.reasoning must be \"on\", \"off\" or \"auto\", got {r:?}"
                    )));
                }
            }
            if let Some(d) = o.devices.as_ref()
                && d.iter().any(|x| x.trim().is_empty())
            {
                return Err(CoreError::Config(format!(
                    "model_overrides.{name}.devices entries must be non-empty device names"
                )));
            }
        }
        Ok(())
    }

    /// Apply documented `BLAZAR_*` env overrides on top of file values.
    /// Env wins over file; each override fails fast on a malformed value.
    #[allow(clippy::too_many_lines)] // one env var per knob, flat by design
    pub fn with_env_overrides(&self) -> CoreResult<Self> {
        let mut cfg = self.clone();
        let env = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());

        if let Some(v) = env("BLAZAR_HOST") {
            cfg.host = v;
        }
        if let Some(v) = env("BLAZAR_PORT") {
            cfg.port = parse_u16("BLAZAR_PORT", &v)?;
        }
        if let Some(v) = env("BLAZAR_DEFAULT_CTX") {
            cfg.default_ctx = parse_u32("BLAZAR_DEFAULT_CTX", &v)?;
        }
        if let Some(v) = env("BLAZAR_IDLE_SLEEP_SECS") {
            cfg.idle_sleep_secs = parse_u64("BLAZAR_IDLE_SLEEP_SECS", &v)?;
        }
        if let Some(v) = env("BLAZAR_IDLE_TIMEOUT_SECS") {
            cfg.idle_timeout_secs = parse_u64("BLAZAR_IDLE_TIMEOUT_SECS", &v)?;
        }
        if let Some(v) = env("BLAZAR_PRELOAD") {
            // Comma-separated model list: BLAZAR_PRELOAD=m1,m2:q4_0
            cfg.preload = v
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
        }
        if let Some(v) = env("BLAZAR_IDLE_RAM_WARM") {
            cfg.idle_ram_warm = parse_bool("BLAZAR_IDLE_RAM_WARM", &v)?;
        }
        if let Some(v) = env("BLAZAR_MAX_LOADED_MODELS") {
            cfg.max_loaded_models = parse_u32("BLAZAR_MAX_LOADED_MODELS", &v)?;
        }
        if let Some(v) = env("BLAZAR_CHILD_TRANSPORT") {
            cfg.child_transport = v;
        }
        if let Some(v) = env("BLAZAR_ENGINE_ASSET") {
            cfg.engine_asset = v;
        }
        if let Some(v) = env("BLAZAR_DOWNLOAD_CONNECTIONS") {
            cfg.download_connections = parse_u32("BLAZAR_DOWNLOAD_CONNECTIONS", &v)?;
        }
        if let Some(v) = env("BLAZAR_DOWNLOAD_SPEED_LIMIT_MB") {
            cfg.download_speed_limit_mb = parse_f64("BLAZAR_DOWNLOAD_SPEED_LIMIT_MB", &v)?;
        }
        if let Some(v) = env("BLAZAR_WHISPER_STREAM_CHUNK_MS") {
            cfg.whisper_stream_chunk_ms = parse_u64("BLAZAR_WHISPER_STREAM_CHUNK_MS", &v)?;
        }
        if let Some(v) = env("BLAZAR_WHISPER_EXTRA_ARGS") {
            // Comma-split like BLAZAR_PRELOAD; flag values that themselves
            // contain commas belong in the TOML list key.
            cfg.whisper_extra_args = Some(split_extra_args_env("BLAZAR_WHISPER_EXTRA_ARGS", &v)?);
        }
        if let Some(v) = env("BLAZAR_SDCPP_EXTRA_ARGS") {
            cfg.sdcpp_extra_args = Some(split_extra_args_env("BLAZAR_SDCPP_EXTRA_ARGS", &v)?);
        }
        if let Some(v) = env("BLAZAR_SPEC") {
            cfg.spec = v;
        }
        if let Some(v) = env("BLAZAR_LAZY_MODE") {
            cfg.lazy_mode = v;
        }
        if let Some(v) = env("BLAZAR_SERVER_TOOLS") {
            cfg.server_tools = Some(v);
        }
        if let Some(v) = env("BLAZAR_SERVER_TOOLS_RUNTIME") {
            cfg.server_tools_runtime = Some(v);
        }
        if let Some(v) = env("BLAZAR_MCP_SERVERS_CONFIG") {
            cfg.mcp_servers_config = Some(v);
        }
        if let Some(v) = env("BLAZAR_MCP_SERVERS_JSON") {
            cfg.mcp_servers_json = Some(v);
        }
        if let Some(v) = env("BLAZAR_CACHE_REUSE") {
            cfg.cache_reuse = parse_u32("BLAZAR_CACHE_REUSE", &v)?;
        }
        if let Some(v) = env("BLAZAR_KEYS") {
            // `name:key[,name:key...]` - machine-composition-friendly form
            // of the [[keys]] tables; budgets/scopes stay file-only.
            cfg.keys = v
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| {
                    let (name, key) = s.split_once(':').unwrap_or((s, s));
                    ApiKey {
                        name: name.to_string(),
                        key: key.to_string(),
                        ..ApiKey::default()
                    }
                })
                .collect();
        }
        if let Some(v) = env("BLAZAR_RPC_SERVERS") {
            cfg.rpc_servers = v;
        }
        if let Some(v) = env("BLAZAR_CACHE_RAM_MB") {
            cfg.cache_ram_mb = parse_i64("BLAZAR_CACHE_RAM_MB", &v)?;
        }
        if let Some(v) = env("BLAZAR_CPU_RANGE") {
            cfg.cpu_range = v;
        }
        if let Some(v) = env("BLAZAR_POLL") {
            cfg.poll = parse_u32("BLAZAR_POLL", &v)?;
        }
        if let Some(v) = env("BLAZAR_REASONING_FORMAT") {
            cfg.reasoning_format = v;
        }
        if let Some(v) = env("BLAZAR_SLOTS") {
            cfg.slots = parse_u32("BLAZAR_SLOTS", &v)?;
        }
        if let Some(v) = env("BLAZAR_CACHE_TYPE") {
            cfg.cache_type = v;
        }
        if let Some(v) = env("BLAZAR_SPEC_CACHE") {
            cfg.spec_cache = parse_bool("BLAZAR_SPEC_CACHE", &v)?;
        }
        if let Some(v) = env("BLAZAR_SPEC_AUTO_NGRAM") {
            cfg.spec_auto_ngram = parse_bool("BLAZAR_SPEC_AUTO_NGRAM", &v)?;
        }
        if let Some(v) = env("BLAZAR_SPEC_AUTO_MANAGE") {
            cfg.spec_auto_manage = parse_bool("BLAZAR_SPEC_AUTO_MANAGE", &v)?;
        }
        if let Some(v) = env("BLAZAR_UBATCH_AUTO") {
            cfg.ubatch_auto = parse_bool("BLAZAR_UBATCH_AUTO", &v)?;
        }
        if let Some(v) = env("BLAZAR_CTX_EXTEND") {
            cfg.ctx_extend = parse_f64("BLAZAR_CTX_EXTEND", &v)?;
        }
        if let Some(v) = env("BLAZAR_CPU_MOE_N") {
            cfg.cpu_moe_n = parse_i32("BLAZAR_CPU_MOE_N", &v)?;
        }
        if let Some(v) = env("BLAZAR_CPU_FFN_N") {
            cfg.cpu_ffn_n = parse_i32("BLAZAR_CPU_FFN_N", &v)?;
        }
        if let Some(v) = env("BLAZAR_OVERRIDE_TENSOR") {
            cfg.override_tensor = v
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect();
        }

        Self::apply_wave_env_overrides(&mut cfg)?;

        if let Some(v) = env("BLAZAR_SLOT_PROMPT_SIMILARITY") {
            cfg.slot_prompt_similarity = parse_f64("BLAZAR_SLOT_PROMPT_SIMILARITY", &v)?;
        }
        if let Some(v) = env("BLAZAR_SENTINEL") {
            cfg.sentinel = parse_bool("BLAZAR_SENTINEL", &v)?;
        }
        if let Some(v) = env("BLAZAR_SENTINEL_STALL_SECS") {
            cfg.sentinel_stall_secs = parse_u64("BLAZAR_SENTINEL_STALL_SECS", &v)?;
        }
        if let Some(v) = env("BLAZAR_SENTINEL_ENFORCE") {
            cfg.sentinel_enforce = parse_bool("BLAZAR_SENTINEL_ENFORCE", &v)?;
        }
        if let Some(v) = env("BLAZAR_AUDIT_LOG") {
            cfg.audit_log = parse_bool("BLAZAR_AUDIT_LOG", &v)?;
        }
        cfg.validate()?;
        Ok(cfg)
    }

    /// Later-wave env knobs (`BLAZAR_AGENT` ..= `BLAZAR_ENGINE_CHECK_SECS`),
    /// split out only to keep `with_env_overrides` under the line budget.
    fn apply_wave_env_overrides(cfg: &mut Self) -> CoreResult<()> {
        let env = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
        if let Some(v) = env("BLAZAR_AGENT") {
            cfg.agent = parse_bool("BLAZAR_AGENT", &v)?;
        }
        if let Some(v) = env("BLAZAR_SESSIONS") {
            cfg.sessions = parse_bool("BLAZAR_SESSIONS", &v)?;
        }
        if let Some(v) = env("BLAZAR_ROUTER") {
            cfg.router = parse_bool("BLAZAR_ROUTER", &v)?;
        }
        if let Some(v) = env("BLAZAR_ROUTER_MAX_MODELS") {
            cfg.router_max_models = parse_u32("BLAZAR_ROUTER_MAX_MODELS", &v)?;
        }
        if let Some(v) = env("BLAZAR_DEVICES") {
            cfg.devices = v
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect();
        }
        if let Some(v) = env("BLAZAR_ENGINE_CHECK_SECS") {
            cfg.engine_check_secs = parse_u64("BLAZAR_ENGINE_CHECK_SECS", &v)?;
        }
        Ok(())
    }
}

fn parse_u16(key: &str, raw: &str) -> CoreResult<u16> {
    raw.parse::<u16>()
        .map_err(|e| CoreError::Config(format!("invalid {key} {raw:?}: {e}")))
}
fn parse_u32(key: &str, raw: &str) -> CoreResult<u32> {
    raw.parse::<u32>()
        .map_err(|e| CoreError::Config(format!("invalid {key} {raw:?}: {e}")))
}
fn parse_u64(key: &str, raw: &str) -> CoreResult<u64> {
    raw.parse::<u64>()
        .map_err(|e| CoreError::Config(format!("invalid {key} {raw:?}: {e}")))
}
fn parse_i64(key: &str, raw: &str) -> CoreResult<i64> {
    raw.parse::<i64>()
        .map_err(|e| CoreError::Config(format!("invalid {key} {raw:?}: {e}")))
}
/// `tensor_split` syntax shared by the global knob and every per-model
/// overlay: comma-separated positive finite numbers (ratios, e.g. "3,1").
/// A blank value means unset (the C6 inherit path), so it validates clean.
fn validate_tensor_split(value: &str, origin: &str) -> CoreResult<()> {
    if value.trim().is_empty() {
        return Ok(());
    }
    for part in value.split(',') {
        let ok = part
            .trim()
            .parse::<f64>()
            .is_ok_and(|v| v.is_finite() && v > 0.0);
        if !ok {
            return Err(CoreError::Config(format!(
                "{origin} entries must be positive numbers (e.g. \"3,1\"), got {part:?}"
            )));
        }
    }
    Ok(())
}
fn parse_f64(key: &str, raw: &str) -> CoreResult<f64> {
    raw.parse::<f64>()
        .map_err(|e| CoreError::Config(format!("invalid {key} {raw:?}: {e}")))
}
fn parse_bool(key: &str, raw: &str) -> CoreResult<bool> {
    raw.parse::<bool>()
        .map_err(|_| CoreError::Config(format!("invalid {key} {raw:?}: expected true or false")))
}
/// Split a comma-separated extra-args env var into flag tokens. Empty
/// segments are dropped; an all-empty value or a non-flag first token is
/// a config error (same rule the TOML list validation enforces).
fn split_extra_args_env(key: &str, raw: &str) -> CoreResult<Vec<String>> {
    let tokens: Vec<String> = raw
        .split(',')
        .map(|t| t.trim().to_string())
        .filter(|t| !t.is_empty())
        .collect();
    if tokens.is_empty() {
        return Err(CoreError::Config(format!(
            "invalid {key} {raw:?}: expected comma-separated engine flags"
        )));
    }
    if !tokens[0].starts_with('-') {
        return Err(CoreError::Config(format!(
            "invalid {key} {raw:?}: must start with a flag token - values ride their preceding flag"
        )));
    }
    Ok(tokens)
}
fn parse_i32(key: &str, raw: &str) -> CoreResult<i32> {
    raw.parse::<i32>()
        .map_err(|e| CoreError::Config(format!("invalid {key} {raw:?}: {e}")))
}

fn default_stall_secs() -> u64 {
    30
}

fn default_preemption() -> String {
    "off".to_string()
}

fn default_preempt_after_ms() -> u64 {
    250
}

fn default_child_header_timeout_secs() -> u64 {
    120
}

fn default_admission_drain_secs() -> u64 {
    30
}

fn default_sdcpp_child_header_timeout_secs() -> u64 {
    900
}

fn default_media_job_wait_secs() -> u64 {
    900
}

fn default_raw_lane_max_tokens() -> u64 {
    2048
}

fn default_prompt_recipe() -> String {
    "child".into()
}

fn default_decode_policy() -> String {
    "free".into()
}

/// `lo-hi` decimal CPU range with lo <= hi (upstream `--cpu-range` syntax).
fn valid_cpu_range(s: &str) -> bool {
    let Some((lo, hi)) = s.split_once('-') else {
        return false;
    };
    match (lo.parse::<u32>(), hi.parse::<u32>()) {
        (Ok(lo), Ok(hi)) => lo <= hi,
        _ => false,
    }
}

/// Hex CPU mask: optional 0x prefix, then one or more hex digits (bit
/// N = CPU N; upstream accepts arbitrarily long masks).
fn valid_cpu_mask(s: &str) -> bool {
    let digits = s.strip_prefix("0x").unwrap_or(s);
    !digits.is_empty() && digits.chars().all(|c| c.is_ascii_hexdigit())
}

/// `TOKEN_ID(+/-)BIAS` - decimal token id, one sign, decimal bias
/// magnitude (the sign is required so `15043-3` and `15043+3` are
/// distinct; upstream applies the bias verbatim).
fn valid_logit_bias(s: &str) -> bool {
    let Some(pos) = s.find(['+', '-']) else {
        return false;
    };
    let (id, rest) = s.split_at(pos);
    let bias = &rest[1..];
    !id.is_empty()
        && id.chars().all(|c| c.is_ascii_digit())
        && !bias.is_empty()
        && bias.chars().all(|c| c.is_ascii_digit())
}

fn default_slots() -> u32 {
    0
}

fn default_fleet_heartbeat_secs() -> u64 {
    15
}

fn default_fleet_ttl_secs() -> u64 {
    45
}

fn default_discovery_port() -> u16 {
    11439
}

fn default_agent_port() -> u16 {
    11440
}

fn default_agent_policy() -> String {
    "ask-owner".into()
}

fn default_true() -> bool {
    true
}

fn default_reserve_default_tokens() -> u64 {
    1024
}

fn default_engine_check_secs() -> u64 {
    86_400 // daily; 0 disables
}

/// KV cache types upstream accepts for K and V (`-ctk`/`-ctv`), plus the
/// `turbo3`/`turbo4` grades from the turboquant fork lineage (WHT-rotated
/// KV, ~4.3x/3.8x compression). Turbo grades are fork-only: upstream
/// llama-server rejects them at child load, and the capacity ladder never
/// auto-adopts them - they ride an explicit user pin (config or override)
/// on a fork lane, with quality evidence in the kv-quality receipts.
/// `turbo2` stays out until it carries a measured receipt. `f8_e4m3` is
/// the OCP-FP8 KV grade (upstream PR #28392): pin-only for now - the
/// ladder never auto-selects it until quality receipts land, the profile
/// compiler drops it on MLA/DeepSeek-class models (upstream excludes fp8
/// caches there), and a probed manifest lacking the grade drops the pin
/// with an engine-update hint.
pub const CACHE_TYPES: &[&str] = &[
    "f32", "f16", "bf16", "f8_e4m3", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1", "turbo3",
    "turbo4",
];

fn valid_cache_type(s: &str) -> bool {
    s.is_empty() || CACHE_TYPES.contains(&s)
}

const LOAD_MODES: [&str; 4] = ["", "mmap", "mlock", "direct-io"];

fn valid_override_tensor(s: &str) -> bool {
    match s.split_once('=') {
        Some((pat, dev)) => !pat.is_empty() && !dev.is_empty(),
        None => false,
    }
}

/// Shared, swappable config: the daemon's single source of truth.
///
/// The supervisor owns one handle and the gateway reads through it, so a
/// hot reload swaps ONE object and every reader sees the new generation
/// at its next read - no second copy to drift stale. Reads clone an
/// `Arc<Config>` (cheap pointer bump) and never hold the lock beyond
/// that clone, so no guard can cross an `.await` by construction.
#[derive(Clone, Debug)]
pub struct ConfigHandle(std::sync::Arc<std::sync::RwLock<std::sync::Arc<Config>>>);

impl ConfigHandle {
    #[must_use]
    pub fn new(config: Config) -> Self {
        Self(std::sync::Arc::new(std::sync::RwLock::new(
            std::sync::Arc::new(config),
        )))
    }

    /// Current config generation. The clone is an `Arc` bump; callers
    /// treat the returned value as a read-only snapshot for the whole
    /// operation they are inside (snapshot-once discipline - prevents
    /// torn reads that straddle a reload).
    #[must_use]
    pub fn cfg(&self) -> std::sync::Arc<Config> {
        std::sync::Arc::clone(&self.0.read().expect("config lock"))
    }

    /// Install a new generation; returns the previous one so callers
    /// can diff for side effects (preload list changes, reload events).
    #[must_use]
    pub fn swap(&self, next: Config) -> std::sync::Arc<Config> {
        let mut guard = self.0.write().expect("config lock");
        std::mem::replace(&mut *guard, std::sync::Arc::new(next))
    }
}

#[cfg(test)]
#[allow(non_snake_case)]
mod tests {
    use super::*;

    #[test]
    fn unit__capability_lane_auto_install__enabled_by_default() {
        assert!(
            Config::default().capability_lane_auto_install,
            "curated-lane rescue is the default experience; registry-only scope bounds it"
        );
    }

    #[test]
    fn unit__capability_lane_auto_install__explicit_opt_out_overrides_default() {
        let cfg: Config = toml::from_str("capability_lane_auto_install = false").unwrap();
        assert!(!cfg.capability_lane_auto_install);
    }

    #[test]
    fn unit__boot_extra_args__structure_validated_and_reserved_deferred_to_compile() {
        // Config layer enforces shape only (non-empty trimmed tokens,
        // flag-first); engine pins + manifest gating are the profile
        // dialect's authority, so a reserved flag like --port passes
        // here and dies at child compile with the teaching error.
        let good = Config {
            sdcpp_extra_args: Some(vec![
                "--control-net".into(),
                "/models/cnet.safetensors".into(),
            ]),
            whisper_extra_args: Some(vec!["--suppress-nst".into()]),
            ..Config::default()
        };
        good.validate().expect("well-formed lists validate");

        let empty_tok = Config {
            sdcpp_extra_args: Some(vec!["--taesd".into(), "  ".into()]),
            ..Config::default()
        };
        let err = empty_tok.validate().unwrap_err().to_string();
        assert!(err.contains("non-empty after trimming"), "got: {err}");

        let bare_first = Config {
            whisper_extra_args: Some(vec!["4".into(), "--threads".into()]),
            ..Config::default()
        };
        let err = bare_first.validate().unwrap_err().to_string();
        assert!(err.contains("must start with a flag token"), "got: {err}");
    }

    #[test]
    fn unit__fleet_contribute_join__shape_and_loopback_refused_valid_passes() {
        // Prod intent: the contributor daemon must point at ANOTHER
        // box's gateway. Loopback bases self-join for no effect, and
        // non-URL junk would only die later inside the worker child.
        let valid = Config {
            fleet_contribute_join: Some("http://192.168.1.20:11435".into()),
            ..Config::default()
        };
        valid.validate().expect("remote gateway base validates");

        for bad_base in [
            "192.168.1.20:11435",       // no scheme
            "ftp://192.168.1.20:11435", // wrong scheme
            "http://",                  // no host
        ] {
            let err = Config {
                fleet_contribute_join: Some(bad_base.into()),
                ..Config::default()
            }
            .validate()
            .unwrap_err()
            .to_string();
            assert!(
                err.contains("must be an http(s)://host:port gateway base"),
                "shape refuse for {bad_base:?}, got: {err}"
            );
        }

        for self_join in [
            "http://127.0.0.1:11435",
            "http://localhost:11435",
            "http://127.1.2.3:11435",
        ] {
            let err = Config {
                fleet_contribute_join: Some(self_join.into()),
                ..Config::default()
            }
            .validate()
            .unwrap_err()
            .to_string();
            assert!(
                err.contains("points back at this daemon"),
                "loopback refuse for {self_join:?}, got: {err}"
            );
        }
    }

    #[test]
    fn unit__split_extra_args_env__trims_drops_empties_and_refuses_bare_leads() {
        let split =
            split_extra_args_env("K", " --taesd , , /models/tae.safetensors ,, --threads, 4 ")
                .expect("comma list splits");
        assert_eq!(
            split,
            vec![
                "--taesd".to_string(),
                "/models/tae.safetensors".to_string(),
                "--threads".to_string(),
                "4".to_string(),
            ]
        );
        assert!(split_extra_args_env("K", " , , ").is_err());
        let err = split_extra_args_env("K", "cnet.safetensors")
            .unwrap_err()
            .to_string();
        assert!(err.contains("must start with a flag token"), "got: {err}");
    }

    /// Live receipt 2026-09-29: a minimal config.toml (the validate
    /// sandbox writes exactly `port = N` + a model override) ran the
    /// daemon with the adaptive reshaper dead for the whole reshape
    /// campaign - no adoption under 8-stream load for 300s. This pin is
    /// the contract: omitting a key must inherit the DOCUMENTED default
    /// (`Config::default()`), never a serde zero-value.
    #[test]
    fn unit__from_toml__minimal_config_inherits_documented_defaults() {
        let cfg = Config::from_toml("port = 1234").expect("minimal config parses");
        assert_eq!(cfg.port, 1234);
        assert!(cfg.adaptive_slots, "adaptive_slots must default ON");
        assert_eq!(
            cfg.slots_policy,
            SlotsPolicy::Demand,
            "slots must default to the demand-first policy"
        );
        assert!(cfg.warmup);
        assert_eq!(cfg.raw_lane_max_tokens, 2048);
    }

    /// `slots_policy` is a closed lowercase enum: the documented values
    /// parse, anything else fails fast instead of falling back silently.
    #[test]
    fn unit__from_toml__slots_policy_parses_lowercase_and_rejects_unknown() {
        let cfg = Config::from_toml("slots_policy = \"capacity\"").expect("capacity policy parses");
        assert_eq!(cfg.slots_policy, SlotsPolicy::Capacity);
        let cfg = Config::from_toml("slots_policy = \"demand\"").expect("demand policy parses");
        assert_eq!(cfg.slots_policy, SlotsPolicy::Demand);
        let err = Config::from_toml("slots_policy = \"throughput\"")
            .expect_err("an unknown policy must not parse");
        assert!(err.to_string().contains("throughput"), "{err}");
    }

    #[test]
    fn unit__mcp_server__env_clear_tri_state() {
        // Absent: no opinion spelled out - stdio spawn scrubs (the
        // secure default), url servers stay valid without opting out.
        let absent_stdio = toml::from_str::<McpServer>(
            "name = \"srv\"\ncommand = [\"uvx\", \"mcp-server-fetch\"]",
        )
        .expect("minimal stdio server parses");
        assert!(absent_stdio.env_clear.is_none());
        let absent_url =
            toml::from_str::<McpServer>("name = \"srv\"\nurl = \"http://127.0.0.1:8808/mcp\"")
                .expect("minimal url server parses");
        assert!(absent_url.env_clear.is_none());
        // Explicit legacy opt-out still parses.
        let inherit = toml::from_str::<McpServer>(
            "name = \"srv\"\ncommand = [\"uvx\", \"mcp-server-fetch\"]\nenv_clear = false",
        )
        .expect("explicit inherit parses");
        assert_eq!(inherit.env_clear, Some(false));
        // Explicit scrub round-trips too.
        let scrubbed = toml::from_str::<McpServer>(
            "name = \"srv\"\ncommand = [\"uvx\", \"mcp-server-fetch\"]\nenv_clear = true",
        )
        .expect("explicit scrub parses");
        assert_eq!(scrubbed.env_clear, Some(true));
        // Absent url server is config-valid: the url guard only fires
        // on an EXPLICIT env_clear (sandbox options are stdio-only).
        let mut cfg = Config::default();
        cfg.mcp.push(absent_url);
        cfg.validate()
            .expect("url server without env_clear is valid");
    }

    #[test]
    fn unit__flatten_hierarchy__sections_parse_identical_to_flat() {
        let nested = Config::from_toml(
            "[gateway]\nhost = \"127.0.0.1\"\nport = 11500\n\n[resources]\ndefault_ctx = 4096\nmax_loaded_models = 3\n",
        )
        .expect("nested sections parse");
        let flat = Config::from_toml(
            "host = \"127.0.0.1\"\nport = 11500\ndefault_ctx = 4096\nmax_loaded_models = 3\n",
        )
        .expect("flat spelling parses");
        assert_eq!(
            nested.to_toml().expect("serialize"),
            flat.to_toml().expect("serialize")
        );
    }

    #[test]
    fn unit__flatten_hierarchy__prefix_families_hoist() {
        let nested = Config::from_toml(
            "[speculative]\nspec_draft_p_min = 0.9\n\n[diffusion]\nsdcpp_max_vram = \"2048\"\n",
        )
        .expect("prefix-family sections parse");
        let flat = Config::from_toml("spec_draft_p_min = 0.9\nsdcpp_max_vram = \"2048\"\n")
            .expect("flat spelling parses");
        assert_eq!(
            nested.to_toml().expect("serialize"),
            flat.to_toml().expect("serialize")
        );
    }

    #[test]
    fn unit__flatten_hierarchy__root_and_section_collision_refused() {
        let err = Config::from_toml("port = 11500\n[gateway]\nport = 11501\n")
            .expect_err("same key twice must refuse");
        let err = err.to_string();
        assert!(
            err.contains("both at the root and inside [gateway]"),
            "{err}"
        );
    }

    #[test]
    fn unit__flatten_hierarchy__foreign_key_names_home_section() {
        let err = Config::from_toml("[gateway]\ndefault_ctx = 4096\n")
            .expect_err("foreign key in section must refuse");
        let err = err.to_string();
        assert!(err.contains("does not accept \"default_ctx\""), "{err}");
        assert!(err.contains("(it belongs to [resources])"), "{err}");
        assert!(
            err.contains("members: host, port, allow_unauthenticated_remote"),
            "{err}"
        );
    }

    #[test]
    fn unit__flatten_hierarchy__empty_section_is_noop_and_unknown_sections_stay_loud() {
        let emptied = Config::from_toml("[gateway]\n").expect("empty section hoists nothing");
        assert_eq!(
            emptied.to_toml().expect("serialize"),
            Config::default().to_toml().expect("serialize")
        );
        // An unrecognized table is not ours to flatten: it keeps today's
        // loud unknown-field failure, naming the offender.
        let err = Config::from_toml("[not_a_section]\nfoo = 1\n")
            .expect_err("unknown section stays a hard error");
        assert!(err.to_string().contains("not_a_section"), "{err:#}");
    }

    #[test]
    fn unit__flatten_hierarchy__section_members_are_real_config_keys() {
        // Drift pin: every allowlisted member must be an actual Config
        // field, so a renamed or removed field breaks this test instead of
        // silently stranding its section entry. The defaults table cannot
        // prove this (Option fields skip-serialize when None), so the
        // deserializer itself is the oracle: a member that exists but
        // takes a different type fails with a TYPE error, while a member
        // that does not exist fails with "unknown field".
        for (section, members) in SECTION_FIELDS {
            for member in *members {
                match Config::from_toml(&format!("{member} = 0\n")) {
                    // The field exists and even accepted the zero - fine.
                    Ok(_) => {}
                    Err(err) => {
                        let err = err.to_string();
                        assert!(
                            !err.contains("unknown field"),
                            "[{section}] lists {member:?} but Config has no such field: {err}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn unit__child_transport__unix_validates_and_garbage_rejects() {
        // F35 lift pin: the unix lane is a first-class transport now -
        // on unix it validates; on every other platform the validator
        // teaches the boundary instead of silently accepting.
        let unix_cfg = Config {
            child_transport: "unix".into(),
            ..Config::default()
        };
        #[cfg(unix)]
        unix_cfg.validate().expect("unix transport must validate");
        #[cfg(not(unix))]
        {
            let err = unix_cfg.validate().unwrap_err().to_string();
            assert!(err.contains("requires a unix platform"), "{err}");
        }
        // Garbage still fails fast with the enum spelled out.
        let grpc_cfg = Config {
            child_transport: "grpc".into(),
            ..Config::default()
        };
        let err = grpc_cfg.validate().unwrap_err().to_string();
        assert!(
            err.contains("tcp") && err.contains("unix") && err.contains("grpc"),
            "{err}"
        );
    }

    #[test]
    fn unit__retired_pins__default_config_has_none() {
        assert_eq!(Config::default().retired_default_pins().len(), 0);
    }

    #[test]
    fn unit__strip_removed_knobs__removed_key_loads_instead_of_locking_out() {
        // The exact shape of every config written while the knob lived:
        // an upgraded binary must load it (warn + strip), never deny.
        let raw = "port = 11435\nauto_restart_engine_switch = false\n";
        let cfg = Config::from_toml(raw).expect("removed knob must not lock out load");
        assert_eq!(cfg.port, 11435);
        let stripped = Config::strip_removed_knobs(raw).expect("strip");
        assert!(
            !stripped.contains("auto_restart_engine_switch"),
            "{stripped}"
        );
        assert!(stripped.contains("port = 11435"), "{stripped}");
    }

    #[test]
    fn unit__strip_removed_knobs__unknown_key_stays_hard_error() {
        // Typo catching survives the strip lane: anything not in
        // REMOVED_KNOBS is still a load failure.
        let err = Config::from_toml("port = 11435\nnot_a_real_knob = true\n")
            .expect_err("unknown keys must stay loud");
        assert!(err.to_string().contains("not_a_real_knob"), "{err:#}");
    }

    #[test]
    fn unit__strip_removed_knobs__clean_config_passes_through_unchanged() {
        let raw = "port = 11435\ndefault_ctx = 4096\n";
        assert_eq!(Config::strip_removed_knobs(raw).expect("strip"), raw);
    }

    #[test]
    fn unit__retired_pins__each_retired_global_value_fires() {
        let pins = Config {
            cache_reuse: 256,
            spec: "off".into(),
            ..Config::default()
        }
        .retired_default_pins();
        assert_eq!(pins.len(), 2, "{pins:?}");
        assert!(
            pins.iter().any(|p| p.contains("cache_reuse = 256")),
            "{pins:?}"
        );
        assert!(
            pins.iter().any(|p| p.contains("spec = \"off\"")),
            "{pins:?}"
        );
        // Current-default values never fire, explicit or not.
        assert_eq!(
            Config {
                cache_reuse: 0,
                spec: "auto".into(),
                ..Config::default()
            }
            .retired_default_pins()
            .len(),
            0
        );
    }

    #[test]
    fn unit__retired_pins__overlay_spec_names_the_model() {
        let mut cfg = Config::default();
        cfg.model_overrides.insert(
            "qwen3.5-9b".into(),
            ModelOverride {
                spec: Some("off".into()),
                ..ModelOverride::default()
            },
        );
        let pins = cfg.retired_default_pins();
        assert_eq!(pins.len(), 1, "{pins:?}");
        assert!(pins[0].contains("qwen3.5-9b"), "{}", pins[0]);
        assert!(pins[0].contains("spec"), "{}", pins[0]);
    }

    #[test]
    fn unit__effective_cache_type_kv__precedence_and_mirror() {
        // Global K set + legacy grade set: V mirrors the legacy grade.
        let mut cfg = Config {
            cache_type: "q5_0".into(),
            cache_type_k: "q8_0".into(),
            ..Config::default()
        };
        let (k, v) = cfg.effective_cache_type_kv("m");
        assert_eq!((k.as_str(), v.as_str()), ("q8_0", "q5_0"));

        // Overlay side beats the global side; the unset counterpart
        // still mirrors the legacy grade.
        cfg.model_overrides.insert(
            "m".into(),
            ModelOverride {
                cache_type_k: Some("q4_0".into()),
                ..ModelOverride::default()
            },
        );
        let (k, v) = cfg.effective_cache_type_kv("m");
        assert_eq!((k.as_str(), v.as_str()), ("q4_0", "q5_0"));

        // Nothing set anywhere: both sides resolve to the legacy value
        // ("" = auto ladder downstream).
        let plain = Config::default();
        let (k, v) = plain.effective_cache_type_kv("any");
        assert!(k.is_empty() && v.is_empty());
    }

    #[test]
    fn unit__cache_type_kv__vocabulary_enforced() {
        let cfg = Config {
            cache_type_k: "q9_x".into(),
            ..Config::default()
        };
        let err = cfg.validate().unwrap_err();
        let msg = format!("{err:?}");
        assert!(msg.contains("cache_type_k must be one of"), "{msg}");

        let mut cfg = Config::default();
        cfg.model_overrides.insert(
            "m".into(),
            ModelOverride {
                cache_type_v: Some("nope".into()),
                ..ModelOverride::default()
            },
        );
        let err = cfg.validate().unwrap_err();
        let msg = format!("{err:?}");
        assert!(
            msg.contains("model_overrides.m.cache_type_v must be one of"),
            "{msg}"
        );
    }

    #[test]
    fn unit__lookup_cache__validation_requires_existing_file() {
        let good = std::env::temp_dir().join("blazar-lc-test.bin");
        std::fs::write(&good, b"ggml").unwrap();
        let cfg = Config {
            lookup_cache_static: Some(good.display().to_string()),
            lookup_cache_dynamic: Some("/definitely/not/present/lc.bin".to_string()),
            ..Config::default()
        };
        let err = cfg.validate().unwrap_err();
        let msg = format!("{err:?}");
        assert!(
            msg.contains("lookup_cache_dynamic") && msg.contains("/definitely/not/present/lc.bin"),
            "error names the field and path: {msg}"
        );
        let _ = std::fs::remove_file(&good);

        // Both existing -> validation passes.
        let d = std::env::temp_dir().join("blazar-lc-test-dyn.bin");
        std::fs::write(&d, b"ggml").unwrap();
        let cfg = Config {
            lookup_cache_static: Some(good.display().to_string()),
            lookup_cache_dynamic: Some(d.display().to_string()),
            ..Config::default()
        };
        let _ = std::fs::write(&good, b"ggml");
        assert!(cfg.validate().is_ok());
        let _ = std::fs::remove_file(&d);
    }

    #[test]
    fn unit__sglang_tuning__spec_algorithm_vocabulary_and_floors() {
        // Draft-free ngram validates bare; dflash validates ONLY with
        // a draft dir (the engine hard-requires the draft model,
        // 2026-10-09 receipt); the EAGLE family rides the resolved
        // draft-pair lane so a bare string pin cannot request it.
        SglangTuning {
            spec_algorithm: Some("ngram".into()),
            ..Default::default()
        }
        .validate("sglang")
        .unwrap_or_else(|e| panic!("spec_algorithm ngram must validate: {e}"));
        SglangTuning {
            spec_algorithm: Some("dflash".into()),
            spec_draft_path: Some("/models/qwen3-eagle3-head".into()),
            ..Default::default()
        }
        .validate("sglang")
        .unwrap_or_else(|e| panic!("spec_algorithm dflash + draft must validate: {e}"));
        // dspine is the same class of algorithm: a trained drafter that
        // hard-requires its draft weights.
        SglangTuning {
            spec_algorithm: Some("dspine".into()),
            spec_draft_path: Some("/models/qwen3-8b-dspine-b16".into()),
            ..Default::default()
        }
        .validate("sglang")
        .unwrap_or_else(|e| panic!("spec_algorithm dspine + draft must validate: {e}"));
        // dspark (DFlash's block-diffusion successor) rides the same
        // trained-drafter contract.
        SglangTuning {
            spec_algorithm: Some("dspark".into()),
            spec_draft_path: Some("/models/qwen3-8b-dspark-head".into()),
            ..Default::default()
        }
        .validate("sglang")
        .unwrap_or_else(|e| panic!("spec_algorithm dspark + draft must validate: {e}"));
        assert!(
            SglangTuning {
                spec_algorithm: Some("dspine".into()),
                ..Default::default()
            }
            .validate("sglang")
            .is_err(),
            "spec_algorithm dspine without spec_draft_path must be rejected"
        );
        assert!(
            SglangTuning {
                spec_algorithm: Some("dflash".into()),
                ..Default::default()
            }
            .validate("sglang")
            .is_err(),
            "spec_algorithm dflash without spec_draft_path must be rejected"
        );
        assert!(
            SglangTuning {
                spec_algorithm: Some("dspark".into()),
                ..Default::default()
            }
            .validate("sglang")
            .is_err(),
            "spec_algorithm dspark without spec_draft_path must be rejected"
        );
        for bad in ["eagle", "EAGLE3", "mtp"] {
            assert!(
                SglangTuning {
                    spec_algorithm: Some(bad.into()),
                    ..Default::default()
                }
                .validate("sglang")
                .is_err(),
                "spec_algorithm {bad} must be rejected"
            );
        }
        // Zero counts are configuration typos, not valid knobs.
        for tun in [
            SglangTuning {
                spec_num_steps: Some(0),
                ..Default::default()
            },
            SglangTuning {
                spec_num_draft_tokens: Some(0),
                ..Default::default()
            },
        ] {
            assert!(
                tun.validate("sglang").is_err(),
                "zero spec counts must be rejected"
            );
        }
        SglangTuning {
            spec_num_steps: Some(3),
            spec_num_draft_tokens: Some(4),
            ..Default::default()
        }
        .validate("sglang")
        .unwrap();
    }

    #[test]
    fn unit__sglang_tuning__hicache_l3_vocabulary_and_dependencies() {
        // L3 tier knobs (sglang >= 0.5.23): the storage backend vocab is
        // upstream's choice list (memory.py:148); write_back and
        // buffer_only only make sense with a storage backend beneath
        // them, and the extra-config blob must be a JSON object string
        // because upstream forwards it verbatim to the backend factory.
        SglangTuning {
            hicache_enable: Some(true),
            hicache_storage_backend: Some("file".into()),
            hicache_write_policy: Some("write_back".into()),
            hicache_io_backend: Some("kernel".into()),
            hicache_host_memory_mode: Some("cache".into()),
            hicache_storage_extra_config: Some(r#"{"k":"v"}"#.into()),
            ..Default::default()
        }
        .validate("sglang")
        .unwrap_or_else(|e| panic!("full L3 tier must validate: {e}"));
        let cases: &[(&str, SglangTuning, &str)] = &[
            (
                "unknown backend",
                SglangTuning {
                    hicache_enable: Some(true),
                    hicache_storage_backend: Some("ceph".into()),
                    ..Default::default()
                },
                "hicache_storage_backend",
            ),
            (
                "storage without hicache_enable",
                SglangTuning {
                    hicache_storage_backend: Some("file".into()),
                    ..Default::default()
                },
                "hicache_enable",
            ),
            (
                "write_back without storage",
                SglangTuning {
                    hicache_enable: Some(true),
                    hicache_write_policy: Some("write_back".into()),
                    ..Default::default()
                },
                "hicache_storage_backend",
            ),
            (
                "buffer_only without storage",
                SglangTuning {
                    hicache_enable: Some(true),
                    hicache_host_memory_mode: Some("buffer_only".into()),
                    ..Default::default()
                },
                "hicache_storage_backend",
            ),
            (
                "unknown io backend",
                SglangTuning {
                    hicache_enable: Some(true),
                    hicache_io_backend: Some("io_uring".into()),
                    ..Default::default()
                },
                "hicache_io_backend",
            ),
            (
                "extra config not a JSON object",
                SglangTuning {
                    hicache_enable: Some(true),
                    hicache_storage_backend: Some("file".into()),
                    hicache_storage_extra_config: Some("[1,2]".into()),
                    ..Default::default()
                },
                "hicache_storage_extra_config",
            ),
        ];
        for (name, tuning, needle) in cases {
            let err = tuning.validate("sglang").expect_err(name).to_string();
            assert!(err.contains(needle), "{name}: {err}");
        }
    }

    #[test]
    fn unit__lmcache_daemon__defaults_match_the_documented_surface() {
        // The defaults ARE the daemon contract the runtime spawns with:
        // loopback bind, MP port 5556 (one off upstream's own 5555
        // default so the daemon never collides with a hand-run
        // `lmcache server`), loopback healthcheck frontend on 8765, a
        // 4 GiB L1 pool and LRU eviction. Everything off by default.
        let d = LmcacheDaemon::default();
        assert!(!d.enabled);
        assert_eq!(d.host, "127.0.0.1");
        assert_eq!(d.port, 5556);
        assert_eq!(d.http_port, 8765);
        assert_eq!(d.l1_size_gb, 4);
        assert_eq!(d.eviction_policy, "LRU");
        d.validate("kv.lmcache").unwrap();
        assert!(!KvSection::default().lmcache.enabled);
    }

    #[test]
    fn unit__lmcache_daemon__validate_rejects_daemon_killing_knobs() {
        // Every bad knob here would kill the daemon at boot (argparse
        // or bind failure) - validate must name it with the fix.
        let cases: &[(&str, LmcacheDaemon, &str)] = &[
            (
                "blank host",
                LmcacheDaemon {
                    host: "  ".into(),
                    ..Default::default()
                },
                "kv.lmcache.host must not be empty",
            ),
            (
                "MP port 0",
                LmcacheDaemon {
                    port: 0,
                    ..Default::default()
                },
                "kv.lmcache.port must be a real port",
            ),
            (
                "healthcheck port 0",
                LmcacheDaemon {
                    http_port: 0,
                    ..Default::default()
                },
                "kv.lmcache.http_port must be a real port",
            ),
            (
                "zero L1 pool",
                LmcacheDaemon {
                    l1_size_gb: 0,
                    ..Default::default()
                },
                "kv.lmcache.l1_size_gb must be 1..=64",
            ),
            (
                "oversized L1 pool",
                LmcacheDaemon {
                    l1_size_gb: 65,
                    ..Default::default()
                },
                "kv.lmcache.l1_size_gb must be 1..=64",
            ),
            (
                "eviction typo",
                LmcacheDaemon {
                    eviction_policy: "lru".into(),
                    ..Default::default()
                },
                "kv.lmcache.eviction_policy must be one of LRU, ARC",
            ),
        ];
        for (name, daemon, needle) in cases {
            let err = daemon.validate("kv.lmcache").expect_err(name).to_string();
            assert!(err.contains(needle), "{name}: {err}");
        }
        // Every documented policy name is accepted, including the
        // case-sensitive compound ones.
        for policy in LmcacheDaemon::EVICTION_POLICIES {
            LmcacheDaemon {
                eviction_policy: policy.into(),
                ..Default::default()
            }
            .validate("kv.lmcache")
            .unwrap_or_else(|e| panic!("policy {policy} must validate: {e}"));
        }
    }

    #[test]
    fn unit__config__lmcache_lane_optins_gated_on_the_shared_daemon() {
        // The vllm connector choice is refused outright (upstream has
        // no cross-layout converter), daemon on or off; the sglang
        // lane needs the shared daemon enabled - both legs and the
        // model_overrides smuggle path die at parse time with the fix
        // in the message.
        for daemon_on in [false, true] {
            let err = Config {
                kv: KvSection {
                    lmcache: LmcacheDaemon {
                        enabled: daemon_on,
                        ..Default::default()
                    },
                    translation: TranslationSection::default(),
                },
                vllm: VllmTuning {
                    kv_offload: VllmKvOffload {
                        enabled: true,
                        connector: KvConnectorChoice::Lmcache,
                        ..Default::default()
                    },
                    ..Default::default()
                },
                ..Default::default()
            }
            .validate()
            .expect_err("vllm leg")
            .to_string();
            assert!(
                err.contains("not available on the vllm lane")
                    && err.contains("\"offload\" connector"),
                "daemon_on={daemon_on}: {err}"
            );
        }

        let sglang_leg = Config {
            sglang: SglangTuning {
                lmcache: SglangLmcache { enabled: true },
                ..Default::default()
            },
            ..Default::default()
        };
        let err = sglang_leg.validate().expect_err("sglang leg").to_string();
        assert!(
            err.contains("sglang.lmcache.enabled requires [kv.lmcache] enabled"),
            "{err}"
        );

        let mut overrides = std::collections::BTreeMap::new();
        overrides.insert(
            "m1".to_string(),
            ModelOverride {
                sglang: Some(SglangTuning {
                    lmcache: SglangLmcache { enabled: true },
                    ..Default::default()
                }),
                ..Default::default()
            },
        );
        let overlay_leg = Config {
            model_overrides: overrides,
            ..Default::default()
        };
        let err = overlay_leg.validate().expect_err("overlay leg").to_string();
        assert!(
            err.contains("model_overrides.m1.sglang.lmcache.enabled requires [kv.lmcache] enabled"),
            "{err}"
        );

        // With the daemon on, the sglang lane validates - that is the
        // whole point of the gate, not a blanket ban.
        Config {
            kv: KvSection {
                lmcache: LmcacheDaemon {
                    enabled: true,
                    ..Default::default()
                },
                translation: TranslationSection::default(),
            },
            sglang: SglangTuning {
                lmcache: SglangLmcache { enabled: true },
                ..Default::default()
            },
            ..Default::default()
        }
        .validate()
        .unwrap_or_else(|e| panic!("sglang lane on the shared daemon must validate: {e}"));
    }

    #[test]
    fn unit__sglang_tuning__paged_experts_knob_exclusivity() {
        // The paged-expert host store, a weights host offload and a
        // sharded spawn are three plans the engine never combines:
        // each pair is refused at parse for the global lane and every
        // model override.
        for where_ in ["sglang", "model_overrides.m1.sglang"] {
            let err = SglangTuning {
                paged_experts: Some(true),
                cpu_offload_gb: Some(4.0),
                ..Default::default()
            }
            .validate(where_)
            .expect_err(where_)
            .to_string();
            assert!(
                err.contains("paged_experts and") && err.contains("cpu_offload_gb"),
                "{where_}: {err}"
            );
            let err = SglangTuning {
                paged_experts: Some(true),
                tp_size: Some(2),
                ..Default::default()
            }
            .validate(where_)
            .expect_err(where_)
            .to_string();
            assert!(err.contains("single-GPU"), "{where_}: {err}");
            let err = SglangTuning {
                paged_experts_num_resident: Some(8),
                ..Default::default()
            }
            .validate(where_)
            .expect_err(where_)
            .to_string();
            assert!(
                err.contains("paged_experts_num_resident needs"),
                "{where_}: {err}"
            );
            // The engaged knob alone validates; geometry and K bounds
            // are compile-time facts the ladder owns.
            SglangTuning {
                paged_experts: Some(true),
                paged_experts_num_resident: Some(8),
                ..Default::default()
            }
            .validate(where_)
            .unwrap_or_else(|e| panic!("{where_}: engaged pair must validate: {e}"));
            // Auto (None) with an offload pin is legal - the ladder
            // simply never auto-engages beside a host offload.
            SglangTuning {
                cpu_offload_gb: Some(4.0),
                ..Default::default()
            }
            .validate(where_)
            .unwrap_or_else(|e| panic!("{where_}: auto + offload must validate: {e}"));
            // Opt-out stays exact: false with any neighbor is inert.
            SglangTuning {
                paged_experts: Some(false),
                ..Default::default()
            }
            .validate(where_)
            .unwrap_or_else(|e| panic!("{where_}: opt-out must validate: {e}"));
        }
    }

    #[test]
    fn unit__vllm_tuning__spec_knob_gates() {
        // Speculative decoding joins the vllm lane as two flat knobs:
        // only the draft-free speculators are first-class (a draft
        // family would strand `--spec-model` outside the struct), a
        // token count without a method never reaches the engine, and
        // zero proposals per step is not speculation. Same gates for
        // the global lane and every model override.
        for where_ in ["vllm", "model_overrides.m1.vllm"] {
            let err = VllmTuning {
                spec_method: Some("eagle".into()),
                ..Default::default()
            }
            .validate(where_)
            .expect_err(where_)
            .to_string();
            assert!(
                err.contains("spec_method must be one of suffix, ngram")
                    && err.contains("extra_args"),
                "{where_}: {err}"
            );
            let err = VllmTuning {
                spec_num_tokens: Some(4),
                ..Default::default()
            }
            .validate(where_)
            .expect_err(where_)
            .to_string();
            assert!(err.contains("spec_num_tokens needs"), "{where_}: {err}");
            let err = VllmTuning {
                spec_method: Some("suffix".into()),
                spec_num_tokens: Some(0),
                ..Default::default()
            }
            .validate(where_)
            .expect_err(where_)
            .to_string();
            assert!(
                err.contains("spec_num_tokens must be >= 1"),
                "{where_}: {err}"
            );
            // The engaged pair and the unset default both validate -
            // the gates refuse pairings, never the feature.
            VllmTuning {
                spec_method: Some("ngram".into()),
                spec_num_tokens: Some(4),
                ..Default::default()
            }
            .validate(where_)
            .unwrap_or_else(|e| panic!("{where_}: engaged pair must validate: {e}"));
            VllmTuning::default()
                .validate(where_)
                .unwrap_or_else(|e| panic!("{where_}: default must validate: {e}"));
        }
    }

    #[test]
    #[allow(non_snake_case)] // unit__<x>__<y> double-underscore convention
    fn unit__sglang_tuning__lmcache_and_hicache_are_exclusive() {
        // Upstream 0.5.23 rejects --enable-lmcache together with
        // --enable-hierarchical-cache at engine boot; the same XOR
        // fires earlier here for the global lane and every override.
        for where_ in ["sglang", "model_overrides.m1.sglang"] {
            let err = SglangTuning {
                lmcache: SglangLmcache { enabled: true },
                hicache_enable: Some(true),
                ..Default::default()
            }
            .validate(where_)
            .expect_err(where_)
            .to_string();
            assert!(
                err.contains("lmcache.enabled and") && err.contains("hicache_enable"),
                "{where_}: {err}"
            );
            // LMCache alone (radix cache stays on by default) is fine.
            SglangTuning {
                lmcache: SglangLmcache { enabled: true },
                ..Default::default()
            }
            .validate(where_)
            .unwrap_or_else(|e| panic!("{where_}: lmcache alone must validate: {e}"));
        }
    }

    #[test]
    // suite convention: unit__scenario__expected (6b)
    #[allow(non_snake_case)]
    fn unit__translation_section__allow_admits_only_known_builtins() {
        // Defaults: knob off, nothing admitted - valid.
        assert!(TranslationSection::default().validate().is_ok());
        // On with an empty allow list = every built-in - valid.
        assert!(
            TranslationSection {
                enabled: true,
                allow: vec![]
            }
            .validate()
            .is_ok()
        );
        // Narrowed to a known id - valid.
        assert!(
            TranslationSection {
                enabled: true,
                allow: vec!["repage".into()]
            }
            .validate()
            .is_ok()
        );
        // Unknown id: the error teaches the known set.
        let err = TranslationSection {
            enabled: true,
            allow: vec!["gqa-split".into()],
        }
        .validate()
        .expect_err("unknown converter must fail validation");
        assert!(
            err.contains("unknown converter") && err.contains("defuse, repage"),
            "{err}"
        );
        // And Config::validate propagates the section error.
        let mut cfg = Config::default();
        cfg.kv.translation.allow = vec!["bogus".into()];
        assert!(cfg.validate().is_err());
    }

    #[test]
    // suite convention: unit__scenario__expected (6b)
    #[allow(non_snake_case)]
    fn unit__kv_translation__parses_from_toml_and_defaults_off() {
        let cfg =
            Config::from_toml("[kv]\n[kv.translation]\nenabled = true\nallow = [\"defuse\"]\n")
                .expect("kv.translation stanza must parse");
        assert!(cfg.kv.translation.enabled);
        assert_eq!(cfg.kv.translation.allow, vec!["defuse".to_string()]);
        // Absent stanza: the whole translation surface stays off.
        let bare = Config::from_toml("").expect("bare config must parse");
        assert!(!bare.kv.translation.enabled);
        assert_eq!(bare.kv.translation.allow, [] as [std::string::String; 0]);
    }

    #[test]
    // suite convention: unit__scenario__expected (6b)
    #[allow(non_snake_case)]
    fn unit__capability_registry_pubkey__shape_gated_at_load_not_fetch() {
        // Absent by default: the compiled-in key anchors verification.
        assert!(Config::default().capability_registry_pubkey.is_none());

        // A well-formed 44-char raw-key pin (real shape, decodes to 32
        // bytes at the fetch site) passes load-time validation.
        let good = Config::from_toml(
            "capability_registry_pubkey = \"WnTgolleCcVJEMo0hjvywAS5PsKJZIGh0d8ETBdx+Xw=\"",
        )
        .expect("well-formed pubkey pin must parse");
        assert!(good.validate().is_ok());

        // Typos fail at config load (from_toml parses + validates in
        // one step) with the shape spelled out, not at fetch time in a
        // running daemon.
        for bad in [
            "AAAA",                                          // too short
            "WnTgolleCcVJEMo0hjvywAS5PsKJZIGh0d8ETBdx+Xw",   // 43 chars, missing '='
            "WnTgolleCcVJEMo0hjvywAS5PsKJZIGh0d8ETBdx+Xw==", // double padding
            "not!base64!key!with!symbols!padding!to!44!x==", // charset
        ] {
            let err = Config::from_toml(&format!("capability_registry_pubkey = \"{bad}\""))
                .expect_err("malformed pubkey pin must fail at config load");
            assert!(
                err.to_string().contains("capability_registry_pubkey")
                    && err.to_string().contains("blazar registry keygen"),
                "teaching names the knob and the generator: {err}"
            );
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)] // one table-driven vocabulary contract
    fn unit__sglang_tuning__disagg_vocabulary_and_role_dependencies() {
        // PD disaggregation knobs (sglang 0.5.23 flag surface): roles
        // and transfer backends are closed upstream vocabularies; the
        // decode-only knobs require a decode role; radix cache is
        // refused under the fake backend (upstream rejects the combo)
        // and when no real transfer backend is configured at all.
        SglangTuning {
            disagg_mode: Some("prefill".into()),
            disagg_transfer_backend: Some("mooncake_tcp".into()),
            disagg_bootstrap_port: Some(8998),
            ..Default::default()
        }
        .validate("sglang")
        .unwrap_or_else(|e| panic!("prefill role must validate: {e}"));
        SglangTuning {
            pdmux_enable: Some(true),
            pdmux_config_path: Some("/etc/blazar/pdmux.yaml".into()),
            ..Default::default()
        }
        .validate("sglang")
        .unwrap_or_else(|e| panic!("pdmux collocation must validate: {e}"));
        SglangTuning {
            disagg_mode: Some("decode".into()),
            disagg_transfer_backend: Some("fake".into()),
            disagg_decode_allocation_policy: Some("prefill_complete".into()),
            ..Default::default()
        }
        .validate("sglang")
        .unwrap_or_else(|e| panic!("decode role must validate: {e}"));
        // Two chunks: the full table outgrew the stack-array lint once
        // the fused-kernel cases landed.
        let head: Vec<(&str, SglangTuning, &str)> = vec![
            (
                "unknown role",
                SglangTuning {
                    disagg_mode: Some("router".into()),
                    ..Default::default()
                },
                "disagg_mode",
            ),
            (
                "unknown transfer backend",
                SglangTuning {
                    disagg_mode: Some("decode".into()),
                    disagg_transfer_backend: Some("ucx".into()),
                    ..Default::default()
                },
                "disagg_transfer_backend",
            ),
            (
                "unknown allocation policy",
                SglangTuning {
                    disagg_mode: Some("decode".into()),
                    disagg_decode_allocation_policy: Some("auto".into()),
                    ..Default::default()
                },
                "disagg_decode_allocation_policy",
            ),
            (
                "allocation policy on non-decode lane",
                SglangTuning {
                    disagg_decode_allocation_policy: Some("early".into()),
                    ..Default::default()
                },
                "disagg_mode",
            ),
            (
                "radix cache under fake backend",
                SglangTuning {
                    disagg_mode: Some("decode".into()),
                    disagg_transfer_backend: Some("fake".into()),
                    disagg_decode_radix_cache: Some(true),
                    ..Default::default()
                },
                "disagg_decode_radix_cache",
            ),
            (
                "radix cache without transfer backend",
                SglangTuning {
                    disagg_mode: Some("decode".into()),
                    disagg_decode_radix_cache: Some(true),
                    ..Default::default()
                },
                "disagg_decode_radix_cache",
            ),
            (
                "pair with manual role",
                SglangTuning {
                    disagg_pair: Some(true),
                    disagg_mode: Some("prefill".into()),
                    ..Default::default()
                },
                "disagg_pair",
            ),
            (
                "attn dp below one",
                SglangTuning {
                    attn_dp_size: Some(0),
                    ..Default::default()
                },
                "attn_dp_size",
            ),
            (
                "cp below one",
                SglangTuning {
                    cp_size: Some(0),
                    ..Default::default()
                },
                "cp_size",
            ),
            (
                "dcp below one",
                SglangTuning {
                    dcp_size: Some(0),
                    ..Default::default()
                },
                "dcp_size",
            ),
            (
                "both fused-kernel vendors at once",
                SglangTuning {
                    megakernel_enable: Some(true),
                    monokernel_enable: Some(true),
                    ..Default::default()
                },
                "megakernel_enable",
            ),
            (
                "cp strategy without context parallelism",
                SglangTuning {
                    cp_strategy: Some("zigzag".into()),
                    ..Default::default()
                },
                "cp_strategy",
            ),
            (
                "cp strategy bad vocabulary",
                SglangTuning {
                    cp_size: Some(2),
                    cp_strategy: Some("random".into()),
                    ..Default::default()
                },
                "cp_strategy",
            ),
            (
                "dcp backend without dcp",
                SglangTuning {
                    dcp_comm_backend: Some("a2a".into()),
                    ..Default::default()
                },
                "dcp_comm_backend",
            ),
            (
                "dcp backend bad vocabulary",
                SglangTuning {
                    dcp_size: Some(2),
                    dcp_comm_backend: Some("ucx".into()),
                    ..Default::default()
                },
                "dcp_comm_backend",
            ),
            (
                "retired cuda graph backend",
                SglangTuning {
                    cuda_graph_backend_decode: Some("tc_piecewise".into()),
                    ..Default::default()
                },
                "cuda_graph_backend_decode",
            ),
            (
                "zero decode polling interval",
                SglangTuning {
                    disagg_decode_polling_interval: Some(0),
                    ..Default::default()
                },
                "disagg_decode_polling_interval",
            ),
            (
                "attn dp does not divide tp",
                SglangTuning {
                    tp_size: Some(4),
                    attn_dp_size: Some(3),
                    ..Default::default()
                },
                "attn_dp_size",
            ),
        ];
        let cases: Vec<(&str, SglangTuning, &str)> = head;
        let tail: Vec<(&str, SglangTuning, &str)> = vec![
            (
                "pdmux without a plan file",
                SglangTuning {
                    pdmux_enable: Some(true),
                    ..Default::default()
                },
                "pdmux_config_path",
            ),
            (
                "pdmux plan without the switch",
                SglangTuning {
                    pdmux_config_path: Some("/etc/blazar/pdmux.yaml".into()),
                    ..Default::default()
                },
                "pdmux_enable",
            ),
            (
                "pdmux alongside the two-child pair",
                SglangTuning {
                    pdmux_enable: Some(true),
                    pdmux_config_path: Some("/etc/blazar/pdmux.yaml".into()),
                    disagg_pair: Some(true),
                    ..Default::default()
                },
                "pdmux_enable",
            ),
            (
                "pdmux alongside a manual role",
                SglangTuning {
                    pdmux_enable: Some(true),
                    pdmux_config_path: Some("/etc/blazar/pdmux.yaml".into()),
                    disagg_mode: Some("prefill".into()),
                    ..Default::default()
                },
                "pdmux_enable",
            ),
        ];
        let mut cases = cases;
        cases.extend(tail);
        for (name, tuning, needle) in cases {
            let err = tuning.validate("sglang").expect_err(name).to_string();
            assert!(err.contains(needle), "{name}: {err}");
        }
    }

    #[test]
    fn unit__sglang_tuning__depth_knob_validation() {
        // retraction_policy is a closed upstream vocabulary; the accept
        // thresholds are probabilities (0..=1); eagle-topk is a count.
        // priority retraction carries an engine-required companion
        // (enable_priority_scheduling), enforced here so the config
        // fails before any spawn.
        SglangTuning {
            retraction_policy: Some("priority".into()),
            enable_priority_scheduling: Some(true),
            speculative_eagle_topk: Some(4),
            speculative_accept_threshold_single: Some(0.1),
            speculative_accept_threshold_acc: Some(0.95),
            ..Default::default()
        }
        .validate("sglang")
        .unwrap();
        SglangTuning {
            retraction_policy: Some("length".into()),
            ..Default::default()
        }
        .validate("sglang")
        .unwrap();
        assert!(
            SglangTuning {
                retraction_policy: Some("priority".into()),
                ..Default::default()
            }
            .validate("sglang")
            .is_err(),
            "priority retraction without enable_priority_scheduling must be rejected"
        );
        for bad in ["random", "fcfs", ""] {
            assert!(
                SglangTuning {
                    retraction_policy: Some(bad.into()),
                    ..Default::default()
                }
                .validate("sglang")
                .is_err(),
                "retraction_policy {bad:?} must be rejected"
            );
        }
        for (single, acc) in [(Some(-0.1), None), (Some(1.5), None), (None, Some(2.0))] {
            assert!(
                SglangTuning {
                    speculative_accept_threshold_single: single,
                    speculative_accept_threshold_acc: acc,
                    ..Default::default()
                }
                .validate("sglang")
                .is_err(),
                "thresholds {single:?}/{acc:?} outside 0..=1 must be rejected"
            );
        }
        assert!(
            SglangTuning {
                speculative_eagle_topk: Some(0),
                ..Default::default()
            }
            .validate("sglang")
            .is_err(),
            "eagle-topk 0 must be rejected"
        );
    }

    #[test]
    fn unit__whisper_tuning__knob_validation() {
        // A set beam must be a real beam (0 is the sentinel-free invalid);
        // VAD thresholds are probabilities; VAD tuning without a VAD
        // model is a hard error (the knobs would be silently inert).
        let bad = vec![
            Config {
                whisper_beam_size: Some(0),
                ..Config::default()
            },
            Config {
                whisper_vad_threshold: Some(1.5),
                whisper_vad_model: Some("silero-vad-v5.ggml".into()),
                ..Config::default()
            },
            Config {
                whisper_vad_min_speech_duration_ms: Some(100),
                ..Config::default()
            },
        ];
        for cfg in &bad {
            assert!(
                cfg.validate().is_err(),
                "expected rejection: {:?}",
                cfg.validate().err()
            );
        }
        let good = Config {
            whisper_vad_model: Some("silero-vad-v5.ggml".into()),
            whisper_vad_threshold: Some(0.45),
            whisper_vad_min_silence_duration_ms: Some(120),
            whisper_beam_size: Some(5),
            whisper_diarize: true,
            ..Config::default()
        };
        assert!(good.validate().is_ok(), "{:?}", good.validate().err());
    }

    #[test]
    fn unit__sdcpp_components__ip_adapter_requires_clip_vision() {
        // Upstream refuses --ip-adapter without --clip_vision at boot;
        // blazar refuses at config-write time with the fix in the error.
        let lone = Config {
            sdcpp_ip_adapter: Some("/models/ip-adapter.safetensors".into()),
            ..Config::default()
        };
        let err = lone.validate().unwrap_err().to_string();
        assert!(err.contains("sdcpp_clip_vision"), "{err}");
        let pair = Config {
            sdcpp_ip_adapter: Some("/models/ip-adapter.safetensors".into()),
            sdcpp_clip_vision: Some("/models/clip_vision.safetensors".into()),
            ..Config::default()
        };
        assert!(pair.validate().is_ok(), "{:?}", pair.validate().err());
    }

    #[test]
    fn unit__mlx_tuning__floors_and_unknown_field_rejected() {
        // Zero counts/sizes are configuration typos, not valid knobs.
        for field in [
            MlxTuning {
                kv_bits: Some(0),
                ..Default::default()
            },
            MlxTuning {
                kv_group_size: Some(0),
                ..Default::default()
            },
            MlxTuning {
                prefill_step_size: Some(0),
                ..Default::default()
            },
            MlxTuning {
                prompt_cache_size: Some(0),
                ..Default::default()
            },
            MlxTuning {
                prompt_cache_bytes: Some(0),
                ..Default::default()
            },
            MlxTuning {
                decode_concurrency: Some(0),
                ..Default::default()
            },
            MlxTuning {
                prompt_concurrency: Some(0),
                ..Default::default()
            },
        ] {
            assert!(
                field.validate("mlx").is_err(),
                "zero mlx counts must be rejected"
            );
        }
        // 0 is legitimate upstream for these two (verified in the
        // installed mlx_lm 0.32.0 source): num_draft_tokens floors at 0
        // server-side (0 = no drafting), quantized_kv_start is a token
        // position with default 5000.
        MlxTuning {
            num_draft_tokens: Some(0),
            quantized_kv_start: Some(0),
            ..Default::default()
        }
        .validate("mlx")
        .unwrap();
        MlxTuning {
            draft_model: Some("/models/qwen3-0.5b-4bit.d".into()),
            num_draft_tokens: Some(3),
            kv_bits: Some(4),
            kv_group_size: Some(32),
            quantized_kv_start: Some(8),
            prefill_step_size: Some(512),
            prompt_cache_size: Some(16),
            prompt_cache_bytes: Some(1 << 30),
            decode_concurrency: Some(4),
            prompt_concurrency: Some(4),
            ..Default::default()
        }
        .validate("mlx")
        .unwrap();
        // Unknown keys fail loudly at parse (deny_unknown_fields) -
        // typos must not silently no-op.
        let bad = toml::from_str::<MlxTuning>(r"typo_field = 1");
        assert!(bad.is_err(), "unknown mlx knob must be rejected");
    }

    #[test]
    fn unit__samplers_validation__comma_parts_trimmed_empty_rejected() {
        // Comma-separated names, trimmed; empty parts are user typos that
        // would otherwise land in the engine chain as unmatched names.
        Config {
            samplers: "top_k, top_p,typ_p".into(),
            ..Default::default()
        }
        .validate()
        .unwrap();
        Config {
            samplers: "top_k;top_p".into(),
            ..Default::default()
        }
        .validate()
        .unwrap_err();
        for bad in [",,", "top_k,,top_p", "top_k,-bad"] {
            let cfg = Config {
                samplers: bad.into(),
                ..Default::default()
            };
            assert!(cfg.validate().is_err(), "{bad:?} must be rejected");
        }
    }

    // one assertion per rejected vocabulary keeps the teaching
    // text and its expectation adjacent
    #[allow(clippy::too_many_lines)]
    #[test]
    fn unit__wire_validation__enum_and_range_rejects() {
        // autotune: scheduled is now a real posture (idle-gated
        // spec-race loop); typos get the plain vocabulary error;
        // off/advise/scheduled/default all validate and the
        // accessors map their postures.
        for good in [None, Some("off"), Some("advise"), Some("scheduled")] {
            Config {
                autotune: good.map(str::to_string),
                ..Default::default()
            }
            .validate()
            .unwrap();
        }
        for bad in ["auto", "always"] {
            let err = Config {
                autotune: Some(bad.into()),
                ..Default::default()
            }
            .validate()
            .unwrap_err()
            .to_string();
            assert!(err.contains("autotune must be one of"), "{bad}: {err}");
        }
        assert!(!Config::default().autotune_advise());
        assert!(!Config::default().autotune_scheduled());
        assert!(
            Config {
                autotune: Some("advise".into()),
                ..Default::default()
            }
            .autotune_advise()
        );
        assert!(
            Config {
                autotune: Some("scheduled".into()),
                ..Default::default()
            }
            .autotune_scheduled()
        );
        for bad in ["turbo", "ultra"] {
            let cfg = Config {
                reasoning_effort: bad.into(),
                ..Default::default()
            };
            assert!(cfg.validate().is_err(), "{bad} must be rejected");
        }
        Config {
            reasoning_effort: "xhigh".into(),
            ..Default::default()
        }
        .validate()
        .unwrap();
        // Server-side reasoning switch: tri-state vocabulary, empty = off.
        for bad in ["enabled", "true", "0"] {
            let cfg = Config {
                reasoning: bad.into(),
                ..Default::default()
            };
            assert!(
                cfg.validate().is_err(),
                "reasoning {bad:?} must be rejected"
            );
        }
        for good in ["", "on", "off", "auto"] {
            Config {
                reasoning: good.into(),
                ..Default::default()
            }
            .validate()
            .unwrap_or_else(|e| panic!("reasoning {good:?} must validate: {e}"));
        }
        let mut overrides = std::collections::BTreeMap::new();
        overrides.insert(
            "m1".to_string(),
            ModelOverride {
                reasoning: Some("yes".into()),
                ..Default::default()
            },
        );
        assert!(
            Config {
                model_overrides: overrides,
                ..Default::default()
            }
            .validate()
            .is_err(),
            "overlay reasoning vocabulary must be enforced"
        );
        assert!(
            Config {
                prio: 4,
                ..Default::default()
            }
            .validate()
            .is_err(),
            "prio range"
        );
        assert!(
            Config {
                prio_batch: -2,
                ..Default::default()
            }
            .validate()
            .is_err(),
            "prio_batch range"
        );
        assert!(
            Config {
                spec_draft_ngl: "many".into(),
                ..Default::default()
            }
            .validate()
            .is_err(),
            "spec_draft_ngl vocabulary"
        );
        Config {
            spec_draft_ngl: "all".into(),
            ..Default::default()
        }
        .validate()
        .unwrap();
        assert!(
            Config {
                spec_draft_p_min: Some(1.5),
                ..Default::default()
            }
            .validate()
            .is_err(),
            "p_min range"
        );
    }

    #[test]
    fn unit__wire_validation__override_kv_shape() {
        assert!(
            Config {
                override_kv: vec!["key=value".into()],
                ..Default::default()
            }
            .validate()
            .is_err(),
            "missing TYPE colon"
        );
        Config {
            override_kv: vec!["tokenizer.ggml.add_bos_token=bool:false".into()],
            ..Default::default()
        }
        .validate()
        .unwrap();
        Config {
            override_kv: vec!["k=int:notanumber".into()],
            ..Default::default()
        }
        .validate()
        .unwrap(); // shape ok; the ENGINE parses the value
    }

    #[test]
    fn unit__wire_validation__tensor_preset_vocabulary() {
        assert!(
            Config {
                tensor_preset: "everything-on-cpu".into(),
                ..Default::default()
            }
            .validate()
            .is_err()
        );
        let cfg = Config {
            tensor_preset: "moe-cpu-offload".into(),
            ..Default::default()
        };
        cfg.validate().unwrap();
        assert_eq!(
            cfg.effective_override_tensor("any-model"),
            &["exps=CPU".to_string()]
        );
    }

    #[test]
    fn unit__wire_validation__image_token_cross_check() {
        assert!(
            Config {
                image_max_tokens: 256,
                image_min_tokens: 512,
                ..Default::default()
            }
            .validate()
            .is_err(),
            "max < min"
        );
        Config {
            image_max_tokens: 256,
            image_min_tokens: 64,
            ..Default::default()
        }
        .validate()
        .unwrap();
    }

    #[test]
    fn unit__wire_overlay__effective_warmup_and_reasoning() {
        let mut cfg = Config::default();
        assert!(cfg.effective_warmup("m"), "global default true");
        cfg.warmup = false;
        assert!(!cfg.effective_warmup("m"));
        cfg.model_overrides.insert(
            "m".into(),
            ModelOverride {
                warmup: Some(true),
                reasoning_budget: Some(128),
                reasoning_effort: Some("high".into()),
                ..Default::default()
            },
        );
        assert!(cfg.effective_warmup("m"), "overlay wins");
        assert_eq!(cfg.effective_reasoning_budget("m"), 128);
        assert_eq!(cfg.effective_reasoning_effort("m"), "high");
        // Other models inherit the global.
        assert!(!cfg.effective_warmup("other"));
        assert_eq!(cfg.effective_reasoning_budget("other"), -1);
    }

    #[test]
    fn unit__defaults_roundtrip_toml__stable() {
        let cfg = Config::default();
        let raw = cfg.to_toml().unwrap();
        let back = Config::from_toml(&raw).unwrap();
        assert_eq!(cfg, back);
    }

    #[test]
    #[allow(clippy::too_many_lines)] // manifest snapshot: one cohesive table
    fn unit__full_manifest_roundtrip_toml__stable() {
        // Golden contract: a config that sets a representative value on
        // EVERY knob family (Options, containers, model override + sampler
        // defaults) must survive to_toml -> from_toml identically, and the
        // serialization itself must be byte-stable (second pass equal).
        // Mirrors scripts/validate.py gate (c) at the type level.
        let lks = std::env::temp_dir().join("blazar-gold-lks.bin");
        let lkd = std::env::temp_dir().join("blazar-gold-lkd.bin");
        std::fs::write(&lks, b"lk").unwrap();
        std::fs::write(&lkd, b"lk").unwrap();
        let raw = format!(
            r#"
host = "127.0.0.1"
port = 11499
default_ctx = 2048
idle_sleep_secs = 77
cache_reuse = 128
poll = 77
reasoning_format = "deepseek"
slot_prompt_similarity = 0.6
cpu_range = "0-7"
cpu_moe_n = 2
cpu_ffn_n = 1
override_tensor = [".ffn_.*_exps.=CPU"]
spec = "off"
# Pull a missing catalog draft on first spawn instead of degrading to
# dense (auto) / failing (explicit modes); failure falls back to the
# without-autopull behavior. Per-model ensure lane only.
spec_autopull = true
kv_unified_per_slot = 4096
swa_full = true
ctx_checkpoints = 16
no_kv_offload = true
load_mode = "mlock"
agent = true
cache_idle_slots = false
warmup = false
image_max_tokens = 4096
image_min_tokens = 64
embd_normalize = 2
threads_http = 2
no_host = true
op_offload = true
sessions = true
batch_size = 512
ubatch_size = 256
threads_batch = 2
main_gpu = 0
split_mode = "layer"
tensor_split = "3,1"
prio = 2
prio_batch = 2
ctx_extend = 2.0
yarn_orig_ctx = 4096
yarn_ext_factor = 1.5
yarn_attn_factor = 1.75
child_auth = true
lookup_cache_static = '{lks}'
lookup_cache_dynamic = '{lkd}'
models_autoload = false
poll_batch = true
spec_draft_p_min = 0.1
spec_draft_p_split = 0.1
spec_draft_poll = 2
spec_draft_poll_batch = true
reasoning_preserve = true

[[keys]]
name = "gatekey"
key = "plm-gate"
models = []

[[remotes]]
name = "edge"
url = "http://127.0.0.1:1/v1"
key = "rk"

[engine_env]
PROBE = "marker"

[model_overrides.m]
ctx = 3072
slots = 1
spec = "ngram"
loras = []
extra_args = ["--probe"]
cache_type = "q8_0"
kv_unified = true
ctx_extend = 2.0
cpu_moe_n = 1
override_tensor = [".ffn_.*_exps.=CPU"]
devices = ["Vulkan1"]
warmup = false
reasoning_budget = 512
reasoning_effort = "low"
replicas = 1
pin = true
chat_template = "chatml"
spm_infill = true

[model_overrides.m.sampler_defaults]
temperature = 0.7
top_k = 40
top_p = 0.9
min_p = 0.05
top_n_sigma = 0.0
typical_p = 1.0
repeat_penalty = 1.1
repeat_last_n = 64
presence_penalty = 0.0
frequency_penalty = 0.0
dry_multiplier = 0.8
dry_base = 1.75
dry_allowed_length = 2
dry_penalty_last_n = 256
xtc_probability = 0.0
xtc_threshold = 0.1
mirostat = 0
seed = 42
"#,
            lks = lks.display(),
            lkd = lkd.display(),
        );
        let cfg = Config::from_toml(&raw).unwrap();
        let out1 = cfg.to_toml().unwrap();
        let back = Config::from_toml(&out1).unwrap();
        assert_eq!(cfg, back, "struct round-trip must be lossless");
        let out2 = back.to_toml().unwrap();
        assert_eq!(out1, out2, "toml serialization must be byte-stable");
        assert!(out1.contains("plm-gate"));
        assert!(out1.contains("chat_template = \"chatml\""));
        let _ = std::fs::remove_file(&lks);
        let _ = std::fs::remove_file(&lkd);
    }

    #[test]
    fn unit__default_file_contains_documented_defaults() {
        let raw = Config::default().to_toml().unwrap();
        assert!(raw.contains("port = 11435"));
        assert!(raw.contains("default_ctx = 16384"));
        assert!(raw.contains("idle_sleep_secs = 300"));
        assert!(raw.contains("idle_timeout_secs = 1800"));
        // Docs-drift pins: these two defaults were wrongly documented from a stale
        // code reading and only caught by diffing the live `config defaults` dump.
        assert!(raw.contains("adaptive_slots = true"));
        assert!(raw.contains("slots_policy = \"demand\""));
        assert!(raw.contains("engine_check_secs = 86400"));
        assert!(raw.contains("keep_tags = 2"));
    }

    #[test]
    fn unit__new_knobs__validated() {
        // Old config files (missing the new keys) still parse: serde default.
        let old = r"port = 11434
default_ctx = 16384
";
        let cfg = Config::from_toml(old).unwrap();
        assert_eq!(cfg.cpu_range, "");
        assert_eq!(cfg.poll, 0);

        // spec ngram accepted globally and per-overlay.
        Config::from_toml("spec = \"ngram\"\n").unwrap();
        Config::from_toml("[model_overrides.m]\nspec = \"ngram\"\n").unwrap();

        // Typed n-gram variants accepted at both scopes ("ngram" stays the
        // only shorthand; "ngram-simple" remains rejected below).
        for spec in ["ngram-map-k", "ngram-map-k4v", "ngram-mod", "ngram-cache"] {
            Config::from_toml(&format!("spec = \"{spec}\"\n")).unwrap();
            Config::from_toml(&format!("[model_overrides.m]\nspec = \"{spec}\"\n")).unwrap();
        }
        assert!(Config::from_toml("spec = \"ngram-map\"\n").is_err());

        for bad in ["0", "5-1", "lo-hi", "0-15-3"] {
            assert!(
                Config::from_toml(&format!("cpu_range = \"{bad}\"\n")).is_err(),
                "{bad}"
            );
        }
        Config::from_toml("cpu_range = \"0-15\"\n").unwrap();

        assert!(Config::from_toml("poll = 101\n").is_err());
        Config::from_toml("poll = 100\n").unwrap();

        assert!(Config::from_toml("reasoning_format = \"bogus\"\n").is_err());
        Config::from_toml("reasoning_format = \"deepseek\"\n").unwrap();
        assert!(
            Config::from_toml("spec = \"ngram-simple\"\n").is_err(),
            "raw spec types are not config values"
        );

        // Retention knob: absent -> default, 1 allowed, 0 rejected (it
        // would starve the active lane's rollback target for nothing).
        assert_eq!(
            Config::from_toml("port = 11434\n").unwrap().keep_tags,
            DEFAULT_KEEP_TAGS
        );
        assert_eq!(Config::from_toml("keep_tags = 1\n").unwrap().keep_tags, 1);
        assert!(Config::from_toml("keep_tags = 0\n").is_err());
    }

    #[test]
    fn unit__warm_peg__per_engine_overrides_resolve() {
        use crate::engine_kind::EngineKind;
        // Defaults: peg both lanes, never the eager engines.
        let base = WarmPeg::default();
        assert!(base.enabled_for(&EngineKind::Sglang));
        assert!(base.enabled_for(&EngineKind::LlamaCpp));
        assert!(!base.enabled_for(&EngineKind::MistralRs));

        // Per-engine override beats the default; siblings keep it.
        let off = WarmPeg {
            sglang: Some(false),
            ..base.clone()
        };
        assert!(!off.enabled_for(&EngineKind::Sglang));
        assert!(off.enabled_for(&EngineKind::LlamaCpp));

        // Default-off kills both unless an engine opts back in.
        let selective = WarmPeg {
            default: false,
            llamacpp: Some(true),
            ..base
        };
        assert!(!selective.enabled_for(&EngineKind::Sglang));
        assert!(selective.enabled_for(&EngineKind::LlamaCpp));

        // The [warm_peg] table parses end-to-end and the legacy top-level
        // pin is gone (fail-loud rename, no compat shim).
        let cfg = Config::from_toml("[warm_peg]\ndefault = false\nsglang = true\n")
            .expect("warm_peg table parses");
        assert!(!cfg.warm_peg.enabled_for(&EngineKind::LlamaCpp));
        assert!(cfg.warm_peg.enabled_for(&EngineKind::Sglang));
        assert!(
            Config::from_toml("warm_after_spawn = false\n").is_err(),
            "the old top-level pin must fail loudly after the rename"
        );
    }

    #[test]
    fn unit__model_load_timeout_secs__parsed_and_guarded() {
        // Accept: raises the JIT-lane health budget.
        let cfg = Config::from_toml("model_load_timeout_secs = 600\n").expect("600 parses");
        assert_eq!(cfg.model_load_timeout_secs, Some(600));
        // Default: None = the built-in 180s.
        assert_eq!(Config::default().model_load_timeout_secs, None);
        // Reject: zero budgets out every spawn.
        let err = Config::from_toml("model_load_timeout_secs = 0\n").expect_err("0 rejected");
        assert!(
            err.to_string().contains("model_load_timeout_secs"),
            "error names the field: {err}"
        );
    }

    #[test]
    fn unit__engine_routing__parsed_and_guarded() {
        // Default: auto - a freshly pulled model never hits the
        // wrong-lane 400 out of the box. Manual stays reachable.
        let d = Config::default().engine_routing;
        assert_eq!(d.mode, RoutingMode::Auto);
        assert_eq!(d.policy, RoutingPolicy::Quality);

        let cfg = Config::from_toml("[engine_routing]\nmode = \"manual\"\n")
            .expect("manual parses explicitly");
        assert_eq!(cfg.engine_routing.mode, RoutingMode::Manual);

        let cfg = Config::from_toml("[engine_routing]\nmode = \"auto\"\npolicy = \"throughput\"\n")
            .expect("auto + throughput parse");
        assert_eq!(cfg.engine_routing.mode, RoutingMode::Auto);
        assert_eq!(cfg.engine_routing.policy, RoutingPolicy::Throughput);

        // Unknown mode/policy values fail loudly at parse time.
        let err = Config::from_toml("[engine_routing]\nmode = \"yolo\"\n")
            .expect_err("unknown mode rejected");
        assert!(err.to_string().contains("yolo"), "error names it: {err}");
        let err = Config::from_toml("[engine_routing]\npolicy = \"balanced\"\n")
            .expect_err("unknown policy rejected");
        assert!(
            err.to_string().contains("balanced"),
            "error names it: {err}"
        );

        // Per-model pin: exact tag or kind, wins over both modes.
        let cfg =
            Config::from_toml("[model_overrides.\"qwen2.5-0.5b\"]\nengine = \"b10980-cuda\"\n")
                .expect("engine pin parses");
        assert_eq!(
            cfg.model_overrides["qwen2.5-0.5b"].engine.as_deref(),
            Some("b10980-cuda")
        );
    }

    #[test]
    fn unit__sglang_knobs__validated() {
        // Accepted: the full post-28-flag knob surface parses + validates.
        Config::from_toml(
            "[sglang]\ngrammar_backend = \"xgrammar\"\ntokenizer_mode = \"slow\"\n\
             tokenizer_backend = \"fastokens\"\nradix_eviction_policy = \"lfu\"\n\
             sleep_on_idle = true\nmemory_saver = true\nsession_radix_cache = true\n\
             mixed_chunk = true\ncache_report = true\ndynamic_batch_tokenizer = true\n\
             tokenizer_worker_num = 2\ndetokenizer_worker_num = 2\n\
             dynamic_batch_tokenizer_batch_size = 8\n\
             dynamic_batch_tokenizer_batch_timeout = 0.01\nbatch_notify_size = 32\n\
             scheduler_recv_interval = 2\nwatchdog_timeout = 300.0\n\
             cuda_graph_bs = [1, 2, 4]\nmax_total_tokens = 65536\n\
             cuda_graph_backend_prefill = \"disabled\"\n\
             tp_size = 2\nmax_lora_rank = 64\nlora_backend = \"pytorch\"\n",
        )
        .unwrap();

        // Choice rejections name the field and the allowed set.
        for (field, raw) in [
            ("grammar_backend", "[sglang]\ngrammar_backend = \"regex\"\n"),
            ("tokenizer_mode", "[sglang]\ntokenizer_mode = \"turbo\"\n"),
            (
                "tokenizer_backend",
                "[sglang]\ntokenizer_backend = \"slowmatic\"\n",
            ),
            (
                "radix_eviction_policy",
                "[sglang]\nradix_eviction_policy = \"fifo\"\n",
            ),
        ] {
            let err = Config::from_toml(raw).unwrap_err().to_string();
            assert!(err.contains(field), "{field}: {err}");
            assert!(err.contains("must be one of"), "{field}: {err}");
        }

        // Numeric floors + list sanity, global scope.
        for (field, raw) in [
            ("batch_notify_size", "[sglang]\nbatch_notify_size = 0\n"),
            (
                "scheduler_recv_interval",
                "[sglang]\nscheduler_recv_interval = 0\n",
            ),
            ("watchdog_timeout", "[sglang]\nwatchdog_timeout = 0.0\n"),
            ("max_total_tokens", "[sglang]\nmax_total_tokens = 0\n"),
            ("cuda_graph_bs", "[sglang]\ncuda_graph_bs = []\n"),
            ("cuda_graph_bs", "[sglang]\ncuda_graph_bs = [1, 0]\n"),
            (
                "cuda_graph_backend_prefill",
                "[sglang]\ncuda_graph_backend_prefill = \"junk\"\n",
            ),
        ] {
            let err = Config::from_toml(raw).unwrap_err().to_string();
            assert!(err.contains(field), "{field}: {err}");
        }

        // Per-overlay scope validates with the full where_ path.
        let err = Config::from_toml("[model_overrides.m.sglang]\ntokenizer_mode = \"turbo\"\n")
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("model_overrides.m.sglang.tokenizer_mode"),
            "{err}"
        );
    }

    #[test]
    fn unit__llama_server_knobs__validated() {
        // Full llama-server surface parses at both scopes.
        Config::from_toml(
            "sse_ping_interval = -1\nserver_timeout_secs = 600\n\
             chat_template_kwargs = \"{\\\"enable_thinking\\\": false}\"\n\
             cont_batching = false\nreuse_port = true\nlora_init_without_apply = true\n",
        )
        .unwrap();
        Config::from_toml("cont_batching = true\nsse_ping_interval = 30\n").unwrap();

        // FA override parses at both extremes; absent stays auto (None).
        let fa = Config::from_toml("flash_attention = false\n").unwrap();
        assert_eq!(fa.flash_attention, Some(false));
        let fa = Config::from_toml("flash_attention = true\n").unwrap();
        assert_eq!(fa.flash_attention, Some(true));
        assert_eq!(Config::default().flash_attention, None);

        // -1 (disable) is the floor for the SSE ping; 0-second server timeout
        // would kill every stream; the kwargs string must be a JSON object.
        for (field, raw) in [
            ("sse_ping_interval", "sse_ping_interval = -2\n"),
            ("server_timeout_secs", "server_timeout_secs = 0\n"),
            ("chat_template_kwargs", "chat_template_kwargs = \"[]\"\n"),
            (
                "chat_template_kwargs",
                "chat_template_kwargs = \"not json\"\n",
            ),
            (
                "model_overrides.m.chat_template_kwargs",
                "[model_overrides.m]\nchat_template_kwargs = \"[]\"\n",
            ),
            (
                "model_overrides.m.chat_template_kwargs",
                "[model_overrides.m]\nchat_template_kwargs = \"\"\n",
            ),
        ] {
            let err = Config::from_toml(raw).unwrap_err().to_string();
            assert!(err.contains(field), "{field}: {err}");
        }
        // Overlay kwargs parse and resolve: explicit overlay beats global,
        // unpinned models keep the global (see effective_chat_template_kwargs).
        let cfg = Config::from_toml(
            "chat_template_kwargs = \"{\\\"a\\\": 1}\"\n\
             [model_overrides.m]\nchat_template_kwargs = \"{\\\"b\\\": 2}\"\n",
        )
        .unwrap();
        assert_eq!(cfg.effective_chat_template_kwargs("m"), Some(r#"{"b": 2}"#));
        assert_eq!(
            cfg.effective_chat_template_kwargs("other"),
            Some(r#"{"a": 1}"#)
        );
        assert_eq!(Config::default().effective_chat_template_kwargs("m"), None);
    }

    #[test]
    fn unit__gap_knobs__validated() {
        // The full gap surface parses at defaults (everything off/empty =
        // engine defaults) and round-trips the typed values.
        let d = Config::default();
        assert!(!d.child_webui);
        assert_eq!(d.cache_prompt, None);
        assert_eq!(d.prefill_assistant, None);
        assert_eq!(d.skip_chat_parsing, None);
        assert_eq!(d.media_path, None);
        assert_eq!(d.logit_bias, [] as [std::string::String; 0]);
        assert!(!d.ignore_eos);
        assert!(!d.spec_default);
        assert_eq!(d.spec_draft_n_min, 0);
        let cfg = Config::from_toml(
            "child_webui = true\ncache_prompt = false\nprefill_assistant = true\n\
             skip_chat_parsing = true\nignore_eos = true\nspec = \"off\"\nspec_default = true\n\
             spec_draft_n_min = 2\ncpu_mask = \"0xff\"\ncpu_mask_batch = \"0xf0\"\n\
             cpu_strict_batch = true\n\
             logit_bias = [\"15043-3\", \"29902+1\"]\n",
        )
        .unwrap();
        assert!(cfg.child_webui);
        assert_eq!(cfg.cache_prompt, Some(false));
        assert_eq!(cfg.prefill_assistant, Some(true));
        assert_eq!(cfg.skip_chat_parsing, Some(true));
        assert!(cfg.ignore_eos && cfg.spec_default);
        assert_eq!(cfg.spec_draft_n_min, 2);
        assert_eq!(cfg.cpu_mask, "0xff");
        assert_eq!(cfg.logit_bias, vec!["15043-3", "29902+1"]);

        // Hex masks and batch ranges carry the same grammar as cpu_range.
        for (field, raw) in [
            ("cpu_mask", "cpu_mask = \"0x\"\n"),
            ("cpu_mask", "cpu_mask = \"0xzz\"\n"),
            ("cpu_mask_batch", "cpu_mask_batch = \"0x\"\n"),
            ("cpu_range_batch", "cpu_range_batch = \"3-0\"\n"),
            ("spec_draft_cpu_mask", "spec_draft_cpu_mask = \"0xGG\"\n"),
            ("spec_draft_n_min", "spec_draft_n_min = 4096\n"),
        ] {
            let err = Config::from_toml(raw).unwrap_err().to_string();
            assert!(err.contains(field), "{field}: {err}");
        }

        // Range+mask pairs refuse the ambiguous overlap.
        for (field, raw) in [
            ("cpu_range", "cpu_range = \"0-3\"\ncpu_mask = \"0xff\"\n"),
            (
                "cpu_range_batch",
                "cpu_range_batch = \"0-3\"\ncpu_mask_batch = \"0xf0\"\n",
            ),
            (
                "spec_draft_cpu_range",
                "spec_draft_cpu_range = \"0-3\"\nspec_draft_cpu_mask = \"0xff\"\n",
            ),
        ] {
            let err = Config::from_toml(raw).unwrap_err().to_string();
            assert!(err.contains(field), "{field}: {err}");
        }

        // The engine preset needs the spec lane free.
        let err = Config::from_toml("spec = \"auto\"\nspec_default = true\n")
            .unwrap_err()
            .to_string();
        assert!(err.contains("spec_default"), "{err}");

        // logit_bias grammar: token id, ONE sign, bias digits.
        for bad in [
            "\"-3\"",
            "\"15043\"",
            "\"15043--3\"",
            "\"a-b\"",
            "\"15 43-3\"",
        ] {
            let err = Config::from_toml(&format!("logit_bias = [{bad}]\n"))
                .unwrap_err()
                .to_string();
            assert!(err.contains("logit_bias"), "{bad}: {err}");
        }

        // media_path must be a directory that exists here and now.
        let err = Config::from_toml("media_path = \"/nonexistent-media-dir\"\n")
            .unwrap_err()
            .to_string();
        assert!(err.contains("media_path"), "{err}");
        let media = tempfile::tempdir().unwrap();
        let cfg = Config::from_toml(&format!(
            "media_path = {:?}\n",
            media.path().display().to_string()
        ))
        .unwrap();
        assert_eq!(cfg.media_path.as_deref(), media.path().to_str());
    }

    #[test]
    fn unit__constraint_overlays__validated() {
        // Each family member alone is fine (files exist, JSON parses).
        let tmp = tempfile::tempdir().unwrap();
        let gbnf = tmp.path().join("constrain.gbnf");
        std::fs::write(&gbnf, "root ::= \"ok\"\n").unwrap();
        let schema = tmp.path().join("constrain.json");
        std::fs::write(&schema, "{\"type\": \"object\"}\n").unwrap();
        for raw in [
            "[model_overrides.m]\ngrammar = \"root ::= \\\"ok\\\"\"\n".to_string(),
            format!(
                "[model_overrides.m]\ngrammar_file = {:?}\n",
                gbnf.display().to_string()
            ),
            "[model_overrides.m]\njson_schema = \"{\\\"type\\\": \\\"object\\\"}\"\n".to_string(),
            format!(
                "[model_overrides.m]\njson_schema_file = {:?}\n",
                schema.display().to_string()
            ),
        ] {
            Config::from_toml(&raw).unwrap();
        }

        // Exclusivity: inline vs file per family, grammar vs json_schema.
        for (needle, raw) in [
            (
                "set only one of grammar or grammar_file",
                format!(
                    "[model_overrides.m]\ngrammar = \"x\"\ngrammar_file = {:?}\n",
                    gbnf.display().to_string()
                ),
            ),
            (
                "set only one of json_schema or json_schema_file",
                format!(
                    "[model_overrides.m]\njson_schema = \"1\"\njson_schema_file = {:?}\n",
                    schema.display().to_string()
                ),
            ),
            (
                "mutually exclusive",
                "[model_overrides.m]\ngrammar = \"x\"\njson_schema = \"1\"\n".to_string(),
            ),
            (
                "must be valid JSON",
                "[model_overrides.m]\njson_schema = \"not json\"\n".to_string(),
            ),
            (
                ".grammar_file not found",
                "[model_overrides.m]\ngrammar_file = \"/nonexistent.gbnf\"\n".to_string(),
            ),
            (
                ".json_schema_file not found",
                "[model_overrides.m]\njson_schema_file = \"/nonexistent.json\"\n".to_string(),
            ),
            (
                "cannot pair with ignore_eos",
                "ignore_eos = true\n[model_overrides.m]\njson_schema = \
                 \"{\\\"type\\\": \\\"object\\\"}\"\n"
                    .to_string(),
            ),
            (
                "cannot pair with ignore_eos",
                format!(
                    "ignore_eos = true\n[model_overrides.m]\ngrammar_file = {:?}\n",
                    gbnf.display().to_string()
                ),
            ),
        ] {
            let err = Config::from_toml(&raw).unwrap_err().to_string();
            assert!(err.contains(needle), "{needle}: {err}");
        }
    }

    #[test]
    fn unit__mistralrs_knobs__validated() {
        // Accepted: the full 20-knob surface parses + validates, globally and
        // per-overlay.
        let full = "[mistralrs]\nmax_batch_size = 4\nmax_prefill_chunk_tokens = 1024\n\
                    max_decode_steps_before_prefill = 16\nprefix_cache_n = 0\n\
                    pa_block_size = 64\npa_cache_type = \"f8e4m3\"\npa_context_len = 4096\n\
                    lora_max_rank = 64\nlora_max_adapters = 2\nlora_max_bytes = 1073741824\n\
                    mtp = true\nmtp_model = \"mtp-draft\"\nmtp_n_predict = 3\n\
                    mtp_draft_sampling = \"greedy\"\nencoder_cache_memory_mb = 512\n\
                    max_num_images = 2\nmax_image_length = 1024\ndisable_metrics = true\n\
                    disable_access_log = true\ndevice_layers = \"0:12;1:24\"\n";
        Config::from_toml(full).unwrap();
        Config::from_toml("[mistralrs]\npa_cache_type = \"auto\"\n").unwrap();
        Config::from_toml("[model_overrides.m.mistralrs]\nmax_batch_size = 2\n").unwrap();

        // Floors name the field.
        for (field, raw) in [
            ("max_batch_size", "[mistralrs]\nmax_batch_size = 0\n"),
            (
                "prefix_cache_n_is_exempt",
                "[mistralrs]\nprefix_cache_n = 0\n",
            ),
            ("pa_block_size", "[mistralrs]\npa_block_size = 0\n"),
            ("lora_max_rank", "[mistralrs]\nlora_max_rank = 0\n"),
            ("mtp_n_predict", "[mistralrs]\nmtp_n_predict = 0\n"),
        ] {
            let ok = field == "prefix_cache_n_is_exempt";
            let res = Config::from_toml(raw);
            assert_eq!(res.is_ok(), ok, "{field}: {res:?}");
        }

        // Draft-sampling choices + the mtp_model-without-mtp footgun + the
        // device_layers ORD:NUM grammar.
        for (field, raw) in [
            (
                "mtp_draft_sampling",
                "[mistralrs]\nmtp_draft_sampling = \"chaotic\"\n",
            ),
            ("mtp_model", "[mistralrs]\nmtp_model = \"orphan-draft\"\n"),
            ("device_layers", "[mistralrs]\ndevice_layers = \"0-12\"\n"),
            ("device_layers", "[mistralrs]\ndevice_layers = \"all\"\n"),
            // pa_cache_type is an engine enum (auto | f8e4m3), not a free
            // KV-cache dtype string - anything else dies at child boot.
            ("pa_cache_type", "[mistralrs]\npa_cache_type = \"q4k\"\n"),
        ] {
            let err = Config::from_toml(raw).unwrap_err().to_string();
            assert!(err.contains(field), "{field}: {err}");
        }
    }

    #[test]
    fn unit__rope_freq_knobs__parsed_and_default_none() {
        // All three ride the engine/model defaults when unset.
        let d = Config::default();
        assert_eq!(d.rope_freq_base, None);
        assert_eq!(d.rope_freq_scale, None);
        assert_eq!(d.checkpoint_min_step, None);
        let cfg = Config::from_toml(
            "rope_freq_base = 1000000.0\nrope_freq_scale = 0.5\ncheckpoint_min_step = 256\n",
        )
        .unwrap();
        assert_eq!(cfg.rope_freq_base, Some(1_000_000.0));
        assert_eq!(cfg.rope_freq_scale, Some(0.5));
        assert_eq!(cfg.checkpoint_min_step, Some(256));
    }

    #[test]
    fn unit__unknown_top_level_key__config_error() {
        let raw = "port = 1234\nbogus_knob = 3\n";
        let err = Config::from_toml(raw).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("bogus_knob"),
            "error must name the unknown key: {msg}"
        );
    }

    #[test]
    fn unit__overlay_unknown_key__config_error() {
        let raw = "[model_overrides.m]\nctx = 8192\nwrong = true\n";
        let err = Config::from_toml(raw).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("wrong"),
            "error must name the unknown overlay key: {msg}"
        );
    }

    #[test]
    fn unit__cold_only_diff__bind_time_flagged_hot_clean() {
        // Hot-reload contract: only bind-time knobs refuse to apply live;
        // a runtime knob change must produce an empty cold-only diff.
        let old = Config::default();
        let next = Config {
            idle_timeout_secs: 120,
            ..Config::default()
        };
        assert!(
            Config::cold_only_diff(&old, &next).is_empty(),
            "runtime knob flip must apply hot"
        );
        let next = Config {
            port: 12345,
            ..Config::default()
        };
        assert_eq!(
            Config::cold_only_diff(&old, &next),
            vec!["port"],
            "bind-time knob must be flagged cold-only"
        );
    }

    #[test]
    fn unit__overlay_dotted_name__rpc_servers_from_toml() {
        // Model names routinely contain dots (gemma3-270m, qwen3-0.6b):
        // the overlay key must survive from_toml as ONE literal key, not
        // split into nested tables by the TOML dotted-key rule.
        let raw = r#"
[model_overrides."gemma3-270m"]
rpc_servers = "127.0.0.1:51001,127.0.0.1:51002"
"#;
        let cfg = Config::from_toml(raw).unwrap();
        assert_eq!(
            cfg.effective_rpc_servers("gemma3-270m"),
            "127.0.0.1:51001,127.0.0.1:51002",
            "dotted overlay key must parse and replace the global list"
        );
        assert_eq!(cfg.effective_rpc_servers("other"), "");
    }

    #[test]
    fn unit__overlay_merge__overlay_wins() {
        let mut cfg = Config::default();
        cfg.model_overrides.insert(
            "qwen3-coder-30b".into(),
            ModelOverride {
                ctx: Some(32768),
                ..Default::default()
            },
        );
        assert_eq!(cfg.effective_ctx("qwen3-coder-30b"), 32768);
        assert_eq!(cfg.effective_ctx("other-model"), cfg.default_ctx);
    }

    #[test]
    fn unit__validation__eviction_before_sleep_rejected() {
        let cfg = Config {
            idle_sleep_secs: 600,
            idle_timeout_secs: 300,
            ..Config::default()
        };
        let err = cfg.validate().unwrap_err();
        assert!(err.to_string().contains("idle_timeout_secs"));
    }

    #[test]
    fn unit__remote_scheme_policy__ladder_rungs_and_edge_cases() {
        use RemoteSchemePolicy::*;
        let cases: &[(&str, RemoteSchemePolicy)] = &[
            ("https://gpu.example.net:9443/base", HttpsOk),
            ("HTTPS://UPPER.CASE:9443/x", HttpsOk),
            ("http://localhost:11434", LoopbackHttpOk),
            ("http://127.0.0.1:11434/v1", LoopbackHttpOk),
            ("http://user:secret@192.168.1.9:8000/api", LanHttpWarn),
            ("http://10.0.0.4:8000", LanHttpWarn),
            ("http://169.254.7.7:80", LanHttpWarn),
            ("http://[::1]:9000", LoopbackHttpOk),
            ("http://[fe80::1%eth0]:9000", LanHttpWarn),
            ("http://[fd00::5]:8000", LanHttpWarn),
            ("http://8.8.8.8:443", InsecureHttpRefused),
            (
                "http://gpu-node.example.internal:11434",
                InsecureHttpRefused,
            ),
            ("ftp://127.0.0.1/x", InsecureHttpRefused),
            ("http://", InsecureHttpRefused),
            ("not-a-url", InsecureHttpRefused),
        ];
        for (url, want) in cases {
            let got = remote_scheme_policy(url);
            assert_eq!(&got, want, "url {url:?} classified {got:?}, want {want:?}");
        }
    }

    #[test]
    fn unit__validation__remote_scheme_ladder_enforced() {
        let remote = |url: &str, allow: bool| Remote {
            name: "peer".into(),
            url: url.into(),
            key: String::new(),
            allow_insecure_http: allow,
        };
        for url in [
            "https://gpu.example.net",
            "http://127.0.0.1:11434",
            "http://10.0.0.4:8000",
        ] {
            let cfg = Config {
                remotes: vec![remote(url, false)],
                ..Config::default()
            };
            cfg.validate()
                .unwrap_or_else(|e| panic!("{url} must validate: {e}"));
        }
        let cfg = Config {
            remotes: vec![remote("http://8.8.8.8:443", false)],
            ..Config::default()
        };
        let err = cfg.validate().unwrap_err().to_string();
        assert!(err.contains("peer"), "error names the remote: {err}");
        assert!(
            err.contains("allow_insecure_http"),
            "error teaches the escape hatch: {err}"
        );
        let cfg = Config {
            remotes: vec![remote("http://8.8.8.8:443", true)],
            ..Config::default()
        };
        cfg.validate()
            .unwrap_or_else(|e| panic!("explicit opt-in must validate: {e}"));
    }

    #[test]
    fn unit__validation__reasoning_prm_requires_secure_endpoint_and_pinned_config() {
        let prm = ReasoningPrmConfig {
            url: "https://prm.example.net/v1/score".into(),
            api_key_env: Some("BLAZAR_PRM_API_KEY".into()),
            calibration_id: Some("math-prm-2026-11".into()),
            timeout_ms: 1_000,
        };
        let cfg = Config {
            reasoning_prm: Some(prm.clone()),
            ..Config::default()
        };
        cfg.validate().expect("HTTPS PRM config should validate");

        let encoded = toml::to_string(&cfg).expect("serialize config");
        let decoded: Config = toml::from_str(&encoded).expect("deserialize config");
        assert_eq!(decoded.reasoning_prm.as_ref(), Some(&prm));

        let bad_url = Config {
            reasoning_prm: Some(ReasoningPrmConfig {
                url: "http://10.0.0.7:8000/score".into(),
                ..prm.clone()
            }),
            ..Config::default()
        };
        assert!(bad_url.validate().is_err());

        let embedded_credentials = Config {
            reasoning_prm: Some(ReasoningPrmConfig {
                url: "https://user:secret@prm.example.net/score".into(),
                ..prm.clone()
            }),
            ..Config::default()
        };
        assert!(embedded_credentials.validate().is_err());

        let invalid_env = Config {
            reasoning_prm: Some(ReasoningPrmConfig {
                api_key_env: Some("BLAZAR-PRM-KEY".into()),
                ..prm.clone()
            }),
            ..Config::default()
        };
        assert!(invalid_env.validate().is_err());

        let invalid_timeout = Config {
            reasoning_prm: Some(ReasoningPrmConfig {
                timeout_ms: 10_000,
                ..prm
            }),
            ..Config::default()
        };
        assert!(invalid_timeout.validate().is_err());
    }

    #[test]
    fn unit__validation__reasoning_prm_calibration_id_charset_and_length() {
        let with_calibration_id = |calibration_id: &str| Config {
            reasoning_prm: Some(ReasoningPrmConfig {
                url: "https://prm.example.net/v1/score".into(),
                calibration_id: Some(calibration_id.into()),
                ..ReasoningPrmConfig::default()
            }),
            ..Config::default()
        };
        let longest_allowed = "x".repeat(128);
        let one_char_too_long = "x".repeat(129);
        for calibration_id in ["a", "math-prm-2026-11", "A_z-0.9", longest_allowed.as_str()] {
            with_calibration_id(calibration_id)
                .validate()
                .unwrap_or_else(|e| {
                    panic!(
                        "calibration_id {calibration_id:?} of {} chars must validate: {e}",
                        calibration_id.len()
                    )
                });
        }
        for calibration_id in [
            "",
            one_char_too_long.as_str(),
            "math prm",
            "math/prm",
            "caf\u{e9}",
        ] {
            let err = with_calibration_id(calibration_id)
                .validate()
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("reasoning_prm.calibration_id"),
                "error must name calibration_id for {calibration_id:?}: {err}"
            );
        }
    }

    #[test]
    fn unit__validation__reasoning_prm_timeout_bounds_are_inclusive() {
        let with_timeout_ms = |timeout_ms: u64| Config {
            reasoning_prm: Some(ReasoningPrmConfig {
                url: "https://prm.example.net/v1/score".into(),
                timeout_ms,
                ..ReasoningPrmConfig::default()
            }),
            ..Config::default()
        };
        for timeout_ms in [100, 5_000] {
            with_timeout_ms(timeout_ms)
                .validate()
                .unwrap_or_else(|e| panic!("timeout_ms {timeout_ms} must validate: {e}"));
        }
        for timeout_ms in [99, 5_001] {
            let err = with_timeout_ms(timeout_ms)
                .validate()
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("reasoning_prm.timeout_ms"),
                "error must name timeout_ms for {timeout_ms}: {err}"
            );
        }
    }

    #[test]
    fn unit__validation__reasoning_prm_loopback_http_endpoint_accepted() {
        let cfg = Config {
            reasoning_prm: Some(ReasoningPrmConfig {
                url: "http://127.0.0.1:8080/score".into(),
                ..ReasoningPrmConfig::default()
            }),
            ..Config::default()
        };
        cfg.validate()
            .unwrap_or_else(|e| panic!("loopback PRM endpoint must validate: {e}"));
    }

    #[test]
    fn unit__validation__reasoning_prm_unknown_field_rejected() {
        let err = toml::from_str::<Config>(
            "[reasoning_prm]\nurl = \"https://prm.example.net/v1/score\"\napi_key = \"secret\"\n",
        )
        .expect_err("typo'd field must hard-error, not be ignored")
        .to_string();
        assert!(
            err.contains("unknown field") && err.contains("api_key"),
            "error must name the rejected field: {err}"
        );
    }

    #[test]
    fn unit__validation__reasoning_verifier_requires_secure_endpoint_and_env_key() {
        let verifier = ReasoningVerifierConfig {
            url: "https://verify.example.net/v1/score".into(),
            api_key_env: Some("BLAZAR_VERIFIER_KEY".into()),
            timeout_ms: 1_000,
        };
        let cfg = Config {
            reasoning_verifier: Some(verifier.clone()),
            ..Config::default()
        };
        cfg.validate()
            .expect("HTTPS verifier config should validate");

        let encoded = toml::to_string(&cfg).expect("serialize config");
        let decoded: Config = toml::from_str(&encoded).expect("deserialize config");
        assert_eq!(decoded.reasoning_verifier.as_ref(), Some(&verifier));

        let bad_url = Config {
            reasoning_verifier: Some(ReasoningVerifierConfig {
                url: "http://10.0.0.7:8000/score".into(),
                ..verifier.clone()
            }),
            ..Config::default()
        };
        assert!(bad_url.validate().is_err());

        let embedded_credentials = Config {
            reasoning_verifier: Some(ReasoningVerifierConfig {
                url: "https://user:secret@verify.example.net/score".into(),
                ..verifier.clone()
            }),
            ..Config::default()
        };
        assert!(embedded_credentials.validate().is_err());

        let invalid_env = Config {
            reasoning_verifier: Some(ReasoningVerifierConfig {
                api_key_env: Some("BLAZAR-VERIFIER-KEY".into()),
                ..verifier.clone()
            }),
            ..Config::default()
        };
        assert!(invalid_env.validate().is_err());

        let invalid_timeout = Config {
            reasoning_verifier: Some(ReasoningVerifierConfig {
                timeout_ms: 10_000,
                ..verifier
            }),
            ..Config::default()
        };
        assert!(invalid_timeout.validate().is_err());
    }

    #[test]
    fn unit__validation__reasoning_verifier_timeout_bounds_are_inclusive() {
        let with_timeout_ms = |timeout_ms: u64| Config {
            reasoning_verifier: Some(ReasoningVerifierConfig {
                url: "https://verify.example.net/v1/score".into(),
                timeout_ms,
                ..ReasoningVerifierConfig::default()
            }),
            ..Config::default()
        };
        for timeout_ms in [100, 5_000] {
            with_timeout_ms(timeout_ms)
                .validate()
                .unwrap_or_else(|e| panic!("timeout_ms {timeout_ms} must validate: {e}"));
        }
        for timeout_ms in [99, 5_001] {
            let err = with_timeout_ms(timeout_ms)
                .validate()
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("reasoning_verifier.timeout_ms"),
                "error must name timeout_ms for {timeout_ms}: {err}"
            );
        }
    }

    #[test]
    fn unit__validation__reasoning_verifier_loopback_http_endpoint_accepted() {
        let cfg = Config {
            reasoning_verifier: Some(ReasoningVerifierConfig {
                url: "http://127.0.0.1:8080/score".into(),
                ..ReasoningVerifierConfig::default()
            }),
            ..Config::default()
        };
        cfg.validate()
            .unwrap_or_else(|e| panic!("loopback verifier endpoint must validate: {e}"));
    }

    #[test]
    fn unit__validation__reasoning_verifier_unknown_field_rejected() {
        let err = toml::from_str::<Config>(
            "[reasoning_verifier]\nurl = \"https://verify.example.net/v1/score\"\napi_key = \"secret\"\n",
        )
        .expect_err("typo'd field must hard-error, not be ignored")
        .to_string();
        assert!(
            err.contains("unknown field") && err.contains("api_key"),
            "error must name the rejected field: {err}"
        );
    }

    #[test]
    fn unit__validation__reasoning_verifier_defaults_and_legacy_configs() {
        assert_eq!(ReasoningVerifierConfig::default().timeout_ms, 750);
        // A config written before the section existed still parses with
        // the verifier absent.
        let legacy =
            Config::from_toml("port = 11435\n").expect("config without [reasoning_verifier]");
        assert!(legacy.reasoning_verifier.is_none());
        assert!(Config::default().reasoning_verifier.is_none());
    }

    #[test]
    fn unit__validation__code_checker_round_trip_and_toml_defaults() {
        let cfg =
            Config::from_toml("[code_checker]\ninterpreter = \"python3.12\"\ntimeout_ms = 2500\n")
                .expect("[code_checker] parses");
        let checker = cfg
            .code_checker
            .clone()
            .expect("section presence arms the check");
        assert_eq!(checker.interpreter, "python3.12");
        assert_eq!(checker.timeout_ms, 2_500);
        cfg.validate().expect("explicit values validate");

        let encoded = toml::to_string(&cfg).expect("serialize config");
        let decoded: Config = toml::from_str(&encoded).expect("deserialize config");
        assert_eq!(decoded.code_checker.as_ref(), Some(&checker));

        let bare = Config::from_toml("[code_checker]\n").expect("every key has a default");
        assert_eq!(
            bare.code_checker,
            Some(CodeCheckerConfig {
                interpreter: "python3".into(),
                timeout_ms: 5_000,
            })
        );

        let legacy = Config::from_toml("port = 11435\n").expect("config without the section");
        assert!(legacy.code_checker.is_none());
        assert!(Config::default().code_checker.is_none());
    }

    #[test]
    fn unit__validation__code_checker_rejects_empty_interpreter_and_out_of_range_timeout() {
        let empty_interpreter = Config {
            code_checker: Some(CodeCheckerConfig {
                interpreter: "   ".into(),
                ..CodeCheckerConfig::default()
            }),
            ..Config::default()
        };
        let err = empty_interpreter
            .validate()
            .expect_err("an empty interpreter cannot arm a checker");
        assert!(err.to_string().contains("code_checker.interpreter"));

        let out_of_range = |timeout_ms: u64| Config {
            code_checker: Some(CodeCheckerConfig {
                timeout_ms,
                ..CodeCheckerConfig::default()
            }),
            ..Config::default()
        };
        assert!(out_of_range(99).validate().is_err());
        assert!(out_of_range(30_001).validate().is_err());
        assert!(out_of_range(100).validate().is_ok());
        assert!(out_of_range(30_000).validate().is_ok());
    }

    #[test]
    fn unit__validation__code_checker_unknown_field_rejected() {
        let err =
            Config::from_toml("[code_checker]\ninterpreter = \"python3\"\nsandbox = \"docker\"\n")
                .expect_err("deny_unknown_fields holds for the section");
        assert!(err.to_string().contains("unknown field"));
    }

    #[test]
    fn unit__validation__adaptive_defaults_match_the_documented_switches() {
        let defaults = AdaptiveConfig::default();
        assert_eq!(defaults.mode, None, "unset follows the lane");
        assert_eq!(defaults.max_extra_calls, 6);
        assert_eq!(defaults.max_parallel, 4);
        assert_eq!(defaults.deadline_secs, 120);
        assert_eq!(defaults.think_max_tokens, 2048);
        assert_eq!(defaults.decompose_mode, DecomposeMode::Auto);
        assert!(
            defaults.repair && defaults.parallel && defaults.think && defaults.decompose,
            "every stage is allowed by default"
        );
        assert_eq!(
            defaults.reasoning_search,
            SearchPolicy::Auto,
            "search decides on its own evidence"
        );
        // A config file written before the section existed still parses,
        // to exactly these values.
        let legacy = Config::from_toml("port = 11435\n").expect("config without [adaptive]");
        assert_eq!(legacy.adaptive, defaults);
        assert_eq!(Config::default().adaptive, defaults);
    }

    #[test]
    fn unit__validation__adaptive_bounds_are_inclusive() {
        let with_bounds = |max_extra_calls: u32,
                           max_parallel: u32,
                           deadline_secs: u64,
                           think_max_tokens: u32| Config {
            adaptive: AdaptiveConfig {
                max_extra_calls,
                max_parallel,
                deadline_secs,
                think_max_tokens,
                ..AdaptiveConfig::default()
            },
            ..Config::default()
        };
        for (calls, parallel, secs, think) in
            [(0, 1, 1, 64), (32, 16, 600, 32_768), (6, 4, 120, 2048)]
        {
            with_bounds(calls, parallel, secs, think)
                .validate()
                .unwrap_or_else(|e| {
                    panic!("bounds ({calls}, {parallel}, {secs}, {think}) must validate: {e}")
                });
        }
        let rejected = |label: &str, cfg: Config, field: &str| {
            let err = cfg.validate().expect_err(label).to_string();
            assert!(
                err.contains(field),
                "{label}: error must name {field}: {err}"
            );
        };
        // One step past each edge of every bounded field. `max_extra_calls`
        // has no "one below": its floor is 0 and the unsigned type refuses
        // negatives before validation runs (pinned by its own test).
        rejected(
            "max_extra_calls above",
            with_bounds(33, 4, 120, 2048),
            "adaptive.max_extra_calls",
        );
        rejected(
            "max_parallel below",
            with_bounds(6, 0, 120, 2048),
            "adaptive.max_parallel",
        );
        rejected(
            "max_parallel above",
            with_bounds(6, 17, 120, 2048),
            "adaptive.max_parallel",
        );
        rejected(
            "deadline_secs below",
            with_bounds(6, 4, 0, 2048),
            "adaptive.deadline_secs",
        );
        rejected(
            "deadline_secs above",
            with_bounds(6, 4, 601, 2048),
            "adaptive.deadline_secs",
        );
        rejected(
            "think_max_tokens below",
            with_bounds(6, 4, 120, 63),
            "adaptive.think_max_tokens",
        );
        rejected(
            "think_max_tokens above",
            with_bounds(6, 4, 120, 32_769),
            "adaptive.think_max_tokens",
        );
    }

    #[test]
    fn unit__validation__adaptive_negative_call_count_is_refused_at_parse_time() {
        let err = toml::from_str::<Config>("[adaptive]\nmax_extra_calls = -1\n")
            .expect_err("a negative call count must not parse")
            .to_string();
        assert!(
            err.contains("max_extra_calls"),
            "error must name the field: {err}"
        );
    }

    #[test]
    fn unit__validation__reasoning_search_policy_parses_its_three_states() {
        for (text, policy) in [
            ("auto", SearchPolicy::Auto),
            ("on", SearchPolicy::On),
            ("off", SearchPolicy::Off),
        ] {
            let cfg = Config::from_toml(&format!("[adaptive]\nreasoning_search = \"{text}\"\n"))
                .expect("a policy value must parse");
            assert_eq!(cfg.adaptive.reasoning_search, policy);
        }
        assert!(
            Config::from_toml("[adaptive]\nreasoning_search = \"maybe\"\n").is_err(),
            "an unknown policy is rejected, never guessed"
        );
    }

    #[test]
    fn unit__validation__decompose_mode_parses_its_three_states() {
        for (text, mode) in [
            ("auto", DecomposeMode::Auto),
            ("map_reduce", DecomposeMode::MapReduce),
            ("agent", DecomposeMode::Agent),
        ] {
            let cfg = Config::from_toml(&format!("[adaptive]\ndecompose_mode = \"{text}\"\n"))
                .expect("a mode value must parse");
            assert_eq!(cfg.adaptive.decompose_mode, mode);
            assert_eq!(mode.as_str(), text, "the name round-trips");
        }
    }

    #[test]
    fn unit__validation__adaptive_toml_round_trip() {
        let cfg = Config {
            adaptive: AdaptiveConfig {
                mode: Some(AdaptiveMode::Deep),
                max_extra_calls: 9,
                max_parallel: 8,
                deadline_secs: 45,
                repair: false,
                parallel: true,
                think: false,
                think_max_tokens: 4096,
                decompose: true,
                decompose_mode: DecomposeMode::Agent,
                reasoning_search: SearchPolicy::On,
                escalate_to: None,
                decompose_embedder: Some("nomic-embed".into()),
                optimistic_stream: true,
            },
            ..Config::default()
        };
        cfg.validate().expect("explicit config must validate");
        let encoded = cfg.to_toml().expect("serialize config");
        let decoded = Config::from_toml(&encoded).expect("deserialize config");
        assert_eq!(decoded, cfg, "struct round-trip must be lossless");
        let table: Vec<&str> = encoded
            .split("[adaptive]\n")
            .nth(1)
            .expect("[adaptive] table is written")
            .lines()
            .take_while(|line| !line.starts_with('['))
            .collect();
        for line in [
            "mode = \"deep\"",
            "max_extra_calls = 9",
            "max_parallel = 8",
            "deadline_secs = 45",
            "repair = false",
            "think = false",
            "think_max_tokens = 4096",
            "decompose_mode = \"agent\"",
            "reasoning_search = \"on\"",
        ] {
            assert!(
                table.iter().any(|row| row == &line),
                "table must carry {line:?}: {table:?}"
            );
        }
    }

    #[test]
    fn unit__validation__adaptive_unknown_field_rejected() {
        let err = toml::from_str::<Config>("[adaptive]\nmode = \"auto\"\nmax_call = 3\n")
            .expect_err("typo'd field must hard-error, not be ignored")
            .to_string();
        assert!(
            err.contains("unknown field") && err.contains("max_call"),
            "error must name the rejected field: {err}"
        );
    }

    #[test]
    fn unit__validation__adaptive_unknown_mode_strings_rejected() {
        for (field, raw) in [
            ("mode", "[adaptive]\nmode = \"deep2\"\n"),
            ("mode", "[adaptive]\nmode = \"ON\"\n"),
            ("decompose_mode", "[adaptive]\ndecompose_mode = \"chain\"\n"),
        ] {
            let err = toml::from_str::<Config>(raw)
                .expect_err("an unknown variant must hard-error")
                .to_string();
            assert!(
                err.contains("unknown variant") && err.contains(field),
                "error must name {field}: {err}"
            );
        }
        for mode in ["off", "auto", "deep"] {
            let parsed: AdaptiveConfig = toml::from_str(&format!("mode = \"{mode}\"\n"))
                .unwrap_or_else(|e| panic!("mode {mode} must parse: {e}"));
            assert_eq!(parsed.mode.expect("an explicit mode parses").as_str(), mode);
        }
    }

    #[test]
    fn unit__validation__model_pools_parse_and_gate() {
        // Full TOML shape: strategy defaults to ordered, members ride
        // their own table array, remote labels resolve.
        let raw = r#"
            [[remotes]]
            name = "far"
            url = "http://127.0.0.1:1"

            [[model_pools]]
            name = "svc"
            strategy = "least_wait"
            [[model_pools.members]]
            peer = "local"
            model = "m1"
            [[model_pools.members]]
            peer = "far"
            model = "m1"
        "#;
        let cfg: Config = toml::from_str(raw).expect("valid pool config");
        assert_eq!(cfg.model_pools.len(), 1);
        assert_eq!(cfg.model_pools[0].strategy, PoolStrategy::LeastWait);
        assert_eq!(cfg.model_pools[0].members.len(), 2);
        cfg.validate()
            .unwrap_or_else(|e| panic!("must validate: {e}"));

        let pool = |members: Vec<PoolMember>| ModelPool {
            name: "svc".into(),
            strategy: PoolStrategy::Ordered,
            members,
        };
        let local = || PoolMember {
            peer: "local".into(),
            model: "m1".into(),
        };

        // Unknown peer label: teaching refusal naming the known lanes.
        let cfg = Config {
            model_pools: vec![pool(vec![PoolMember {
                peer: "nope".into(),
                model: "m1".into(),
            }])],
            ..Config::default()
        };
        let err = cfg.validate().unwrap_err().to_string();
        assert!(
            err.contains("matches no serving lane"),
            "error teaches the lane list: {err}"
        );

        // Duplicate pool names and memberless pools are refused.
        let cfg = Config {
            model_pools: vec![pool(vec![local()]), pool(vec![local()])],
            ..Config::default()
        };
        assert!(cfg.validate().is_err(), "duplicate pool name refused");
        let cfg = Config {
            model_pools: vec![pool(Vec::new())],
            ..Config::default()
        };
        assert!(cfg.validate().is_err(), "memberless pool refused");

        // Empty member model is refused (a member must name a row).
        let cfg = Config {
            model_pools: vec![pool(vec![PoolMember {
                peer: "local".into(),
                model: String::new(),
            }])],
            ..Config::default()
        };
        assert!(cfg.validate().is_err(), "empty member model refused");
    }

    #[test]
    fn unit__validation__sdcpp_child_header_timeout_range_enforced() {
        // Diffusion lanes need a much taller header ceiling than text
        // (time to first header == full generation time), but the knob
        // is still bounded: 0 disables, 5..=3600s is the sane band.
        assert_eq!(Config::default().sdcpp_child_header_timeout_secs, 900);
        for bad in [3u64, 4, 3601, 9999] {
            let cfg = Config {
                sdcpp_child_header_timeout_secs: bad,
                ..Config::default()
            };
            let err = cfg.validate().unwrap_err();
            assert!(
                err.to_string().contains("sdcpp_child_header_timeout_secs"),
                "value {bad} should be rejected"
            );
        }
        for good in [0u64, 5, 900, 3600] {
            let cfg = Config {
                sdcpp_child_header_timeout_secs: good,
                ..Config::default()
            };
            cfg.validate()
                .unwrap_or_else(|e| panic!("value {good} should be accepted: {e}"));
        }
    }

    #[test]
    fn unit__validate__admission_drain_secs_bounded() {
        for bad in [301u64, 3600, 9999] {
            let cfg = Config {
                admission_drain_secs: bad,
                ..Config::default()
            };
            let err = cfg.validate().unwrap_err();
            assert!(
                err.to_string().contains("admission_drain_secs"),
                "value {bad} should be rejected"
            );
        }
        for good in [0u64, 1, 30, 300] {
            Config {
                admission_drain_secs: good,
                ..Config::default()
            }
            .validate()
            .unwrap_or_else(|e| panic!("value {good} should be accepted: {e}"));
        }
    }

    #[test]
    fn unit__defaults__measured_or_free_knobs_on_costly_knobs_off() {
        // Every default here is a shipped verdict, not a placeholder:
        // flash attention measured 25% faster at identical quality;
        // pii scrub and the audit trail cost nothing and protect the
        // operator; sage attention dies at load without patched CUDA
        // SM80+ GGML, and step-caching trades measured detail for speed.
        let cfg = Config::default();
        assert!(cfg.sdcpp_flash_attention, "fa default flipped off?");
        assert!(cfg.pii_scrub, "pii scrub default flipped off?");
        assert!(cfg.audit_log, "audit log default flipped off?");
        assert!(
            !cfg.sdcpp_sage_attn,
            "sage is fatal off-CUDA - must stay off"
        );
        assert_eq!(cfg.sdcpp_cache_mode, None, "cache mode must stay opt-in");
    }

    #[test]
    fn unit__validation__sdcpp_tuning_knobs_enforced() {
        // cache_mode is an enum-or-unset; rpc entries must look like
        // host:port. Everything else is a launch-time concern.
        let cfg = Config {
            sdcpp_cache_mode: Some("turbo-cache".to_string()),
            ..Config::default()
        };
        let err = cfg.validate().unwrap_err();
        assert!(err.to_string().contains("sdcpp_cache_mode"), "{err}");
        for good in [
            "easycache",
            "ucache",
            "dbcache",
            "taylorseer",
            "cache-dit",
            "spectrum",
        ] {
            let cfg = Config {
                sdcpp_cache_mode: Some(good.to_string()),
                ..Config::default()
            };
            cfg.validate()
                .unwrap_or_else(|e| panic!("{good} should be accepted: {e}"));
        }
        let cfg = Config {
            sdcpp_rpc_servers: vec!["no-port".to_string()],
            ..Config::default()
        };
        assert!(
            cfg.validate()
                .unwrap_err()
                .to_string()
                .contains("sdcpp_rpc_servers")
        );
        // New sd-server knob surface: bad shapes teach, good shapes pass.
        for (field, bad) in [
            ("sdcpp_cache_option", Some("threshold 0.25")),
            ("sdcpp_cache_option", Some("threshold")),
            ("sdcpp_max_vram", Some("abc")),
            ("sdcpp_max_vram", Some("cuda0=0")),
            ("sdcpp_params_backend", Some("gpu")),
            ("sdcpp_params_backend", Some("diffusion=gpu")),
            ("sdcpp_split_mode", Some("diagonal")),
            ("sdcpp_tae", Some("")),
            ("sdcpp_model_args", Some("prefix_cache true")),
            ("sdcpp_model_args", Some("prefix_cache")),
            ("sdcpp_tensor_type_rules", Some("model q6_k")),
            ("sdcpp_tensor_type_rules", Some("q6_k")),
        ] {
            let mut cfg = Config::default();
            match field {
                "sdcpp_cache_option" => cfg.sdcpp_cache_option = bad.map(str::to_string),
                "sdcpp_max_vram" => cfg.sdcpp_max_vram = bad.map(str::to_string),
                "sdcpp_params_backend" => cfg.sdcpp_params_backend = bad.map(str::to_string),
                "sdcpp_split_mode" => cfg.sdcpp_split_mode = bad.map(str::to_string),
                "sdcpp_tae" => cfg.sdcpp_tae = bad.map(str::to_string),
                "sdcpp_model_args" => cfg.sdcpp_model_args = bad.map(str::to_string),
                "sdcpp_tensor_type_rules" => cfg.sdcpp_tensor_type_rules = bad.map(str::to_string),
                _ => unreachable!(),
            }
            let err = cfg.validate().unwrap_err().to_string();
            assert!(err.contains(field), "{field} should reject {bad:?}: {err}");
        }
        let cfg = Config {
            sdcpp_conditioning_cache_size: Some(2000),
            ..Config::default()
        };
        assert!(
            cfg.validate()
                .unwrap_err()
                .to_string()
                .contains("sdcpp_conditioning_cache_size")
        );
        let cfg = Config {
            sdcpp_cache_option: Some("threshold=0.25,reset=0".to_string()),
            sdcpp_max_vram: Some("cuda0=8,cuda1=6".to_string()),
            sdcpp_params_backend: Some("diffusion=disk".to_string()),
            sdcpp_split_mode: Some("diffusion=row,te=layer".to_string()),
            sdcpp_tae: Some("/models/tae.gguf".to_string()),
            sdcpp_conditioning_cache_size: Some(0),
            sdcpp_model_args: Some("qwen_image_2_1_prefix_cache=true".to_string()),
            sdcpp_tensor_type_rules: Some("model.=q6_k,vae.=f16".to_string()),
            ..Config::default()
        };
        cfg.validate()
            .unwrap_or_else(|e| panic!("valid knob set rejected: {e}"));
        let cfg = Config {
            sdcpp_rpc_servers: vec![String::new()],
            ..Config::default()
        };
        assert!(
            cfg.validate()
                .unwrap_err()
                .to_string()
                .contains("sdcpp_rpc_servers")
        );
        let cfg = Config {
            sdcpp_rpc_servers: vec!["10.0.0.2:50052".to_string()],
            ..Config::default()
        };
        cfg.validate().unwrap();
    }

    #[test]
    fn unit__validation__media_job_wait_secs_range_enforced() {
        // 0 = no gateway cap (async handles never wait); the sane band
        // tops out at a full day for marathon video tours.
        assert_eq!(Config::default().media_job_wait_secs, 900);
        for bad in [3u64, 4, 86_401, 999_999] {
            let cfg = Config {
                media_job_wait_secs: bad,
                ..Config::default()
            };
            let err = cfg.validate().unwrap_err();
            assert!(
                err.to_string().contains("media_job_wait_secs"),
                "value {bad} should be rejected"
            );
        }
        for good in [0u64, 5, 900, 86_400] {
            let cfg = Config {
                media_job_wait_secs: good,
                ..Config::default()
            };
            cfg.validate()
                .unwrap_or_else(|e| panic!("value {good} should be accepted: {e}"));
        }
    }

    #[test]
    fn unit__validation__bad_spec_mode_rejected() {
        let cfg = Config {
            spec: "maybe".into(),
            ..Config::default()
        };
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn unit__validation__overlay_bad_spec_rejected() {
        let mut cfg = Config::default();
        cfg.model_overrides.insert(
            "m".into(),
            ModelOverride {
                spec: Some("turbo".into()),
                ..Default::default()
            },
        );
        assert!(cfg.validate().unwrap_err().to_string().contains("m.spec"));
    }

    #[test]
    fn unit__validation__mtp_spec_accepted_both_scopes() {
        let mut cfg = Config {
            spec: "mtp".into(),
            ..Config::default()
        };
        cfg.model_overrides.insert(
            "m".into(),
            ModelOverride {
                spec: Some("mtp".into()),
                ..Default::default()
            },
        );
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn unit__is_valid_spec_mode__full_vocabulary_and_rejects_typos() {
        for mode in [
            "off",
            "auto",
            "ngram",
            "ngram-map-k",
            "ngram-map-k4v",
            "ngram-mod",
            "ngram-cache",
            "mtp",
            "eagle3",
            "dflash",
            "dspark",
            "dspine",
        ] {
            assert!(is_valid_spec_mode(mode), "{mode} must be valid");
        }
        // Typos/case drift the teaching 400 must catch instead of
        // silently falling to the generic catalog pair.
        for bad in ["", "of", "dense", "eagle", "OFF", "Auto", "ngram-map"] {
            assert!(!is_valid_spec_mode(bad), "{bad:?} must be rejected");
        }
    }

    #[test]
    fn unit__validation__server_tools_runtime_shape_and_pairing() {
        // Well-formed runtime + tools = ok.
        let cfg = Config {
            server_tools: Some("all".into()),
            server_tools_runtime: Some("ssh:gpu-box".into()),
            ..Config::default()
        };
        assert!(cfg.validate().is_ok());
        // Bad prefix rejected.
        let cfg = Config {
            server_tools: Some("all".into()),
            server_tools_runtime: Some("jail:strict".into()),
            ..Config::default()
        };
        let err = cfg.validate().unwrap_err().to_string();
        assert!(err.contains("server_tools_runtime"), "{err}");
        // Bare prefix (no value after colon) rejected.
        let cfg = Config {
            server_tools: Some("all".into()),
            server_tools_runtime: Some("docker:".into()),
            ..Config::default()
        };
        assert!(cfg.validate().is_err());
        // Runtime without tools = meaningless, rejected.
        let cfg = Config {
            server_tools_runtime: Some("ssh:gpu-box".into()),
            ..Config::default()
        };
        let err = cfg.validate().unwrap_err().to_string();
        assert!(err.contains("server_tools"), "{err}");
    }

    #[test]
    fn unit__validation__mcp_json_syntax_and_exclusivity() {
        let cfg = Config {
            mcp_servers_json: Some(r#"{"servers": {"fs": {"command": "x"}}}"#.into()),
            ..Config::default()
        };
        assert!(cfg.validate().is_ok());
        let cfg = Config {
            mcp_servers_json: Some("{not json".into()),
            ..Config::default()
        };
        let err = cfg.validate().unwrap_err().to_string();
        assert!(err.contains("mcp_servers_json"), "{err}");
        let cfg = Config {
            mcp_servers_config: Some("/tmp/mcp.json".into()),
            mcp_servers_json: Some("{}".into()),
            ..Config::default()
        };
        let err = cfg.validate().unwrap_err().to_string();
        assert!(err.contains("mutually exclusive"), "{err}");
    }

    #[test]
    fn unit__validation__mcp_server_command_xor_url() {
        let mut cfg = Config::default();
        let stdio = McpServer {
            name: "s".into(),
            command: vec!["sleep".into(), "600".into()],
            url: None,
            env: std::collections::HashMap::new(),
            timeout_secs: default_mcp_timeout_secs(),
            env_clear: Some(false),
            allowed_env: Vec::new(),
            cwd: None,
            max_output_bytes: None,
            follow_redirects: false,
            validate_args: true,
        };
        cfg.mcp.push(stdio.clone());
        cfg.validate().expect("stdio-only server is valid");

        // Neither transport.
        let mut neither = stdio.clone();
        neither.command.clear();
        neither.url = None;
        cfg.mcp[0] = neither;
        assert!(cfg.validate().is_err(), "no transport must be rejected");

        // Both transports.
        let mut both = stdio;
        both.url = Some("http://127.0.0.1:8808/mcp".into());
        cfg.mcp[0] = both;
        assert!(cfg.validate().is_err(), "both transports must be rejected");

        // Malformed url.
        let mut bad = McpServer {
            name: "s".into(),
            command: Vec::new(),
            url: Some("not-a-url".into()),
            env: std::collections::HashMap::new(),
            timeout_secs: default_mcp_timeout_secs(),
            env_clear: Some(false),
            allowed_env: Vec::new(),
            cwd: None,
            max_output_bytes: None,
            follow_redirects: false,
            validate_args: true,
        };
        cfg.mcp[0] = bad.clone();
        assert!(cfg.validate().is_err(), "relative url must be rejected");
        bad.url = Some("https://mcp.example.com/mcp".into());
        cfg.mcp[0] = bad;
        cfg.validate()
            .expect("http(s) url with host is valid, command empty");
    }

    #[test]
    fn unit__validation__mcp_sandbox_options() {
        let hardened = || McpServer {
            name: "s".into(),
            command: vec!["sleep".into(), "600".into()],
            url: None,
            env: std::collections::HashMap::new(),
            timeout_secs: default_mcp_timeout_secs(),
            env_clear: Some(true),
            allowed_env: vec!["PATH".into()],
            cwd: Some("/".into()),
            max_output_bytes: Some(4096),
            follow_redirects: false,
            validate_args: true,
        };
        let mut cfg = Config::default();
        cfg.mcp.push(hardened());
        cfg.validate()
            .unwrap_or_else(|e| panic!("hardened stdio server is valid: {e}"));

        // Sandbox options are stdio-only.
        cfg.mcp[0] = {
            let mut s = hardened();
            s.command.clear();
            s.url = Some("http://127.0.0.1:8808/mcp".into());
            s.allowed_env.clear();
            s
        };
        let err = cfg.validate().unwrap_err().to_string();
        assert!(err.contains("stdio-only"), "{err}");

        // allowed_env without env_clear does nothing - refuse loudly.
        cfg.mcp[0] = {
            let mut s = hardened();
            s.env_clear = Some(false);
            s
        };
        let err = cfg.validate().unwrap_err().to_string();
        assert!(err.contains("only takes effect when env_clear"), "{err}");

        // cwd must name a real directory path, not an empty string.
        cfg.mcp[0] = {
            let mut s = hardened();
            s.cwd = Some("   ".into());
            s
        };
        let err = cfg.validate().unwrap_err().to_string();
        assert!(err.contains("non-empty directory path"), "{err}");

        // Output cap floor: 1024 bytes.
        cfg.mcp[0] = {
            let mut s = hardened();
            s.max_output_bytes = Some(512);
            s
        };
        let err = cfg.validate().unwrap_err().to_string();
        assert!(err.contains("must be >= 1024 (got 512)"), "{err}");
    }

    #[test]
    fn unit__validation__mcp_default_must_name_known_selector() {
        let mut cfg = Config::default();
        cfg.mcp.push(McpServer {
            name: "fetch".into(),
            command: vec!["uvx".into(), "mcp-server-fetch".into()],
            url: None,
            env: std::collections::HashMap::new(),
            timeout_secs: default_mcp_timeout_secs(),
            env_clear: Some(false),
            allowed_env: Vec::new(),
            cwd: None,
            max_output_bytes: None,
            follow_redirects: false,
            validate_args: true,
        });
        for good in ["all", "none", "fetch"] {
            cfg.mcp_default = Some(good.into());
            cfg.validate()
                .unwrap_or_else(|e| panic!("{good} must validate: {e}"));
        }
        cfg.mcp_default = Some("ghost".into());
        let err = cfg.validate().unwrap_err().to_string();
        assert!(
            err.contains("mcp_default 'ghost' matches no configured mcp server"),
            "{err}"
        );
        assert!(err.contains("fetch"), "teaching lists known names: {err}");
        cfg.mcp_default = None;
        assert!(cfg.validate().is_ok());
    }

    /// The aggregate MCP deadline must stay a real bound: 0 would 504
    /// every mediated request at once, and there is no "unbounded"
    /// reading of a wall-clock ceiling.
    #[test]
    fn unit__validation__mcp_max_request_secs_must_be_positive() {
        let mut cfg = Config::default();
        assert!(cfg.validate().is_ok(), "default 120 validates");
        cfg.mcp_max_request_secs = 0;
        let err = cfg.validate().unwrap_err().to_string();
        assert!(err.contains("mcp_max_request_secs must be >= 1"), "{err}");
    }

    /// Key MCP postures are a closed set - anything else fails config
    /// load with the key named, rather than silently meaning "tools".
    #[test]
    fn unit__validation__key_mcp_access_postures() {
        let mut cfg = Config::default();
        for good in ["tools", "catalog", "off"] {
            cfg.keys = vec![ApiKey {
                name: "k".into(),
                key: "plm_k".into(),
                mcp_access: Some(good.into()),
                ..ApiKey::default()
            }];
            cfg.validate()
                .unwrap_or_else(|e| panic!("{good} must validate: {e}"));
        }
        cfg.keys = vec![ApiKey {
            name: "k".into(),
            key: "plm_k".into(),
            mcp_access: Some("read-only".into()),
            ..ApiKey::default()
        }];
        let err = cfg.validate().unwrap_err().to_string();
        assert!(
            err.contains("mcp_access must be one of") && err.contains("'k'"),
            "{err}"
        );
    }

    #[test]
    fn unit__validation__eagle3_spec_accepted_both_scopes() {
        let mut cfg = Config {
            spec: "eagle3".into(),
            ..Config::default()
        };
        cfg.model_overrides.insert(
            "m".into(),
            ModelOverride {
                spec: Some("eagle3".into()),
                ..Default::default()
            },
        );
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn unit__env_override__file_plus_env() {
        // Scoped env mutation: serial test, restored unconditionally.
        let _g = env_lock();
        let cfg = Config {
            port: 1,
            ..Config::default()
        };
        set_env("BLAZAR_PORT", "12345");
        set_env("BLAZAR_DEFAULT_CTX", "4096");
        let merged = cfg.with_env_overrides().unwrap();
        remove_env("BLAZAR_PORT");
        remove_env("BLAZAR_DEFAULT_CTX");
        assert_eq!(merged.port, 12345);
        assert_eq!(merged.default_ctx, 4096);
    }

    #[test]
    fn unit__env_override__malformed_value__named_error() {
        let _g = env_lock();
        set_env("BLAZAR_PORT", "not-a-port");
        let err = Config::default().with_env_overrides().unwrap_err();
        remove_env("BLAZAR_PORT");
        let msg = err.to_string();
        assert!(
            msg.contains("BLAZAR_PORT") && msg.contains("not-a-port"),
            "{msg}"
        );
    }

    #[test]
    fn unit__download_speed_limit__env_override_and_validation() {
        // Scoped env mutation: serial test, restored unconditionally.
        let _g = env_lock();
        set_env("BLAZAR_DOWNLOAD_SPEED_LIMIT_MB", "12.5");
        let merged = Config::default().with_env_overrides().unwrap();
        remove_env("BLAZAR_DOWNLOAD_SPEED_LIMIT_MB");
        assert!((merged.download_speed_limit_mb - 12.5).abs() < f64::EPSILON);
        assert!(merged.validate().is_ok(), "12.5 MB/s is a legal cap");

        set_env("BLAZAR_DOWNLOAD_SPEED_LIMIT_MB", "-3");
        let msg = Config::default()
            .with_env_overrides()
            .unwrap_err()
            .to_string();
        remove_env("BLAZAR_DOWNLOAD_SPEED_LIMIT_MB");
        assert!(
            msg.contains("download_speed_limit_mb") && msg.contains("unlimited"),
            "teaching error names the knob and the 0-means-unlimited escape: {msg}"
        );

        let nan = Config {
            download_speed_limit_mb: f64::NAN,
            ..Config::default()
        };
        assert!(nan.validate().is_err(), "NaN cap must fail validation");
    }

    #[test]
    fn unit__new_knobs__defaults_are_conservative() {
        let c = Config::default();
        assert_eq!(c.cache_type, ""); // auto ladder
        assert!(c.spec_cache);
        assert_eq!(
            c.ctx_extend.to_bits(),
            0.0_f64.to_bits(),
            "default ctx_extend not zero"
        );
        assert_eq!(c.cpu_moe_n, 0);
        assert_eq!(c.override_tensor.len(), 0);
        assert!(!c.agent);
        assert!(c.sessions);
        assert!(c.validate().is_ok());
    }

    #[test]
    fn unit__cache_type__vocabulary_enforced() {
        let ok = Config {
            cache_type: "q4_0".into(),
            ..Config::default()
        };
        assert!(ok.validate().is_ok());
        let bad = Config {
            cache_type: "q9_9".into(),
            ..Config::default()
        };
        let err = bad.validate().unwrap_err().to_string();
        assert!(err.contains("cache_type") && err.contains("q8_0"), "{err}");
        // fork-lane turbo grades are accepted vocabulary (upstream lanes
        // reject them at child load - engine-pin authority stays there)
        let turbo = Config {
            cache_type_k: "turbo3".into(),
            cache_type_v: "turbo4".into(),
            ..Config::default()
        };
        assert!(turbo.validate().is_ok());
        // turbo2 has no measured receipt - not vocabulary yet
        let err = Config {
            cache_type: "turbo2".into(),
            ..Config::default()
        }
        .validate()
        .unwrap_err()
        .to_string();
        assert!(err.contains("turbo2"), "{err}");
        // f8_e4m3 (OCP-FP8 KV, upstream PR #28392) is first-class
        // vocabulary: pin-only - the fit ladder never auto-selects it
        // until perplexity receipts land in the quality registry, and
        // the profile compiler drops it on MLA-class models or engine
        // builds whose probed --help lacks the type.
        let fp8 = Config {
            cache_type: "f8_e4m3".into(),
            ..Config::default()
        };
        assert!(fp8.validate().is_ok());
        // upstream ships E4M3 only; e5m2 is an SGLang spelling, not a
        // llama.cpp KV type
        let err = Config {
            cache_type: "f8_e5m2".into(),
            ..Config::default()
        }
        .validate()
        .unwrap_err()
        .to_string();
        assert!(err.contains("f8_e5m2"), "{err}");
    }

    #[test]
    fn unit__ctx_extend__range_enforced() {
        for ok in [0.0, 2.0, 16.0, 32.0] {
            let c = Config {
                ctx_extend: ok,
                ..Config::default()
            };
            assert!(c.validate().is_ok(), "{ok} should validate");
        }
        for bad in [0.5, 1.0, 33.0, -2.0] {
            let c = Config {
                ctx_extend: bad,
                ..Config::default()
            };
            assert!(c.validate().is_err(), "{bad} should reject");
        }
    }

    #[test]
    fn unit__override_tensor__shape_enforced() {
        let ok = Config {
            override_tensor: vec![".ffn_.*_exps.=CPU".into()],
            ..Config::default()
        };
        assert!(ok.validate().is_ok());
        for bad in ["no-device-separator", "=CPU"] {
            let c = Config {
                override_tensor: vec![bad.into()],
                ..Config::default()
            };
            assert!(c.validate().is_err(), "{bad} should reject");
        }
    }

    #[test]
    fn unit__effective_knobs__overlay_beats_global() {
        let c = Config {
            cache_type: "q8_0".into(),
            ctx_extend: 2.0,
            cpu_moe_n: 4,
            cpu_ffn_n: 1,
            override_tensor: vec!["global=CPU".into()],
            model_overrides: BTreeMap::from([(
                "m1".into(),
                ModelOverride {
                    cache_type: Some("q5_0".into()),
                    ctx_extend: Some(4.0),
                    cpu_moe_n: Some(8),
                    cpu_ffn_n: Some(2),
                    override_tensor: Some(vec!["local=GPU".into()]),
                    ..ModelOverride::default()
                },
            )]),
            ..Config::default()
        };
        assert_eq!(c.effective_cache_type("m1"), "q5_0");
        assert_eq!(c.effective_ctx_extend("m1").to_bits(), 4.0_f64.to_bits());
        assert_eq!(c.effective_cpu_moe_n("m1"), 8);
        assert_eq!(c.effective_cpu_ffn_n("m1"), 2);
        assert_eq!(
            c.effective_override_tensor("m1"),
            &["local=GPU".to_string()]
        );
        // other models fall through to globals
        assert_eq!(c.effective_cache_type("m2"), "q8_0");
        assert_eq!(
            c.effective_override_tensor("m2"),
            &["global=CPU".to_string()]
        );
    }

    /// Test-only resolver (F118: the live auth path is gateway keys.rs
    /// `ct_eq`, constant-time - this plain `==` must never be reachable
    /// from request handling).
    impl Config {
        fn key_for(&self, presented: &str) -> Option<&ApiKey> {
            self.keys.iter().find(|k| k.key == presented)
        }
    }

    #[test]
    fn unit__keys_env__name_key_pairs() {
        let _g = env_lock();
        set_env("BLAZAR_KEYS", " alice:plm_a , bob:plm_b ,");
        let cfg = Config::default().with_env_overrides().unwrap();
        remove_env("BLAZAR_KEYS");
        assert_eq!(cfg.keys.len(), 2);
        assert_eq!(cfg.keys[0].name, "alice");
        assert_eq!(cfg.keys[0].key, "plm_a");
        assert!(cfg.key_for("plm_b").is_some_and(|k| k.name == "bob"));
    }

    #[test]
    fn unit__keys_tables__parse_scope_and_budgets() {
        let raw = r#"
port = 11500
[[keys]]
name = "ci"
key = "plm_ci"
models = ["qwen3.5-9b"]
rpm = 12
tpm = 4000
daily_tokens = 1_000_000
[[keys]]
name = "admin"
key = "plm_admin"
"#;
        let cfg = Config::from_toml(raw).unwrap();
        assert_eq!(cfg.keys.len(), 2);
        let ci = cfg.key_for("plm_ci").unwrap();
        assert_eq!(ci.models, vec!["qwen3.5-9b".to_string()]);
        assert_eq!(ci.rpm, 12);
        assert_eq!(ci.tpm, 4000);
        assert_eq!(ci.daily_tokens, 1_000_000);
        assert!(
            cfg.key_for("plm_admin")
                .is_some_and(|k| k.models.is_empty())
        );
    }

    #[test]
    fn unit__legacy_api_keys__in_memory_migration() {
        let raw = "port = 11500\napi_keys = [\"k1\", \"k2\"]\n";
        assert!(Config::raw_has_legacy_keys(raw));
        let cfg = Config::from_toml(raw).unwrap();
        assert_eq!(cfg.port, 11500, "the rest of the config survives");
        assert_eq!(cfg.keys.len(), 2);
        assert_eq!(cfg.keys[0].name, "migrated-0");
        assert_eq!(cfg.keys[0].key, "k1");
        assert!(
            cfg.keys.iter().all(|k| k.models.is_empty()),
            "admin power preserved"
        );
        assert!(cfg.key_for("k2").is_some());
        // Canonical round-trip is clean and legacy-free.
        let canon = cfg.to_toml().unwrap();
        assert!(!Config::raw_has_legacy_keys(&canon));
        assert!(canon.contains("[[keys]]"));
        // Absent legacy: normal parse, no false positive.
        assert!(!Config::raw_has_legacy_keys("port = 11500\n"));
    }

    #[test]
    fn unit__keys_validation__rejects_empty_and_duplicates() {
        let cfg = |keys: Vec<ApiKey>| Config {
            keys,
            ..Config::default()
        };
        let c = cfg(vec![ApiKey {
            name: "a".into(),
            key: String::new(),
            ..ApiKey::default()
        }]);
        assert!(c.validate().unwrap_err().to_string().contains("secret"));

        let c = cfg(vec![
            ApiKey {
                name: "a".into(),
                key: "k1".into(),
                ..ApiKey::default()
            },
            ApiKey {
                name: "a".into(),
                key: "k2".into(),
                ..ApiKey::default()
            },
        ]);
        assert!(
            c.validate()
                .unwrap_err()
                .to_string()
                .contains("duplicate name")
        );
    }

    #[test]
    fn unit__load_creates_default_file_when_absent() {
        // Same env-leak guard as the file-load test below.
        let _g = env_lock();
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        let cfg = Config::load(&dirs).unwrap();
        assert_eq!(cfg, Config::default());
        assert!(
            dirs.config_file().exists(),
            "default config must be written"
        );
        // Second load reads the same file back.
        assert_eq!(Config::load(&dirs).unwrap(), Config::default());
    }

    #[test]
    fn unit__load_existing_file__values_honored() {
        // Config::load applies env overrides; hold the env lock so the
        // parallel env-override tests can't leak BLAZAR_PORT into us.
        let _g = env_lock();
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        std::fs::create_dir_all(&dirs.config_dir).unwrap();
        std::fs::write(dirs.config_file(), "port = 9999\ndefault_ctx = 8192\n").unwrap();
        let cfg = Config::load(&dirs).unwrap();
        assert_eq!((cfg.port, cfg.default_ctx), (9999, 8192));
    }

    #[test]
    fn unit__log_level__absent_and_present() {
        let absent = Config::from_toml("port = 9999\n").unwrap();
        assert_eq!(absent.log_level, None);
        let present =
            Config::from_toml("port = 9999\nlog_level = \"blazar=trace,blazar::engine=debug\"\n")
                .unwrap();
        assert_eq!(
            present.log_level.as_deref(),
            Some("blazar=trace,blazar::engine=debug")
        );
    }

    #[test]
    fn unit__update_channel__absent_stable_invalid() {
        // Absent = latest (zero behavior change for existing configs).
        let absent = Config::from_toml("port = 9999\n").unwrap();
        assert_eq!(absent.update_channel, UpdateChannel::Latest);
        // Explicit stable parses.
        let stable = Config::from_toml("port = 9999\nupdate_channel = \"stable\"\n").unwrap();
        assert_eq!(stable.update_channel, UpdateChannel::Stable);
        let latest = Config::from_toml("port = 9999\nupdate_channel = \"latest\"\n").unwrap();
        assert_eq!(latest.update_channel, UpdateChannel::Latest);
        // Typos fail loudly instead of silently falling back.
        assert!(Config::from_toml("port = 9999\nupdate_channel = \"nightly\"\n").is_err());
    }

    #[test]
    fn unit__overlay_chat_template__xor_and_missing_file_rejected() {
        let base = || Config {
            model_overrides: BTreeMap::from([("m".to_string(), ModelOverride::default())]),
            ..Config::default()
        };
        let with = |o: ModelOverride| {
            let mut c = base();
            c.model_overrides.insert("m".to_string(), o);
            c
        };
        let both = ModelOverride {
            chat_template: Some("{{}}".into()),
            chat_template_file: Some("/x.tpl".into()),
            ..Default::default()
        };
        let err = with(both).validate().unwrap_err();
        assert!(
            err.to_string().contains("only one of chat_template"),
            "{err}"
        );

        let missing = ModelOverride {
            chat_template_file: Some("/definitely/not/present.tpl".into()),
            ..Default::default()
        };
        let err = with(missing).validate().unwrap_err();
        assert!(
            err.to_string().contains("/definitely/not/present.tpl"),
            "{err}"
        );

        let tpl = std::env::temp_dir().join("blazar-tpl-test.j2");
        std::fs::write(&tpl, "{{ message }}").unwrap();
        let good = ModelOverride {
            chat_template_file: Some(tpl.display().to_string()),
            ..Default::default()
        };
        with(good).validate().unwrap();
        let _ = std::fs::remove_file(&tpl);
    }

    #[test]
    fn unit__gpu_split_knobs__validated() {
        let c = Config {
            split_mode: "diagonal".into(),
            ..Config::default()
        };
        let err = c.validate().unwrap_err();
        assert!(err.to_string().contains("split_mode"), "{err}");

        let c = Config {
            tensor_split: "3,zero,1".into(),
            ..Config::default()
        };
        let err = c.validate().unwrap_err();
        assert!(err.to_string().contains("tensor_split"), "{err}");

        let c = Config {
            tensor_split: "3,-1".into(),
            ..Config::default()
        };
        let err = c.validate().unwrap_err();
        assert!(err.to_string().contains("tensor_split"), "{err}");

        let c = Config {
            main_gpu: -2,
            ..Config::default()
        };
        let err = c.validate().unwrap_err();
        assert!(err.to_string().contains("main_gpu"), "{err}");

        let c = Config {
            split_mode: "tensor".into(),
            tensor_split: "3,1".into(),
            main_gpu: 0,
            ..Config::default()
        };
        c.validate().unwrap();
    }

    #[test]
    fn unit__tensor_split_overlay__validated_and_replaces_with_empty_inherit() {
        // Invalid overlay value fails loudly, naming the model.
        let c = Config {
            model_overrides: std::collections::BTreeMap::from([(
                "qwen3-8b".to_string(),
                ModelOverride {
                    tensor_split: Some("3,zero".into()),
                    ..ModelOverride::default()
                },
            )]),
            ..Config::default()
        };
        let err = c.validate().unwrap_err();
        assert!(
            err.to_string()
                .contains("model_overrides.\"qwen3-8b\".tensor_split"),
            "{err}"
        );

        // C6: non-empty overlay replaces the global; empty/absent inherits.
        let c = Config {
            tensor_split: "1,1".into(),
            model_overrides: std::collections::BTreeMap::from([
                (
                    "split-model".to_string(),
                    ModelOverride {
                        tensor_split: Some("3,1".into()),
                        ..ModelOverride::default()
                    },
                ),
                (
                    "blank-overlay".to_string(),
                    ModelOverride {
                        tensor_split: Some("   ".into()),
                        ..ModelOverride::default()
                    },
                ),
            ]),
            ..Config::default()
        };
        c.validate().unwrap();
        assert_eq!(c.effective_tensor_split("split-model"), "3,1");
        assert_eq!(c.effective_tensor_split("blank-overlay"), "1,1");
        assert_eq!(c.effective_tensor_split("unlisted"), "1,1");
    }

    #[test]
    fn unit__ngram_mod_knobs__validated() {
        for (field, value) in [
            ("ngram_mod_n_match", 1025u32),
            ("ngram_mod_n_max", 2000),
            ("ngram_mod_n_min", 4096),
        ] {
            let mut c = Config::default();
            match field {
                "ngram_mod_n_match" => c.ngram_mod_n_match = value,
                "ngram_mod_n_max" => c.ngram_mod_n_max = value,
                _ => c.ngram_mod_n_min = value,
            }
            let err = c.validate().unwrap_err();
            assert!(err.to_string().contains(field), "{field}: {err}");
        }
        let c = Config {
            ngram_mod_n_match: 24,
            ngram_mod_n_max: 64,
            ngram_mod_n_min: 48,
            ..Config::default()
        };
        c.validate().unwrap();
    }

    #[test]
    #[allow(clippy::too_many_lines)] // one assertion per sampler field, flat table
    fn unit__sampler_defaults__range_validation() {
        let cfg = |sd: SamplerDefaults| {
            let mut c = Config::default();
            c.model_overrides.insert(
                "m".to_string(),
                ModelOverride {
                    sampler_defaults: Some(sd),
                    ..Default::default()
                },
            );
            c.validate()
        };
        // Valid extremes pass: bounded probabilities, off-values, any seed.
        cfg(SamplerDefaults {
            temperature: Some(0.0),
            top_p: Some(1.0),
            min_p: Some(0.0),
            typical_p: Some(1.0),
            presence_penalty: Some(-2.0),
            frequency_penalty: Some(2.0),
            mirostat: Some(2),
            seed: Some(-1),
            ..Default::default()
        })
        .unwrap();

        for (field, sd) in [
            (
                "top_p",
                SamplerDefaults {
                    top_p: Some(1.5),
                    ..Default::default()
                },
            ),
            (
                "min_p",
                SamplerDefaults {
                    min_p: Some(-0.1),
                    ..Default::default()
                },
            ),
            (
                "typical_p",
                SamplerDefaults {
                    typical_p: Some(2.0),
                    ..Default::default()
                },
            ),
            (
                "temperature",
                SamplerDefaults {
                    temperature: Some(-1.0),
                    ..Default::default()
                },
            ),
            (
                "top_k",
                SamplerDefaults {
                    top_k: Some(-5),
                    ..Default::default()
                },
            ),
            (
                "repeat_penalty",
                SamplerDefaults {
                    repeat_penalty: Some(-0.5),
                    ..Default::default()
                },
            ),
            (
                "repeat_last_n",
                SamplerDefaults {
                    repeat_last_n: Some(-1),
                    ..Default::default()
                },
            ),
            (
                "dry_multiplier",
                SamplerDefaults {
                    dry_multiplier: Some(-1.0),
                    ..Default::default()
                },
            ),
            (
                "dry_base",
                SamplerDefaults {
                    dry_base: Some(1.0),
                    ..Default::default()
                },
            ),
            (
                "dry_allowed_length",
                SamplerDefaults {
                    dry_allowed_length: Some(-2),
                    ..Default::default()
                },
            ),
            (
                "dry_penalty_last_n",
                SamplerDefaults {
                    dry_penalty_last_n: Some(-1),
                    ..Default::default()
                },
            ),
            (
                "xtc_probability",
                SamplerDefaults {
                    xtc_probability: Some(1.2),
                    ..Default::default()
                },
            ),
            (
                "xtc_threshold",
                SamplerDefaults {
                    xtc_threshold: Some(-0.5),
                    ..Default::default()
                },
            ),
            (
                "mirostat",
                SamplerDefaults {
                    mirostat: Some(3),
                    ..Default::default()
                },
            ),
        ] {
            let err = cfg(sd).unwrap_err();
            assert!(
                err.to_string().contains(field),
                "error must name {field}: {err}"
            );
        }
    }

    #[test]
    fn unit__sampler_defaults__unknown_field_rejected_by_serde() {
        let err = serde_json::from_str::<SamplerDefaults>("{\"temp\": 0.5}");
        assert!(err.is_err(), "typo'd field must hard-error, not ignore");
        let sd: SamplerDefaults = serde_json::from_str(
            "{\"temperature\": 0.7, \"top_k\": 40, \"mirostat\": 1, \"seed\": -1}",
        )
        .unwrap();
        assert_eq!(sd.temperature, Some(0.7));
        assert_eq!(sd.mirostat, Some(1));
    }

    /// Tests mutate process env; serialize with a global lock so parallel
    /// test threads never race on the same variable.
    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    fn env_lock() -> std::sync::MutexGuard<'static, ()> {
        ENV_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    // Edition 2024 makes env mutation an unsafe operation: std requires
    // that no other thread read or write the environment concurrently.
    // Every caller of these helpers holds `env_lock()`, and the env-reading
    // production code under test runs on the calling thread between lock
    // acquire and release - the one safety condition std demands.
    /// # Safety-free wrapper around `std::env::set_var` (see note above).
    fn set_env(key: &str, value: &str) {
        #[expect(unsafe_code)]
        unsafe {
            std::env::set_var(key, value);
        }
    }

    /// # Safety-free wrapper around `std::env::remove_var` (see note above).
    fn remove_env(key: &str) {
        #[expect(unsafe_code)]
        unsafe {
            std::env::remove_var(key);
        }
    }
}

#[cfg(test)]
#[allow(non_snake_case)] // unit__<x>__<y> double-underscore convention
mod persist_tests {
    use super::persist_config;

    #[test]
    fn unit__persist_config__concurrent_writers_all_succeed() {
        // Pin: a FIXED temp name made concurrent writers race write->rename;
        // the loser died with a spurious io ENOENT (live case: three
        // parallel `blazar upgrade` CLIs on a fresh HOME crashed one CLI
        // before it could print its result). Every writer must succeed and
        // the final file must be one complete body - never torn, never
        // missing.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::thread::scope(|s| {
            for t in 0..8 {
                let path = &path;
                s.spawn(move || {
                    for i in 0..25 {
                        persist_config(path, &format!("port = {t}{i:02}\n")).unwrap();
                    }
                });
            }
        });
        let body = std::fs::read_to_string(&path).unwrap();
        assert!(body.starts_with("port = "), "final body intact: {body}");
        let tmp_residue = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(std::result::Result::ok)
            .filter(|e| {
                e.file_name()
                    .to_string_lossy()
                    .starts_with("config.toml.tmp-write")
            })
            .count();
        assert_eq!(tmp_residue, 0, "no orphaned temps after clean runs");
    }

    #[test]
    fn unit__persist_config__backs_up_keeps_five_atomic() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        for i in 0..7 {
            persist_config(&path, &format!("port = 1143{i}\n")).unwrap();
        }
        // Final body wins atomically; no temp residue.
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "port = 11436\n");
        let tmp_residue = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(std::result::Result::ok)
            .filter(|e| {
                e.file_name()
                    .to_string_lossy()
                    .starts_with("config.toml.tmp-write")
            })
            .count();
        assert_eq!(tmp_residue, 0, "temp files must be renamed away");
        // Backups exist, keep-5 enforced, and - since every writer's
        // backup name is unique (pid + per-writer counter) - no two
        // writes ever collapse onto one backup name.
        let baks = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(std::result::Result::ok)
            .filter(|e| {
                e.file_name()
                    .to_string_lossy()
                    .starts_with("config.toml.bak-")
            })
            .count();
        assert_eq!(baks, 5, "7 writes -> keep-5 backups, one per writer");
    }

    #[test]
    #[cfg(unix)]
    fn unit__persist_config__secrets_files_are_owner_only() {
        // BLZ-4 pin: the persisted config carries [[keys]] bearer
        // secrets; the file, and every backup, must be 0600 regardless
        // of how permissive the surrounding directory/umask is.
        use std::os::unix::fs::PermissionsExt;
        fn world_bits(p: &std::path::Path) -> u32 {
            std::fs::metadata(p).unwrap().permissions().mode() & 0o777
        }
        let dir = tempfile::tempdir().unwrap();
        // Deliberately loose parent: proves the modes come from
        // persist_config, not from an inherited restrictive default.
        std::fs::set_permissions(dir.path(), {
            use std::os::unix::fs::PermissionsExt;
            let mut p = std::fs::metadata(dir.path()).unwrap().permissions();
            p.set_mode(0o777);
            p
        })
        .unwrap();
        let path = dir.path().join("config.toml");
        persist_config(&path, "port = 11434\n").unwrap();
        persist_config(&path, "port = 11435\n").unwrap(); // forces a backup
        assert_eq!(world_bits(&path), 0o600, "final config is owner-only");
        let baks: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(std::result::Result::ok)
            .filter(|e| {
                e.file_name()
                    .to_string_lossy()
                    .starts_with("config.toml.bak-")
            })
            .collect();
        assert!(!baks.is_empty(), "second write produced a backup");
        for b in &baks {
            assert_eq!(
                world_bits(&b.path()),
                0o600,
                "backup {} is owner-only",
                b.path().display()
            );
        }
    }
}
