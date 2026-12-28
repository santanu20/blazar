use std::str::FromStr;

use rusqlite::{Connection, params};

use crate::dirs::BlazarDirs;
use crate::engine_kind::EngineKind;
use crate::error::{CoreError, CoreResult};

/// SQLite-backed persistent state (WAL mode). One DB file at
/// `<data_dir>/blazar.db`. Schema versioned via `PRAGMA user_version`.
///
/// Tables:
/// - engines:  installed llama-server builds + capability manifest JSON
/// - models:   pulled GGUFs (plain files, no blob store)
/// - profiles: per-(model, engine) launch argv + benchmark results
/// - loras:    `LoRA` adapters per model
/// - jobs / `job_events`: durable background-job spine (v8) - every async
///   surface (audio, image, video) records its job here so records,
///   events, and terminal results survive gateway restarts
/// - responses: durable Responses-API registry (v8) - `previous_response_id`
///   chaining survives restarts
/// - `model_caps`: per-(model, engine) capability certificates (v8)
#[derive(Debug)]
pub struct Store {
    conn: Connection,
}

// v11 adds `bench_results` (plain-bench payloads persisted by
// `blazar bench`; scorecards fall back to it when no tuned profile
// carries benchmark_json). Purely additive - CREATE TABLE IF NOT
// EXISTS inside the migration batch covers both fresh and old stores.
// v12 adds `completion_cards` (slim OpenAI chat-completion metadata
// cards - the id->metadata mapping behind POST /v1/chat/completions/{id}).
// Cards exist ONLY for completions created with a `metadata` field;
// the cap prunes oldest-first so the table stays bounded.
/// v15: BLZ-1 object ownership - `jobs.owner` + `responses.owner` (the
/// creating key's name, for object-level authorization). Bump exists so
/// v14 stores re-enter the migration block and take the two ALTERs;
/// without it they sat at the latest version and every owner INSERT
/// failed (the model-doctor poll 404 on upgraded stores).
/// v17 adds `spec_receipts` (measured spec-mode race verdicts per
/// model+engine+mode, written by `blazar tune <model> --spec-race`).
/// Purely additive - CREATE TABLE IF NOT EXISTS inside the migration
/// batch covers both fresh and old stores.
/// v18 adds `usage_daily` (per-model daily token/latency rollups,
/// flushed by the gateway's in-memory usage meter). Additive the same
/// way.
/// v19 grows `spec_receipts` with provenance axes (hardware
/// fingerprint, exact spec parameters, tuned-vs-default flag,
/// repetitions) and adds the optimization ledger
/// (`optimization_experiments` + `optimization_measurements` +
/// `optimization_events` + `active_profiles`) - the append-only
/// evidence base tuning adoption will be judged against. Existing
/// `spec_receipts` rows keep tuned=0: every pre-v19 ngram race ran
/// engine defaults, and an honest unknown beats a guessed provenance.
/// v20 adds `pools_ops` (persisted gateway pool member overrides,
/// opt-in via `pools_ops_persist`).
/// v21 adds `pools_affinity` (persisted pool cache-affinity rows,
/// riding the same `pools_ops_persist` opt-in).
/// v22 adds `pools_window_events` (rolling steering-rate event log,
/// snapshot-replaced at graceful shutdown so history and rates survive
/// a restart; same opt-in).
/// v23 adds `loras.sha256` (adapter-file digest captured at `lora add`
/// time; session-bank identity binds the adapter set by (path, sha),
/// so a swapped adapter file under an unchanged path can never silently
/// ride a bank restored for the bytes that actually produced it).
/// v25 adds `models.license` (licence text captured at pull time from
/// the registry licence layer or the HF model card; NULL = no licence
/// on record - imported/adopted models have no upstream licence).
/// v26 adds `shape_receipts` (the slot shape `blazar tune --slots`
/// measured per (model, engine, hardware, stream count) - adaptive
/// slots grow straight to it on matching hardware).
/// v27 swaps the single `one_active_engine` index for a per-slot one:
/// the serving kinds share the active slot, every other kind owns its
/// own (see [`EngineKind::is_serving_lane`]). No table or column
/// changes, no data rewrite - the bump re-enters the migration block so
/// v26 stores take the index swap.
const SCHEMA_VERSION: i32 = 27;

const SCHEMA_SQL: &str = "
CREATE TABLE IF NOT EXISTS engines (
    tag          TEXT PRIMARY KEY,
    asset        TEXT NOT NULL,
    sha256       TEXT NOT NULL,
    installed_at INTEGER NOT NULL,
    active       INTEGER NOT NULL DEFAULT 0,
    manifest     TEXT NOT NULL,
    kind         TEXT NOT NULL DEFAULT 'llamacpp'
);
CREATE TABLE IF NOT EXISTS models (
    name       TEXT PRIMARY KEY,
    repo       TEXT NOT NULL,
    quant      TEXT NOT NULL,
    path       TEXT NOT NULL,
    bytes      INTEGER NOT NULL,
    sha256     TEXT,
    mmproj_path TEXT,
    components  TEXT NOT NULL DEFAULT '[]',
    shards     INTEGER NOT NULL DEFAULT 1,
    arch       TEXT,
    params     REAL,
    ctx_train  INTEGER,
    pulled_at  INTEGER NOT NULL,
    last_used_at INTEGER NOT NULL DEFAULT 0,
    license     TEXT
);
CREATE TABLE IF NOT EXISTS profiles (
    model_name     TEXT NOT NULL,
    engine_tag     TEXT NOT NULL,
    args_hash      TEXT NOT NULL,
    args_json      TEXT NOT NULL,
    benchmark_json TEXT,
    updated_at     INTEGER NOT NULL,
    PRIMARY KEY (model_name, engine_tag)
);
CREATE TABLE IF NOT EXISTS loras (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    model_name TEXT NOT NULL,
    path       TEXT NOT NULL,
    scale      REAL NOT NULL DEFAULT 1.0,
    sha256     TEXT
);
CREATE TABLE IF NOT EXISTS key_usage (
    day      TEXT NOT NULL, -- UTC YYYY-MM-DD
    name     TEXT NOT NULL, -- [[keys]] name
    requests INTEGER NOT NULL DEFAULT 0,
    tokens   INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (day, name)
);
CREATE TABLE IF NOT EXISTS model_modalities (
    model      TEXT PRIMARY KEY,     -- models.name (logical row key)
    modalities TEXT NOT NULL,        -- JSON array of advertised modalities
    seen_at    INTEGER NOT NULL      -- unix secs, last child confirmation
);
CREATE TABLE IF NOT EXISTS bench_history (
    id    INTEGER PRIMARY KEY AUTOINCREMENT,
    ts    INTEGER NOT NULL,          -- unix secs
    engine_tag TEXT NOT NULL,
    model TEXT NOT NULL,
    tg_tokens_per_sec REAL NOT NULL, -- llama-bench tg128 median
    pp_tokens_per_sec REAL NOT NULL DEFAULT 0,
    ctx   INTEGER NOT NULL DEFAULT 0,
    kind  TEXT NOT NULL DEFAULT 'llamacpp', -- lane that produced the row
    ttft_ms REAL,                    -- HTTP lane: first-token latency
    gen_tps REAL,                    -- HTTP lane: generation t/s (usage)
    prompt_tps REAL,                 -- HTTP lane: prompt t/s (usage)
    images_per_sec REAL,             -- HTTP image lane: images/s
    detail TEXT,                     -- HTTP lane: probe params JSON
    quant TEXT,                      -- v13 evidence axis: model quantization
    hw_fingerprint TEXT              -- v13 evidence axis: canonical hw string
);
CREATE TABLE IF NOT EXISTS spec_receipts (
    model       TEXT NOT NULL,       -- models.name the race measured
    engine_tag  TEXT NOT NULL,       -- engine lane that hosted the race
    mode        TEXT NOT NULL,       -- dense | ngram | dflash | draft
    tok_per_s   REAL NOT NULL,       -- single-stream wall tok/s, greedy
    dense_tps   REAL NOT NULL,       -- the race's dense baseline
    ratio       REAL NOT NULL,       -- tok_per_s / dense_tps
    measured_at INTEGER NOT NULL,    -- unix secs
    hw_fingerprint TEXT,             -- v19 provenance: canonical hw string
    spec_params   TEXT,              -- v19 provenance: exact knobs raced (JSON)
    tuned         INTEGER NOT NULL DEFAULT 0, -- knobs deliberately configured vs engine defaults
    reps          INTEGER NOT NULL DEFAULT 1, -- race repetitions behind the number
    PRIMARY KEY (model, engine_tag, mode)
);
CREATE TABLE IF NOT EXISTS shape_receipts (
    model          TEXT NOT NULL,       -- models.name the slot race measured
    engine_tag     TEXT NOT NULL,       -- engine lane that hosted the race
    hw_fingerprint TEXT NOT NULL,       -- canonical hw string: a shape is a property of this hardware
    clients        INTEGER NOT NULL,    -- concurrent streams the race ran
    slots          INTEGER NOT NULL,    -- slot count that won the race
    agg_tok_per_s  REAL NOT NULL,       -- aggregate wall tok/s of the winning shape
    per_stream_tok_per_s REAL NOT NULL, -- agg / clients
    ctx            INTEGER NOT NULL,    -- total ctx the race ran at
    measured_at    INTEGER NOT NULL,    -- unix secs
    PRIMARY KEY (model, engine_tag, hw_fingerprint, clients)
);
CREATE TABLE IF NOT EXISTS pools_ops (
    key           TEXT PRIMARY KEY,  -- '{pool}:{member effective}'
    drained       INTEGER NOT NULL DEFAULT 0,
    drained_until INTEGER,           -- unix secs deadline, NULL = no TTL
    pinned        INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS pools_affinity (
    key           TEXT PRIMARY KEY,  -- '{pool}:{opener hash}'
    effective     TEXT NOT NULL,     -- member that served the opener
    at_unix       INTEGER NOT NULL   -- unix secs of the last serve
);
CREATE TABLE IF NOT EXISTS pools_window_events (
    pool          TEXT NOT NULL,     -- pool the event routed through
    kind          TEXT NOT NULL,     -- 'req' or 'hit'
    member        TEXT,              -- steered-to member (hit rows only)
    at_unix       INTEGER NOT NULL   -- unix secs of the routing decision
);
CREATE TABLE IF NOT EXISTS usage_daily (
    day           INTEGER NOT NULL,  -- yyyymmdd local day
    model         TEXT NOT NULL,
    in_tokens     INTEGER NOT NULL DEFAULT 0,
    out_tokens    INTEGER NOT NULL DEFAULT 0,
    cached_tokens INTEGER NOT NULL DEFAULT 0,
    requests      INTEGER NOT NULL DEFAULT 0,
    gen_secs      REAL NOT NULL DEFAULT 0,    -- streaming window seconds
    ttft_count    INTEGER NOT NULL DEFAULT 0, -- TTFT samples
    ttft_ms_total REAL NOT NULL DEFAULT 0,    -- sum, for mean
    PRIMARY KEY (day, model)
);
CREATE TABLE IF NOT EXISTS usage_workload (
    day           INTEGER NOT NULL,  -- yyyymmdd local day
    model         TEXT NOT NULL,
    kind          TEXT NOT NULL,     -- WorkloadKind label at admission
    requests      INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (day, model, kind)
);
CREATE TABLE IF NOT EXISTS optimization_experiments (
    id             INTEGER PRIMARY KEY,
    created_at     INTEGER NOT NULL,   -- unix secs
    model          TEXT NOT NULL,      -- models.name under optimization
    engine_tag     TEXT NOT NULL,      -- engine lane measured on
    hw_fingerprint TEXT,               -- canonical hw string (null = unknown, never guessed)
    quant          TEXT,               -- model quantization artifact identity
    config_json    TEXT NOT NULL,      -- the candidate's effective launch config
    profile_hash   TEXT NOT NULL,      -- compiled-profile identity for rollback joins
    objective      TEXT NOT NULL       -- Interactive | Throughput | Memory
);
CREATE TABLE IF NOT EXISTS optimization_measurements (
    id            INTEGER PRIMARY KEY,
    experiment_id INTEGER NOT NULL REFERENCES optimization_experiments(id),
    ts            INTEGER NOT NULL,    -- unix secs
    kind          TEXT NOT NULL,       -- llama-bench-grid | gateway-drive | ppl-quality | ...
    metrics_json  TEXT NOT NULL        -- raw measurements, append-only
);
CREATE TABLE IF NOT EXISTS optimization_events (
    id            INTEGER PRIMARY KEY,
    experiment_id INTEGER NOT NULL REFERENCES optimization_experiments(id),
    ts            INTEGER NOT NULL,    -- unix secs
    kind          TEXT NOT NULL,       -- measured | adopted | rolled-back | rejected | ...
    reason        TEXT NOT NULL        -- human-readable decision justification
);
CREATE TABLE IF NOT EXISTS active_profiles (
    model          TEXT NOT NULL,
    engine_tag     TEXT NOT NULL,
    experiment_id  INTEGER NOT NULL REFERENCES optimization_experiments(id),
    updated_at     INTEGER NOT NULL,   -- unix secs
    PRIMARY KEY (model, engine_tag)
);
CREATE TABLE IF NOT EXISTS jobs (
    id            TEXT PRIMARY KEY,
    kind          TEXT NOT NULL,      -- audio | image | video | batch
    model         TEXT,               -- serving model, when one is named
    state         TEXT NOT NULL,      -- queued | running | completed | failed | cancelled | abandoned
    request_json  TEXT NOT NULL DEFAULT '{}', -- kind-specific submit descriptor
    result_json   TEXT,               -- terminal payload (small, inline)
    error         TEXT,
    artifact_path TEXT,               -- larger result/input file, relative to data_dir
    owner         TEXT,               -- BLZ-1: creating key name; NULL = open gateway or pre-scoping legacy
    created_at    INTEGER NOT NULL,
    updated_at    INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_jobs_state ON jobs(state);
CREATE INDEX IF NOT EXISTS idx_jobs_updated ON jobs(updated_at);
CREATE TABLE IF NOT EXISTS job_events (
    seq       INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id    TEXT NOT NULL,
    ts        INTEGER NOT NULL,
    kind      TEXT NOT NULL,          -- created | started | completed | failed | cancelled | abandoned
    data_json TEXT                    -- optional event detail
);
CREATE INDEX IF NOT EXISTS idx_job_events_job ON job_events(job_id, seq);
CREATE TABLE IF NOT EXISTS responses (
    id            TEXT PRIMARY KEY,   -- resp_... client-chainable id
    model         TEXT NOT NULL,
    input_json    TEXT NOT NULL,
    output_json   TEXT NOT NULL,
    input_tokens  INTEGER,
    output_tokens INTEGER,
    ts            INTEGER NOT NULL,
    conversation  TEXT NOT NULL DEFAULT '',  -- v10: grouping key for /v1/conversations
    owner         TEXT,                            -- BLZ-1: creating key name; NULL = open gateway or pre-scoping legacy
    body_json     TEXT                            -- v10: exact completed body (background mode fidelity)
);
CREATE TABLE IF NOT EXISTS model_caps (
    model      TEXT NOT NULL,
    engine_tag TEXT NOT NULL,
    tested_at  INTEGER NOT NULL,
    caps_json  TEXT NOT NULL,
    quant          TEXT,
    hw_fingerprint TEXT,
    PRIMARY KEY (model, engine_tag)
);
CREATE TABLE IF NOT EXISTS bench_results (
    model        TEXT NOT NULL,
    engine_tag   TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    updated_at   INTEGER NOT NULL,
    quant          TEXT,
    hw_fingerprint TEXT,
    workload       TEXT,
    profile_hash   TEXT,
    PRIMARY KEY (model, engine_tag)
);
CREATE TABLE IF NOT EXISTS completion_cards (
    id        TEXT PRIMARY KEY,
    model     TEXT NOT NULL,
    created   INTEGER NOT NULL,
    metadata  TEXT NOT NULL,
    updated_at INTEGER NOT NULL
);
";

/// One `bench_history` row reduced to what lane calibration needs: the
/// llama-bench decode median (`tg128`) for a measured model.
#[derive(Debug, Clone)]
pub struct BenchHistoryLaneRow {
    pub model: String,
    pub tg_tokens_per_sec: f64,
}

/// Why a lane cannot start, recorded by the lane health sweep: the
/// dynamic loader cannot resolve these shared libraries on this host.
/// Stored inside the lane's manifest JSON (`"broken"`), so no schema
/// change is involved and every older manifest reads as startable.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct BrokenLane {
    /// Sonames the loader reported as `not found`, sorted.
    pub missing_libs: Vec<String>,
    /// Unix epoch seconds of the sweep that first recorded it.
    pub since_epoch: i64,
}

/// The one manifest field the routing filters need; decoding nothing
/// else keeps the check cheap on paths that read every lane row.
#[derive(serde::Deserialize)]
struct BrokenProbe {
    #[serde(default)]
    broken: Option<BrokenLane>,
}

/// Row shapes shared across crates.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EngineRow {
    pub tag: String,
    pub asset: String,
    pub sha256: String,
    pub installed_at: i64,
    /// Holds the active flag of its slot. The serving kinds share one
    /// slot (one text lane serves chat), every other kind owns its slot
    /// - so a llama.cpp row and an sd.cpp row can both be active.
    pub active: bool,
    pub manifest: String,
    /// Which upstream project this engine wraps. Rows written before
    /// the column existed deserialize as `llamacpp` (serde default).
    #[serde(default)]
    pub kind: crate::engine_kind::EngineKind,
}

/// One HTTP-lane bench measurement (non-llamacpp engines: prompt/tg via
/// streaming + usage stats, images via time-to-image). Fields the lane
/// did not measure stay `None` - the image lane has no TTFT, the text
/// lane has no images/s.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct HttpBenchRecord {
    /// Serving kind that produced the row (schema default `llamacpp`
    /// keeps legacy rows readable without a join).
    pub kind: String,
    pub engine_tag: String,
    pub model: String,
    pub ttft_ms: Option<f64>,
    pub gen_tps: Option<f64>,
    pub prompt_tps: Option<f64>,
    pub images_per_sec: Option<f64>,
    /// Probe parameters (reps, `max_tokens`, size/steps) so a stored row
    /// is reproducible without reading the code that wrote it.
    pub detail_json: Option<String>,
}

impl EngineRow {
    /// Routing class of this lane, from the provenance stamped in its
    /// manifest: forks (`"source": "fork"`) are capability shims and
    /// lose same-kind ties to mainstream builds. Undecodable or legacy
    /// manifests count as mainstream - the pre-fork default.
    #[must_use]
    pub fn lane_class(&self) -> crate::engine_kind::LaneClass {
        let fork = serde_json::from_str::<serde_json::Value>(&self.manifest)
            .is_ok_and(|m| m.get("source").is_some_and(|s| s.as_str() == Some("fork")));
        if fork {
            crate::engine_kind::LaneClass::Fork
        } else {
            crate::engine_kind::LaneClass::Mainstream
        }
    }

    /// Recorded start failure: the lane health sweep found the loader
    /// cannot resolve this lane's shared libraries. `None` = startable
    /// or never checked.
    #[must_use]
    pub fn broken(&self) -> Option<BrokenLane> {
        serde_json::from_str::<BrokenProbe>(&self.manifest)
            .ok()
            .and_then(|probe| probe.broken)
    }

    /// Whether a recorded start failure stands on this lane.
    #[must_use]
    pub fn is_broken(&self) -> bool {
        self.broken().is_some()
    }
}

/// The rows a router may pick: lanes that cannot start are left out.
/// Applied where the `(tag, kind, lane class)` lists are built, so every
/// lane decision - spawn, predictions, `blazar plan` - skips them alike.
pub fn startable_rows(rows: &[EngineRow]) -> impl Iterator<Item = &EngineRow> {
    rows.iter().filter(|row| !row.is_broken())
}

/// UTC calendar date (`YYYY-MM-DD`) for an epoch-seconds stamp.
/// Scorecards and capability certificates cite verification dates;
/// sharing one implementation keeps the CLI and gateway citing the
/// same calendar without a date dependency. Civil-calendar inverse of
/// the epoch day count (Hinnant's `civil_from_days`); pinned against
/// known dates including a leap day and a non-leap century year.
#[must_use]
pub fn epoch_to_utc_date(secs: i64) -> String {
    let days = secs.div_euclid(86_400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}")
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ModelRow {
    pub name: String,
    pub repo: String,
    pub quant: String,
    pub path: String,
    pub bytes: i64,
    #[serde(default)]
    pub sha256: Option<String>,
    #[serde(default)]
    pub mmproj_path: Option<String>,
    /// Diffusion component set (sdcpp lane): the `DiT` `path` above is
    /// unservable alone - the VAE and text encoder(s) complete the model.
    /// Flag-keyed because families differ in dialect: Qwen-Image pairs
    /// `--vae`/`--llm`, FLUX pairs `--vae`/`--t5xxl`/`--clip_l`. Empty on
    /// every text model (that emptiness IS the text/diffusion routing
    /// domain marker).
    #[serde(default)]
    pub components: Vec<ComponentFile>,
    #[serde(default = "default_shards")]
    pub shards: i64,
    #[serde(default)]
    pub arch: Option<String>,
    #[serde(default)]
    pub params: Option<f64>,
    #[serde(default)]
    pub ctx_train: Option<i64>,
    pub pulled_at: i64,
    /// Last time this model went resident (spawn admission). Stays fresh
    /// while loaded by definition; ages out only when nothing re-spawns it.
    /// Backfilled from `pulled_at` at v9 migration.
    #[serde(default)]
    pub last_used_at: i64,
    /// Licence text captured from the pull source (ollama-registry licence
    /// layer or HF cardData.license); None = no licence on record -
    /// imported and adopted models carry no upstream licence to store.
    #[serde(default)]
    pub license: Option<String>,
}

/// One diffusion component: the sd-server flag it rides and the local
/// file that satisfies it (`--vae` -> VAE, `--t5xxl` -> T5 encoder, ...).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ComponentFile {
    pub flag: String,
    pub path: String,
}

impl ComponentFile {
    #[must_use]
    pub fn new(flag: &str, path: &str) -> Self {
        Self {
            flag: flag.to_string(),
            path: path.to_string(),
        }
    }
}

/// Quantization-method tokens that mark a safetensors checkpoint as
/// engine-picky: AWQ/GPTQ/FP8 dirs serve on sglang's vLLM-style loader
/// but dequant broken on mistral.rs prebuilt builds (live-proven
/// v0.9.3: dtype-mismatch empty 200s, garbage tokens under f16).
const QUANTIZED_SAFETENSORS_TOKENS: [&str; 3] = ["awq", "gptq", "fp8"];

/// GGUF quantization tokens ollama appends to model tags
/// (`qwen3.5:9b-q4_K_M`). Recognized for name folding ONLY - an unknown
/// tail never strips, and ollama size/recency tags (`latest`, `7b`)
/// are deliberately absent: folding those would silently rewrite user
/// intent onto whatever stem happens to exist.
const GGUF_QUANT_TOKENS: &[&str] = &[
    "f32", "f16", "bf16", "q2_k", "q3_k", "q3_k_s", "q3_k_m", "q3_k_l", "q4_0", "q4_1", "q4_k_s",
    "q4_k_m", "q5_0", "q5_1", "q5_k_s", "q5_k_m", "q6_k", "q8_0", "q8_1", "tq1_0", "tq2_0",
    "mxfp4", "iq4_xs", "iq4_nl", "iq3_m", "iq3_s", "iq3_xs", "iq2_m", "iq2_s", "iq2_xs", "iq2_xxs",
    "iq1_s", "iq1_m",
];

/// Drop a trailing GGUF quant tag from a colon-swapped migrant name:
/// `qwen3.5-9b-q4_K_M` -> `qwen3.5-9b`. `None` when the tail is not a
/// known quant token (case-insensitive) - callers must not fold then.
fn strip_quant_tag(swapped: &str) -> Option<String> {
    let (stem, tail) = swapped.rsplit_once(['-', ':'])?;
    let tail = tail.to_ascii_lowercase();
    GGUF_QUANT_TOKENS
        .contains(&tail.as_str())
        .then(|| stem.to_string())
}

/// The quantized-safetensors routing signal, shared by every caller
/// (store rows, CLI name+path pairs): true when the checkpoint is NOT
/// a GGUF file and any name/repo/path token names a quantization
/// method. Word-boundary matched so names like "hawk" stay clean.
#[must_use]
pub fn quantized_safetensors_signal(name: &str, repo: &str, path: &str) -> bool {
    if path.to_ascii_lowercase().ends_with(".gguf") {
        return false;
    }
    [name, repo, path].iter().any(|s| {
        s.to_ascii_lowercase()
            .split(|c: char| !c.is_ascii_alphanumeric())
            .any(|tok| QUANTIZED_SAFETENSORS_TOKENS.contains(&tok))
    })
}

/// MLX-format signal: the pull convention carries the marker in the
/// repo (`mlx-community/...`) or name/path token, with the on-disk
/// layout probe as fallback - community dirs renamed away from the
/// `mlx` token still route correctly. Callers gate on the row being a
/// directory (the safetensors class) exactly as they do for
/// `safetensors` - a GGUF file from an mlx repo is a GGUF row.
#[must_use]
pub fn mlx_signal(name: &str, repo: &str, path: &str) -> bool {
    let token = [name, repo, path].iter().any(|s| {
        s.to_ascii_lowercase()
            .split(|c: char| !c.is_ascii_alphanumeric())
            .any(|tok| tok == "mlx")
    });
    token || mlx_layout_config(path)
}

/// On-disk MLX-layout fallback for [`mlx_signal`]: MLX quantized dirs
/// carry a `quantization` (often mirrored as `quantization_config`)
/// block with NUMERIC `bits` + `group_size` and NO `quant_method`
/// string - the layout every local MLX pull stamps (mlx-lm
/// `save_shards`). Quantized-safetensors dirs (AWQ/GPTQ/torchao)
/// always carry `quant_method`, which cleanly excludes them; plain
/// bf16 dirs carry no quantization block at all. Files, missing or
/// undecodable `config.json`, and non-MLX layouts return false - the
/// token signal stays primary, this only closes the renamed-dir gap.
fn mlx_layout_config(path: &str) -> bool {
    let cfg = std::path::Path::new(path).join("config.json");
    let Ok(raw) = std::fs::read_to_string(&cfg) else {
        return false;
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return false;
    };
    // A quant_method stamp in EITHER key marks an AWQ/GPTQ/torchao
    // dir - MLX layouts never carry it anywhere.
    let stamped = ["quantization", "quantization_config"].iter().any(|k| {
        v.get(k)
            .is_some_and(|b| b.get("quant_method").is_some_and(|m| !m.is_null()))
    });
    if stamped {
        return false;
    }
    ["quantization", "quantization_config"].iter().any(|key| {
        v.get(key).is_some_and(|block| {
            block.get("bits").is_some_and(serde_json::Value::is_number)
                && block
                    .get("group_size")
                    .is_some_and(serde_json::Value::is_number)
        })
    })
}

impl ModelRow {
    /// True for quantized safetensors checkpoints (AWQ/GPTQ/FP8). The
    /// `quant` column is UNRELIABLE for this (an AWQ dir pulls with
    /// quant `4BIT`, an FP8-dynamic dir with `BF16`) - the honest
    /// signal is the quantization-method token in the name/repo/path,
    /// which the pull convention always carries
    /// (`model-instruct-awq.d`). GGUF rows are never "quantized
    /// safetensors" - GGUF quants are a different, well-served lane.
    #[must_use]
    pub fn is_quantized_safetensors(&self) -> bool {
        quantized_safetensors_signal(&self.name, &self.repo, &self.path)
    }

    /// True for MLX-format community dirs. The token marker (repo
    /// `mlx-community/...`, or an `mlx` name/path token) plus the
    /// caller's dir gate is the discriminator - MLX dirs are
    /// quantized-safetensors-shaped, so routing consults this BEFORE
    /// [`Self::is_quantized_safetensors`]. Dirs whose tokens lost the
    /// `mlx` marker fall back to the on-disk layout probe (see
    /// [`mlx_signal`]).
    #[must_use]
    pub fn is_mlx(&self) -> bool {
        mlx_signal(&self.name, &self.repo, &self.path)
    }

    /// True for `.litertlm` bundles (LiteRT-LM and kin): single-file,
    /// self-contained, decodable only by the `OpenAiHost` lane. The
    /// extension IS the format - no token heuristics, unlike the
    /// safetensors/MLX signals above.
    #[must_use]
    pub fn is_litert_bundle(&self) -> bool {
        self.path.to_ascii_lowercase().ends_with(".litertlm")
    }

    /// Local path for a component flag, if the set carries it.
    #[must_use]
    pub fn component(&self, flag: &str) -> Option<&str> {
        self.components
            .iter()
            .find(|c| c.flag == flag)
            .map(|c| c.path.as_str())
    }

    /// Diffusion-domain routing marker: a row carrying any component
    /// set serves on the sdcpp lane - component families carry
    /// `--vae`/text-encoder files, standalone checkpoints (SD 1.5,
    /// SDXL) carry a self-referencing `--model` entry. Every text row
    /// has no set at all.
    #[must_use]
    pub fn has_component_set(&self) -> bool {
        !self.components.is_empty()
    }

    /// Image edits (`/v1/images/edits`) need the vision-encoder
    /// companion; families without one teach instead of re-pull-looping.
    #[must_use]
    pub fn serves_image_edits(&self) -> bool {
        self.component("--llm_vision").is_some()
    }
}

fn default_shards() -> i64 {
    1
}

#[derive(Debug, Clone)]
/// One row of the `bench_results` table - the durable plain-bench
/// history `blazar bench` upserts (model + lane keyed).
pub struct BenchResultRow {
    pub model: String,
    pub engine_tag: String,
    pub payload_json: String,
    pub updated_at: i64,
    /// v13 evidence axes - `None` on every row written before the
    /// columns existed (honest unknowns, never backfilled guesses).
    pub quant: Option<String>,
    pub hw_fingerprint: Option<String>,
    pub workload: Option<String>,
    pub profile_hash: Option<String>,
}

/// v13 knowledge-graph evidence axes stamped on measurement rows so each
/// row is self-contained (model x engine x quant x hardware) without a
/// join against `models`. Fill-at-write is best-effort: a caller that
/// cannot see an axis passes `None` and the row honestly records the
/// gap. `workload` is reserved for the upcoming workload classifier.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EvidenceAxes {
    pub quant: Option<String>,
    pub hw_fingerprint: Option<String>,
    pub workload: Option<String>,
    pub profile_hash: Option<String>,
}

impl EvidenceAxes {
    /// Canonical hardware fingerprint, `gpu=<name>|vram_mib=<n>|cpu=<arch>`.
    /// Flat by design - one GROUP BY key in SQL, diffable in a terminal,
    /// and extendable later without breaking existing rows. Callers own
    /// assembly (they hold the engine manifest / probe context); the
    /// store only owns the format.
    #[must_use]
    pub fn hw_fingerprint(gpu: Option<&str>, vram_mib: Option<u64>, arch: &str) -> Option<String> {
        let gpu = gpu?.trim();
        if gpu.is_empty() {
            return None;
        }
        // Unknown VRAM omits the segment rather than fabricating
        // vram_mib=0 - the string stays honest and groupable.
        match vram_mib {
            Some(vram) => format!("gpu={gpu}|vram_mib={vram}|cpu={arch}"),
            None => format!("gpu={gpu}|cpu={arch}"),
        }
        .into()
    }

    /// Fingerprint from an engine row's `manifest` JSON column
    /// (devices[0] name + `total_mib`). None for unparseable or
    /// device-less manifests - the row then honestly records no
    /// hardware axis instead of guessing.
    #[must_use]
    pub fn hw_fingerprint_from_manifest(manifest_json: &str) -> Option<String> {
        let m = serde_json::from_str::<serde_json::Value>(manifest_json).ok()?;
        let d = m["devices"].as_array()?.first()?;
        Self::hw_fingerprint(
            d["name"].as_str(),
            d["total_mib"].as_u64(),
            std::env::consts::ARCH,
        )
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ProfileRow {
    pub model_name: String,
    pub engine_tag: String,
    pub args_hash: String,
    pub args_json: String,
    #[serde(default)]
    pub benchmark_json: Option<String>,
    pub updated_at: i64,
}

/// One spec-race verdict from `blazar tune <model> --spec-race`: the
/// measured single-stream tok/s of a speculation mode against the same
/// race's dense baseline. Receipts are the evidence base the supervisor
/// consults when resolving `spec = "auto"` - a measured mode beats the
/// heuristic chain only because a user ran the race on this hardware.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SpecReceiptRow {
    pub model: String,
    pub engine_tag: String,
    /// dense | ngram | dflash | draft
    pub mode: String,
    pub tok_per_s: f64,
    pub dense_tps: f64,
    pub ratio: f64,
    pub measured_at: i64,
    /// Canonical hardware string of the machine that raced (None on
    /// pre-v19 rows - honest unknown).
    #[serde(default)]
    pub hw_fingerprint: Option<String>,
    /// Exact speculation knobs raced, as JSON (None = engine defaults).
    #[serde(default)]
    pub spec_params: Option<String>,
    /// True only when the racing knobs were deliberately configured
    /// (tuned ngram sizes, a chosen draft pair) - an engine-default
    /// arm racing alongside tuned ones is not adoption-grade evidence.
    #[serde(default)]
    pub tuned: bool,
    /// Repetitions behind the measured number.
    #[serde(default = "default_spec_reps")]
    pub reps: i64,
}

/// The slot shape a `blazar tune --slots` race measured: for this many
/// concurrent streams, on this engine and hardware, this many slots
/// carried the most aggregate tok/s. Adaptive slots consults it when
/// they grow - one reshape to the measured shape instead of a climb.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ShapeReceiptRow {
    pub model: String,
    pub engine_tag: String,
    /// Canonical hardware string of the machine that raced.
    pub hw_fingerprint: String,
    pub clients: i64,
    pub slots: i64,
    pub agg_tok_per_s: f64,
    pub per_stream_tok_per_s: f64,
    pub ctx: i64,
    pub measured_at: i64,
}

fn default_spec_reps() -> i64 {
    1
}

/// Provenance a spec race must declare when persisting a receipt, so
/// `spec = "auto"` never mistakes an engine-default fluke for a tuned
/// verdict. Passed to [`Store::put_spec_receipt`].
#[derive(Debug, Clone, Default)]
pub struct SpecProvenance<'a> {
    /// Canonical hardware fingerprint of the racing machine.
    pub hw_fingerprint: Option<&'a str>,
    /// Exact knobs raced (already JSON-serialized by the caller).
    pub spec_params: Option<&'a str>,
    /// Whether the knobs were deliberately configured.
    pub tuned: bool,
    /// Race repetitions.
    pub reps: i64,
}

/// One in-memory usage delta the gateway accumulates per (day, model)
/// bucket and hands to [`Store::add_usage_delta`] on flush.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct UsageDelta {
    pub in_tokens: i64,
    pub out_tokens: i64,
    pub cached_tokens: i64,
    pub requests: i64,
    pub gen_secs: f64,
    pub ttft_count: i64,
    pub ttft_ms_total: f64,
}

/// One per-model daily usage rollup row (gateway usage meter target).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct UsageDayRow {
    pub day: i64,
    pub model: String,
    pub in_tokens: i64,
    pub out_tokens: i64,
    pub cached_tokens: i64,
    pub requests: i64,
    pub gen_secs: f64,
    pub ttft_count: i64,
    pub ttft_ms_total: f64,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
/// One row of the `usage_workload` mix table - requests a model served
/// of one workload kind on one day. The routing derivation folds these
/// into a [`crate::routing_policy::WorkloadMix`].
pub struct UsageWorkloadRow {
    pub day: i64,
    pub model: String,
    /// `WorkloadKind::as_str` label recorded at admission.
    pub kind: String,
    pub requests: i64,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LoraRow {
    pub id: i64,
    pub model_name: String,
    pub path: String,
    pub scale: f64,
    /// Adapter-file digest captured at `lora add` time. `None` marks a
    /// legacy row (pre-v23) or one whose file could not be hashed -
    /// the strict restore gate refuses to certify those, so an unknown
    /// never silently passes for the bytes on disk.
    #[serde(default)]
    pub sha256: Option<String>,
}

/// One durable background job (audio/image/video async work). `state` is
/// the persistence-level truth; the gateway keeps live handles alongside.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct JobRow {
    pub id: String,
    pub kind: String,
    pub model: Option<String>,
    pub state: String,
    pub request_json: String,
    pub result_json: Option<String>,
    pub error: Option<String>,
    pub artifact_path: Option<String>,
    /// BLZ-1: creating key's name. `None` = open gateway or a legacy
    /// row from before scoping existed (visible to all callers).
    #[serde(default)]
    pub owner: Option<String>,
    pub created_at: i64,
    pub updated_at: i64,
}

/// One append-only job history event (the "story" behind a job).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct JobEventRow {
    pub seq: i64,
    pub job_id: String,
    pub ts: i64,
    pub kind: String,
    pub data_json: Option<String>,
}

/// Slim chat-completion card: the id->metadata mapping that lets
/// `POST /v1/chat/completions/{id}` update metadata after the fact.
/// Stored only for completions whose create request carried
/// `metadata` (non-stream; streams cannot be persisted after the
/// fact - bytes are already on the wire).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CompletionCardRow {
    pub id: String,
    pub model: String,
    pub created: i64,
    pub metadata_json: String,
    pub updated_at: i64,
}

/// Persisted Responses-API entry: enough to reconstruct a
/// `previous_response_id` chain after a restart.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct StoredResponseRow {
    pub id: String,
    pub model: String,
    pub input_json: String,
    pub output_json: String,
    pub input_tokens: Option<i64>,
    pub output_tokens: Option<i64>,
    pub ts: i64,
    /// v10: grouping key set when the request carried `conversation`
    /// (or inherited it through a `previous_response_id` chain).
    pub conversation: String,
    /// BLZ-1: creating key's name. `None` = open gateway or a legacy
    /// row from before scoping existed (visible to all callers).
    #[serde(default)]
    pub owner: Option<String>,
    /// v10: the exact completed body JSON when the gateway kept it
    /// (background mode always; foreground when cheap). `None` on
    /// pre-v10 rows - GET reconstructs the shape instead.
    pub body_json: Option<String>,
}

#[must_use]
/// Reads a store row for callers that only decorate output with it. An
/// honest absence stays `None`; a failed read is logged and also reads as
/// absent, so a broken store is never mistaken for missing data.
pub fn row_or_warn<T, E: std::fmt::Display>(op: &'static str, outcome: Result<T, E>) -> Option<T> {
    match outcome {
        Ok(row) => Some(row),
        Err(error) => {
            tracing::warn!("store read failed ({op}) - treated as absent: {error}");
            None
        }
    }
}

#[cfg(test)]
mod row_or_warn_tests {
    #![allow(non_snake_case)]
    use super::row_or_warn;

    #[test]
    fn unit__row_or_warn__keeps_value_and_reads_failed_query_as_absent() {
        assert_eq!(
            row_or_warn::<Option<i32>, std::fmt::Error>("ok", Ok(Some(7))).flatten(),
            Some(7),
            "a present row passes through"
        );
        assert_eq!(
            row_or_warn::<Option<i32>, std::fmt::Error>("absent", Ok(None)),
            Some(None),
            "an honest absence stays an honest absence"
        );
        assert_eq!(
            row_or_warn::<i32, _>("failed", Err("table missing")),
            None,
            "a failed read reads as absent (after warning)"
        );
    }
}

#[must_use]
pub fn unix_now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(0))
}

/// UTC day key (`yyyymmdd`) for a unix timestamp. Usage days are UTC
/// buckets - the same convention the OpenAI/Anthropic usage APIs use
/// for server-side accounting; local-date bucketing would need a date
/// dependency for a cosmetic difference. Tests MUST derive their day
/// keys from this (a hardcoded date slides out of the 30-day window
/// the day after it passes).
#[must_use]
pub fn utc_day_key(unix_secs: i64) -> i64 {
    let days = unix_secs.div_euclid(86_400);
    // Civil-from-days (Howard Hinnant's algorithm): no date crate.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (yoe * 365 + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    // January and February belong to the next civil year (March-based
    // era math); without this, Jan/Feb day keys land one year behind.
    let y = if m <= 2 { y + 1 } else { y };
    y * 10_000 + m * 100 + d
}

impl Store {
    /// Open (creating directories and file as needed) and migrate.
    pub fn open(dirs: &BlazarDirs) -> CoreResult<Self> {
        std::fs::create_dir_all(&dirs.data_dir)?;
        let conn = Connection::open(dirs.db_file())?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        conn.pragma_update(None, "foreign_keys", "ON")?;
        conn.pragma_update(None, "busy_timeout", 5000)?;
        // Every request path reads several rows before dispatch; without a statement
        // cache SQLite re-parses and re-plans the same SQL on each of those reads.
        conn.set_prepared_statement_cache_capacity(64);
        let store = Self { conn };
        store.migrate()?;
        Ok(store)
    }

    /// Consistent snapshot of the live database via `SQLite` `VACUUM INTO`.
    /// A raw file copy of a live WAL database can be torn mid-transaction
    /// (F130); `VACUUM INTO` is transactionally consistent by construction.
    /// Fails if the destination file already exists (`SQLite` contract).
    pub fn snapshot_db_to(&self, dst: &std::path::Path) -> CoreResult<()> {
        let dst = dst.to_string_lossy().into_owned();
        self.conn.execute("VACUUM INTO ?1", [dst])?;
        Ok(())
    }

    /// Column names of `table` - the source of truth for additive
    /// migrations deciding whether an ALTER is still owed.
    fn table_columns(&self, table: &str) -> CoreResult<Vec<String>> {
        let mut stmt = self
            .conn
            .prepare_cached(&format!("PRAGMA table_info({table})"))?;
        let mut cols = stmt.query([])?;
        let mut names = Vec::new();
        while let Some(r) = cols.next()? {
            names.push(r.get(1)?);
        }
        Ok(names)
    }

    #[allow(clippy::too_many_lines)] // one flat additive-migration ladder, not logic
    fn migrate(&self) -> CoreResult<()> {
        let version: i32 = self
            .conn
            .query_row("PRAGMA user_version", [], |r| r.get(0))?;
        if version < SCHEMA_VERSION {
            self.conn.execute_batch(SCHEMA_SQL)?;
            // v10->v11: `bench_results` (plain-bench persistence) is
            // CREATE-TABLE-IF-NOT-EXISTS in SCHEMA_SQL - nothing more
            // to do here; the version bump replays the batch on
            // existing stores.
            // v4 added engines.kind. CREATE TABLE IF NOT EXISTS covers
            // fresh databases; existing ones need the explicit ALTER.
            if !self.table_columns("engines")?.contains(&"kind".to_string()) {
                self.conn.execute(
                    "ALTER TABLE engines ADD COLUMN kind TEXT NOT NULL DEFAULT 'llamacpp'",
                    [],
                )?;
            }
            // v5->v6: the three fixed diffusion columns became one
            // flag-keyed `components` JSON column (families differ in
            // dialect: Qwen pairs --vae/--llm, FLUX pairs --t5xxl/
            // --clip_l). Fresh databases get it from SCHEMA_SQL; v5
            // databases fold their legacy columns into it and drop them.
            let model_cols = self.table_columns("models")?;
            if !model_cols.contains(&"components".to_string()) {
                self.conn.execute(
                    "ALTER TABLE models ADD COLUMN components TEXT NOT NULL DEFAULT '[]'",
                    [],
                )?;
            }
            if model_cols.iter().any(|c| c.starts_with("vae_path")) {
                // Collected up front: rewriting rows while the SELECT
                // cursor is still open on the same table is undefined.
                type LegacyComponentCols = (String, Option<String>, Option<String>, Option<String>);
                let legacy: Vec<LegacyComponentCols> = self
                    .conn
                    .prepare_cached("SELECT name, vae_path, llm_path, llm_vision_path FROM models")?
                    .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?
                    .collect::<Result<Vec<_>, _>>()?;
                for (name, vae, llm, vision) in legacy {
                    let folded: Vec<ComponentFile> =
                        [("--vae", vae), ("--llm", llm), ("--llm_vision", vision)]
                            .into_iter()
                            .filter_map(|(flag, path)| path.map(|p| ComponentFile::new(flag, &p)))
                            .collect();
                    let folded_json = serde_json::to_string(&folded)
                        .map_err(|e| CoreError::Catalog(e.to_string()))?;
                    self.conn.execute(
                        "UPDATE models SET components = ?1 WHERE name = ?2",
                        params![folded_json, name],
                    )?;
                }
                for col in ["vae_path", "llm_path", "llm_vision_path"] {
                    self.conn
                        .execute(&format!("ALTER TABLE models DROP COLUMN {col}"), [])?;
                }
            }
            // v9->v10: responses grew `conversation` (listing handle for
            // /v1/conversations) and `body_json` (the exact completed body,
            // so background-mode polls return what the foreground call would
            // have received). Both nullable-or-default - no backfill owed:
            // pre-v10 rows keep the reconstructed-shape GET contract.
            let resp_cols = self.table_columns("responses")?;
            if !resp_cols.contains(&"conversation".to_string()) {
                self.conn.execute(
                    "ALTER TABLE responses ADD COLUMN conversation TEXT NOT NULL DEFAULT ''",
                    [],
                )?;
            }
            if !resp_cols.contains(&"body_json".to_string()) {
                self.conn
                    .execute("ALTER TABLE responses ADD COLUMN body_json TEXT", [])?;
            }
            // Index lives here, not in SCHEMA_SQL: on an upgrade database
            // SCHEMA_SQL runs before these ALTERs and the index references
            // the not-yet-added column (caught by the v9->v10 upgrade pin).
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_responses_conversation ON responses(conversation, ts)",
                [],
            )?;
            // BLZ-1: jobs and responses grew `owner` (the creating key's
            // name, for object-level authorization). Nullable on purpose:
            // NULL = created on an open gateway or before scoping existed,
            // and those rows stay visible to every caller (documented
            // legacy trust boundary; fresh keyed rows always carry an
            // owner). No backfill is owed or possible - ownership was
            // never recorded.
            if !resp_cols.contains(&"owner".to_string()) {
                self.conn
                    .execute("ALTER TABLE responses ADD COLUMN owner TEXT", [])?;
            }
            let job_cols = self.table_columns("jobs")?;
            if !job_cols.contains(&"owner".to_string()) {
                self.conn
                    .execute("ALTER TABLE jobs ADD COLUMN owner TEXT", [])?;
            }
            // v8->v9: models gained `last_used_at` (disk intelligence:
            // `blazar prune --unused` ages models out by spawn activity).
            // Fresh databases get it from SCHEMA_SQL; v8 databases take the
            // ALTER plus a backfill from `pulled_at` so an existing model
            // is never instantly "unused" the day this ships.
            if !model_cols.contains(&"last_used_at".to_string()) {
                self.conn.execute(
                    "ALTER TABLE models ADD COLUMN last_used_at INTEGER NOT NULL DEFAULT 0",
                    [],
                )?;
                self.conn.execute(
                    "UPDATE models SET last_used_at = pulled_at WHERE last_used_at = 0",
                    [],
                )?;
            }
            // v6->v7: bench_history grew HTTP-lane columns (kind + probe
            // metrics). Fresh databases get them from SCHEMA_SQL; v6
            // databases take additive ALTERs and keep every legacy row
            // (NULL metrics mark rows the llama-bench lane wrote).
            let bench_cols = self.table_columns("bench_history")?;
            if !bench_cols.contains(&"kind".to_string()) {
                self.conn.execute(
                    "ALTER TABLE bench_history ADD COLUMN kind TEXT NOT NULL DEFAULT 'llamacpp'",
                    [],
                )?;
                for col in [
                    "ttft_ms REAL",
                    "gen_tps REAL",
                    "prompt_tps REAL",
                    "images_per_sec REAL",
                    "detail TEXT",
                ] {
                    let (name, ty) = col.split_once(' ').unwrap_or((col, "TEXT"));
                    self.conn.execute(
                        &format!("ALTER TABLE bench_history ADD COLUMN {name} {ty}"),
                        [],
                    )?;
                }
            }
            // v13 + v14 step migrations live in their own functions
            // directly below; ordering matters (axes columns first,
            // then the one-active-engine index).
            self.migrate_v13_evidence_axes()?;
            // v14: the `one_active_engine` partial unique index moves
            // the one-serving-engine invariant into the DATABASE (a
            // second active row becomes an impossibility, not a
            // discipline). The index deliberately does NOT live in
            // SCHEMA_SQL (same pattern as idx_responses_conversation
            // above): on an upgrade database the batch runs before this
            // block, and legacy stores can hold double-active flags -
            // CREATE UNIQUE INDEX would abort the batch before the
            // repair inside could clean them. Repair keeps the row
            // heal_active_engine would pick (llamacpp first, then the
            // venv text lanes, newest within the tier - rank mirrored
            // from there; keep the two in step); all-lazy actives demote
            // to zero-active, the same state heal lands on for an
            // audio-only box. Repair + index + stamp share one
            // transaction: a mid-failure rolls back and the next
            // open retries the whole step.
            self.migrate_v14_one_active_engine()?;
            // v27: the one-active invariant becomes per-slot - the serving
            // kinds share one slot, every other kind owns its own. The
            // index swap needs no data repair: v14 left at most one active
            // row store-wide, a state every per-slot rule accepts.
            self.migrate_v27_one_active_engine_per_slot()?;
            // v18->v19: `spec_receipts` provenance columns are ALTERs on
            // an existing table (fresh stores get them from SCHEMA_SQL
            // and the guards below no-op); the optimization-ledger
            // tables are CREATE-IF-NOT-EXISTS in SCHEMA_SQL - replay
            // covers them.
            self.migrate_v19_spec_provenance()?;
            // v22->v23: `loras.sha256` (adapter digest for session-bank
            // identity). Same replay-safe guarded-ALTER shape as the
            // engines.kind step above: fresh stores get the column from
            // SCHEMA_SQL, upgrade stores take the ALTER, legacy rows
            // keep NULL - an honest unknown the strict restore gate
            // treats as unverifiable, never as a match.
            if !self.table_columns("loras")?.contains(&"sha256".to_string()) {
                self.conn
                    .execute("ALTER TABLE loras ADD COLUMN sha256 TEXT", [])?;
            }
            // v24->v25: `models.license` (licence text captured at pull
            // time from the registry licence layer or HF cardData.license).
            // Same replay-safe guarded-ALTER shape as the steps above:
            // fresh stores get the column from SCHEMA_SQL, upgrade stores
            // take the ALTER, and legacy rows keep NULL - an honest
            // "no licence on record", never a guessed upstream licence.
            if !self
                .table_columns("models")?
                .contains(&"license".to_string())
            {
                self.conn
                    .execute("ALTER TABLE models ADD COLUMN license TEXT", [])?;
            }
        }
        // v15->v16: `model_modalities` (engine-advertised output
        // modalities, e.g. llama-server's architecture object marking
        // native decision models) is CREATE-TABLE-IF-NOT-EXISTS in
        // SCHEMA_SQL - nothing more to do here; the version bump
        // replays the batch on existing stores.
        // v16->v17: `spec_receipts` (spec-race verdicts) is likewise
        // CREATE-TABLE-IF-NOT-EXISTS in SCHEMA_SQL - replay covers it.
        // v17->v18: `usage_daily` (usage rollups) same replay story.
        // v18->v19: see `migrate_v19_spec_provenance` - replay covers
        // the new ledger tables; the receipt ALTERs live there.
        // v23->v24: `usage_workload` (per-model x workload-kind daily
        // request counts) is CREATE-TABLE-IF-NOT-EXISTS in SCHEMA_SQL -
        // replay covers it. No backfill: days before v24 carry usage
        // totals but no kind mix; the routing derivation treats that
        // as thin evidence, never guesses a mix.
        Ok(())
    }

    /// v13: knowledge-graph evidence axes. Every measurement
    /// table gains nullable axis columns so a row is self-contained
    /// (model x engine x quant x hw), independent of joins against
    /// `models` (which a later `blazar rm` would break). Fresh
    /// databases get them from `SCHEMA_SQL`; existing stores take
    /// additive ALTERs. No backfill: rows written before v13 keep
    /// `NULL` axes - honest unknowns, never guessed.
    fn migrate_v13_evidence_axes(&self) -> CoreResult<()> {
        let caps_cols = self.table_columns("model_caps")?;
        if !caps_cols.contains(&"quant".to_string()) {
            for col in ["quant TEXT", "hw_fingerprint TEXT"] {
                let (name, ty) = col.split_once(' ').unwrap_or((col, "TEXT"));
                self.conn.execute(
                    &format!("ALTER TABLE model_caps ADD COLUMN {name} {ty}"),
                    [],
                )?;
            }
        }
        let results_cols = self.table_columns("bench_results")?;
        if !results_cols.contains(&"quant".to_string()) {
            for col in [
                "quant TEXT",
                "hw_fingerprint TEXT",
                "workload TEXT",
                "profile_hash TEXT",
            ] {
                let (name, ty) = col.split_once(' ').unwrap_or((col, "TEXT"));
                self.conn.execute(
                    &format!("ALTER TABLE bench_results ADD COLUMN {name} {ty}"),
                    [],
                )?;
            }
        }
        let bench_cols = self.table_columns("bench_history")?;
        if !bench_cols.contains(&"quant".to_string()) {
            for col in ["quant TEXT", "hw_fingerprint TEXT"] {
                let (name, ty) = col.split_once(' ').unwrap_or((col, "TEXT"));
                self.conn.execute(
                    &format!("ALTER TABLE bench_history ADD COLUMN {name} {ty}"),
                    [],
                )?;
            }
        }
        Ok(())
    }

    /// v14: repair legacy overlapping `active` flags, then create the
    /// `one_active_engine` partial unique index - all in ONE transaction
    /// (mid-failure rolls back to v12, the next open retries). The index
    /// lives here instead of `SCHEMA_SQL` on purpose: the schema batch
    /// replays before repair could run, and a `CREATE UNIQUE INDEX` would
    /// abort on legacy double-active rows.
    fn migrate_v14_one_active_engine(&self) -> CoreResult<()> {
        let v14 = self.conn.unchecked_transaction()?;
        let active_count: i64 =
            v14.query_row("SELECT COUNT(*) FROM engines WHERE active = 1", [], |r| {
                r.get(0)
            })?;
        if active_count > 1 {
            // Rank mirrors heal_active_engine's serving-succession tier
            // through the shared kind predicate (unknown kind strings
            // from future lanes rank 0 - the honest floor).
            let rank = |kind: &str| match kind {
                "llamacpp" => 2,
                k if crate::engine_kind::EngineKind::from_str(k)
                    .is_ok_and(crate::engine_kind::EngineKind::is_venv_serving_lane) =>
                {
                    1
                }
                _ => 0,
            };
            let actives: Vec<(String, String, i64)> = v14
                .prepare_cached("SELECT tag, kind, installed_at FROM engines WHERE active = 1")?
                .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
                .collect::<Result<Vec<_>, _>>()?;
            // max_by with (rank, installed_at) mirrors
            // heal_active_engine's max_by_key pick; the last maximum
            // wins ties, so equal ranks resolve to the newest row.
            let keeper = actives
                .iter()
                .max_by(|a, b| (rank(a.1.as_str()), a.2).cmp(&(rank(b.1.as_str()), b.2)));
            match keeper {
                Some((tag, kind, _)) if rank(kind.as_str()) > 0 => {
                    v14.execute(
                        "UPDATE engines SET active = 0 WHERE active = 1 AND tag != ?1",
                        params![tag],
                    )?;
                    tracing::warn!(
                        "repaired {active_count} overlapping active engine flags - kept {tag} (heal_active_engine preference)"
                    );
                }
                _ => {
                    v14.execute("UPDATE engines SET active = 0", [])?;
                    tracing::warn!(
                        "repaired {active_count} overlapping active engine flags - all lazy lanes; store lands at zero-active until the next heal"
                    );
                }
            }
        }
        v14.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS one_active_engine \
             ON engines(active) WHERE active = 1",
            [],
        )?;
        v14.pragma_update(None, "user_version", SCHEMA_VERSION)?;
        v14.commit()?;
        self.conn
            .pragma_update(None, "user_version", SCHEMA_VERSION)?;
        Ok(())
    }

    /// v27: swap the single `one_active_engine` index for the per-slot
    /// `one_active_engine_per_slot` (the index's CASE key: serving kinds
    /// collapse to one shared slot, every other kind is its own - see
    /// [`EngineKind::is_serving_lane`]). No data rewrite: v14 left at
    /// most one active row store-wide, a state every per-slot rule
    /// accepts. Drop + create + stamp share one transaction, so a
    /// mid-failure rolls back to v26 and the next open retries. An older
    /// binary opening this v27 store skips the migration and keeps
    /// working: its writes demote store-wide first, so they never
    /// violate the per-slot index.
    fn migrate_v27_one_active_engine_per_slot(&self) -> CoreResult<()> {
        let v27 = self.conn.unchecked_transaction()?;
        v27.execute("DROP INDEX IF EXISTS one_active_engine", [])?;
        v27.execute(
            &format!(
                "CREATE UNIQUE INDEX IF NOT EXISTS one_active_engine_per_slot ON engines(CASE WHEN kind IN ({}) THEN '' ELSE kind END) WHERE active = 1",
                EngineKind::SERVING_LANE_KINDS_SQL
            ),
            [],
        )?;
        v27.pragma_update(None, "user_version", SCHEMA_VERSION)?;
        v27.commit()?;
        Ok(())
    }

    /// v19: `spec_receipts` grows the provenance axes the supervisor
    /// needs before trusting a receipt - which hardware produced it,
    /// which exact knobs the race ran, whether those knobs were
    /// deliberately tuned or engine defaults, and how many repetitions
    /// back the number. Additive ALTERs for pre-v19 stores; fresh ones
    /// carry the columns from `SCHEMA_SQL`. No backfill: tuned defaults
    /// to 0 because every pre-v19 ngram arm raced engine defaults -
    /// an honest unknown, never a guessed provenance.
    fn migrate_v19_spec_provenance(&self) -> CoreResult<()> {
        let cols = self.table_columns("spec_receipts")?;
        for col in [
            "hw_fingerprint TEXT",
            "spec_params TEXT",
            "tuned INTEGER NOT NULL DEFAULT 0",
            "reps INTEGER NOT NULL DEFAULT 1",
        ] {
            let (name, ty) = col.split_once(' ').unwrap_or((col, "TEXT"));
            if !cols.contains(&name.to_string()) {
                self.conn.execute(
                    &format!("ALTER TABLE spec_receipts ADD COLUMN {name} {ty}"),
                    [],
                )?;
            }
        }
        Ok(())
    }

    // ---- durable jobs (v8) -------------------------------------------

    /// Insert a job row plus its `created` event in one transaction - a
    /// crash between the two must never leave an event-less job.
    pub fn insert_job(&self, job: &JobRow) -> CoreResult<()> {
        let tx = self.conn.unchecked_transaction()?;
        tx.execute(
            "INSERT INTO jobs (id, kind, model, state, request_json, result_json, error, artifact_path, created_at, updated_at, owner)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
            params![
                job.id,
                job.kind,
                job.model,
                job.state,
                job.request_json,
                job.result_json,
                job.error,
                job.artifact_path,
                job.created_at,
                job.updated_at,
                job.owner
            ],
        )?;
        tx.execute(
            "INSERT INTO job_events (job_id, ts, kind) VALUES (?1, ?2, 'created')",
            params![job.id, job.created_at],
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Transition a job's state (and terminal payload/error). Returns
    /// `false` when no such job row exists - callers decide whether that
    /// is a 404 or an in-memory-only straggler.
    pub fn set_job_state(
        &self,
        id: &str,
        state: &str,
        result_json: Option<&str>,
        error: Option<&str>,
    ) -> CoreResult<bool> {
        // One-way close: only a still-open row (queued/running) may flip
        // state. First terminal state wins - a cancelled row can never be
        // silently resurrected to completed by a late racer (e.g. a
        // doctor/audio task that outlived its cancel).
        let n = self.conn.execute(
            "UPDATE jobs SET state = ?2, result_json = COALESCE(?3, result_json), error = ?4, updated_at = ?5 \
             WHERE id = ?1 AND state IN ('queued','running')",
            params![id, state, result_json, error, unix_now()],
        )?;
        Ok(n == 1)
    }

    /// User-initiated delete of a terminal job's payload (the Sora-plane
    /// `DELETE /v1/videos/{id}`): flips `completed`/`failed` rows to
    /// `cancelled` and drops the stored result/error so the render is no
    /// longer servable. Deliberately narrower than `set_job_state`'s
    /// one-way close - that invariant still holds (open rows can only be
    /// closed once); this only narrows from an already-terminal state,
    /// which nothing else may do. Returns `false` when the row is open,
    /// already cancelled, or missing.
    pub fn delete_job_result(&self, id: &str) -> CoreResult<bool> {
        let n = self.conn.execute(
            "UPDATE jobs SET state = 'cancelled', result_json = NULL, error = NULL, updated_at = ?2 \
             WHERE id = ?1 AND state IN ('completed','failed')",
            params![id, unix_now()],
        )?;
        Ok(n == 1)
    }

    /// Attach a spilled-result artifact path to a job row (results too
    /// large for the inline column). Separate from `set_job_state` so a
    /// transition never needs to know about disk spillover.
    pub fn set_job_artifact(&self, id: &str, artifact_path: &str) -> CoreResult<bool> {
        let n = self.conn.execute(
            "UPDATE jobs SET artifact_path = ?2, updated_at = ?3 WHERE id = ?1",
            params![id, artifact_path, unix_now()],
        )?;
        Ok(n == 1)
    }

    pub fn append_job_event(
        &self,
        job_id: &str,
        kind: &str,
        data_json: Option<&str>,
    ) -> CoreResult<()> {
        self.conn.execute(
            "INSERT INTO job_events (job_id, ts, kind, data_json) VALUES (?1, ?2, ?3, ?4)",
            params![job_id, unix_now(), kind, data_json],
        )?;
        Ok(())
    }

    pub fn get_job(&self, id: &str) -> CoreResult<Option<JobRow>> {
        self.conn
            .query_row(
                "SELECT id, kind, model, state, request_json, result_json, error, artifact_path, created_at, updated_at, owner FROM jobs WHERE id = ?1",
                params![id],
                |r| {
                    Ok(JobRow {
                        id: r.get(0)?,
                        kind: r.get(1)?,
                        model: r.get(2)?,
                        state: r.get(3)?,
                        request_json: r.get(4)?,
                        result_json: r.get(5)?,
                        error: r.get(6)?,
                        artifact_path: r.get(7)?,
                        created_at: r.get(8)?,
                        updated_at: r.get(9)?,
                        owner: r.get(10)?,
                    })
                },
            )
            .map(Some)
            .or_else(|e| match e {
                rusqlite::Error::QueryReturnedNoRows => Ok(None),
                other => Err(other.into()),
            })
    }

    /// Newest-first job listing. `state`/`kind` filter, `limit` clamped
    /// to 1..=1000 (the admin plane, not a firehose). `owner` scopes the
    /// listing to the calling key; legacy rows with a NULL owner stay
    /// visible to every caller (BLZ-1: open-gateway continuity).
    pub fn list_jobs(
        &self,
        state: Option<&str>,
        kind: Option<&str>,
        limit: u64,
        owner: Option<&str>,
    ) -> CoreResult<Vec<JobRow>> {
        let limit = limit.clamp(1, 1000);
        let mut sql = String::from(
            "SELECT id, kind, model, state, request_json, result_json, error, artifact_path, created_at, updated_at, owner FROM jobs",
        );
        let mut conds: Vec<&str> = Vec::new();
        // Owned SQL values: filter strings are pattern-scoped borrows, so the
        // bind vec must own its data to outlive the if-let arms.
        let mut binds: Vec<rusqlite::types::Value> = Vec::new();
        if let Some(s) = state {
            conds.push("state = ?");
            binds.push(rusqlite::types::Value::Text(s.to_string()));
        }
        if let Some(k) = kind {
            conds.push("kind = ?");
            binds.push(rusqlite::types::Value::Text(k.to_string()));
        }
        if let Some(o) = owner {
            conds.push("(owner IS NULL OR owner = ?)");
            binds.push(rusqlite::types::Value::Text(o.to_string()));
        }
        if !conds.is_empty() {
            sql.push_str(" WHERE ");
            sql.push_str(&conds.join(" AND "));
        }
        sql.push_str(" ORDER BY updated_at DESC, id LIMIT ?");
        // limit is clamped to 1..=1000 by the caller; try_from keeps the
        // cast total instead of `as` truncation.
        let limit_i = i64::try_from(limit).unwrap_or(1000);
        binds.push(rusqlite::types::Value::Integer(limit_i));
        let mut stmt = self.conn.prepare_cached(&sql)?;
        let rows = stmt.query_map(rusqlite::params_from_iter(binds), |r| {
            Ok(JobRow {
                id: r.get(0)?,
                kind: r.get(1)?,
                model: r.get(2)?,
                state: r.get(3)?,
                request_json: r.get(4)?,
                result_json: r.get(5)?,
                error: r.get(6)?,
                artifact_path: r.get(7)?,
                created_at: r.get(8)?,
                updated_at: r.get(9)?,
                owner: r.get(10)?,
            })
        })?;
        rows.collect::<Result<Vec<_>, _>>().map_err(Into::into)
    }

    /// Job events, oldest-first (the story reads in order).
    pub fn job_events(&self, job_id: &str, limit: u64) -> CoreResult<Vec<JobEventRow>> {
        let limit = i64::try_from(limit.clamp(1, 1000)).unwrap_or(1000);
        let mut stmt = self.conn.prepare_cached(
            "SELECT seq, job_id, ts, kind, data_json FROM (
                SELECT * FROM job_events WHERE job_id = ?1 ORDER BY seq DESC LIMIT ?2
            ) ORDER BY seq ASC",
        )?;
        let rows = stmt.query_map(params![job_id, limit], |r| {
            Ok(JobEventRow {
                seq: r.get(0)?,
                job_id: r.get(1)?,
                ts: r.get(2)?,
                kind: r.get(3)?,
                data_json: r.get(4)?,
            })
        })?;
        rows.collect::<Result<Vec<_>, _>>().map_err(Into::into)
    }

    /// Boot-time honesty sweep: every job still `queued`/`running` whose
    /// `updated_at` predates `cutoff_unix` belonged to a dead gateway -
    /// mark it `abandoned` with a teaching error and an event. Two callers,
    /// two cutoffs: at boot the cutoff is `now - grace` (the grace window
    /// keeps a concurrently-live second daemon from reaping the other's
    /// fresh work), and a delayed second pass cuts at this daemon's start
    /// time - catching rows whose last update fell inside the grace window
    /// (killed less than `grace` before boot) which the first pass
    /// deliberately spared. This daemon's own jobs always have
    /// `updated_at >= its start`, so live work is never reaped.
    /// Returns the swept ids (for the boot log).
    pub fn sweep_jobs_updated_before(&self, cutoff_unix: i64) -> CoreResult<Vec<String>> {
        let swept: Vec<String> = {
            let mut stmt = self.conn.prepare_cached(
                "SELECT id FROM jobs WHERE state IN ('queued','running') AND updated_at < ?1",
            )?;
            let rows = stmt.query_map(params![cutoff_unix], |r| r.get::<_, String>(0))?;
            rows.collect::<Result<Vec<_>, _>>()?
        };
        let now = unix_now();
        for id in &swept {
            self.conn.execute(
                "UPDATE jobs SET state = 'abandoned', error = 'gateway restarted while the job was in flight - resubmit to rerun; completed artifacts were kept', updated_at = ?2 WHERE id = ?1",
                params![id, now],
            )?;
            self.conn.execute(
                "INSERT INTO job_events (job_id, ts, kind, data_json) VALUES (?1, ?2, 'abandoned', ?3)",
                params![id, now, r#"{"reason":"gateway_restart"}"#],
            )?;
        }
        Ok(swept)
    }

    /// Bounded retention: terminal jobs older than `older_than_secs`
    /// (and their events) are deleted, and the artifact paths of the
    /// deleted rows are returned so the caller can remove the spilled
    /// files - the store owns the rows, not the disk. Called at boot -
    /// the table must not grow forever (and neither may the spill dir).
    pub fn prune_jobs(&self, older_than_secs: i64) -> CoreResult<(u64, Vec<String>)> {
        let cutoff = unix_now() - older_than_secs.max(0);
        let tx = self.conn.unchecked_transaction()?;
        // Collected before the delete in the same transaction: after it,
        // the paths would be unrecoverable (and unlinkable).
        let artifacts = {
            let mut stmt = tx.prepare_cached(
                "SELECT artifact_path FROM jobs WHERE state IN ('completed','failed','cancelled','abandoned') \
                 AND updated_at < ?1 AND artifact_path IS NOT NULL",
            )?;
            let rows = stmt.query_map(params![cutoff], |r| r.get::<_, String>(0))?;
            rows.collect::<Result<Vec<_>, _>>()?
        };
        tx.execute(
            "DELETE FROM job_events WHERE job_id IN (
                SELECT id FROM jobs WHERE state IN ('completed','failed','cancelled','abandoned') AND updated_at < ?1
            )",
            params![cutoff],
        )?;
        let n = tx.execute(
            "DELETE FROM jobs WHERE state IN ('completed','failed','cancelled','abandoned') AND updated_at < ?1",
            params![cutoff],
        )?;
        tx.commit()?;
        Ok((u64::try_from(n).unwrap_or(0), artifacts))
    }

    // ---- durable responses (v8) --------------------------------------

    /// Shared row mapper for the 10-column `responses` SELECT shape
    /// (positional order fixed across get/list queries).
    fn map_response_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<StoredResponseRow> {
        Ok(StoredResponseRow {
            id: r.get(0)?,
            model: r.get(1)?,
            input_json: r.get(2)?,
            output_json: r.get(3)?,
            input_tokens: r.get(4)?,
            output_tokens: r.get(5)?,
            ts: r.get(6)?,
            conversation: r.get(7)?,
            body_json: r.get(8)?,
            owner: r.get(9)?,
        })
    }

    pub fn put_response(&self, r: &StoredResponseRow) -> CoreResult<()> {
        self.conn.execute(
            "INSERT INTO responses (id, model, input_json, output_json, input_tokens, output_tokens, ts, conversation, body_json, owner)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
             ON CONFLICT(id) DO UPDATE SET
               model = excluded.model, input_json = excluded.input_json,
               output_json = excluded.output_json, input_tokens = excluded.input_tokens,
               output_tokens = excluded.output_tokens, ts = excluded.ts,
               conversation = excluded.conversation, body_json = excluded.body_json,
               owner = excluded.owner",
            params![
                r.id,
                r.model,
                r.input_json,
                r.output_json,
                r.input_tokens,
                r.output_tokens,
                r.ts,
                r.conversation,
                r.body_json,
                r.owner
            ],
        )?;
        Ok(())
    }

    pub fn get_response(&self, id: &str) -> CoreResult<Option<StoredResponseRow>> {
        self.conn
            .query_row(
                "SELECT id, model, input_json, output_json, input_tokens, output_tokens, ts, conversation, body_json, owner FROM responses WHERE id = ?1",
                params![id],
                |r| {
                    Ok(StoredResponseRow {
                        id: r.get(0)?,
                        model: r.get(1)?,
                        input_json: r.get(2)?,
                        output_json: r.get(3)?,
                        input_tokens: r.get(4)?,
                        output_tokens: r.get(5)?,
                        ts: r.get(6)?,
                        conversation: r.get(7)?,
                        body_json: r.get(8)?,
                        owner: r.get(9)?,
                    })
                },
            )
            .map(Some)
            .or_else(|e| match e {
                rusqlite::Error::QueryReturnedNoRows => Ok(None),
                other => Err(other.into()),
            })
    }

    /// Every visible stored response grouped under `conversation`, oldest
    /// first - the listing behind `GET /v1/conversations/{id}`. `owner`
    /// scopes the rows to the calling key; legacy NULL-owner rows stay
    /// visible to every caller (BLZ-1).
    pub fn list_conversation(
        &self,
        conversation: &str,
        owner: Option<&str>,
    ) -> CoreResult<Vec<StoredResponseRow>> {
        let mut sql = String::from(
            "SELECT id, model, input_json, output_json, input_tokens, output_tokens, ts, conversation, body_json, owner
             FROM responses WHERE conversation = ?1",
        );
        if owner.is_some() {
            sql.push_str(" AND (owner IS NULL OR owner = ?2)");
        }
        sql.push_str(" ORDER BY ts ASC, id ASC");
        let mut stmt = self.conn.prepare_cached(&sql)?;
        let rows = match owner {
            Some(o) => stmt.query_map(params![conversation, o], Self::map_response_row)?,
            None => stmt.query_map(params![conversation], Self::map_response_row)?,
        };
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Prune the visible responses in `conversation` (DELETE endpoint).
    /// With `owner`, only that key's rows go - a mixed-owner conversation
    /// is deleted piecemeal, mirroring the row-level visibility contract.
    /// Returns the number of rows removed so the API can say what it did.
    pub fn delete_conversation(&self, conversation: &str, owner: Option<&str>) -> CoreResult<u64> {
        let n = match owner {
            Some(o) => self.conn.execute(
                "DELETE FROM responses WHERE conversation = ?1 AND (owner IS NULL OR owner = ?2)",
                params![conversation, o],
            )?,
            None => self.conn.execute(
                "DELETE FROM responses WHERE conversation = ?1",
                params![conversation],
            )?,
        };
        Ok(u64::try_from(n).unwrap_or(0))
    }

    // ---- completion metadata cards (v12) ------------------------------

    /// Upper bound on persisted cards. Completions vastly outnumber
    /// stored responses (every metadata-tagged chat passes here), so the
    /// cap prunes oldest-updated-first instead of growing forever.
    const COMPLETION_CARD_CAP: i64 = 4096;

    /// Persist (or overwrite) the slim card for a completion created
    /// with `metadata`. Prunes beyond the cap in the same transaction
    /// window - a card that ages out simply stops being updatable, which
    /// the update endpoint teaches.
    pub fn put_completion_card(&self, card: &CompletionCardRow) -> CoreResult<()> {
        self.conn.execute(
            "INSERT INTO completion_cards (id, model, created, metadata, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT(id) DO UPDATE SET
               model = excluded.model, created = excluded.created,
               metadata = excluded.metadata, updated_at = excluded.updated_at",
            params![
                card.id,
                card.model,
                card.created,
                card.metadata_json,
                card.updated_at
            ],
        )?;
        self.conn.execute(
            "DELETE FROM completion_cards WHERE id IN (
                SELECT id FROM completion_cards
                 ORDER BY updated_at DESC, id DESC
                 LIMIT -1 OFFSET ?1
            )",
            params![Self::COMPLETION_CARD_CAP],
        )?;
        Ok(())
    }

    /// Update only the metadata of an existing card. `Ok(None)` = no
    /// card under this id (never created with metadata, streamed,
    /// expired, or pruned) - the caller turns that into the teaching 404.
    pub fn update_completion_card(
        &self,
        id: &str,
        metadata_json: &str,
        updated_at: i64,
    ) -> CoreResult<Option<CompletionCardRow>> {
        let n = self.conn.execute(
            "UPDATE completion_cards SET metadata = ?2, updated_at = ?3 WHERE id = ?1",
            params![id, metadata_json, updated_at],
        )?;
        if n == 0 {
            return Ok(None);
        }
        self.get_completion_card(id)
    }

    pub fn get_completion_card(&self, id: &str) -> CoreResult<Option<CompletionCardRow>> {
        self.conn
            .query_row(
                "SELECT id, model, created, metadata, updated_at FROM completion_cards WHERE id = ?1",
                params![id],
                |r| {
                    Ok(CompletionCardRow {
                        id: r.get(0)?,
                        model: r.get(1)?,
                        created: r.get(2)?,
                        metadata_json: r.get(3)?,
                        updated_at: r.get(4)?,
                    })
                },
            )
            .map(Some)
            .or_else(|e| match e {
                rusqlite::Error::QueryReturnedNoRows => Ok(None),
                other => Err(other.into()),
            })
    }

    /// Mirror of the in-memory registry contract: entries older than
    /// `ttl_secs` die; past `cap` rows the oldest die. Keeps SQLite the
    /// same shape the RAM registry always had.
    pub fn prune_responses(&self, ttl_secs: u64, cap: usize) -> CoreResult<()> {
        let now = unix_now();
        let ttl = i64::try_from(ttl_secs).unwrap_or(i64::MAX);
        self.conn.execute(
            "DELETE FROM responses WHERE ts < ?1",
            params![now.saturating_sub(ttl)],
        )?;
        let excess: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM responses", [], |r| r.get::<_, i64>(0))?
            - i64::try_from(cap).unwrap_or(i64::MAX);
        if excess > 0 {
            self.conn.execute(
                "DELETE FROM responses WHERE id IN (
                    SELECT id FROM responses ORDER BY ts ASC LIMIT ?1
                )",
                params![excess],
            )?;
        }
        Ok(())
    }

    // ---- model capability certificates (v8) ---------------------------

    pub fn put_model_caps(&self, model: &str, engine_tag: &str, caps_json: &str) -> CoreResult<()> {
        self.put_model_caps_with_axes(model, engine_tag, caps_json, &EvidenceAxes::default())
    }

    /// v13 axes-bearing variant: upserts the cert with its evidence axes.
    /// Upsert semantics: a re-write with empty axes deliberately clears
    /// the axis columns - the row IS the latest measurement, and stale
    /// axes from an older write must not survive a newer one.
    pub fn put_model_caps_with_axes(
        &self,
        model: &str,
        engine_tag: &str,
        caps_json: &str,
        axes: &EvidenceAxes,
    ) -> CoreResult<()> {
        self.conn.execute(
            "INSERT INTO model_caps (model, engine_tag, tested_at, caps_json, quant, hw_fingerprint)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT(model, engine_tag) DO UPDATE SET
               tested_at = excluded.tested_at, caps_json = excluded.caps_json,
               quant = excluded.quant, hw_fingerprint = excluded.hw_fingerprint",
            params![model, engine_tag, unix_now(), caps_json, axes.quant, axes.hw_fingerprint],
        )?;
        Ok(())
    }

    /// Exact-pair read for evidence accumulation: `(tested_at, caps_json)`
    /// for one `(model, engine_tag)` - deliberately NOT latest-wins. A
    /// certificate from a different lane is not prior evidence for this
    /// lane, so the caller must ask for the pair it is about to write.
    pub fn get_model_caps_pair(
        &self,
        model: &str,
        engine_tag: &str,
    ) -> CoreResult<Option<(i64, String)>> {
        match self.conn.query_row(
            "SELECT tested_at, caps_json FROM model_caps WHERE model = ?1 AND engine_tag = ?2",
            params![model, engine_tag],
            |r| Ok((r.get(0)?, r.get(1)?)),
        ) {
            Ok(pair) => Ok(Some(pair)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(other) => Err(other.into()),
        }
    }

    pub fn get_model_caps(&self, model: &str) -> CoreResult<Option<(String, String)>> {
        // Latest verification wins: certs are keyed (model, engine_tag),
        // so a model served by two lanes carries two rows - admission
        // and scorecards must read the most recent measurement, not
        // whichever row SQLite happens to return first.
        self.conn
            .query_row(
                "SELECT engine_tag, caps_json FROM model_caps WHERE model = ?1 \
                 ORDER BY tested_at DESC LIMIT 1",
                params![model],
                |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)),
            )
            .map(Some)
            .or_else(|e| match e {
                rusqlite::Error::QueryReturnedNoRows => Ok(None),
                other => Err(other.into()),
            })
    }

    /// Same record as [`get_model_caps`] with its `tested_at` epoch stamp -
    /// scorecards cite the verification date, so it travels with the caps.
    pub fn get_model_caps_dated(&self, model: &str) -> CoreResult<Option<(String, i64, String)>> {
        self.get_model_caps_dated_with_axes(model)
            .map(|o| o.map(|(tag, at, caps, _)| (tag, at, caps)))
    }

    /// v13 axes-bearing variant of [`get_model_caps_dated`].
    pub fn get_model_caps_dated_with_axes(
        &self,
        model: &str,
    ) -> CoreResult<Option<(String, i64, String, EvidenceAxes)>> {
        self.conn
            .query_row(
                "SELECT engine_tag, tested_at, caps_json, quant, hw_fingerprint FROM model_caps WHERE model = ?1 \
                 ORDER BY tested_at DESC LIMIT 1",
                params![model],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, i64>(1)?,
                        r.get::<_, String>(2)?,
                        EvidenceAxes {
                            quant: r.get(3)?,
                            hw_fingerprint: r.get(4)?,
                            workload: None,
                            profile_hash: None,
                        },
                    ))
                },
            )
            .map(Some)
            .or_else(|e| match e {
                rusqlite::Error::QueryReturnedNoRows => Ok(None),
                other => Err(other.into()),
            })
    }

    // ---- bench result records -----------------------------------------
    // `blazar bench` upserts its measured rows here (tune-owned launch
    // profiles keep their richer payload in `profiles.benchmark_json`;
    // this table is the plain-bench history scorecards fall back to).

    pub fn put_bench_result(
        &self,
        model: &str,
        engine_tag: &str,
        payload_json: &str,
    ) -> CoreResult<()> {
        self.put_bench_result_with_axes(model, engine_tag, payload_json, &EvidenceAxes::default())
    }

    /// v13 axes-bearing variant: same upsert semantics as
    /// [`put_bench_result`], with the row's evidence axes attached. A
    /// re-write with empty axes clears them (latest write = the truth).
    pub fn put_bench_result_with_axes(
        &self,
        model: &str,
        engine_tag: &str,
        payload_json: &str,
        axes: &EvidenceAxes,
    ) -> CoreResult<()> {
        self.conn.execute(
            "INSERT INTO bench_results (model, engine_tag, payload_json, updated_at, quant, hw_fingerprint, workload, profile_hash)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
             ON CONFLICT(model, engine_tag) DO UPDATE SET
               payload_json = excluded.payload_json, updated_at = excluded.updated_at,
               quant = excluded.quant, hw_fingerprint = excluded.hw_fingerprint,
               workload = excluded.workload, profile_hash = excluded.profile_hash",
            params![
                model,
                engine_tag,
                payload_json,
                unix_now(),
                axes.quant,
                axes.hw_fingerprint,
                axes.workload,
                axes.profile_hash
            ],
        )?;
        Ok(())
    }

    /// Latest plain-bench payload for a model - `engine_tag = Some`
    /// pins the lane, `None` takes the most recent across lanes.
    pub fn latest_bench_result(
        &self,
        model: &str,
        engine_tag: Option<&str>,
    ) -> CoreResult<Option<(String, String, i64)>> {
        self.conn
            .query_row(
                "SELECT engine_tag, payload_json, updated_at FROM bench_results
                 WHERE model = ?1 AND (?2 IS NULL OR engine_tag = ?2)
                 ORDER BY updated_at DESC, rowid DESC LIMIT 1",
                params![model, engine_tag],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, i64>(2)?,
                    ))
                },
            )
            .map(Some)
            .or_else(|e| match e {
                rusqlite::Error::QueryReturnedNoRows => Ok(None),
                other => Err(other.into()),
            })
    }

    /// v13 axes-bearing variant of [`latest_bench_result`].
    pub fn latest_bench_result_with_axes(
        &self,
        model: &str,
        engine_tag: Option<&str>,
    ) -> CoreResult<Option<(String, String, i64, EvidenceAxes)>> {
        self.conn
            .query_row(
                "SELECT engine_tag, payload_json, updated_at, quant, hw_fingerprint, workload, profile_hash
                 FROM bench_results
                 WHERE model = ?1 AND (?2 IS NULL OR engine_tag = ?2)
                 ORDER BY updated_at DESC, rowid DESC LIMIT 1",
                params![model, engine_tag],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, i64>(2)?,
                        EvidenceAxes {
                            quant: r.get(3)?,
                            hw_fingerprint: r.get(4)?,
                            workload: r.get(5)?,
                            profile_hash: r.get(6)?,
                        },
                    ))
                },
            )
            .map(Some)
            .or_else(|e| match e {
                rusqlite::Error::QueryReturnedNoRows => Ok(None),
                other => Err(other.into()),
            })
    }

    /// Every plain-bench payload on record - one query for the console's
    /// Benchmarks view instead of a per-model lookup per row.
    pub fn list_bench_results(&self) -> CoreResult<Vec<BenchResultRow>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT model, engine_tag, payload_json, updated_at, quant, hw_fingerprint, workload, profile_hash
             FROM bench_results
             ORDER BY model, engine_tag",
        )?;
        let rows = stmt
            .query_map([], |r| {
                Ok(BenchResultRow {
                    model: r.get(0)?,
                    engine_tag: r.get(1)?,
                    payload_json: r.get(2)?,
                    updated_at: r.get(3)?,
                    quant: r.get(4)?,
                    hw_fingerprint: r.get(5)?,
                    workload: r.get(6)?,
                    profile_hash: r.get(7)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// Every tuned launch profile on record - pairs with
    /// `list_bench_results` to show measured vs tuned per model + lane.
    pub fn list_profiles(&self) -> CoreResult<Vec<ProfileRow>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT model_name, engine_tag, args_hash, args_json, benchmark_json, updated_at
             FROM profiles ORDER BY model_name, engine_tag",
        )?;
        let rows = stmt
            .query_map([], |r| {
                Ok(ProfileRow {
                    model_name: r.get(0)?,
                    engine_tag: r.get(1)?,
                    args_hash: r.get(2)?,
                    args_json: r.get(3)?,
                    benchmark_json: r.get(4)?,
                    updated_at: r.get(5)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    pub fn conn(&self) -> &Connection {
        &self.conn
    }

    /// Engine-row upsert statement. The conflict-update deliberately
    /// ignores `active`: row refreshes never move the serving flag -
    /// only `set_active_engine` (and boot heal) do.
    const UPSERT_ENGINE_SQL: &str =
        "INSERT INTO engines (tag, asset, sha256, installed_at, active, manifest, kind)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
             ON CONFLICT(tag) DO UPDATE SET
               asset = excluded.asset, sha256 = excluded.sha256,
               installed_at = excluded.installed_at, manifest = excluded.manifest,
               kind = excluded.kind";

    /// The slot a kind string competes in - the Rust mirror of the
    /// per-slot unique index's CASE expression: the serving kinds share
    /// one slot, every other kind (including a kind string this binary
    /// cannot parse) is its own. The per-slot pins hold the two together,
    /// so this must never drift from the index SQL.
    fn engine_slot_key(kind: &str) -> String {
        EngineKind::from_str(kind)
            .ok()
            .filter(|k| k.is_serving_lane())
            .map_or_else(|| kind.to_string(), |_| String::new())
    }

    pub fn upsert_engine(&self, e: &EngineRow) -> CoreResult<()> {
        // The v27 one_active_engine_per_slot partial index makes a second
        // active row in one slot a database impossibility, so an active
        // upsert must demote every other row of the SAME slot in the same
        // transaction as the write (a crash between the two would
        // otherwise land that slot at zero active - the exact F120 class
        // set_active_engine already guards).
        if e.active {
            let tx = self.conn.unchecked_transaction()?;
            // Demote others only when this write actually claims the
            // active slot: a NEW row (INSERT path), or a row that
            // already holds the flag (cleanup no-op - the demote's
            // `tag != ?` excludes it). A conflict-update on an INACTIVE
            // row ignores `active` by contract above, so demoting
            // others there would strand the store at zero-active for
            // nothing - skip it and keep today's end state.
            let already_inactive = tx
                .query_row(
                    "SELECT active FROM engines WHERE tag = ?1",
                    params![e.tag],
                    |r| r.get::<_, i64>(0),
                )
                .is_ok_and(|a| a == 0);
            if !already_inactive {
                tx.execute(
                    &format!(
                        "UPDATE engines SET active = 0 WHERE active = 1 AND tag != ?1 AND (CASE WHEN kind IN ({}) THEN '' ELSE kind END) = ?2",
                        EngineKind::SERVING_LANE_KINDS_SQL
                    ),
                    params![e.tag, Self::engine_slot_key(e.kind.as_str())],
                )?;
            }
            tx.execute(
                Self::UPSERT_ENGINE_SQL,
                params![
                    e.tag,
                    e.asset,
                    e.sha256,
                    e.installed_at,
                    i64::from(e.active),
                    e.manifest,
                    e.kind
                ],
            )?;
            tx.commit()?;
            return Ok(());
        }
        self.conn.execute(
            Self::UPSERT_ENGINE_SQL,
            params![
                e.tag,
                e.asset,
                e.sha256,
                e.installed_at,
                i64::from(e.active),
                e.manifest,
                e.kind
            ],
        )?;
        Ok(())
    }

    /// Flip the active flag of `tag`'s slot: the serving slot when the
    /// tag is a serving kind, the kind's own slot otherwise. Fails
    /// (changing nothing) when `tag` is not installed - never silently
    /// leaves a slot the caller meant to fill at zero active.
    pub fn set_active_engine(&self, tag: &str) -> CoreResult<()> {
        // F120: both UPDATEs inside one transaction - a crash between
        // them used to leave the store with ZERO active engines.
        let tx = self.conn.unchecked_transaction()?;
        let kind: Option<String> = tx
            .query_row(
                "SELECT kind FROM engines WHERE tag = ?1",
                params![tag],
                |r| r.get(0),
            )
            .map(Some)
            .or_else(|e| match e {
                rusqlite::Error::QueryReturnedNoRows => Ok(None),
                other => Err(other),
            })?;
        let Some(kind) = kind else {
            return Err(CoreError::Store(rusqlite::Error::QueryReturnedNoRows));
        };
        tx.execute(
            &format!(
                "UPDATE engines SET active = 0 WHERE active = 1 AND (CASE WHEN kind IN ({}) THEN '' ELSE kind END) = ?1",
                EngineKind::SERVING_LANE_KINDS_SQL
            ),
            params![Self::engine_slot_key(&kind)],
        )?;
        tx.execute("UPDATE engines SET active = 1 WHERE tag = ?1", params![tag])?;
        tx.commit()?;
        Ok(())
    }

    /// Boot-time self-heal for the active flags, per slot. Three states
    /// heal:
    ///
    /// 1. any slot whose candidates hold a serving kind sitting at zero
    ///    active (rank: llama.cpp lanes before venv serving lanes); an
    ///    audio-only or lazy store is legitimate at zero
    /// 2. a slot holding MORE than one active row - a pre-v27 store can
    ///    only reach that through raw SQL, so keep the best row and
    ///    demote the rest
    /// 3. an active row whose kind string this binary cannot parse:
    ///    demote it - it would otherwise block the slot index (a binary
    ///    that knows the kind re-heals it on first boot)
    ///
    /// Never returns a lazy engine. Healing the serving slot never
    /// touches another slot's holder.
    pub fn heal_active_engine(&self) -> CoreResult<Option<String>> {
        // Pass 1: demote every active row that must not hold any flag.
        let actives: Vec<(String, String)> = {
            let mut stmt = self
                .conn
                .prepare("SELECT tag, kind FROM engines WHERE active = 1")?;
            let rows = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?;
            rows.collect::<Result<_, _>>()?
        };
        for (tag, kind) in &actives {
            let Ok(parsed) = EngineKind::from_str(kind) else {
                tracing::warn!(
                    "heal: active engine {} has unknown kind {} - demoted, a binary that knows the kind re-heals it",
                    tag,
                    kind
                );
                self.conn
                    .execute("UPDATE engines SET active = 0 WHERE tag = ?1", params![tag])?;
                continue;
            };
            if parsed.is_lazy_lane() {
                // A lazy lane would not block the per-slot index (its slot
                // is its own kind) but it must never keep a flag.
                tracing::info!(
                    "heal: lazy engine {} was active - demoted (audio lanes never claim a flag)",
                    tag
                );
                self.conn
                    .execute("UPDATE engines SET active = 0 WHERE tag = ?1", params![tag])?;
            }
        }

        // Pass 2: the serving slot must hold exactly one active row.
        let serving: Vec<(String, EngineKind, i64)> = {
            let mut stmt = self
                .conn
                .prepare("SELECT tag, kind, installed_at FROM engines WHERE active = 1")?;
            let rows = stmt.query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    EngineKind::from_str(&r.get::<_, String>(1)?),
                    r.get::<_, i64>(2)?,
                ))
            })?;
            rows.filter_map(|row| match row {
                Ok((tag, Ok(kind), installed_at)) if kind.is_serving_lane() => {
                    Some((tag, kind, installed_at))
                }
                _ => None,
            })
            .collect()
        };
        let rank = |k: &EngineKind| match k {
            EngineKind::LlamaCpp => 2,
            k if k.is_venv_serving_lane() => 1,
            _ => 0,
        };
        if serving.len() > 1 {
            // A pre-v27 store can only reach this through raw SQL; keep
            // the best row (rank, then install time) and demote the rest.
            let Some((keeper, _, _)) = serving
                .iter()
                .max_by(|a, b| (rank(&a.1), a.2).cmp(&(rank(&b.1), b.2)))
            else {
                return Ok(None);
            };
            tracing::warn!(
                "heal: {} active serving engines - keeping {}, demoting the rest",
                serving.len(),
                keeper
            );
            self.conn.execute(
                &format!(
                    "UPDATE engines SET active = 0 WHERE active = 1 AND tag != ?1 AND kind IN ({})",
                    EngineKind::SERVING_LANE_KINDS_SQL
                ),
                params![keeper.as_str()],
            )?;
            return Ok(Some(keeper.clone()));
        }
        // Pass 3: an empty serving slot gets the best serving row; a
        // slot with one holder is healthy - healing is a no-op, the
        // contract every boot and pin relies on.
        if serving.is_empty() {
            let pick = self
                .list_engines()?
                .into_iter()
                .filter(|row| rank(&row.kind) > 0)
                .max_by_key(|row| (rank(&row.kind), row.installed_at))
                .map(|row| row.tag);
            match pick {
                Some(row) => {
                    self.set_active_engine(&row)?;
                    Ok(Some(row))
                }
                None => Ok(None),
            }
        } else {
            Ok(None)
        }
    }

    /// Rewrite one engine row's manifest JSON (supersede marking,
    /// lazy architecture-coverage mining). Fails when `tag` is unknown
    /// so a stale caller can never invent a row.
    pub fn update_engine_manifest(&self, tag: &str, manifest_json: &str) -> CoreResult<()> {
        let changed = self.conn.execute(
            "UPDATE engines SET manifest = ?2 WHERE tag = ?1",
            params![tag, manifest_json],
        )?;
        if changed == 0 {
            return Err(CoreError::Store(rusqlite::Error::QueryReturnedNoRows));
        }
        Ok(())
    }

    /// Kind of a specific engine tag, retired or active - capability
    /// certificates store only the tag, and tags are arbitrary build
    /// strings (`b11370-cuda`, `mlx-0.32.0`); the kind comparison the
    /// certificate gate needs lives here. `None` when the row is gone
    /// or its kind no longer parses (callers fail open).
    pub fn engine_kind_of_tag(&self, tag: &str) -> CoreResult<Option<EngineKind>> {
        let mut stmt = self
            .conn
            .prepare_cached("SELECT kind FROM engines WHERE tag = ?")?;
        let mut rows = stmt.query([tag])?;
        if let Some(r) = rows.next()? {
            let raw: String = r.get(0)?;
            Ok(EngineKind::from_str(&raw).ok())
        } else {
            Ok(None)
        }
    }

    /// Decode-throughput history for one engine lane, oldest first.
    /// llama-bench rows carry the `tg128` median; HTTP-lane rows mirror
    /// their `gen_tps` into the same column (both are decode t/s on the
    /// lane, and both calibrate the predictor - failed HTTP probes write
    /// 0.0, which the predictor's positivity filter drops). History for
    /// deleted models is included - callers join `get_model` for sizes
    /// and skip what is gone.
    /// Every `bench_history` row with a decode-rate reading, oldest first.
    /// Engine updates prune old `engines` rows, so retired tags survive only
    /// here; calibration falls back to this when the active lane is empty.
    pub fn bench_history_all(&self) -> CoreResult<Vec<BenchHistoryLaneRow>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT model, tg_tokens_per_sec FROM bench_history \
             WHERE tg_tokens_per_sec IS NOT NULL ORDER BY ts ASC",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok(BenchHistoryLaneRow {
                model: r.get(0)?,
                tg_tokens_per_sec: r.get(1)?,
            })
        })?;
        Ok(rows.collect::<Result<Vec<_>, _>>()?)
    }

    pub fn bench_history_for_lane(&self, engine_tag: &str) -> CoreResult<Vec<BenchHistoryLaneRow>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT model, tg_tokens_per_sec FROM bench_history \
             WHERE engine_tag = ?1 AND tg_tokens_per_sec IS NOT NULL \
             ORDER BY ts ASC",
        )?;
        let rows = stmt.query_map([engine_tag], |r| {
            Ok(BenchHistoryLaneRow {
                model: r.get(0)?,
                tg_tokens_per_sec: r.get(1)?,
            })
        })?;
        rows.collect::<Result<Vec<_>, _>>().map_err(CoreError::from)
    }

    /// The engine that serves chat traffic: the holder of the SERVING
    /// slot - the one active row whose kind is a serving kind. The
    /// sd.cpp lane keeps its own active row in its own slot and is NOT
    /// this slot. A [lazy] audio engine never holds this slot. A row
    /// whose kind string this binary cannot parse is treated as absent;
    /// healing picks a known lane.
    pub fn active_engine(&self) -> CoreResult<Option<EngineRow>> {
        let mut stmt = self.conn.prepare_cached(&format!(
            "SELECT tag, asset, sha256, installed_at, active, manifest, kind FROM engines WHERE active = 1 AND kind IN ({})",
            EngineKind::SERVING_LANE_KINDS_SQL
        ))?;
        let mut rows = stmt.query([])?;
        while let Some(r) = rows.next()? {
            match read_engine_row(r)? {
                EngineRowRead::Known(row) => return Ok(Some(row)),
                // An active row the binary cannot parse is treated as
                // absent: heal_active_engine then claims the slot for
                // the newest known serving lane instead of bricking
                // boot. The row itself is never touched - a newer
                // binary parses it again.
                EngineRowRead::UnknownKind { tag, kind } => tracing::warn!(
                    tag = %tag,
                    kind = %kind,
                    "active engine row kind unknown to this binary - treated as absent, healing picks a known lane"
                ),
            }
        }
        Ok(None)
    }

    /// The active row of ONE slot: the serving slot when `kind` is a
    /// serving kind, the kind's own slot otherwise. The serving kinds
    /// share their slot, so at most one of them answers; a kind that
    /// owns its slot answers independently of the serving slot.
    pub fn active_engine_of_kind(&self, kind: EngineKind) -> CoreResult<Option<EngineRow>> {
        let mut stmt = self
            .conn
            .prepare_cached("SELECT tag, asset, sha256, installed_at, active, manifest, kind FROM engines WHERE active = 1 AND kind = ?1")?;
        let mut rows = stmt.query(params![kind.as_str()])?;
        while let Some(r) = rows.next()? {
            // The per-slot index caps a slot at one active row, so the
            // loop answers on its first hit; a row this binary cannot
            // parse never matches a known kind's name and reads as
            // absent here too.
            if let EngineRowRead::Known(row) = read_engine_row(r)? {
                return Ok(Some(row));
            }
        }
        Ok(None)
    }

    pub fn list_engines(&self) -> CoreResult<Vec<EngineRow>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT tag, asset, sha256, installed_at, active, manifest, kind FROM engines ORDER BY installed_at DESC, rowid DESC",
        )?;
        let mut rows = stmt.query([])?;
        let mut engines = Vec::new();
        while let Some(r) = rows.next()? {
            match read_engine_row(r)? {
                EngineRowRead::Known(row) => engines.push(row),
                EngineRowRead::UnknownKind { tag, kind } => tracing::warn!(
                    tag = %tag,
                    kind = %kind,
                    "engine row kind unknown to this binary - quarantined until upgrade"
                ),
            }
        }
        Ok(engines)
    }

    /// Roster rows whose kind this binary cannot parse, as `(tag, kind
    /// text)` pairs, for surfaces that teach the upgrade path (doctor).
    /// The rows stay untouched in the store and parse again under a
    /// newer binary - quarantine is read-side only.
    pub fn unknown_kind_engine_rows(&self) -> CoreResult<Vec<(String, String)>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT tag, asset, sha256, installed_at, active, manifest, kind FROM engines ORDER BY installed_at DESC, rowid DESC",
        )?;
        let mut rows = stmt.query([])?;
        let mut quarantined = Vec::new();
        while let Some(r) = rows.next()? {
            if let EngineRowRead::UnknownKind { tag, kind } = read_engine_row(r)? {
                quarantined.push((tag, kind));
            }
        }
        Ok(quarantined)
    }

    pub fn delete_engine(&self, tag: &str) -> CoreResult<()> {
        self.conn
            .execute("DELETE FROM engines WHERE tag = ?1", params![tag])?;
        Ok(())
    }

    /// Persist engine-advertised output modalities for a model row
    /// (e.g. `["decisions"]` from llama-server's `architecture`
    /// object). Overwrites on every child confirmation - the child is
    /// the source of truth, the store is the cache.
    pub fn set_model_modalities(&self, model: &str, modalities: &[String]) -> CoreResult<()> {
        let json =
            serde_json::to_string(modalities).map_err(|e| CoreError::Catalog(e.to_string()))?;
        self.conn.execute(
            "INSERT INTO model_modalities(model, modalities, seen_at) VALUES (?1, ?2, ?3)
             ON CONFLICT(model) DO UPDATE SET modalities = ?2, seen_at = ?3",
            params![model, json, unix_now()],
        )?;
        Ok(())
    }

    /// Cached modalities for a model, `None` when no running child has
    /// advertised them yet.
    pub fn model_modalities(&self, model: &str) -> CoreResult<Option<Vec<String>>> {
        let row: Result<String, rusqlite::Error> = self.conn.query_row(
            "SELECT modalities FROM model_modalities WHERE model = ?1",
            params![model],
            |r| r.get(0),
        );
        let json: Option<String> = match row {
            Ok(j) => Some(j),
            Err(rusqlite::Error::QueryReturnedNoRows) => None,
            Err(other) => return Err(other.into()),
        };
        json.map(|j| serde_json::from_str(&j).map_err(|e| CoreError::Catalog(e.to_string())))
            .transpose()
    }

    /// The whole modalities cache in one read (model -> modalities),
    /// for listing surfaces.
    pub fn all_model_modalities(&self) -> CoreResult<Vec<(String, Vec<String>)>> {
        self.conn
            .prepare_cached("SELECT model, modalities FROM model_modalities")?
            .query_map([], |r| {
                let model: String = r.get(0)?;
                let json: String = r.get(1)?;
                Ok((model, json))
            })?
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .map(|(model, json)| {
                serde_json::from_str(&json)
                    .map(|modalities| (model, modalities))
                    .map_err(|e| CoreError::Catalog(e.to_string()))
            })
            .collect()
    }

    pub fn upsert_model(&self, m: &ModelRow) -> CoreResult<()> {
        // `#N` is the internal replica-key separator (supervisor B1):
        // a model literally named `x#2` would collide with replica keys.
        if m.name.contains('#') {
            return Err(CoreError::Catalog(format!(
                "model name {:?} contains '#', which is reserved for replica keys \
                 (supervisor `model#N`); rename the model",
                m.name
            )));
        }
        // A GGUF with architecture `clip` is a vision projector: it can only
        // ride as a model's `mmproj` sidecar. Registered as weights, such a
        // row costs every request the admission wait and a spawn that dies at
        // load with `CLIP cannot be used as main model`. The safetensors
        // image-embedding lane spells its class `CLIPModel` - a different
        // string, which keeps loading.
        if m.arch
            .as_deref()
            .is_some_and(|a| a.eq_ignore_ascii_case("clip"))
        {
            return Err(CoreError::Catalog(format!(
                "{:?} is a vision projector (GGUF architecture `clip`), not model weights; \
                 attach it with `blazar mmproj <model> <mmproj.gguf path>`",
                m.path
            )));
        }
        // `last_used_at = 0` means "never went resident"; a freshly
        // pulled model starts aged at its pull stamp so it is never
        // instantly "unused" (same semantics the v8->v9 migration
        // backfills for pre-existing rows).
        let last_used_at = if m.last_used_at == 0 {
            m.pulled_at
        } else {
            m.last_used_at
        };
        self.conn.execute(
            "INSERT INTO models (name, repo, quant, path, bytes, sha256, mmproj_path, components,
                                 shards, arch, params, ctx_train, pulled_at, last_used_at, license)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15)
             ON CONFLICT(name) DO UPDATE SET
               repo = excluded.repo, quant = excluded.quant, path = excluded.path,
               bytes = excluded.bytes, sha256 = excluded.sha256,
               mmproj_path = excluded.mmproj_path, components = excluded.components,
               shards = excluded.shards,
               arch = excluded.arch, params = excluded.params,
               ctx_train = excluded.ctx_train, pulled_at = excluded.pulled_at,
               last_used_at = excluded.last_used_at, license = excluded.license",
            params![
                m.name,
                m.repo,
                m.quant,
                m.path,
                m.bytes,
                m.sha256,
                m.mmproj_path,
                serde_json::to_string(&m.components)
                    .map_err(|e| CoreError::Catalog(e.to_string()))?,
                m.shards,
                m.arch,
                m.params,
                m.ctx_train,
                m.pulled_at,
                last_used_at,
                m.license
            ],
        )?;
        Ok(())
    }

    pub fn get_model(&self, name: &str) -> CoreResult<Option<ModelRow>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT name, repo, quant, path, bytes, sha256, mmproj_path, components, shards, arch,
                    params, ctx_train, pulled_at, last_used_at, license
             FROM models WHERE name = ?1",
        )?;
        let mut rows = stmt.query(params![name])?;
        if let Some(r) = rows.next()? {
            return Ok(Some(model_from_row(r)?));
        }
        Ok(None)
    }

    pub fn list_models(&self) -> CoreResult<Vec<ModelRow>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT name, repo, quant, path, bytes, sha256, mmproj_path, components, shards, arch,
                    params, ctx_train, pulled_at, last_used_at, license
             FROM models ORDER BY name",
        )?;
        let rows = stmt.query_map([], model_from_row)?;
        Ok(rows.collect::<Result<Vec<_>, _>>()?)
    }

    /// Stamp `last_used_at = now` for a model going resident (spawn
    /// admission touch). Returns whether a row was updated - false is a
    /// caller-side curiosity (name vanished mid-flight), not an error.
    pub fn touch_model_used(&self, name: &str) -> CoreResult<bool> {
        let n = self.conn.execute(
            "UPDATE models SET last_used_at = ?2 WHERE name = ?1",
            params![name, unix_now()],
        )?;
        Ok(n > 0)
    }

    /// Map a user-supplied model name onto a store row for ollama
    /// migrants: exact match first, then a `model:tag` -> `model-tag`
    /// `:`->`-` swap, then a quant-tag fold (`model:tag-q4_K_M` ->
    /// `model-tag`). Returns the input unchanged when nothing matches,
    /// so callers keep their own not-found error text (fail loud, no
    /// hidden rewrite). Shared rule for the CLI boundary and the
    /// gateway's `ensure` path; `pull` never uses it (its colon is the
    /// `owner/repo:QUANT` separator).
    ///
    /// Ollama-migrant names carry a quant tag (`qwen3.5:9b-q4_K_M`).
    /// The plain colon-swap misses (no row ends in the tag), so as a
    /// LAST resort the ladder strips a trailing quant token from the
    /// swapped form and retries the exact row. The strip only fires
    /// after every exact form missed - a row that genuinely ends in a
    /// quant token is found before the strip can rewrite it, and an
    /// ambiguity beyond the strip stays the caller's error (this fn
    /// resolves, it never guesses between rows).
    pub fn resolve_model_name(&self, name: &str) -> String {
        if !name.contains(':') {
            return name.to_string();
        }
        let hit = |n: &str| self.get_model(n).is_ok_and(|r| r.is_some());
        if hit(name) {
            return name.to_string();
        }
        let swapped = name.replace(':', "-");
        if hit(&swapped) {
            return swapped;
        }
        // Ollama migrant names carry the quant as a suffix tag
        // (`qwen3.5:9b-q4_K_M`); when no row keeps that suffix, fold the
        // tag away and try the bare stem. The strip only fires after
        // every exact form missed - a row genuinely ending in a quant
        // token is found by the arms above before this can rewrite it,
        // and unknown tails (e.g. `latest`) never strip, so ambiguity
        // beyond the fold stays the caller's error to raise.
        if let Some(stem) = strip_quant_tag(&swapped).filter(|stem| hit(stem)) {
            return stem;
        }
        name.to_string()
    }

    pub fn delete_model(&self, name: &str) -> CoreResult<bool> {
        Ok(self
            .conn
            .execute("DELETE FROM models WHERE name = ?1", params![name])?
            == 1)
    }

    pub fn upsert_profile(&self, p: &ProfileRow) -> CoreResult<()> {
        self.conn.execute(
            "INSERT INTO profiles (model_name, engine_tag, args_hash, args_json, benchmark_json, updated_at)
             VALUES (?1,?2,?3,?4,?5,?6)
             ON CONFLICT(model_name, engine_tag) DO UPDATE SET
               args_hash = excluded.args_hash, args_json = excluded.args_json,
               benchmark_json = excluded.benchmark_json, updated_at = excluded.updated_at",
            params![p.model_name, p.engine_tag, p.args_hash, p.args_json, p.benchmark_json, p.updated_at],
        )?;
        Ok(())
    }

    pub fn get_profile(&self, model: &str, engine_tag: &str) -> CoreResult<Option<ProfileRow>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT model_name, engine_tag, args_hash, args_json, benchmark_json, updated_at
             FROM profiles WHERE model_name = ?1 AND engine_tag = ?2",
        )?;
        let mut rows = stmt.query(params![model, engine_tag])?;
        if let Some(r) = rows.next()? {
            return Ok(Some(ProfileRow {
                model_name: r.get(0)?,
                engine_tag: r.get(1)?,
                args_hash: r.get(2)?,
                args_json: r.get(3)?,
                benchmark_json: r.get(4)?,
                updated_at: r.get(5)?,
            }));
        }
        Ok(None)
    }

    /// Remove a model's tuned profile row for a lane. The A/B runner
    /// uses this to restore the pre-experiment state on lanes that had
    /// NO tuned profile (baseline = compiled defaults): restore is
    /// delete-when-absent, upsert-when-present - never a placeholder
    /// row that would masquerade as a tuned profile.
    pub fn delete_profile(&self, model: &str, engine_tag: &str) -> CoreResult<()> {
        self.conn.execute(
            "DELETE FROM profiles WHERE model_name = ?1 AND engine_tag = ?2",
            params![model, engine_tag],
        )?;
        Ok(())
    }

    /// Upsert one spec-race receipt. Keyed (model, `engine_tag`, mode):
    /// the latest measurement of a mode replaces the previous one - a
    /// receipt is "current truth for this hardware", not an audit log.
    /// `prov` carries the provenance axes (hw fingerprint, exact knobs,
    /// tuned flag, repetitions) that make the receipt trustworthy.
    /// Persist one pool-member operator override row (v20). Plain
    /// tuples on purpose: the core store cannot see gateway types, so
    /// the gateway converts to/from `MemberOps` at its edges.
    pub fn put_pool_op(
        &self,
        key: &str,
        drained: bool,
        drained_until_unix: Option<i64>,
        pinned: bool,
    ) -> CoreResult<()> {
        self.conn.execute(
            "INSERT INTO pools_ops (key, drained, drained_until, pinned)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(key) DO UPDATE SET
                  drained = excluded.drained,
                  drained_until = excluded.drained_until,
                  pinned = excluded.pinned",
            params![key, drained, drained_until_unix, pinned],
        )?;
        Ok(())
    }

    /// Remove one pool-member override row (undrain/unpin back to
    /// defaults).
    pub fn clear_pool_op(&self, key: &str) -> CoreResult<()> {
        self.conn
            .execute("DELETE FROM pools_ops WHERE key = ?1", params![key])?;
        Ok(())
    }

    /// All persisted pool-member overrides: `(key, drained,
    /// drained_until unix secs, pinned)`. Expired-deadline filtering
    /// and instant conversion live in the gateway (clock semantics
    /// are a gateway concern).
    #[allow(clippy::type_complexity)] // one row tuple: (key, drained, deadline_unix, pinned)
    pub fn load_pool_ops(&self) -> CoreResult<Vec<(String, bool, Option<i64>, bool)>> {
        let mut stmt = self
            .conn
            .prepare_cached("SELECT key, drained, drained_until, pinned FROM pools_ops")?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, i64>(1)? != 0,
                r.get::<_, Option<i64>>(2)?,
                r.get::<_, i64>(3)? != 0,
            ))
        })?;
        rows.collect::<Result<Vec<_>, _>>().map_err(CoreError::from)
    }

    /// Persist one pool cache-affinity row (v21): which member served
    /// the opener hashed by `key`, at unix `at_unix`. Plain tuples on
    /// purpose - the gateway owns clock and TTL semantics.
    pub fn put_pool_affinity(&self, key: &str, effective: &str, at_unix: i64) -> CoreResult<()> {
        self.conn.execute(
            "INSERT INTO pools_affinity (key, effective, at_unix)
             VALUES (?1, ?2, ?3)
             ON CONFLICT(key) DO UPDATE SET
                  effective = excluded.effective,
                  at_unix = excluded.at_unix",
            params![key, effective, at_unix],
        )?;
        Ok(())
    }

    /// Remove one pool cache-affinity row (expired at boot, or its
    /// pool vanished from the config).
    pub fn clear_pool_affinity(&self, key: &str) -> CoreResult<()> {
        self.conn
            .execute("DELETE FROM pools_affinity WHERE key = ?1", params![key])?;
        Ok(())
    }

    /// All persisted pool cache-affinity rows: `(key, effective,
    /// at_unix)`. TTL freshness checks and instant conversion live in
    /// the gateway.
    pub fn load_pool_affinity(&self) -> CoreResult<Vec<(String, String, i64)>> {
        let mut stmt = self
            .conn
            .prepare_cached("SELECT key, effective, at_unix FROM pools_affinity")?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, i64>(2)?,
            ))
        })?;
        rows.collect::<Result<Vec<_>, _>>().map_err(CoreError::from)
    }

    /// Replace the whole rolling-window event log (v22) in one
    /// transaction: the gateway snapshots both windows at graceful
    /// shutdown and hands them over as `(pool, kind, member, at_unix)`
    /// tuples. Bulk-replace (not per-event writes) keeps the request
    /// path free of store traffic.
    pub fn replace_pool_windows(
        &self,
        rows: &[(String, String, Option<String>, i64)],
    ) -> CoreResult<()> {
        let tx = self.conn.unchecked_transaction()?;
        tx.execute("DELETE FROM pools_window_events", [])?;
        {
            let mut stmt = tx.prepare_cached(
                "INSERT INTO pools_window_events (pool, kind, member, at_unix)
                 VALUES (?1, ?2, ?3, ?4)",
            )?;
            for (pool, kind, member, at_unix) in rows {
                stmt.execute(params![pool, kind, member, at_unix])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// All persisted window events ordered oldest-first: `(pool, kind,
    /// member, at_unix)`. Age pruning and instant conversion live in
    /// the gateway.
    /// Plain tuples on purpose - core cannot see gateway types; the
    /// window maps are rebuilt gateway-side from these rows.
    #[allow(clippy::type_complexity)]
    pub fn load_pool_windows(&self) -> CoreResult<Vec<(String, String, Option<String>, i64)>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT pool, kind, member, at_unix FROM pools_window_events
             ORDER BY at_unix ASC",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, Option<String>>(2)?,
                r.get::<_, i64>(3)?,
            ))
        })?;
        rows.collect::<Result<Vec<_>, _>>().map_err(CoreError::from)
    }

    pub fn put_spec_receipt(
        &self,
        model: &str,
        engine_tag: &str,
        mode: &str,
        tok_per_s: f64,
        dense_tps: f64,
        prov: &SpecProvenance<'_>,
    ) -> CoreResult<()> {
        let ratio = if dense_tps > 0.0 {
            tok_per_s / dense_tps
        } else {
            0.0
        };
        self.conn.execute(
            "INSERT INTO spec_receipts
                 (model, engine_tag, mode, tok_per_s, dense_tps, ratio, measured_at,
                  hw_fingerprint, spec_params, tuned, reps)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
             ON CONFLICT(model, engine_tag, mode) DO UPDATE SET
                  tok_per_s      = excluded.tok_per_s,
                  dense_tps      = excluded.dense_tps,
                  ratio          = excluded.ratio,
                  measured_at    = excluded.measured_at,
                  hw_fingerprint = excluded.hw_fingerprint,
                  spec_params    = excluded.spec_params,
                  tuned          = excluded.tuned,
                  reps           = excluded.reps",
            params![
                model,
                engine_tag,
                mode,
                tok_per_s,
                dense_tps,
                ratio,
                unix_now(),
                prov.hw_fingerprint,
                prov.spec_params,
                i64::from(prov.tuned),
                prov.reps
            ],
        )?;
        Ok(())
    }

    /// All spec-race receipts for one model on one engine lane.
    pub fn list_spec_receipts(
        &self,
        model: &str,
        engine_tag: &str,
    ) -> CoreResult<Vec<SpecReceiptRow>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT model, engine_tag, mode, tok_per_s, dense_tps, ratio, measured_at,
                    hw_fingerprint, spec_params, tuned, reps
             FROM spec_receipts WHERE model = ?1 AND engine_tag = ?2
             ORDER BY ratio DESC",
        )?;
        let rows = stmt.query_map(params![model, engine_tag], |r| {
            Ok(SpecReceiptRow {
                model: r.get(0)?,
                engine_tag: r.get(1)?,
                mode: r.get(2)?,
                tok_per_s: r.get(3)?,
                dense_tps: r.get(4)?,
                ratio: r.get(5)?,
                measured_at: r.get(6)?,
                hw_fingerprint: r.get(7)?,
                spec_params: r.get(8)?,
                tuned: r.get::<_, i64>(9)? != 0,
                reps: r.get(10)?,
            })
        })?;
        rows.collect::<Result<Vec<_>, _>>().map_err(CoreError::from)
    }

    /// Record the winning slot shape of a `blazar tune --slots` race.
    /// One row per (model, engine, hardware, stream count): a re-race
    /// on the same axes replaces the number.
    pub fn put_shape_receipt(&self, row: &ShapeReceiptRow) -> CoreResult<()> {
        self.conn.execute(
            "INSERT INTO shape_receipts
                 (model, engine_tag, hw_fingerprint, clients, slots,
                  agg_tok_per_s, per_stream_tok_per_s, ctx, measured_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
             ON CONFLICT (model, engine_tag, hw_fingerprint, clients) DO UPDATE SET
                 slots = excluded.slots,
                 agg_tok_per_s = excluded.agg_tok_per_s,
                 per_stream_tok_per_s = excluded.per_stream_tok_per_s,
                 ctx = excluded.ctx,
                 measured_at = excluded.measured_at",
            params![
                row.model,
                row.engine_tag,
                row.hw_fingerprint,
                row.clients,
                row.slots,
                row.agg_tok_per_s,
                row.per_stream_tok_per_s,
                row.ctx,
                row.measured_at,
            ],
        )?;
        Ok(())
    }

    /// Every slot-shape receipt a model holds on an engine lane, most
    /// streams first. Callers match `hw_fingerprint` against the live
    /// hardware themselves - a shape measured elsewhere is not evidence.
    pub fn list_shape_receipts(
        &self,
        model: &str,
        engine_tag: &str,
    ) -> CoreResult<Vec<ShapeReceiptRow>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT model, engine_tag, hw_fingerprint, clients, slots,
                    agg_tok_per_s, per_stream_tok_per_s, ctx, measured_at
             FROM shape_receipts WHERE model = ?1 AND engine_tag = ?2
             ORDER BY clients DESC, agg_tok_per_s DESC",
        )?;
        let rows = stmt.query_map(params![model, engine_tag], |r| {
            Ok(ShapeReceiptRow {
                model: r.get(0)?,
                engine_tag: r.get(1)?,
                hw_fingerprint: r.get(2)?,
                clients: r.get(3)?,
                slots: r.get(4)?,
                agg_tok_per_s: r.get(5)?,
                per_stream_tok_per_s: r.get(6)?,
                ctx: r.get(7)?,
                measured_at: r.get(8)?,
            })
        })?;
        rows.collect::<Result<Vec<_>, _>>().map_err(CoreError::from)
    }

    /// Add one per-model usage delta into the daily rollup (upsert
    /// accumulates: the gateway flushes in-memory buckets here).
    pub fn add_usage_delta(&self, day: i64, model: &str, delta: &UsageDelta) -> CoreResult<()> {
        let UsageDelta {
            in_tokens,
            out_tokens,
            cached_tokens,
            requests,
            gen_secs,
            ttft_count,
            ttft_ms_total,
        } = *delta;
        self.conn.execute(
            "INSERT INTO usage_daily (day, model, in_tokens, out_tokens, cached_tokens, requests, gen_secs, ttft_count, ttft_ms_total)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
             ON CONFLICT(day, model) DO UPDATE SET
                 in_tokens     = in_tokens + excluded.in_tokens,
                 out_tokens    = out_tokens + excluded.out_tokens,
                 cached_tokens = cached_tokens + excluded.cached_tokens,
                 requests      = requests + excluded.requests,
                 gen_secs      = gen_secs + excluded.gen_secs,
                 ttft_count    = ttft_count + excluded.ttft_count,
                 ttft_ms_total = ttft_ms_total + excluded.ttft_ms_total",
            params![
                day,
                model,
                in_tokens,
                out_tokens,
                cached_tokens,
                requests,
                gen_secs,
                ttft_count,
                ttft_ms_total
            ],
        )?;
        Ok(())
    }

    /// Usage rollups for the last `days` days, oldest first.
    pub fn list_usage_days(&self, days: i64) -> CoreResult<Vec<UsageDayRow>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT day, model, in_tokens, out_tokens, cached_tokens, requests, gen_secs, ttft_count, ttft_ms_total
             FROM usage_daily WHERE day >= strftime('%Y%m%d', 'now', ?1)
             ORDER BY day, model",
        )?;
        let rows = stmt.query_map(params![format!("-{days} days")], |r| {
            Ok(UsageDayRow {
                day: r.get(0)?,
                model: r.get(1)?,
                in_tokens: r.get(2)?,
                out_tokens: r.get(3)?,
                cached_tokens: r.get(4)?,
                requests: r.get(5)?,
                gen_secs: r.get(6)?,
                ttft_count: r.get(7)?,
                ttft_ms_total: r.get(8)?,
            })
        })?;
        rows.collect::<Result<Vec<_>, _>>().map_err(CoreError::from)
    }

    /// Batch upsert of per-model workload-kind counts into the daily
    /// mix table. Same accumulate-on-conflict contract as
    /// [`Self::add_usage_delta`]: the gateway flushes in-memory
    /// buckets here, so a retried flush must add, never overwrite.
    pub fn add_usage_workload_deltas(
        &self,
        batch: &[(i64, String, String, i64)],
    ) -> CoreResult<()> {
        let tx = self.conn.unchecked_transaction()?;
        {
            let mut stmt = tx.prepare_cached(
                "INSERT INTO usage_workload (day, model, kind, requests)
                 VALUES (?1, ?2, ?3, ?4)
                 ON CONFLICT(day, model, kind) DO UPDATE SET
                     requests = requests + excluded.requests",
            )?;
            for (day, model, kind, requests) in batch {
                stmt.execute(params![day, model, kind, requests])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// Per-model workload-kind mix for the last `days` days, oldest
    /// first. The routing derivation's evidence base (thin evidence =
    /// no derivation, never a guessed mix).
    pub fn list_usage_workload(&self, days: i64) -> CoreResult<Vec<UsageWorkloadRow>> {
        self.usage_workload_where(None, days)
    }

    /// One model's workload-kind mix for the last `days` days. What the
    /// per-model routing derivation reads: a lane prediction needs this
    /// model's mix only, so it must not scan every model's rows to
    /// learn it.
    pub fn usage_workload_for(&self, model: &str, days: i64) -> CoreResult<Vec<UsageWorkloadRow>> {
        self.usage_workload_where(Some(model), days)
    }

    /// `model = None` reads every model's rows (the autotune evidence
    /// sweep); `Some` narrows the same window to one model.
    fn usage_workload_where(
        &self,
        model: Option<&str>,
        days: i64,
    ) -> CoreResult<Vec<UsageWorkloadRow>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT day, model, kind, requests
             FROM usage_workload
             WHERE day >= strftime('%Y%m%d', 'now', ?1)
               AND (?2 IS NULL OR model = ?2)
             ORDER BY day, model, kind",
        )?;
        let rows = stmt.query_map(params![format!("-{days} days"), model], |r| {
            Ok(UsageWorkloadRow {
                day: r.get(0)?,
                model: r.get(1)?,
                kind: r.get(2)?,
                requests: r.get(3)?,
            })
        })?;
        rows.collect::<Result<Vec<_>, _>>().map_err(CoreError::from)
    }

    #[allow(clippy::too_many_arguments)] // flat row mirror, not logic
    pub fn add_lora(
        &self,
        model_name: &str,
        path: &str,
        scale: f64,
        sha256: Option<&str>,
    ) -> CoreResult<i64> {
        self.conn.execute(
            "INSERT INTO loras (model_name, path, scale, sha256) VALUES (?1, ?2, ?3, ?4)",
            params![model_name, path, scale, sha256],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    pub fn delete_lora(&self, id: i64) -> CoreResult<bool> {
        Ok(self
            .conn
            .execute("DELETE FROM loras WHERE id = ?1", params![id])?
            == 1)
    }

    pub fn list_loras(&self, model_name: Option<&str>) -> CoreResult<Vec<LoraRow>> {
        let (sql, binds): (&str, Vec<&str>) = match model_name {
            Some(m) => (
                "SELECT id, model_name, path, scale, sha256 FROM loras WHERE model_name = ?1 ORDER BY id",
                vec![m],
            ),
            None => (
                "SELECT id, model_name, path, scale, sha256 FROM loras ORDER BY id",
                vec![],
            ),
        };
        let mut stmt = self.conn.prepare_cached(sql)?;
        let rows = stmt.query_map(rusqlite::params_from_iter(binds.iter()), |r| {
            Ok(LoraRow {
                id: r.get(0)?,
                model_name: r.get(1)?,
                path: r.get(2)?,
                scale: r.get(3)?,
                sha256: r.get(4)?,
            })
        })?;
        Ok(rows.collect::<Result<Vec<_>, _>>()?)
    }

    /// Today's (or any day's) per-key counters, for `/api/keys` + budgets.
    pub fn key_usage(&self, day: &str) -> CoreResult<Vec<KeyUsageRow>> {
        let mut stmt = self
            .conn
            .prepare_cached("SELECT day, name, requests, tokens FROM key_usage WHERE day = ?1")?;
        let rows = stmt.query_map(rusqlite::params![day], |r| {
            Ok(KeyUsageRow {
                day: r.get(0)?,
                name: r.get(1)?,
                requests: r.get(2)?,
                tokens: r.get(3)?,
            })
        })?;
        Ok(rows.collect::<Result<Vec<_>, _>>()?)
    }

    /// Append a bench measurement (tune --search winner, engine gates).
    pub fn record_bench(
        &self,
        engine_tag: &str,
        model: &str,
        tg: f64,
        pp: f64,
        ctx: i64,
    ) -> CoreResult<()> {
        self.record_bench_with_axes(engine_tag, model, tg, pp, ctx, &EvidenceAxes::default())
    }

    /// v13 axes-bearing variant of [`record_bench`].
    pub fn record_bench_with_axes(
        &self,
        engine_tag: &str,
        model: &str,
        tg: f64,
        pp: f64,
        ctx: i64,
        axes: &EvidenceAxes,
    ) -> CoreResult<()> {
        self.conn.execute(
            "INSERT INTO bench_history (ts, engine_tag, model, tg_tokens_per_sec, pp_tokens_per_sec, ctx, quant, hw_fingerprint) \
             VALUES (unixepoch(), ?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            rusqlite::params![engine_tag, model, tg, pp, ctx, axes.quant, axes.hw_fingerprint],
        )?;
        Ok(())
    }

    /// One HTTP-lane probe outcome. `tg_tokens_per_sec` mirrors
    /// `gen_tps` so the latest-bench readers stay meaningful across
    /// lanes; the kind + detail columns carry what the llama-bench row
    /// never had (dialect, probe parameters, TTFT).
    pub fn record_http_bench(&self, rec: &HttpBenchRecord) -> CoreResult<()> {
        self.record_http_bench_with_axes(rec, &EvidenceAxes::default())
    }

    /// v13 axes-bearing variant of [`record_http_bench`].
    pub fn record_http_bench_with_axes(
        &self,
        rec: &HttpBenchRecord,
        axes: &EvidenceAxes,
    ) -> CoreResult<()> {
        self.conn.execute(
            "INSERT INTO bench_history \
             (ts, engine_tag, model, tg_tokens_per_sec, pp_tokens_per_sec, ctx, \
              kind, ttft_ms, gen_tps, prompt_tps, images_per_sec, detail, quant, hw_fingerprint) \
             VALUES (unixepoch(), ?1, ?2, ?3, 0, 0, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
            rusqlite::params![
                rec.engine_tag,
                rec.model,
                rec.gen_tps.unwrap_or(0.0),
                rec.kind,
                rec.ttft_ms,
                rec.gen_tps,
                rec.prompt_tps,
                rec.images_per_sec,
                rec.detail_json,
                axes.quant,
                axes.hw_fingerprint,
            ],
        )?;
        Ok(())
    }

    /// The single most recent bench row overall (engine gate baseline).
    pub fn latest_bench_by_time(&self) -> CoreResult<Option<(String, f64, String)>> {
        let mut stmt = self
            .conn
            .prepare_cached("SELECT engine_tag, tg_tokens_per_sec, model FROM bench_history ORDER BY id DESC LIMIT 1")?;
        let mut rows = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?;
        Ok(rows.next().transpose()?)
    }

    /// Most recent bench row per model: `engine_tag`, `tg` t/s, `model`.
    pub fn latest_benches(&self) -> CoreResult<Vec<(String, f64, String)>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT engine_tag, tg_tokens_per_sec, model FROM bench_history b \
             WHERE id = (SELECT MAX(id) FROM bench_history b2 WHERE b2.model = b.model) \
             ORDER BY model",
        )?;
        let rows = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?;
        Ok(rows.collect::<Result<Vec<_>, _>>()?)
    }

    /// Merge one day's counters for a batch of keys into the store
    /// (monotonic high-water mark, not an overwrite). The gateway holds
    /// live absolute counters and flushes the whole day-state behind -
    /// but a flush must never SHRINK a persisted row: a gateway that
    /// booted through a store outage comes back zero-based
    /// (`KeysLimiter::loaded` degrades instead of blocking boot), and
    /// its first successful flush would erase the day's already
    /// persisted baseline, resetting the daily token budget mid-day
    /// (quota bypass). Within one (day, key) the counters only ever
    /// grow, so `MAX()` is exact, not a heuristic. One transaction per
    /// batch.
    pub fn set_key_usage_day(&self, day: &str, rows: &[(String, u64, u64)]) -> CoreResult<()> {
        let tx = self.conn.unchecked_transaction()?;
        for (name, requests, tokens) in rows {
            tx.execute(
                "INSERT INTO key_usage (day, name, requests, tokens) VALUES (?1, ?2, ?3, ?4)
                 ON CONFLICT (day, name) DO UPDATE SET
                     requests = MAX(requests, excluded.requests),
                     tokens   = MAX(tokens, excluded.tokens)",
                rusqlite::params![
                    day,
                    name,
                    i64::try_from(*requests).unwrap_or(i64::MAX),
                    i64::try_from(*tokens).unwrap_or(i64::MAX)
                ],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    /// Add a whole flush-batch of per-model usage deltas in ONE
    /// transaction - the gateway's meter hands every drained bucket
    /// here per tick. All-or-nothing on purpose: a mid-batch failure
    /// must leave the day-rows untouched so the caller can requeue the
    /// entire batch and retry next tick without double-counting.
    pub fn add_usage_deltas(&self, batch: &[(i64, String, UsageDelta)]) -> CoreResult<()> {
        let tx = self.conn.unchecked_transaction()?;
        for (day, model, delta) in batch {
            let UsageDelta {
                in_tokens,
                out_tokens,
                cached_tokens,
                requests,
                gen_secs,
                ttft_count,
                ttft_ms_total,
            } = *delta;
            tx.execute(
                "INSERT INTO usage_daily (day, model, in_tokens, out_tokens, cached_tokens, requests, gen_secs, ttft_count, ttft_ms_total)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
                 ON CONFLICT(day, model) DO UPDATE SET
                     in_tokens     = in_tokens + excluded.in_tokens,
                     out_tokens    = out_tokens + excluded.out_tokens,
                     cached_tokens = cached_tokens + excluded.cached_tokens,
                     requests      = requests + excluded.requests,
                     gen_secs      = gen_secs + excluded.gen_secs,
                     ttft_count    = ttft_count + excluded.ttft_count,
                     ttft_ms_total = ttft_ms_total + excluded.ttft_ms_total",
                params![
                    day,
                    model,
                    in_tokens,
                    out_tokens,
                    cached_tokens,
                    requests,
                    gen_secs,
                    ttft_count,
                    ttft_ms_total
                ],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    // the columns of optimization_experiments, one param each:
    // bundling a struct here buys nothing over the row it becomes
    #[allow(clippy::too_many_arguments)]
    /// Register one optimization experiment (immutable identity row)
    /// and return its id. Lifecycle NEVER mutates this row -
    /// measurements and transitions land in the append-only
    /// [`Store::append_measurement`] / [`Store::append_event`] tables,
    /// so the audit trail reads as history, not as final state.
    pub fn insert_experiment(
        &self,
        model: &str,
        engine_tag: &str,
        hw_fingerprint: Option<&str>,
        quant: Option<&str>,
        config_json: &str,
        profile_hash: &str,
        objective: &str,
    ) -> CoreResult<i64> {
        self.conn.execute(
            "INSERT INTO optimization_experiments
                 (created_at, model, engine_tag, hw_fingerprint, quant, config_json, profile_hash, objective)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                unix_now(),
                model,
                engine_tag,
                hw_fingerprint,
                quant,
                config_json,
                profile_hash,
                objective
            ],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    /// Append one raw measurement to an experiment (bench grid, gateway
    /// drive, quality probe - `kind` says which; `metrics_json` is the
    /// verbatim numbers).
    pub fn append_measurement(
        &self,
        experiment_id: i64,
        kind: &str,
        metrics_json: &str,
    ) -> CoreResult<()> {
        self.conn.execute(
            "INSERT INTO optimization_measurements (experiment_id, ts, kind, metrics_json)
             VALUES (?1, ?2, ?3, ?4)",
            params![experiment_id, unix_now(), kind, metrics_json],
        )?;
        Ok(())
    }

    /// Append one lifecycle transition (`measured` | `adopted` |
    /// `rolled-back` | `rejected` | ...) with its human-readable
    /// justification. The current lifecycle state of an experiment is
    /// derived from these events - never stored as mutable status.
    pub fn append_event(&self, experiment_id: i64, kind: &str, reason: &str) -> CoreResult<()> {
        self.conn.execute(
            "INSERT INTO optimization_events (experiment_id, ts, kind, reason)
             VALUES (?1, ?2, ?3, ?4)",
            params![experiment_id, unix_now(), kind, reason],
        )?;
        Ok(())
    }

    /// Point `active_profiles` at the experiment whose verified
    /// candidate the (model, engine) lane is now serving. This pointer
    /// IS the adoption act - rolling back means re-pointing at the
    /// previous experiment, whose row and measurements never left.
    pub fn set_active_profile(
        &self,
        model: &str,
        engine_tag: &str,
        experiment_id: i64,
    ) -> CoreResult<()> {
        self.conn.execute(
            "INSERT INTO active_profiles (model, engine_tag, experiment_id, updated_at)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(model, engine_tag) DO UPDATE SET
                 experiment_id = excluded.experiment_id,
                 updated_at    = excluded.updated_at",
            params![model, engine_tag, experiment_id, unix_now()],
        )?;
        Ok(())
    }

    /// Which ledger experiment the (model, `engine_tag`) lane currently
    /// serves, and when that pointer moved. `None` when the serving
    /// profile predates the v19 ledger - the caller reports that
    /// honestly instead of inventing provenance.
    pub fn active_profile_of(
        &self,
        model: &str,
        engine_tag: &str,
    ) -> CoreResult<Option<(i64, i64)>> {
        let row = self.conn.query_row(
            "SELECT experiment_id, updated_at FROM active_profiles
             WHERE model = ?1 AND engine_tag = ?2",
            params![model, engine_tag],
            |r| Ok((r.get(0)?, r.get(1)?)),
        );
        match row {
            Ok(pair) => Ok(Some(pair)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Fetch one experiment's immutable identity row. `--apply` reads
    /// this to validate that the id names a real candidate before any
    /// adoption write happens.
    pub fn get_experiment(&self, experiment_id: i64) -> CoreResult<Option<ExperimentRow>> {
        let row = self.conn.query_row(
            "SELECT id, created_at, model, engine_tag, hw_fingerprint, quant,
                    config_json, profile_hash, objective
             FROM optimization_experiments WHERE id = ?1",
            params![experiment_id],
            |r| {
                Ok(ExperimentRow {
                    id: r.get(0)?,
                    created_at: r.get(1)?,
                    model: r.get(2)?,
                    engine_tag: r.get(3)?,
                    hw_fingerprint: r.get(4)?,
                    quant: r.get(5)?,
                    config_json: r.get(6)?,
                    profile_hash: r.get(7)?,
                    objective: r.get(8)?,
                })
            },
        );
        match row {
            Ok(row) => Ok(Some(row)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Every lifecycle event for one experiment, oldest first - the
    /// audit trail `--apply` checks for a `verified` transition (and
    /// the one a future `--why` lane will replay for operators).
    pub fn list_experiment_events(
        &self,
        experiment_id: i64,
    ) -> CoreResult<Vec<(i64, String, String)>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT ts, kind, reason FROM optimization_events
             WHERE experiment_id = ?1 ORDER BY id ASC",
        )?;
        let rows = stmt
            .query_map(params![experiment_id], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                ))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }
}

/// One immutable `optimization_experiments` row: the candidate's
/// identity - what was tried, on which lane and hardware, with which
/// exact argv. Lifecycle lives in `optimization_events`, never here.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ExperimentRow {
    pub id: i64,
    pub created_at: i64,
    pub model: String,
    pub engine_tag: String,
    pub hw_fingerprint: Option<String>,
    pub quant: Option<String>,
    pub config_json: String,
    pub profile_hash: String,
    pub objective: String,
}

/// Daily usage counters for one key.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct KeyUsageRow {
    pub day: String,
    pub name: String,
    pub requests: i64,
    pub tokens: i64,
}

/// One roster row read leniently: a kind string this binary does not
/// know (a lane shipped by a newer blazar) surfaces as
/// [`EngineRowRead::UnknownKind`] instead of a hard SQL error, so one
/// forward-written row cannot fail every roster read. Live incident
/// 2026-09-27: an engines row written by a newer binary bricked serve
/// boot at store-open and crash-looped the daemon 518 times.
enum EngineRowRead {
    Known(EngineRow),
    UnknownKind { tag: String, kind: String },
}

fn read_engine_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<EngineRowRead> {
    let tag: String = r.get(0)?;
    let kind_text: String = r.get(6)?;
    let Ok(kind) = EngineKind::from_str(&kind_text) else {
        return Ok(EngineRowRead::UnknownKind {
            tag,
            kind: kind_text,
        });
    };
    Ok(EngineRowRead::Known(EngineRow {
        tag,
        asset: r.get(1)?,
        sha256: r.get(2)?,
        installed_at: r.get(3)?,
        active: r.get::<_, i64>(4)? != 0,
        manifest: r.get(5)?,
        kind,
    }))
}

fn model_from_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<ModelRow> {
    let raw_components: Option<String> = r.get(7)?;
    let components = match raw_components.as_deref() {
        // Empty/NULL predates a pull ever attaching a set; anything else
        // must decode - a silently-dropped set would re-route the row to
        // the text lanes and die at spawn with a confusing crash.
        None | Some("") => Vec::new(),
        Some(raw) => serde_json::from_str(raw).map_err(|e| {
            rusqlite::Error::FromSqlConversionFailure(7, rusqlite::types::Type::Text, Box::new(e))
        })?,
    };
    Ok(ModelRow {
        name: r.get(0)?,
        repo: r.get(1)?,
        quant: r.get(2)?,
        path: r.get(3)?,
        bytes: r.get(4)?,
        sha256: r.get(5)?,
        // NULL and '' both mean "no projector": hand-edited stores and
        // older writers use the empty-string dialect, and treating
        // Some("") as attached would misclassify the model as multimodal
        // (cache_reuse skip, mmproj lazy/offload flags firing on text
        // models). Same normalization the components field applies above.
        mmproj_path: match r.get::<_, Option<String>>(6)? {
            Some(p) if !p.is_empty() => Some(p),
            _ => None,
        },
        components,
        shards: r.get(8)?,
        arch: r.get(9)?,
        params: r.get(10)?,
        ctx_train: r.get(11)?,
        pulled_at: r.get(12)?,
        last_used_at: r.get(13)?,
        license: r.get(14)?,
    })
}

#[cfg(test)]
#[allow(non_snake_case)]
mod tests {
    use super::*;
    use crate::engine_kind::EngineKind;

    fn tmp_store() -> (tempfile::TempDir, Store) {
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        let store = Store::open(&dirs).unwrap();
        (tmp, store)
    }

    fn manifest_row(tag: &str, manifest: &str) -> EngineRow {
        EngineRow {
            tag: tag.into(),
            asset: "built-fork".into(),
            sha256: String::new(),
            installed_at: 0,
            active: false,
            manifest: manifest.into(),
            kind: EngineKind::LlamaCpp,
        }
    }

    /// A lane the health sweep recorded as unstartable reads back its
    /// missing libraries; every older manifest (no `broken` field, or a
    /// field that is not an object) reads as startable.
    #[test]
    #[allow(non_snake_case)]
    fn unit__engine_row_broken__reads_the_recorded_libraries_only() {
        let broken = manifest_row(
            "fork-a",
            r#"{"tag":"fork-a","broken":{"missing_libs":["libcublas.so.12","libcudart.so.12"],"since_epoch":42}}"#,
        );
        assert_eq!(
            broken.broken().map(|b| (b.missing_libs, b.since_epoch)),
            Some((
                vec!["libcublas.so.12".to_string(), "libcudart.so.12".to_string()],
                42
            ))
        );
        assert!(broken.is_broken());
        for legacy in [
            r#"{"tag":"x"}"#,
            "{}",
            "not json",
            r#"{"broken":null}"#,
            r#"{"broken":"nope"}"#,
        ] {
            let row = manifest_row("x", legacy);
            assert_eq!(
                row.broken(),
                None,
                "manifest {legacy} must read as startable"
            );
            assert!(!row.is_broken());
        }
    }

    /// Routers see startable lanes only: a lane that cannot start drops
    /// out of the row list whatever its kind, and an all-healthy list is
    /// unchanged.
    #[test]
    #[allow(non_snake_case)]
    fn unit__startable_rows__leave_out_lanes_that_cannot_start() {
        let healthy = manifest_row("b1", r#"{"tag":"b1"}"#);
        let broken = manifest_row(
            "fork-a",
            r#"{"broken":{"missing_libs":["libcudart.so.12"],"since_epoch":1}}"#,
        );
        let rows = vec![healthy, broken, manifest_row("sglang-1", "{}")];
        let tags: Vec<&str> = startable_rows(&rows).map(|r| r.tag.as_str()).collect();
        assert_eq!(tags, ["b1", "sglang-1"]);
        assert_eq!(startable_rows(&[]).count(), 0);
    }

    /// The per-model read returns one model's rows inside the window
    /// only: other models' rows and rows older than the window stay out,
    /// while the every-model read still sees both models.
    #[test]
    #[allow(non_snake_case)]
    fn unit__usage_workload_for__returns_one_model_inside_the_window() {
        let (_t, s) = tmp_store();
        let today: i64 = s
            .conn()
            .query_row(
                "SELECT CAST(strftime('%Y%m%d','now') AS INTEGER)",
                [],
                |r| r.get(0),
            )
            .unwrap();
        let old: i64 = s
            .conn()
            .query_row(
                "SELECT CAST(strftime('%Y%m%d','now','-40 days') AS INTEGER)",
                [],
                |r| r.get(0),
            )
            .unwrap();
        s.add_usage_workload_deltas(&[
            (today, "m".into(), "interactive_chat".into(), 4),
            (today, "other".into(), "long_prefill".into(), 9),
            (old, "m".into(), "batch".into(), 7),
        ])
        .unwrap();

        let mine = s.usage_workload_for("m", 30).unwrap();
        assert_eq!(mine.len(), 1);
        assert_eq!((mine[0].model.as_str(), mine[0].requests), ("m", 4));

        let everyone = s.list_usage_workload(30).unwrap();
        let names: Vec<&str> = everyone.iter().map(|r| r.model.as_str()).collect();
        assert_eq!(names, vec!["m", "other"]);
    }

    #[test]
    fn unit__completion_card__put_update_get_roundtrip() {
        let (_t, s) = tmp_store();
        let card = CompletionCardRow {
            id: "chatcmpl-abc".into(),
            model: "qwen3:14b".into(),
            created: 1_760_000_000,
            metadata_json: r#"{"tag":"eval-42"}"#.into(),
            updated_at: 1_760_000_000,
        };
        s.put_completion_card(&card).unwrap();
        let got = s.get_completion_card("chatcmpl-abc").unwrap().unwrap();
        assert_eq!(got.metadata_json, r#"{"tag":"eval-42"}"#);
        assert_eq!(got.model, "qwen3:14b");

        let upd = s
            .update_completion_card("chatcmpl-abc", r#"{"tag":"eval-43"}"#, 1_760_000_900)
            .unwrap()
            .unwrap();
        assert_eq!(upd.metadata_json, r#"{"tag":"eval-43"}"#);
        assert_eq!(upd.updated_at, 1_760_000_900);

        // Unknown id: Ok(None) - the API layer turns this into the
        // teaching 404, not a store error.
        assert!(
            s.update_completion_card("chatcmpl-nope", "{}", 1)
                .unwrap()
                .is_none()
        );
        assert!(s.get_completion_card("chatcmpl-nope").unwrap().is_none());
    }

    /// Quota-recovery contract: the day write is a monotonic merge, so
    /// a degraded flush (reboot through a store outage = zero-based
    /// counters) can never lower the persisted baseline; only growth
    /// persists. Regression-pins the `MAX()` upsert semantics.
    #[test]
    fn unit__key_usage_day__monotonic_merge_never_lowers_counters() {
        let (_t, s) = tmp_store();
        let row = |r: u64, t: u64| vec![("k".to_string(), r, t)];
        s.set_key_usage_day("2026-11-20", &row(10, 900_000))
            .unwrap();
        // Degraded flush lands LOWER counters - merge keeps the high-water mark.
        s.set_key_usage_day("2026-11-20", &row(3, 3_000)).unwrap();
        let rows = s.key_usage("2026-11-20").unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!((rows[0].requests, rows[0].tokens), (10, 900_000));
        // Genuine growth still persists.
        s.set_key_usage_day("2026-11-20", &row(12, 1_200_000))
            .unwrap();
        let rows = s.key_usage("2026-11-20").unwrap();
        assert_eq!((rows[0].requests, rows[0].tokens), (12, 1_200_000));
    }

    #[test]
    fn integration__completion_card__v11_store_migrates_to_v12() {
        // Simulate a v11 database: completion_cards absent, user_version 11.
        // (Open a real store first, then drop only the new table - a
        // hand-rolled minimal schema would fool the older-step column
        // backfills the migration also replays.)
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        {
            let s = Store::open(&dirs).unwrap();
            s.conn()
                .execute_batch("DROP TABLE completion_cards; PRAGMA user_version = 11;")
                .unwrap();
        }
        // Reopen: migrate() recreates the table, stamps v12, and the
        // card accessors work on the upgraded store.
        let s = Store::open(&dirs).unwrap();
        let v: i32 = s
            .conn()
            .query_row("PRAGMA user_version", [], |r| r.get(0))
            .unwrap();
        assert_eq!(v, SCHEMA_VERSION);
        s.put_completion_card(&CompletionCardRow {
            id: "x".into(),
            model: "m".into(),
            created: 1,
            metadata_json: "{}".into(),
            updated_at: 1,
        })
        .unwrap();
        assert!(s.get_completion_card("x").unwrap().is_some());
    }

    #[test]
    fn unit__store_schema_created__tables_exist() {
        let (_t, s) = tmp_store();
        let n: i64 = s
            .conn()
            .query_row("SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name IN ('engines','models','profiles','loras','jobs','job_events','responses','model_caps')", [], |r| r.get(0))
            .unwrap();
        assert_eq!(n, 8);
    }

    fn job_row(id: &str, kind: &str, state: &str, updated_at: i64) -> JobRow {
        JobRow {
            id: id.into(),
            kind: kind.into(),
            model: Some("qwen3-8b".into()),
            state: state.into(),
            request_json: "{}".into(),
            result_json: None,
            error: None,
            artifact_path: None,
            created_at: updated_at,
            updated_at,
            owner: None,
        }
    }

    #[test]
    fn unit__jobs__lifecycle_rows_and_events() {
        let (_t, s) = tmp_store();
        s.insert_job(&job_row("job_1", "audio", "queued", 1000))
            .unwrap();
        // insert_job stamps the 'created' event itself - the story starts with one row.
        let events = s.job_events("job_1", 10).unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].kind, "created");

        assert!(s.set_job_state("job_1", "running", None, None).unwrap());
        s.append_job_event("job_1", "progress", Some(r#"{"pct":50}"#))
            .unwrap();
        assert!(
            s.set_job_state("job_1", "completed", Some(r#"{"text":"hi"}"#), None)
                .unwrap()
        );
        // Unknown id: the contract returns false, not an error.
        assert!(!s.set_job_state("job_9", "completed", None, None).unwrap());

        let row = s.get_job("job_1").unwrap().unwrap();
        assert_eq!(row.state, "completed");
        assert_eq!(row.result_json.as_deref(), Some(r#"{"text":"hi"}"#));
        let events = s.job_events("job_1", 10).unwrap();
        assert_eq!(
            events.iter().map(|e| e.kind.as_str()).collect::<Vec<_>>(),
            vec!["created", "progress"]
        );

        // Listing filters: state and kind both apply, newest-updated first.
        // job_1's transitions stamped real-clock updated_at, so job_2 must
        // sit strictly in the future to be the newest deterministically.
        s.insert_job(&job_row("job_2", "image", "completed", unix_now() + 10))
            .unwrap();
        let listed = s.list_jobs(Some("completed"), None, 10, None).unwrap();
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].id, "job_2");
        let listed = s.list_jobs(None, Some("image"), 10, None).unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].id, "job_2");
        let listed = s.list_jobs(None, None, 1, None).unwrap();
        assert_eq!(listed.len(), 1);
    }

    #[test]
    fn unit__owner_scope__list_jobs_filters_foreign_rows() {
        // BLZ-1: owner-scoped listing sees own rows + legacy NULL-owner
        // rows only; the operator plane passes None and sees everything.
        let (_t, s) = tmp_store();
        let mut legacy = job_row("legacy", "audio", "completed", 1000);
        legacy.owner = None;
        let mut alpha = job_row("alpha_job", "audio", "completed", 2000);
        alpha.owner = Some("alpha".into());
        let mut beta = job_row("beta_job", "audio", "completed", 3000);
        beta.owner = Some("beta".into());
        s.insert_job(&legacy).unwrap();
        s.insert_job(&alpha).unwrap();
        s.insert_job(&beta).unwrap();

        let all = s.list_jobs(None, None, 10, None).unwrap();
        assert_eq!(all.len(), 3, "operator listing unscoped");
        let seen: Vec<&str> = all.iter().map(|r| r.id.as_str()).collect();
        assert!(
            seen.contains(&"legacy") && seen.contains(&"alpha_job") && seen.contains(&"beta_job")
        );

        let for_alpha = s.list_jobs(None, None, 10, Some("alpha")).unwrap();
        assert_eq!(for_alpha.len(), 2, "own + legacy");
        assert!(
            for_alpha.iter().all(|r| r.id != "beta_job"),
            "foreign rows filtered at the data layer"
        );

        let for_gamma = s.list_jobs(None, None, 10, Some("gamma")).unwrap();
        assert_eq!(for_gamma.len(), 1, "only the legacy row is shared");
        assert_eq!(for_gamma[0].id, "legacy");

        // Roundtrip: the owner survives insert -> get.
        let got = s.get_job("alpha_job").unwrap().unwrap();
        assert_eq!(got.owner.as_deref(), Some("alpha"));
    }

    #[test]
    fn unit__owner_scope__conversation_rows_filter_and_delete_scoped() {
        // BLZ-1: a mixed-owner conversation lists per caller and a scoped
        // delete removes only the rows that caller can see.
        let (_t, s) = tmp_store();
        let row = |id: &str, owner: Option<&str>| StoredResponseRow {
            id: id.into(),
            model: "m".into(),
            input_json: "[]".into(),
            output_json: "[]".into(),
            input_tokens: None,
            output_tokens: None,
            ts: 1,
            conversation: "conv-1".into(),
            body_json: None,
            owner: owner.map(str::to_string),
        };
        s.put_response(&row("r_legacy", None)).unwrap();
        s.put_response(&row("r_alpha", Some("alpha"))).unwrap();
        s.put_response(&row("r_beta", Some("beta"))).unwrap();

        let alpha_rows = s.list_conversation("conv-1", Some("alpha")).unwrap();
        assert_eq!(alpha_rows.len(), 2);
        assert!(alpha_rows.iter().all(|r| r.id != "r_beta"));

        let unscoped = s.list_conversation("conv-1", None).unwrap();
        assert_eq!(unscoped.len(), 3, "open-gateway / operator view");

        let deleted = s.delete_conversation("conv-1", Some("alpha")).unwrap();
        assert_eq!(deleted, 2, "legacy + own row removed");
        let left = s.list_conversation("conv-1", Some("beta")).unwrap();
        assert_eq!(left.len(), 1, "beta's row survives alpha's delete");
        assert_eq!(left[0].id, "r_beta");
    }

    #[test]
    fn unit__jobs__boot_sweep_abandons_inflight_with_grace() {
        let (_t, s) = tmp_store();
        let now = unix_now();
        // Stale in-flight row: last touched an hour ago - must be reaped.
        s.insert_job(&job_row("old", "audio", "running", now - 3600))
            .unwrap();
        // Fresh in-flight row: last touched now - a live concurrent daemon
        // must never be reaped by a second gateway's boot sweep.
        s.insert_job(&job_row("fresh", "audio", "running", now))
            .unwrap();
        // Terminal row: sweep does not touch it even when ancient.
        s.insert_job(&job_row("done", "audio", "completed", now - 3600))
            .unwrap();

        let swept = s.sweep_jobs_updated_before(unix_now() - 5).unwrap();
        assert_eq!(swept, vec!["old".to_string()]);

        let old = s.get_job("old").unwrap().unwrap();
        assert_eq!(old.state, "abandoned");
        assert!(old.error.as_deref().unwrap().contains("resubmit"));
        let fresh = s.get_job("fresh").unwrap().unwrap();
        assert_eq!(fresh.state, "running");
        let done = s.get_job("done").unwrap().unwrap();
        assert_eq!(done.state, "completed");
        // The abandonment is part of the story.
        let events = s.job_events("old", 10).unwrap();
        assert!(events.iter().any(|e| e.kind == "abandoned"));
    }

    #[test]
    fn unit__jobs__late_sweep_reaps_grace_window_survivors_only() {
        let (_t, s) = tmp_store();
        let now = unix_now();
        // Killed moments before boot: survived the grace pass (updated_at
        // inside the window), but predates the daemon - the late pass
        // with the daemon-start cutoff must reap it.
        s.insert_job(&job_row("zombie", "doctor", "running", now - 3))
            .unwrap();
        // This daemon's own live work: updated after boot - never reaped,
        // even when a long probe keeps the row silent for minutes.
        s.insert_job(&job_row("live", "doctor", "running", now + 30))
            .unwrap();

        let swept = s.sweep_jobs_updated_before(now).unwrap();
        assert_eq!(swept, vec!["zombie".to_string()]);
        assert_eq!(s.get_job("zombie").unwrap().unwrap().state, "abandoned");
        assert_eq!(s.get_job("live").unwrap().unwrap().state, "running");
    }

    #[test]
    fn unit__jobs__delete_result_purges_terminal_only() {
        let (_t, s) = tmp_store();
        let now = unix_now();
        // A completed row carrying a render...
        s.insert_job(&job_row("render", "video", "running", now))
            .unwrap();
        s.set_job_state("render", "completed", Some("{\"result\":{}}"), None)
            .unwrap();
        // ...an open row...
        s.insert_job(&job_row("wip", "video", "running", now))
            .unwrap();
        // ...and an already-cancelled one.
        s.insert_job(&job_row("gone", "video", "running", now))
            .unwrap();
        s.set_job_state("gone", "cancelled", None, None).unwrap();

        // Delete only narrows from completed/failed.
        assert!(s.delete_job_result("render").unwrap());
        assert!(!s.delete_job_result("wip").unwrap());
        assert!(!s.delete_job_result("gone").unwrap());

        let purged = s.get_job("render").unwrap().unwrap();
        assert_eq!(purged.state, "cancelled");
        assert!(purged.result_json.is_none());
        assert!(purged.error.is_none());
        // Open + already-cancelled rows are untouched.
        assert_eq!(s.get_job("wip").unwrap().unwrap().state, "running");
        assert_eq!(s.get_job("gone").unwrap().unwrap().state, "cancelled");
        // Idempotent second delete.
        assert!(!s.delete_job_result("render").unwrap());
    }

    #[test]
    fn unit__jobs__prune_removes_terminal_and_events() {
        let (_t, s) = tmp_store();
        let now = unix_now();
        s.insert_job(&job_row("ancient", "video", "completed", now - 30 * 86400))
            .unwrap();
        s.insert_job(&job_row("recent", "video", "completed", now))
            .unwrap();
        s.insert_job(&job_row(
            "old_inflight",
            "video",
            "running",
            now - 30 * 86400,
        ))
        .unwrap();

        let (n, artifacts) = s.prune_jobs(7 * 86400).unwrap();
        assert_eq!(n, 1);
        assert!(artifacts.is_empty(), "no artifact on this row");
        assert!(s.get_job("ancient").unwrap().is_none());
        // Events die with their job - no orphans.
        assert_eq!(s.job_events("ancient", 10).unwrap(), Vec::new());
        // Recent terminal and old-but-in-flight both survive (the sweep owns in-flight).
        assert!(s.get_job("recent").unwrap().is_some());
        assert!(s.get_job("old_inflight").unwrap().is_some());
    }

    #[test]
    fn unit__jobs__prune_returns_artifact_paths_of_deleted_rows_only() {
        let (_t, s) = tmp_store();
        let now = unix_now();
        let mut spilled = job_row("spilled", "video", "completed", now - 30 * 86400);
        spilled.artifact_path = Some("/tmp/jobs/spilled/result".into());
        s.insert_job(&spilled).unwrap();
        let mut kept = job_row("kept", "video", "completed", now);
        kept.artifact_path = Some("/tmp/jobs/kept/result".into());
        s.insert_job(&kept).unwrap();
        let mut inflight = job_row("inflight", "video", "running", now - 30 * 86400);
        inflight.artifact_path = Some("/tmp/jobs/inflight/result".into());
        s.insert_job(&inflight).unwrap();

        let (n, artifacts) = s.prune_jobs(7 * 86400).unwrap();
        assert_eq!(n, 1);
        // Only the pruned row's path comes back - the caller deletes
        // exactly those files and nothing else.
        assert_eq!(artifacts, vec!["/tmp/jobs/spilled/result".to_string()]);
    }

    #[test]
    fn unit__responses__put_get_prune_ttl_cap() {
        let (_t, s) = tmp_store();
        let row = |id: &str, ts: i64| StoredResponseRow {
            id: id.into(),
            model: "qwen3-8b".into(),
            input_json: "[]".into(),
            output_json: "[]".into(),
            input_tokens: Some(1),
            output_tokens: Some(2),
            ts,
            conversation: String::new(),
            body_json: None,
            owner: None,
        };
        let now = unix_now();
        s.put_response(&row("r_old_ttl", now - 7200)).unwrap();
        s.put_response(&row("r_a", now)).unwrap();
        s.put_response(&row("r_b", now)).unwrap();
        s.put_response(&row("r_c", now)).unwrap();
        s.put_response(&row("r_d", now)).unwrap();

        let got = s.get_response("r_a").unwrap().unwrap();
        assert_eq!(got.model, "qwen3-8b");
        assert!(s.get_response("missing").unwrap().is_none());
        // Upsert on conflict: same id re-put updates, not errors.
        s.put_response(&row("r_a", now + 1)).unwrap();
        assert_eq!(s.get_response("r_a").unwrap().unwrap().ts, now + 1);

        // TTL death + cap trim in one prune: expired row goes, then the
        // oldest of the survivors until 3 rows remain.
        s.prune_responses(3600, 3).unwrap();
        assert!(s.get_response("r_old_ttl").unwrap().is_none());
        assert!(s.get_response("r_a").unwrap().is_some());
        assert!(s.get_response("r_d").unwrap().is_some());
        let n: i64 = s
            .conn()
            .query_row("SELECT COUNT(*) FROM responses", [], |r| r.get(0))
            .unwrap();
        assert_eq!(n, 3);
    }

    fn engine_row(tag: &str, at: i64, active: bool, kind: EngineKind) -> EngineRow {
        EngineRow {
            tag: tag.into(),
            asset: "cpu".into(),
            sha256: "x".into(),
            installed_at: at,
            active,
            // Manifest JSON is opaque at this layer - the runtime layer
            // parses it; heal only reads kind/active/installed_at.
            manifest: "{}".into(),
            kind,
        }
    }

    /// Schema-level writer for the active-flag pins: it bypasses every
    /// Store method, so the unique index alone decides whether the row
    /// lands.
    fn insert_active_row_raw(s: &Store, tag: &str, kind: &str) -> rusqlite::Result<usize> {
        s.conn().execute(
            "INSERT INTO engines (tag, asset, sha256, installed_at, active, manifest, kind)
             VALUES (?1, 'cpu', 'x', 10, 1, '{}', ?2)",
            params![tag, kind],
        )
    }

    /// `(tag, active)` of every row, newest first - the whole-store view
    /// the per-slot pins assert on.
    fn active_flags(s: &Store) -> Vec<(String, bool)> {
        s.list_engines()
            .unwrap()
            .into_iter()
            .map(|r| (r.tag, r.active))
            .collect()
    }

    /// Remove every unique index on `engines` so a pin can stage active
    /// rows no Store writer would ever produce (the repair inputs).
    fn drop_engine_unique_indexes(s: &Store) {
        let names: Vec<String> = s
            .conn()
            .prepare_cached(
                "SELECT name FROM sqlite_master
                 WHERE type = 'index' AND tbl_name = 'engines' AND sql LIKE 'CREATE UNIQUE INDEX%'",
            )
            .unwrap()
            .query_map([], |r| r.get(0))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap();
        for name in names {
            s.conn()
                .execute_batch(&format!("DROP INDEX {name}"))
                .unwrap();
        }
    }

    #[test]
    fn unit__heal_active_engine__demotes_lazy_active_and_picks_text_lane() {
        let (_t, s) = tmp_store();
        // The pre-guard incident shape: a whisper row holds the serving
        // flag while text lanes sit installed - a text boot over this
        // store would pick no adapter and die.
        s.upsert_engine(&engine_row("b5130", 5000, true, EngineKind::Whisper))
            .unwrap();
        s.upsert_engine(&engine_row("m1", 4000, false, EngineKind::MistralRs))
            .unwrap();
        s.upsert_engine(&engine_row("b4000", 3000, false, EngineKind::LlamaCpp))
            .unwrap();

        let healed = s.heal_active_engine().unwrap();
        assert_eq!(
            healed,
            Some("b4000".to_string()),
            "llamacpp outranks a newer mistralrs row"
        );
        let active = s.active_engine().unwrap().expect("a text lane serves");
        assert_eq!(
            (active.tag.as_str(), active.kind),
            ("b4000", EngineKind::LlamaCpp)
        );
        let whisper = s
            .list_engines()
            .unwrap()
            .into_iter()
            .find(|r| r.tag == "b5130")
            .unwrap();
        assert!(
            !whisper.active,
            "the lazy row was demoted off the serving slot"
        );
    }

    #[test]
    fn unit__heal_active_engine__audio_only_box_lands_zero_active() {
        let (_t, s) = tmp_store();
        s.upsert_engine(&engine_row("2023.11.14-2", 5000, true, EngineKind::Piper))
            .unwrap();
        // Demotion with nothing to promote: the box rests at zero-active
        // (its pre-lane state); /v1/audio serving never read the flag.
        assert_eq!(s.heal_active_engine().unwrap(), None);
        assert!(s.active_engine().unwrap().is_none());
        // Idempotent: the second pass is a plain no-op.
        assert_eq!(s.heal_active_engine().unwrap(), None);
    }

    #[test]
    fn unit__heal_active_engine__healthy_active_untouched() {
        let (_t, s) = tmp_store();
        s.upsert_engine(&engine_row("b4000", 3000, true, EngineKind::LlamaCpp))
            .unwrap();
        s.upsert_engine(&engine_row("b5000", 5000, false, EngineKind::LlamaCpp))
            .unwrap();
        assert_eq!(s.heal_active_engine().unwrap(), None, "no healing to do");
        assert_eq!(
            s.active_engine().unwrap().map(|r| r.tag),
            Some("b4000".to_string()),
            "the newer inactive row did not steal the slot"
        );
    }

    #[test]
    fn unit__store_schema_upgrades__v7_to_v8() {
        // Simulate a v7 database: the four v8 tables absent, user_version 7.
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        {
            let s = Store::open(&dirs).unwrap();
            s.conn()
                .execute_batch(
                    "DROP TABLE jobs; DROP TABLE job_events; DROP TABLE responses; DROP TABLE model_caps; PRAGMA user_version = 7;",
                )
                .unwrap();
        }
        // Reopen: migrate() must recreate the v8 tables and stamp version 8.
        let s = Store::open(&dirs).unwrap();
        let v: i32 = s
            .conn()
            .query_row("PRAGMA user_version", [], |r| r.get(0))
            .unwrap();
        assert_eq!(v, SCHEMA_VERSION);
        // And the recreated tables are functional, not decorative.
        s.insert_job(&job_row("upgrade_probe", "audio", "queued", 1000))
            .unwrap();
        assert!(s.get_job("upgrade_probe").unwrap().is_some());
    }

    #[test]
    fn unit__model_caps_dated__round_trips_with_stamp() {
        let (_tmp, s) = tmp_store();
        assert!(s.get_model_caps_dated("m1").unwrap().is_none());
        s.put_model_caps("m1", "llamacpp-b1", "{\"caps\":{}}")
            .unwrap();
        let (tag, tested_at, caps_json) = s
            .get_model_caps_dated("m1")
            .unwrap()
            .expect("row exists after put");
        assert_eq!(tag, "llamacpp-b1");
        assert!(
            tested_at > 1_700_000_000,
            "stamp is a real epoch: {tested_at}"
        );
        assert_eq!(caps_json, "{\"caps\":{}}");
        // Undated view stays consistent with the dated one.
        assert_eq!(s.get_model_caps("m1").unwrap().unwrap().0, tag);
    }

    #[test]
    fn unit__bench_history_for_lane__reads_llama_and_http_rows_skips_nothing() {
        let (_tmp, s) = tmp_store();
        assert!(s.bench_history_for_lane("lane-x").unwrap().is_empty());
        s.record_bench("lane-x", "m1", 41.5, 1200.0, 4096).unwrap();
        s.record_bench("lane-y", "other", 99.0, 99.0, 4096).unwrap();
        s.record_http_bench(&HttpBenchRecord {
            engine_tag: "lane-x".into(),
            model: "m2".into(),
            kind: "probe".into(),
            ttft_ms: Some(120.0),
            gen_tps: Some(38.0),
            prompt_tps: Some(800.0),
            images_per_sec: None,
            detail_json: None,
        })
        .unwrap();
        let rows = s.bench_history_for_lane("lane-x").unwrap();
        assert_eq!(
            rows.iter()
                .map(|r| (r.model.as_str(), r.tg_tokens_per_sec))
                .collect::<Vec<_>>(),
            vec![("m1", 41.5), ("m2", 38.0)],
            "lane-scoped, oldest first, llama-bench + HTTP mirror rows both included"
        );
    }

    #[test]
    fn unit__bench_history_all__spans_retired_lanes_oldest_first() {
        let (_tmp, s) = tmp_store();
        assert!(s.bench_history_all().unwrap().is_empty());
        // Retired engine tags (rows whose engines entry no longer exists)
        // must still feed machine-level calibration.
        s.record_bench("b11202-cuda", "m1", 41.5, 1200.0, 4096)
            .unwrap();
        s.record_bench("b11417-cuda", "m2", 42.5, 1200.0, 4096)
            .unwrap();
        s.record_bench("sglang-0.5", "m3", 30.0, 900.0, 4096)
            .unwrap();
        let rows = s.bench_history_all().unwrap();
        assert_eq!(
            rows.iter().map(|r| r.model.as_str()).collect::<Vec<_>>(),
            vec!["m1", "m2", "m3"],
            "all rows across every tag, oldest first"
        );
    }

    #[test]
    fn unit__model_caps_pair__exact_pair_not_latest_wins() {
        let (_tmp, s) = tmp_store();
        assert!(
            s.get_model_caps_pair("m1", "lane-a").unwrap().is_none(),
            "no row exists yet"
        );
        s.put_model_caps(
            "m1",
            "lane-a",
            "{\"caps\":{\"chat\":{\"status\":\"PASS\"}}}",
        )
        .unwrap();
        s.put_model_caps(
            "m1",
            "lane-b",
            "{\"caps\":{\"chat\":{\"status\":\"FAIL\"}}}",
        )
        .unwrap();
        // The exact pair returns ITS OWN row even though lane-b is newer
        // (latest-wins would hand back lane-b - wrong for evidence
        // accumulation, where a different lane is not prior evidence).
        let (tested_at, caps_json) = s
            .get_model_caps_pair("m1", "lane-a")
            .unwrap()
            .expect("lane-a pair exists");
        assert!(tested_at > 1_700_000_000);
        assert!(caps_json.contains("\"PASS\""));
        let (_, latest) = s
            .get_model_caps_pair("m1", "lane-b")
            .unwrap()
            .expect("lane-b pair exists");
        assert!(latest.contains("\"FAIL\""));
        assert!(s.get_model_caps_pair("m1", "lane-z").unwrap().is_none());
    }

    #[test]
    fn unit__bench_results__round_trip_pinned_then_latest_any() {
        let (_tmp, s) = tmp_store();
        assert!(s.latest_bench_result("m1", None).unwrap().is_none());
        s.put_bench_result("m1", "lane-a", "[]").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(1100));
        s.put_bench_result("m1", "lane-b", "[]").unwrap();
        // Pinned lookup is exact; unpinned takes the most recent.
        let (tag, payload, _) = s
            .latest_bench_result("m1", Some("lane-a"))
            .unwrap()
            .expect("pinned row exists");
        assert_eq!((tag.as_str(), payload.as_str()), ("lane-a", "[]"));
        let (tag, _, _) = s
            .latest_bench_result("m1", None)
            .unwrap()
            .expect("any row exists");
        assert_eq!(tag, "lane-b", "latest across lanes wins: {tag}");
        // Upsert, not append: re-benching the same (model, lane) replaces.
        s.put_bench_result("m1", "lane-a", "[{\"ts\":1}]").unwrap();
        let (tag, payload, _) = s
            .latest_bench_result("m1", Some("lane-a"))
            .unwrap()
            .expect("row exists after upsert");
        assert_eq!((tag.as_str(), payload.as_str()), ("lane-a", "[{\"ts\":1}]"));
    }

    #[test]
    fn unit__list_bench_results_and_profiles__single_query_inventories() {
        let (_tmp, s) = tmp_store();
        s.put_bench_result("m2", "lane-b", "[]").unwrap();
        s.put_bench_result("m1", "lane-a", "[]").unwrap();
        let listed = s.list_bench_results().unwrap();
        assert_eq!(
            listed
                .iter()
                .map(|r| (r.model.as_str(), r.engine_tag.as_str()))
                .collect::<Vec<_>>(),
            vec![("m1", "lane-a"), ("m2", "lane-b")],
            "sorted by model then lane"
        );
        assert!(s.list_profiles().unwrap().is_empty());
        s.upsert_profile(&ProfileRow {
            model_name: "m1".into(),
            engine_tag: "lane-a".into(),
            args_hash: "h".into(),
            args_json: "{}".into(),
            benchmark_json: None,
            updated_at: 7,
        })
        .unwrap();
        let profiles = s.list_profiles().unwrap();
        assert_eq!(profiles.len(), 1);
        assert_eq!(
            (profiles[0].model_name.as_str(), profiles[0].updated_at),
            ("m1", 7)
        );
    }

    #[test]
    fn unit__store_schema_upgrades__v15_to_v16_modalities() {
        // Simulate a v15 database: no model_modalities table,
        // user_version 15 - the shape every pre-decisions-discovery
        // store has. Reopen replays SCHEMA_SQL (IF NOT EXISTS) and
        // stamps 16; modalities writes round-trip on the upgraded
        // store, and the second reopen proves the presence-gated no-op.
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        {
            let s = Store::open(&dirs).unwrap();
            s.conn()
                .execute_batch("DROP TABLE model_modalities; PRAGMA user_version = 15;")
                .unwrap();
        }
        for pass in 0..2 {
            let s = Store::open(&dirs).unwrap();
            let v: i64 = s
                .conn()
                .query_row("PRAGMA user_version", [], |r| r.get(0))
                .unwrap();
            assert_eq!(v, i64::from(SCHEMA_VERSION));
            assert!(
                s.table_columns("model_modalities")
                    .unwrap()
                    .contains(&"model".to_string())
            );
            if pass == 0 {
                s.set_model_modalities("m", &["decisions".into(), "text".into()])
                    .unwrap();
            }
            assert_eq!(
                s.model_modalities("m").unwrap(),
                Some(vec!["decisions".to_string(), "text".to_string()])
            );
            assert_eq!(s.model_modalities("never-seen").unwrap(), None);
        }
    }

    /// One receipt per (model, engine, hardware, streams): a re-race on
    /// the same axes replaces the number, another machine's race is a
    /// separate row - a shape is a property of the hardware it ran on.
    #[test]
    fn unit__shape_receipts__upsert_per_hardware_and_stream_count() {
        let (_t, s) = tmp_store();
        let row = |fingerprint: &str, clients: i64, slots: i64, agg: f64| ShapeReceiptRow {
            model: "m".into(),
            engine_tag: "e".into(),
            hw_fingerprint: fingerprint.into(),
            clients,
            slots,
            agg_tok_per_s: agg,
            per_stream_tok_per_s: agg / f64::from(u32::try_from(clients).unwrap()),
            ctx: 16_384,
            measured_at: 100,
        };
        s.put_shape_receipt(&row("gpu=A|vram=8192", 2, 2, 70.0))
            .unwrap();
        s.put_shape_receipt(&row("gpu=A|vram=8192", 2, 4, 75.0))
            .unwrap();
        s.put_shape_receipt(&row("gpu=A|vram=8192", 4, 4, 126.0))
            .unwrap();
        s.put_shape_receipt(&row("gpu=B|vram=24576", 4, 8, 400.0))
            .unwrap();
        let rows = s.list_shape_receipts("m", "e").unwrap();
        assert_eq!(
            rows.len(),
            3,
            "same axes re-race upserts, other axes add rows"
        );
        let mine: Vec<_> = rows
            .iter()
            .filter(|r| r.hw_fingerprint == "gpu=A|vram=8192")
            .collect();
        assert_eq!(mine[0].clients, 4, "most streams first");
        assert_eq!(
            (mine[1].clients, mine[1].slots, mine[1].agg_tok_per_s),
            (2, 4, 75.0)
        );
        assert_eq!(
            s.list_shape_receipts("m", "other").unwrap(),
            [] as [ShapeReceiptRow; 0]
        );
    }

    #[test]
    fn unit__spec_receipts__upsert_latest_wins_and_orders_by_ratio() {
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        let s = Store::open(&dirs).unwrap();
        assert_eq!(
            s.list_spec_receipts("m", "e").unwrap(),
            [] as [crate::store::SpecReceiptRow; 0]
        );
        let dense_prov = SpecProvenance::default();
        s.put_spec_receipt("m", "e", "dense", 40.0, 40.0, &dense_prov)
            .unwrap();
        s.put_spec_receipt("m", "e", "draft", 80.0, 40.0, &dense_prov)
            .unwrap();
        s.put_spec_receipt("m", "e", "ngram", 50.0, 40.0, &dense_prov)
            .unwrap();
        // Same mode re-measured: the upsert replaces, never appends.
        s.put_spec_receipt("m", "e", "ngram", 60.0, 40.0, &dense_prov)
            .unwrap();
        let rows = s.list_spec_receipts("m", "e").unwrap();
        assert_eq!(rows.len(), 3, "upsert must keep one row per mode");
        assert_eq!(rows[0].mode, "draft", "ratio DESC puts the winner first");
        #[allow(clippy::cast_precision_loss)] // literal test values
        let expected = 80.0_f64 / 40.0;
        assert!(
            (rows[0].ratio - expected).abs() < 1e-9,
            "ratio = tok_per_s / dense_tps, got {}",
            rows[0].ratio
        );
        assert_eq!(rows[1].mode, "ngram");
        assert_eq!(rows[2].mode, "dense");
        // Receipts are scoped per model+engine: another lane sees none.
        assert_eq!(
            s.list_spec_receipts("m", "other").unwrap(),
            [] as [crate::store::SpecReceiptRow; 0]
        );
        assert_eq!(
            s.list_spec_receipts("other", "e").unwrap(),
            [] as [crate::store::SpecReceiptRow; 0]
        );
    }

    #[test]
    fn unit__store_pool_ops__roundtrip_and_v19_upgrade() {
        // Simulate a v19 database (no pools_ops table): reopen replays
        // SCHEMA_SQL additively and stamps 20; an override row
        // round-trips through put/load and clear removes it.
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        {
            let s = Store::open(&dirs).unwrap();
            s.conn()
                .execute_batch("DROP TABLE pools_ops; PRAGMA user_version = 19;")
                .unwrap();
        }
        let s = Store::open(&dirs).unwrap();
        let v: i64 = s
            .conn()
            .query_row("PRAGMA user_version", [], |r| r.get(0))
            .unwrap();
        assert_eq!(v, i64::from(SCHEMA_VERSION));
        assert_eq!(
            s.load_pool_ops().unwrap(),
            [] as [(std::string::String, bool, std::option::Option<i64>, bool); 0]
        );
        s.put_pool_op("svc:m1", true, Some(1_900_000_000), false)
            .unwrap();
        s.put_pool_op("svc:far:m1", false, None, true).unwrap();
        let mut rows = s.load_pool_ops().unwrap();
        rows.sort_by(|a, b| a.0.cmp(&b.0));
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0], ("svc:far:m1".into(), false, None, true));
        assert_eq!(rows[1], ("svc:m1".into(), true, Some(1_900_000_000), false));
        // Overwrite on conflict, then clear back to empty.
        s.put_pool_op("svc:m1", false, None, false).unwrap();
        s.clear_pool_op("svc:far:m1").unwrap();
        let rows = s.load_pool_ops().unwrap();
        assert_eq!(rows, vec![("svc:m1".to_string(), false, None, false)]);
    }

    #[test]
    fn unit__store_pool_affinity__roundtrip_and_v20_upgrade() {
        // Simulate a v20 database (no pools_affinity table): reopen
        // replays SCHEMA_SQL additively and stamps 21; an affinity
        // row round-trips through put/load and clear removes it.
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        {
            let s = Store::open(&dirs).unwrap();
            s.conn()
                .execute_batch("DROP TABLE pools_affinity; PRAGMA user_version = 20;")
                .unwrap();
        }
        let s = Store::open(&dirs).unwrap();
        let v: i64 = s
            .conn()
            .query_row("PRAGMA user_version", [], |r| r.get(0))
            .unwrap();
        assert_eq!(v, i64::from(SCHEMA_VERSION));
        assert_eq!(
            s.load_pool_affinity().unwrap(),
            [] as [(std::string::String, std::string::String, i64); 0]
        );
        s.put_pool_affinity("svc:abcdef0123456789", "m1", 1_900_000_100)
            .unwrap();
        let rows = s.load_pool_affinity().unwrap();
        assert_eq!(
            rows,
            vec![(
                "svc:abcdef0123456789".to_string(),
                "m1".to_string(),
                1_900_000_100_i64
            )]
        );
        // Upsert rebinds the opener to the member that now serves it.
        s.put_pool_affinity("svc:abcdef0123456789", "far:m1", 1_900_000_200)
            .unwrap();
        s.clear_pool_affinity("svc:abcdef0123456789").unwrap();
        assert_eq!(
            s.load_pool_affinity().unwrap(),
            [] as [(std::string::String, std::string::String, i64); 0]
        );
    }

    #[test]
    fn unit__store_pool_windows__roundtrip_and_v21_upgrade() {
        // Simulate a v21 database (no pools_window_events table):
        // reopen replays SCHEMA_SQL additively and stamps 22; a
        // snapshot bulk-replace round-trips in at_unix order and a
        // second replace fully supersedes the first (the shutdown
        // flush overwrites, never appends).
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        {
            let s = Store::open(&dirs).unwrap();
            s.conn()
                .execute_batch("DROP TABLE pools_window_events; PRAGMA user_version = 21;")
                .unwrap();
        }
        let s = Store::open(&dirs).unwrap();
        let v: i64 = s
            .conn()
            .query_row("PRAGMA user_version", [], |r| r.get(0))
            .unwrap();
        assert_eq!(v, i64::from(SCHEMA_VERSION));
        assert_eq!(
            s.load_pool_windows().unwrap(),
            [] as [(
                std::string::String,
                std::string::String,
                std::option::Option<std::string::String>,
                i64
            ); 0]
        );
        s.replace_pool_windows(&[
            ("svc".into(), "req".into(), None, 1_900_000_010),
            ("svc".into(), "hit".into(), Some("m1".into()), 1_900_000_020),
            (
                "svc".into(),
                "hit".into(),
                Some("far:m1".into()),
                1_900_000_030,
            ),
        ])
        .unwrap();
        let rows = s.load_pool_windows().unwrap();
        assert_eq!(
            rows,
            vec![
                (
                    "svc".to_string(),
                    "req".to_string(),
                    None,
                    1_900_000_010_i64
                ),
                (
                    "svc".to_string(),
                    "hit".to_string(),
                    Some("m1".to_string()),
                    1_900_000_020_i64
                ),
                (
                    "svc".to_string(),
                    "hit".to_string(),
                    Some("far:m1".to_string()),
                    1_900_000_030_i64
                ),
            ]
        );
        // The next graceful-shutdown snapshot replaces the whole log.
        s.replace_pool_windows(&[("svc".into(), "req".into(), None, 1_900_000_040)])
            .unwrap();
        let rows = s.load_pool_windows().unwrap();
        assert_eq!(
            rows,
            vec![(
                "svc".to_string(),
                "req".to_string(),
                None,
                1_900_000_040_i64
            )]
        );
    }

    #[test]
    fn unit__store_schema_upgrades__v16_to_v17_spec_receipts() {
        // Simulate a v16 database: no spec_receipts table,
        // user_version 16 - the shape every pre-F2 store has. Reopen
        // replays SCHEMA_SQL (IF NOT EXISTS) and stamps 17; a receipt
        // write round-trips on the upgraded store, and the second
        // reopen proves the presence-gated no-op.
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        {
            let s = Store::open(&dirs).unwrap();
            s.conn()
                .execute_batch("DROP TABLE spec_receipts; PRAGMA user_version = 16;")
                .unwrap();
        }
        for pass in 0..2 {
            let s = Store::open(&dirs).unwrap();
            let v: i64 = s
                .conn()
                .query_row("PRAGMA user_version", [], |r| r.get(0))
                .unwrap();
            assert_eq!(v, i64::from(SCHEMA_VERSION));
            if pass == 0 {
                let prov = SpecProvenance {
                    hw_fingerprint: Some("gpu:ada|vram:8192|arch:x86_64"),
                    spec_params: Some(r#"{"draft":"qwen3-0.6b.gguf","draft_len":16}"#),
                    tuned: true,
                    reps: 2,
                };
                s.put_spec_receipt("m", "e", "draft", 42.0, 21.0, &prov)
                    .unwrap();
            }
            let rows = s.list_spec_receipts("m", "e").unwrap();
            assert_eq!(rows.len(), 1);
            assert_eq!(rows[0].mode, "draft");
            #[allow(clippy::cast_precision_loss)] // literal test values
            let expected = 42.0 / 21.0;
            assert!((rows[0].ratio - expected).abs() < 1e-9);
            if pass == 0 {
                // Provenance round-trips with the receipt.
                assert_eq!(
                    rows[0].hw_fingerprint.as_deref(),
                    Some("gpu:ada|vram:8192|arch:x86_64")
                );
                assert!(
                    rows[0]
                        .spec_params
                        .as_deref()
                        .is_some_and(|p| p.contains("draft_len"))
                );
                assert!(rows[0].tuned);
                assert_eq!(rows[0].reps, 2);
            }
        }
    }

    #[test]
    fn unit__store_schema_upgrades__v18_to_v19_spec_provenance_and_ledger() {
        // Simulate a v18 database: spec_receipts WITHOUT the provenance
        // columns, no ledger tables, user_version 18. Reopen replays
        // SCHEMA_SQL (creates the ledger tables), the guarded ALTERs
        // add the receipt columns, and the stamp lands at 19. A
        // pre-existing receipt must read back tuned=false / reps=1 -
        // every pre-v19 ngram arm raced engine defaults, and the
        // default says so honestly.
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        {
            let s = Store::open(&dirs).unwrap();
            s.conn()
                .execute_batch(
                    "DROP TABLE optimization_measurements;
                 DROP TABLE optimization_events;
                 DROP TABLE active_profiles;
                 DROP TABLE optimization_experiments;
                 DROP TABLE spec_receipts;
                 CREATE TABLE spec_receipts (
                     model       TEXT NOT NULL,
                     engine_tag  TEXT NOT NULL,
                     mode        TEXT NOT NULL,
                     tok_per_s   REAL NOT NULL,
                     dense_tps   REAL NOT NULL,
                     ratio       REAL NOT NULL,
                     measured_at INTEGER NOT NULL,
                     PRIMARY KEY (model, engine_tag, mode)
                 );
                 INSERT INTO spec_receipts
                     (model, engine_tag, mode, tok_per_s, dense_tps, ratio, measured_at)
                 VALUES ('m', 'e', 'ngram', 40.02, 40.0, 1.0005, 100);
                 PRAGMA user_version = 18;",
                )
                .unwrap();
        }
        for pass in 0..2 {
            let s = Store::open(&dirs).unwrap();
            let v: i64 = s
                .conn()
                .query_row("PRAGMA user_version", [], |r| r.get(0))
                .unwrap();
            assert_eq!(v, i64::from(SCHEMA_VERSION));
            // Legacy row: provenance defaults, never guesses.
            let rows = s.list_spec_receipts("m", "e").unwrap();
            assert_eq!(rows.len(), 1);
            assert_eq!(rows[0].mode, "ngram");
            assert!(!rows[0].tuned, "pre-v19 ngram races ran engine defaults");
            assert_eq!(rows[0].reps, 1);
            assert_eq!(rows[0].hw_fingerprint, None);
            assert_eq!(rows[0].spec_params, None);
            if pass == 0 {
                // Ledger round-trips on the upgraded store: identity,
                // append-only measurements/events, and the pointer.
                let exp = s
                    .insert_experiment(
                        "m",
                        "e",
                        Some("gpu:ada|vram:8192|arch:x86_64"),
                        Some("Q4_K_M"),
                        r#"{"--cache-type-k":"q8_0"}"#,
                        "hash-1",
                        "Throughput",
                    )
                    .unwrap();
                let exp2 = s
                    .insert_experiment("m", "e", None, None, "{}", "hash-2", "Throughput")
                    .unwrap();
                assert!(exp2 > exp, "experiment ids are monotonic");
                s.append_measurement(exp, "llama-bench-grid", r#"{"score":42.0}"#)
                    .unwrap();
                s.append_event(exp, "measured", "grid of 6 rows").unwrap();
                s.append_event(exp, "adopted", "tune-search winner")
                    .unwrap();
                s.set_active_profile("m", "e", exp).unwrap();
                // Pointer is an upsert: re-pointing tracks the newest.
                s.set_active_profile("m", "e", exp2).unwrap();
                let pointer: i64 = s
                    .conn()
                    .query_row(
                        "SELECT experiment_id FROM active_profiles WHERE model='m' AND engine_tag='e'",
                        [],
                        |r| r.get(0),
                    )
                    .unwrap();
                assert_eq!(pointer, exp2);
                let events: i64 = s
                    .conn()
                    .query_row(
                        "SELECT COUNT(*) FROM optimization_events WHERE experiment_id = ?1",
                        rusqlite::params![exp],
                        |r| r.get(0),
                    )
                    .unwrap();
                assert_eq!(events, 2, "events append, never overwrite");
            }
        }
    }

    #[test]
    fn unit__utc_day_key__known_dates_and_a_sane_today() {
        // Epoch and a couple of known civil dates pin the algorithm
        // after its move out of the gateway.
        assert_eq!(utc_day_key(0), 1970_0101);
        assert_eq!(utc_day_key(86_400), 1970_0102);
        assert_eq!(utc_day_key(1_767_225_600), 2026_0101);
        // The live key must always be a current yyyymmdd: a hardcoded
        // test date slides out of the 30-day usage window the day
        // after it passes.
        assert!(utc_day_key(unix_now()) >= 2026_0101);
    }

    #[test]
    fn unit__usage_deltas__single_transaction_batch_accumulates() {
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        let s = Store::open(&dirs).unwrap();
        let d = |out: i64, req: i64| UsageDelta {
            out_tokens: out,
            requests: req,
            ..UsageDelta::default()
        };
        // Two buckets in one batch, one of them twice - the batch tx
        // must accumulate exactly like N sequential single deltas.
        // Day key derived from the clock: a hardcoded date slides out
        // of list_usage_days' 30-day window the day after it passes.
        let today = utc_day_key(unix_now());
        let batch = vec![
            (today, "a".to_string(), d(10, 1)),
            (today, "b".to_string(), d(5, 1)),
            (today, "a".to_string(), d(7, 2)),
        ];
        s.add_usage_deltas(&batch).unwrap();
        let rows = s.list_usage_days(30).unwrap();
        assert_eq!(rows.len(), 2);
        let a = rows.iter().find(|r| r.model == "a").unwrap();
        assert_eq!(a.out_tokens, 17);
        assert_eq!(a.requests, 3);
        let b = rows.iter().find(|r| r.model == "b").unwrap();
        assert_eq!(b.out_tokens, 5);
        assert_eq!(b.requests, 1);
        // A failing batch is all-or-nothing: dropping the table makes
        // every row fail together, nothing partial lands.
        s.conn().execute_batch("DROP TABLE usage_daily;").unwrap();
        let failing = vec![(today, "a".to_string(), d(1, 1))];
        assert!(s.add_usage_deltas(&failing).is_err());
        assert!(
            s.list_usage_days(30).is_err(),
            "failed batch must persist nothing (table still absent => no partial rows)"
        );
    }

    #[test]
    fn unit__profile_row__delete_profile_roundtrips_restore_semantics() {
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        let s = Store::open(&dirs).unwrap();
        assert!(
            s.get_profile("m", "e").unwrap().is_none(),
            "fresh store has no profile row"
        );
        let row = ProfileRow {
            model_name: "m".into(),
            engine_tag: "e".into(),
            args_hash: "h".into(),
            args_json: "[]".into(),
            benchmark_json: None,
            updated_at: 123,
        };
        s.upsert_profile(&row).unwrap();
        assert!(s.get_profile("m", "e").unwrap().is_some());
        s.delete_profile("m", "e").unwrap();
        assert!(
            s.get_profile("m", "e").unwrap().is_none(),
            "delete removes the tuned row"
        );
        // Restore is delete-when-absent: the guard's Drop on a profile
        // that never existed must be a no-op, not an error.
        s.delete_profile("m", "e").unwrap();
    }

    #[test]
    fn unit__experiment_getters__row_and_ordered_events_roundtrip() {
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        let s = Store::open(&dirs).unwrap();
        let id = s
            .insert_experiment(
                "qwen3.5-9b",
                "b1",
                Some("gpu=T|vram_mib=8188|cpu=x86_64"),
                Some("Q4_K_M"),
                r#"["--threads","8"]"#,
                "abc123",
                "Throughput",
            )
            .unwrap();
        assert!(
            s.get_experiment(id + 1).unwrap().is_none(),
            "unknown id reads as absent, not error"
        );
        let row = s.get_experiment(id).unwrap().expect("just inserted");
        assert_eq!(row.model, "qwen3.5-9b");
        assert_eq!(row.engine_tag, "b1");
        assert_eq!(row.quant.as_deref(), Some("Q4_K_M"));
        assert_eq!(row.config_json, r#"["--threads","8"]"#);
        assert_eq!(row.profile_hash, "abc123");
        assert_eq!(row.objective, "Throughput");
        for (kind, reason) in [
            ("attempted", "screen winner"),
            ("measured", "grid"),
            ("verified", "gain"),
        ] {
            s.append_event(id, kind, reason).unwrap();
        }
        let events = s.list_experiment_events(id).unwrap();
        let kinds: Vec<&str> = events.iter().map(|(_, k, _)| k.as_str()).collect();
        assert_eq!(kinds, ["attempted", "measured", "verified"]);
        assert!(events.iter().all(|(_, _, r)| !r.is_empty()));
    }

    #[test]
    fn unit__usage_daily__delta_accumulates_and_windows() {
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        let s = Store::open(&dirs).unwrap();
        // Two flushes for the same (day, model) accumulate; a second
        // model keeps its own bucket.
        s.add_usage_delta(
            20_261_028,
            "m1",
            &UsageDelta {
                in_tokens: 100,
                out_tokens: 40,
                cached_tokens: 80,
                requests: 2,
                gen_secs: 12.5,
                ttft_count: 2,
                ttft_ms_total: 900.0,
            },
        )
        .unwrap();
        s.add_usage_delta(
            20_261_028,
            "m1",
            &UsageDelta {
                in_tokens: 50,
                out_tokens: 10,
                cached_tokens: 0,
                requests: 1,
                gen_secs: 4.5,
                ttft_count: 1,
                ttft_ms_total: 250.0,
            },
        )
        .unwrap();
        s.add_usage_delta(
            20_261_028,
            "m2",
            &UsageDelta {
                in_tokens: 7,
                out_tokens: 3,
                cached_tokens: 0,
                requests: 1,
                gen_secs: 1.0,
                ttft_count: 1,
                ttft_ms_total: 100.0,
            },
        )
        .unwrap();
        let rows = s.list_usage_days(365).unwrap();
        assert_eq!(rows.len(), 2, "one row per (day, model)");
        let m1 = rows.iter().find(|r| r.model == "m1").unwrap();
        assert_eq!(
            (m1.in_tokens, m1.out_tokens, m1.cached_tokens, m1.requests),
            (150, 50, 80, 3)
        );
        assert!((m1.gen_secs - 17.0).abs() < 1e-9);
        assert_eq!(m1.ttft_count, 3);
        assert!((m1.ttft_ms_total - 1150.0).abs() < 1e-9);
    }

    #[test]
    fn unit__store_schema_upgrades__v17_to_v18_usage_daily() {
        // Simulate a v17 database: no usage_daily table, user_version
        // 17 - every pre-F4 store's shape. Reopen replays SCHEMA_SQL
        // and stamps 18; a usage delta round-trips on the upgraded
        // store, and the second reopen proves the no-op path.
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        {
            let s = Store::open(&dirs).unwrap();
            s.conn()
                .execute_batch("DROP TABLE usage_daily; PRAGMA user_version = 17;")
                .unwrap();
        }
        for pass in 0..2 {
            let s = Store::open(&dirs).unwrap();
            let v: i64 = s
                .conn()
                .query_row("PRAGMA user_version", [], |r| r.get(0))
                .unwrap();
            assert_eq!(v, i64::from(SCHEMA_VERSION));
            if pass == 0 {
                s.add_usage_delta(
                    20_261_028,
                    "m",
                    &UsageDelta {
                        in_tokens: 1,
                        out_tokens: 2,
                        cached_tokens: 3,
                        requests: 4,
                        gen_secs: 5.0,
                        ttft_count: 6,
                        ttft_ms_total: 7.0,
                    },
                )
                .unwrap();
            }
            let rows = s.list_usage_days(365).unwrap();
            assert_eq!(rows.len(), 1);
            assert_eq!(
                (rows[0].in_tokens, rows[0].out_tokens, rows[0].requests),
                (1, 2, 4)
            );
        }
    }

    #[test]
    fn unit__store_schema_upgrades__v14_to_v15() {
        // Simulate a v14 database: jobs and responses without the BLZ-1
        // `owner` columns, user_version 14 - the exact shape every store
        // upgraded from v0.26.0 has. (The live repro: a v14 store skipped
        // the whole migration block, so every owner INSERT failed and the
        // model-doctor poll 404'd.)
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        {
            let s = Store::open(&dirs).unwrap();
            s.conn()
                .execute_batch(
                    "DROP TABLE jobs; CREATE TABLE jobs (id TEXT PRIMARY KEY, kind TEXT NOT NULL, model TEXT, state TEXT NOT NULL, request_json TEXT NOT NULL DEFAULT '{}', result_json TEXT, error TEXT, artifact_path TEXT, created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL); \
                     DROP TABLE responses; CREATE TABLE responses (id TEXT PRIMARY KEY, model TEXT NOT NULL, input_json TEXT NOT NULL, output_json TEXT NOT NULL, input_tokens INTEGER, output_tokens INTEGER, ts INTEGER NOT NULL, conversation TEXT NOT NULL DEFAULT '', body_json TEXT); \
                     PRAGMA user_version = 14;",
                )
                .unwrap();
        }
        // Reopen: migrate() adds both owner columns, stamps the current
        // version, and owner-bearing writes round-trip on the upgraded
        // store. The second reopen proves presence-gated no-ops.
        for pass in 0..2 {
            let s = Store::open(&dirs).unwrap();
            let v: i32 = s
                .conn()
                .query_row("PRAGMA user_version", [], |r| r.get(0))
                .unwrap();
            assert_eq!(v, SCHEMA_VERSION);
            assert!(
                s.table_columns("jobs")
                    .unwrap()
                    .contains(&"owner".to_string())
            );
            assert!(
                s.table_columns("responses")
                    .unwrap()
                    .contains(&"owner".to_string())
            );
            if pass == 0 {
                s.insert_job(&JobRow {
                    id: "doc_up_1".into(),
                    kind: "doc".into(),
                    model: Some("m1".into()),
                    state: "completed".into(),
                    request_json: "{}".into(),
                    result_json: None,
                    error: None,
                    artifact_path: None,
                    owner: Some("alpha".into()),
                    created_at: 1,
                    updated_at: 1,
                })
                .unwrap();
                let upgraded = s.get_job("doc_up_1").unwrap().unwrap();
                assert_eq!(upgraded.owner.as_deref(), Some("alpha"));
            }
        }
    }

    #[test]
    fn unit__store_schema_upgrades__v10_to_v11() {
        // Simulate a v10 database: no bench_results table, user_version 10.
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        {
            let s = Store::open(&dirs).unwrap();
            s.conn()
                .execute_batch("DROP TABLE bench_results; PRAGMA user_version = 10;")
                .unwrap();
        }
        // Reopen: migrate() recreates the table, stamps v11, and the
        // accessors work on the upgraded store (the exact gap the live
        // bench hit: version-gated schema replay).
        let s = Store::open(&dirs).unwrap();
        let v: i32 = s
            .conn()
            .query_row("PRAGMA user_version", [], |r| r.get(0))
            .unwrap();
        assert_eq!(v, SCHEMA_VERSION);
        s.put_bench_result("m1", "lane-a", "[]").unwrap();
        assert!(s.latest_bench_result("m1", None).unwrap().is_some());
    }

    #[test]
    fn unit__store_schema_upgrades__v12_to_v13() {
        // Simulate a v12 database: the three measurement tables without
        // the v13 evidence-axes columns, one legacy row each, version 12.
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        {
            let s = Store::open(&dirs).unwrap();
            s.conn()
                .execute_batch(
                    "DROP TABLE bench_history; CREATE TABLE bench_history (id INTEGER PRIMARY KEY AUTOINCREMENT, ts INTEGER NOT NULL, engine_tag TEXT NOT NULL, model TEXT NOT NULL, tg_tokens_per_sec REAL, pp_tokens_per_sec REAL, ctx INTEGER, kind TEXT, ttft_ms REAL, gen_tps REAL, prompt_tps REAL, images_per_sec REAL, detail TEXT); \
                     DROP TABLE model_caps; CREATE TABLE model_caps (model TEXT NOT NULL, engine_tag TEXT NOT NULL, tested_at INTEGER NOT NULL, caps_json TEXT NOT NULL, PRIMARY KEY (model, engine_tag)); \
                     DROP TABLE bench_results; CREATE TABLE bench_results (model TEXT NOT NULL, engine_tag TEXT NOT NULL, payload_json TEXT NOT NULL, updated_at INTEGER NOT NULL, PRIMARY KEY (model, engine_tag)); \
                     INSERT INTO bench_results (model, engine_tag, payload_json, updated_at) VALUES ('m1', 'lane-a', '[]', 11); \
                     INSERT INTO model_caps (model, engine_tag, tested_at, caps_json) VALUES ('m1', 'lane-a', 11, '{}'); \
                     PRAGMA user_version = 12;",
                )
                .unwrap();
        }
        // Reopen: migrate() adds the axes columns, keeps legacy rows with
        // NULL axes (honest - axes capture starts at v13), stamps the
        // current schema version. A second reopen proves the ALTERs are
        // presence-gated no-ops.
        for _ in 0..2 {
            let s = Store::open(&dirs).unwrap();
            let v: i32 = s
                .conn()
                .query_row("PRAGMA user_version", [], |r| r.get(0))
                .unwrap();
            assert_eq!(v, SCHEMA_VERSION);
            for (table, want) in [
                ("bench_history", vec!["quant", "hw_fingerprint"]),
                ("model_caps", vec!["quant", "hw_fingerprint"]),
                (
                    "bench_results",
                    vec!["quant", "hw_fingerprint", "workload", "profile_hash"],
                ),
            ] {
                let have = s.table_columns(table).unwrap();
                for col in want {
                    assert!(
                        have.iter().any(|c| c == col),
                        "{table} lacks {col} after migration"
                    );
                }
            }
            let (_, _, at, axes) = s
                .latest_bench_result_with_axes("m1", None)
                .unwrap()
                .unwrap();
            assert_eq!(at, 11);
            assert_eq!(axes, EvidenceAxes::default(), "legacy row keeps NULL axes");
            let (_, _, _, caps_axes) = s.get_model_caps_dated_with_axes("m1").unwrap().unwrap();
            assert_eq!(caps_axes, EvidenceAxes::default());
        }
    }
    #[test]
    fn unit__one_active_engine__index_rejects_raw_double_active() {
        // The partial unique index is the schema-level guard: even a raw
        // SQL writer bypassing every Store method cannot create two
        // active engines in one slot (here: two llama.cpp rows).
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        let s = Store::open(&dirs).unwrap();
        s.upsert_engine(&engine_row("a", 10, true, EngineKind::LlamaCpp))
            .unwrap();
        let dup = s.conn().execute(
            "INSERT INTO engines (tag, asset, sha256, installed_at, active, manifest, kind) \
             VALUES ('b', 'cpu', 'x', 20, 1, '{}', 'llamacpp')",
            [],
        );
        // The slot key is an expression, which has no column to name, so
        // SQLite reports the violation against the index itself.
        let err = dup.expect_err("second active row must be rejected");
        assert_eq!(
            err.to_string(),
            "UNIQUE constraint failed: index 'one_active_engine_per_slot'"
        );
    }

    #[test]
    fn unit__upsert_engine__active_upsert_demotes_prior() {
        // Upserting a fresh active engine demotes the previous active in
        // the same transaction; conflict-upserts of an already-inactive
        // row never resurrect a zero-active store (legacy end states).
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        let s = Store::open(&dirs).unwrap();
        s.upsert_engine(&engine_row("a", 10, true, EngineKind::LlamaCpp))
            .unwrap();
        s.upsert_engine(&engine_row("b", 20, true, EngineKind::Sglang))
            .unwrap();
        let active: String = s
            .conn()
            .query_row("SELECT tag FROM engines WHERE active = 1", [], |r| r.get(0))
            .unwrap();
        assert_eq!(active, "b");
        // Conflict-reupsert of the demoted 'a' with active=true: the row
        // exists and is inactive - the guard skips the demote so 'b'
        // stays active, and the conflict-update itself ignores active.
        s.upsert_engine(&engine_row("a", 30, true, EngineKind::LlamaCpp))
            .unwrap();
        let active: String = s
            .conn()
            .query_row("SELECT tag FROM engines WHERE active = 1", [], |r| r.get(0))
            .unwrap();
        assert_eq!(active, "b");
    }

    #[test]
    fn unit__active_engine__answers_the_serving_slot_while_sdcpp_is_active() {
        // The flag is per slot: the serving kinds share one slot, sd.cpp
        // owns its own. Both rows hold their flag at once, and the
        // serving readers keep answering the chat lane.
        let (_t, s) = tmp_store();
        s.upsert_engine(&engine_row("b1-cuda", 10, true, EngineKind::LlamaCpp))
            .unwrap();
        s.upsert_engine(&engine_row("master-890", 20, true, EngineKind::SdCpp))
            .unwrap();
        let serving = s
            .active_engine()
            .unwrap()
            .expect("the serving slot is held");
        assert_eq!(
            (serving.tag.as_str(), serving.kind),
            ("b1-cuda", EngineKind::LlamaCpp)
        );
        assert_eq!(
            active_flags(&s),
            [
                ("master-890".to_string(), true),
                ("b1-cuda".to_string(), true)
            ]
        );
    }

    #[test]
    fn unit__active_engine_of_kind__answers_each_slots_holder() {
        let (_t, s) = tmp_store();
        s.upsert_engine(&engine_row("b1-cuda", 10, true, EngineKind::LlamaCpp))
            .unwrap();
        s.upsert_engine(&engine_row("master-890", 20, true, EngineKind::SdCpp))
            .unwrap();
        let of_kind = |kind| s.active_engine_of_kind(kind).unwrap().map(|r| r.tag);
        assert_eq!(of_kind(EngineKind::SdCpp).as_deref(), Some("master-890"));
        assert_eq!(of_kind(EngineKind::LlamaCpp).as_deref(), Some("b1-cuda"));
        // The serving slot is the llama.cpp row's: another serving kind
        // has no active row of its own, and an unclaimed slot is empty.
        assert_eq!(of_kind(EngineKind::Vllm), None);
        assert_eq!(of_kind(EngineKind::Whisper), None);
    }

    #[test]
    fn unit__upsert_engine__serving_upsert_demotes_only_the_serving_slot() {
        // A second llama.cpp row takes the serving slot from the first;
        // the sd.cpp row keeps its own slot's flag through both writes.
        let (_t, s) = tmp_store();
        s.upsert_engine(&engine_row("b1-cuda", 10, true, EngineKind::LlamaCpp))
            .unwrap();
        s.upsert_engine(&engine_row("master-890", 20, true, EngineKind::SdCpp))
            .unwrap();
        s.upsert_engine(&engine_row("b2000", 30, true, EngineKind::LlamaCpp))
            .unwrap();
        assert_eq!(
            s.active_engine().unwrap().map(|r| r.tag).as_deref(),
            Some("b2000")
        );
        assert_eq!(
            active_flags(&s),
            [
                ("b2000".to_string(), true),
                ("master-890".to_string(), true),
                ("b1-cuda".to_string(), false)
            ]
        );
    }

    #[test]
    fn unit__set_active_engine__sdcpp_tag_leaves_the_serving_row_active() {
        let (_t, s) = tmp_store();
        s.upsert_engine(&engine_row_of("b1-cuda", EngineKind::LlamaCpp, 10))
            .unwrap();
        s.upsert_engine(&engine_row_of("master-890", EngineKind::SdCpp, 20))
            .unwrap();
        s.set_active_engine("b1-cuda").unwrap();
        s.set_active_engine("master-890").unwrap();
        assert_eq!(
            s.active_engine().unwrap().map(|r| r.tag).as_deref(),
            Some("b1-cuda"),
            "selecting the sd.cpp lane must not touch the serving slot"
        );
        // The other direction holds too: a serving switch (here to a
        // venv text lane) leaves the sd.cpp slot alone.
        s.upsert_engine(&engine_row_of("sglang-0.5", EngineKind::Sglang, 30))
            .unwrap();
        s.set_active_engine("sglang-0.5").unwrap();
        assert_eq!(
            active_flags(&s),
            [
                ("sglang-0.5".to_string(), true),
                ("master-890".to_string(), true),
                ("b1-cuda".to_string(), false)
            ]
        );
    }

    #[test]
    fn unit__heal_active_engine__serving_slot_heals_without_clearing_the_sdcpp_row() {
        // (1) Missing serving slot: an sd.cpp row holds its own flag
        // while the chat lane sits inactive - the shape an sd.cpp
        // install left behind under the one-global-flag store. Heal
        // promotes the chat lane and leaves the sd.cpp flag alone.
        let (_t, s) = tmp_store();
        s.upsert_engine(&engine_row_of("b1-cuda", EngineKind::LlamaCpp, 10))
            .unwrap();
        s.upsert_engine(&engine_row("master-890", 20, true, EngineKind::SdCpp))
            .unwrap();
        assert_eq!(s.heal_active_engine().unwrap().as_deref(), Some("b1-cuda"));
        assert_eq!(
            active_flags(&s),
            [
                ("master-890".to_string(), true),
                ("b1-cuda".to_string(), true)
            ]
        );
        // A healthy serving slot stays a no-op, as before.
        assert_eq!(s.heal_active_engine().unwrap(), None);

        // (2) Duplicated serving slot (a legacy double-active store, the
        // v14 repair's input): heal keeps the row its succession rank
        // prefers - llama.cpp over a newer venv lane - and the sd.cpp
        // row keeps its flag.
        let (_t2, s2) = tmp_store();
        drop_engine_unique_indexes(&s2);
        s2.conn()
            .execute_batch(
                "INSERT INTO engines (tag, asset, sha256, installed_at, active, manifest, kind)
                 VALUES ('master-890', 'cpu', 'x', 30, 1, '{}', 'sdcpp');
                 INSERT INTO engines (tag, asset, sha256, installed_at, active, manifest, kind)
                 VALUES ('sglang-0.5', 'cpu', 'x', 20, 1, '{}', 'sglang');
                 INSERT INTO engines (tag, asset, sha256, installed_at, active, manifest, kind)
                 VALUES ('b1-cuda', 'cpu', 'x', 10, 1, '{}', 'llamacpp');",
            )
            .unwrap();
        assert_eq!(
            s2.heal_active_engine().unwrap().as_deref(),
            Some("b1-cuda"),
            "llamacpp outranks the newer sglang row"
        );
        assert_eq!(
            active_flags(&s2),
            [
                ("master-890".to_string(), true),
                ("sglang-0.5".to_string(), false),
                ("b1-cuda".to_string(), true)
            ]
        );
    }

    #[test]
    fn unit__one_active_engine_per_slot__index_collides_within_a_slot_only() {
        // The unique index guards one active row PER SLOT. Its rule is
        // stated here independently of the code under test - the serving
        // kinds share a slot, every other kind is its own - and checked
        // against every ordered pair of lanes through a writer that
        // bypasses every Store method.
        let serving = |k: EngineKind| k == EngineKind::LlamaCpp || k.is_venv_serving_lane();
        let (_t, s) = tmp_store();
        for first in EngineKind::ALL {
            for second in EngineKind::ALL {
                s.conn().execute("DELETE FROM engines", []).unwrap();
                s.upsert_engine(&engine_row("first", 10, true, first))
                    .unwrap();
                let same_slot = first == second || serving(first) && serving(second);
                let write = insert_active_row_raw(&s, "second", second.as_str());
                assert_eq!(
                    write.is_err(),
                    same_slot,
                    "{first:?} then {second:?}: same slot = {same_slot}"
                );
                let active: i64 = s
                    .conn()
                    .query_row("SELECT COUNT(*) FROM engines WHERE active = 1", [], |r| {
                        r.get(0)
                    })
                    .unwrap();
                assert_eq!(active, if same_slot { 1 } else { 2 });
            }
        }
    }

    #[test]
    fn unit__store_schema_upgrades__v26_swaps_the_one_active_index_for_the_per_slot_index() {
        // A v26 store differs from v27 by exactly one thing: the single
        // `one_active_engine` index. Reopen swaps it for the per-slot
        // index without touching the row that holds the flag, and a
        // second reopen has nothing left to do.
        let (t, s) = tmp_store();
        drop_engine_unique_indexes(&s);
        s.conn()
            .execute_batch(
                "CREATE UNIQUE INDEX one_active_engine ON engines(active) WHERE active = 1;
                 INSERT INTO engines (tag, asset, sha256, installed_at, active, manifest, kind)
                 VALUES ('b1-cuda', 'cpu', 'x', 10, 1, '{}', 'llamacpp');
                 PRAGMA user_version = 26;",
            )
            .unwrap();
        let index_names = |s: &Store| -> Vec<String> {
            s.conn()
                .prepare_cached(
                    "SELECT name FROM sqlite_master
                     WHERE type = 'index' AND tbl_name = 'engines' AND sql LIKE 'CREATE UNIQUE INDEX%'",
                )
                .unwrap()
                .query_map([], |r| r.get(0))
                .unwrap()
                .collect::<rusqlite::Result<_>>()
                .unwrap()
        };
        drop(s);
        let dirs = BlazarDirs {
            config_dir: t.path().join("cfg"),
            data_dir: t.path().join("data"),
        };
        for _ in 0..2 {
            let s = Store::open(&dirs).unwrap();
            let v: i32 = s
                .conn()
                .query_row("PRAGMA user_version", [], |r| r.get(0))
                .unwrap();
            assert_eq!(v, SCHEMA_VERSION);
            assert_eq!(
                index_names(&s),
                ["one_active_engine_per_slot".to_string()],
                "the single-slot index is gone, the per-slot index is live"
            );
            assert_eq!(
                active_flags(&s),
                [("b1-cuda".to_string(), true)],
                "no data rewrite: the flagged row keeps its flag"
            );
            // The per-slot guard is live: a second llama.cpp row in the
            // serving slot dies, an sd.cpp row beside it lands.
            assert!(insert_active_row_raw(&s, "b2000", "llamacpp").is_err());
            insert_active_row_raw(&s, "master-890", "sdcpp").unwrap();
            s.conn()
                .execute("DELETE FROM engines WHERE tag = 'master-890'", [])
                .unwrap();
        }
    }

    #[test]
    fn unit__store_schema_upgrades__v12_repairs_double_active() {
        // Simulate a v12 database with two active engines (possible only
        // via legacy writers predating the index): migration repairs to a
        // single active engine picked with heal_active_engine's
        // preference - lane rank beats installed_at, so the older
        // llamacpp lane wins over the newer whisper lane.
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        {
            let s = Store::open(&dirs).unwrap();
            s.conn()
                .execute_batch(
                    "DROP INDEX IF EXISTS one_active_engine; \
                     INSERT INTO engines (tag, asset, sha256, installed_at, active, manifest, kind) \
                     VALUES ('old-w', 'cpu', 'x', 200, 1, '{}', 'whisper'); \
                     INSERT INTO engines (tag, asset, sha256, installed_at, active, manifest, kind) \
                     VALUES ('keep-l', 'cpu', 'x', 100, 1, '{}', 'llamacpp'); \
                     PRAGMA user_version = 12;",
                )
                .unwrap();
        }
        let s = Store::open(&dirs).unwrap();
        let v: i32 = s
            .conn()
            .query_row("PRAGMA user_version", [], |r| r.get(0))
            .unwrap();
        assert_eq!(v, SCHEMA_VERSION);
        let active: String = s
            .conn()
            .query_row("SELECT tag FROM engines WHERE active = 1", [], |r| r.get(0))
            .unwrap();
        assert_eq!(active, "keep-l");
        // The per-slot index is live post-migration: whisper re-activating
        // its OWN slot while llamacpp holds the serving slot is legal.
        let cross_slot = s
            .conn()
            .execute("UPDATE engines SET active = 1 WHERE tag = 'old-w'", []);
        assert!(cross_slot.is_ok(), "whisper owns its own slot under v27");
        // A raw second active row in the SERVING slot still dies.
        let dup = s.conn().execute(
            "INSERT INTO engines (tag, asset, sha256, installed_at, active, manifest, kind) \
             VALUES ('l2', 'cpu', 'x', 50, 1, '{}', 'llamacpp')",
            [],
        );
        assert!(
            dup.is_err(),
            "the serving slot takes exactly one active row"
        );
        // Reopen is idempotent - nothing left to repair or create.
        drop(s);
        let s = Store::open(&dirs).unwrap();
        let v: i32 = s
            .conn()
            .query_row("PRAGMA user_version", [], |r| r.get(0))
            .unwrap();
        assert_eq!(v, SCHEMA_VERSION);
    }

    #[test]
    fn unit__store_schema_upgrades__v12_all_lazy_lands_zero_active() {
        // Overlapping actives with no text lane: migration demotes all of
        // them, matching what heal_active_engine would decide - the store
        // stays at zero-active until the next heal picks a lane.
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        {
            let s = Store::open(&dirs).unwrap();
            s.conn()
                .execute_batch(
                    "DROP INDEX IF EXISTS one_active_engine; \
                    DROP INDEX IF EXISTS one_active_engine_per_slot; \
                     INSERT INTO engines (tag, asset, sha256, installed_at, active, manifest, kind) \
                     VALUES ('w1', 'cpu', 'x', 200, 1, '{}', 'whisper'); \
                     INSERT INTO engines (tag, asset, sha256, installed_at, active, manifest, kind) \
                     VALUES ('w2', 'cpu', 'x', 300, 1, '{}', 'whisper'); \
                     PRAGMA user_version = 12;",
                )
                .unwrap();
        }
        let s = Store::open(&dirs).unwrap();
        let active: i64 = s
            .conn()
            .query_row("SELECT COUNT(*) FROM engines WHERE active = 1", [], |r| {
                r.get(0)
            })
            .unwrap();
        assert_eq!(active, 0);
        let v: i32 = s
            .conn()
            .query_row("PRAGMA user_version", [], |r| r.get(0))
            .unwrap();
        assert_eq!(v, SCHEMA_VERSION);
    }

    #[test]
    fn unit__store_evidence_axes__bench_results_round_trip() {
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        let s = Store::open(&dirs).unwrap();
        let axes = EvidenceAxes {
            quant: Some("Q4_K_M".into()),
            hw_fingerprint: Some("gpu=RTX 4070|vram_mib=8192|cpu=x86_64".into()),
            workload: None,
            profile_hash: Some("ab12".into()),
        };
        s.put_bench_result_with_axes("m1", "lane-a", "[]", &axes)
            .unwrap();
        let (_, _, _, read) = s
            .latest_bench_result_with_axes("m1", None)
            .unwrap()
            .unwrap();
        assert_eq!(read, axes);
        // Upsert semantics: a later write with empty axes overwrites the
        // stored axes - the row IS the latest measurement, not a merge.
        s.put_bench_result("m1", "lane-a", "[2]").unwrap();
        let (tag, payload, _, empty) = s
            .latest_bench_result_with_axes("m1", None)
            .unwrap()
            .unwrap();
        assert_eq!((tag.as_str(), payload.as_str()), ("lane-a", "[2]"));
        assert_eq!(empty, EvidenceAxes::default());
        // Pinned-lane lookups behave exactly like the pre-axes reader.
        s.put_bench_result_with_axes("m1", "lane-b", "[]", &axes)
            .unwrap();
        let (tag_b, _, _, axes_b) = s
            .latest_bench_result_with_axes("m1", Some("lane-b"))
            .unwrap()
            .unwrap();
        assert_eq!(
            (tag_b.as_str(), axes_b.quant.as_deref()),
            ("lane-b", Some("Q4_K_M"))
        );
        // The legacy reader still returns the same 3-tuple shape.
        let legacy = s
            .latest_bench_result("m1", Some("lane-b"))
            .unwrap()
            .unwrap();
        assert_eq!(legacy.0, "lane-b");
    }

    #[test]
    fn unit__store_evidence_axes__model_caps_round_trip() {
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        let s = Store::open(&dirs).unwrap();
        let axes = EvidenceAxes {
            quant: Some("Q4_0".into()),
            hw_fingerprint: Some("gpu=RTX 4070|vram_mib=8192|cpu=x86_64".into()),
            workload: None,
            profile_hash: None,
        };
        s.put_model_caps_with_axes("m1", "lane-a", "{}", &axes)
            .unwrap();
        let (_, _, caps, read) = s.get_model_caps_dated_with_axes("m1").unwrap().unwrap();
        assert_eq!((caps.as_str(), read.quant.as_deref()), ("{}", Some("Q4_0")));
        // Old writer delegates with empty axes and overwrites them.
        s.put_model_caps("m1", "lane-a", "{2}").unwrap();
        let (_, _, caps2, empty) = s.get_model_caps_dated_with_axes("m1").unwrap().unwrap();
        assert_eq!(caps2.as_str(), "{2}");
        assert_eq!(empty, EvidenceAxes::default());
        // The pre-axes reader keeps its exact 3-tuple contract.
        let (_, _, caps3) = s.get_model_caps_dated("m1").unwrap().unwrap();
        assert_eq!(caps3.as_str(), "{2}");
    }

    #[test]
    fn unit__store_evidence_axes__bench_history_round_trip() {
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        let s = Store::open(&dirs).unwrap();
        let axes = EvidenceAxes {
            quant: Some("Q4_K_M".into()),
            hw_fingerprint: Some("gpu=RTX 4070|vram_mib=8192|cpu=x86_64".into()),
            workload: None,
            profile_hash: None,
        };
        s.record_bench_with_axes("lane-a", "m1", 41.5, 1213.0, 4096, &axes)
            .unwrap();
        let (quant, hw): (Option<String>, Option<String>) = s
            .conn()
            .query_row(
                "SELECT quant, hw_fingerprint FROM bench_history WHERE model = 'm1'",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap();
        assert_eq!(
            (quant.as_deref(), hw.as_deref()),
            (
                Some("Q4_K_M"),
                Some("gpu=RTX 4070|vram_mib=8192|cpu=x86_64")
            )
        );
        // Old writer delegates with empty axes (append-only: NULL row).
        s.record_bench("lane-a", "m1", 40.0, 1100.0, 4096).unwrap();
        let nulls: i64 = s
            .conn()
            .query_row(
                "SELECT COUNT(*) FROM bench_history WHERE model = 'm1' AND quant IS NULL AND hw_fingerprint IS NULL",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(nulls, 1);
    }

    #[test]
    fn unit__evidence_axes__fingerprint_format_is_canonical() {
        // Canonical flat string - the format other code groups by in SQL.
        assert_eq!(
            EvidenceAxes::hw_fingerprint(Some("NVIDIA RTX 4070 Laptop GPU"), Some(8192), "x86_64")
                .as_deref(),
            Some("gpu=NVIDIA RTX 4070 Laptop GPU|vram_mib=8192|cpu=x86_64")
        );
        // Missing or blank GPU name -> not a fingerprint at all.
        assert_eq!(
            EvidenceAxes::hw_fingerprint(None, Some(8192), "x86_64"),
            None
        );
        assert_eq!(
            EvidenceAxes::hw_fingerprint(Some("  "), Some(8192), "x86_64"),
            None
        );
        // VRAM unknown is still a fingerprint (partial but groupable).
        assert_eq!(
            EvidenceAxes::hw_fingerprint(Some("RTX 4070"), None, "aarch64").as_deref(),
            Some("gpu=RTX 4070|cpu=aarch64")
        );
        // Manifest parsing: first device name + total_mib + host arch.
        let manifest = r#"{"devices":[{"name":"NVIDIA GeForce RTX 4070 Laptop GPU","total_mib":8192,"free_mib":8192}]}"#;
        let fp = EvidenceAxes::hw_fingerprint_from_manifest(manifest).unwrap();
        assert_eq!(
            fp,
            format!(
                "gpu=NVIDIA GeForce RTX 4070 Laptop GPU|vram_mib=8192|cpu={}",
                std::env::consts::ARCH
            )
        );
        // Broken manifests degrade to None, never a wrong fingerprint.
        assert_eq!(EvidenceAxes::hw_fingerprint_from_manifest("not json"), None);
        assert_eq!(EvidenceAxes::hw_fingerprint_from_manifest("{}"), None);
        assert_eq!(
            EvidenceAxes::hw_fingerprint_from_manifest(r#"{"devices":[]}"#),
            None
        );
    }

    #[test]
    fn unit__store_schema_upgrades__v9_to_v10() {
        // Simulate a v9 database: responses without the conversation/body_json
        // columns, user_version 9.
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        {
            let s = Store::open(&dirs).unwrap();
            s.conn()
                .execute_batch(
                    "DROP TABLE responses; CREATE TABLE responses (id TEXT PRIMARY KEY, model TEXT NOT NULL, input_json TEXT NOT NULL, output_json TEXT NOT NULL, input_tokens INTEGER, output_tokens INTEGER, ts INTEGER NOT NULL); INSERT INTO responses (id, model, input_json, output_json, input_tokens, output_tokens, ts) VALUES ('legacy', 'm', '[]', '[]', 1, 2, 100); PRAGMA user_version = 9;",
                )
                .unwrap();
        }
        // Reopen: migrate() adds the columns, keeps legacy rows, stamps v10.
        let s = Store::open(&dirs).unwrap();
        let v: i32 = s
            .conn()
            .query_row("PRAGMA user_version", [], |r| r.get(0))
            .unwrap();
        assert_eq!(v, SCHEMA_VERSION);
        let legacy = s.get_response("legacy").unwrap().unwrap();
        assert_eq!(legacy.model, "m");
        assert_eq!(legacy.conversation, "");
        assert!(legacy.body_json.is_none());
    }

    #[test]
    fn unit__conversations__stamp_list_delete() {
        let (_t, s) = tmp_store();
        let row = |id: &str, conv: &str, ts: i64| StoredResponseRow {
            id: id.into(),
            model: "m".into(),
            input_json: "[]".into(),
            output_json: "[]".into(),
            input_tokens: None,
            output_tokens: None,
            ts,
            conversation: conv.into(),
            body_json: None,
            owner: None,
        };
        // Same conversation, distinct timestamps; ordering must be ts ASC.
        s.put_response(&row("r2", "conv-a", 200)).unwrap();
        s.put_response(&row("r1", "conv-a", 100)).unwrap();
        s.put_response(&row("other", "conv-b", 150)).unwrap();

        let listed = s.list_conversation("conv-a", None).unwrap();
        assert_eq!(
            listed.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(),
            vec!["r1", "r2"],
            "conversation listing is chronological"
        );
        assert!(
            s.list_conversation("missing", None).unwrap().is_empty(),
            "missing conversation lists nothing"
        );

        let deleted = s.delete_conversation("conv-a", None).unwrap();
        assert_eq!(deleted, 2);
        assert!(
            s.list_conversation("conv-a", None).unwrap().is_empty(),
            "deleted conversation lists nothing"
        );
        // Other conversations untouched.
        assert_eq!(s.list_conversation("conv-b", None).unwrap().len(), 1);
    }

    #[test]
    fn unit__lane_class__reads_manifest_source_field() {
        use crate::engine_kind::LaneClass;
        let row = |manifest: String| EngineRow {
            tag: "t".into(),
            asset: "a".into(),
            sha256: "x".into(),
            installed_at: 0,
            active: false,
            manifest,
            kind: EngineKind::LlamaCpp,
        };
        // Fork provenance stamps Fork.
        assert_eq!(
            row(r#"{"source":"fork"}"#.into()).lane_class(),
            LaneClass::Fork
        );
        // Legacy/missing field and other sources stay mainstream.
        assert_eq!(row("{}".into()).lane_class(), LaneClass::Mainstream);
        assert_eq!(
            row(r#"{"source":"upstream"}"#.into()).lane_class(),
            LaneClass::Mainstream
        );
        // Undecodable manifest: fail toward the pre-fork default.
        assert_eq!(row("not json".into()).lane_class(), LaneClass::Mainstream);
    }

    #[test]
    fn unit__resolve_model_name__colon_swaps_only_onto_existing_rows() {
        let (_t, s) = tmp_store();
        s.upsert_model(&base_model("qwen3.5-9b")).unwrap();
        // Flat names pass through untouched (no store probe needed).
        assert_eq!(s.resolve_model_name("qwen3.5-9b"), "qwen3.5-9b");
        // ollama migrant input resolves onto the flat row.
        assert_eq!(s.resolve_model_name("qwen3.5:9b"), "qwen3.5-9b");
        // Miss on both forms returns the input verbatim (caller errors).
        assert_eq!(s.resolve_model_name("nope:9b"), "nope:9b");
    }

    #[test]
    fn unit__resolve_model_name__quant_tag_folds_onto_stem_row() {
        let (_t, s) = tmp_store();
        s.upsert_model(&base_model("qwen3.5-9b")).unwrap();
        // Ollama migrant name carrying the quant tag folds onto the
        // bare stem row (the tag names the file's quant, not the row).
        assert_eq!(s.resolve_model_name("qwen3.5:9b-q4_K_M"), "qwen3.5-9b");
        // Quant token matching is case-insensitive (tag casing varies
        // across registries).
        assert_eq!(s.resolve_model_name("qwen3.5:9b-Q8_0"), "qwen3.5-9b");
        // A row that genuinely keeps the quant suffix wins via the
        // plain colon swap BEFORE the fold can rewrite it.
        s.upsert_model(&base_model("model-a-q4_K_M")).unwrap();
        assert_eq!(s.resolve_model_name("model-a:q4_K_M"), "model-a-q4_K_M");
        // Unknown tails (ollama size/recency tags) never fold: the
        // input returns verbatim for the caller to error on.
        assert_eq!(
            s.resolve_model_name("qwen3.5:9b-latest"),
            "qwen3.5:9b-latest"
        );
        // A quant tail whose stem has no row stays verbatim too.
        assert_eq!(s.resolve_model_name("ghost:9b-q4_K_M"), "ghost:9b-q4_K_M");
    }

    #[test]
    fn unit__strip_quant_tag__known_tokens_and_rejection() {
        assert_eq!(
            strip_quant_tag("qwen3.5-9b-q4_K_M").as_deref(),
            Some("qwen3.5-9b")
        );
        assert_eq!(strip_quant_tag("m-f16").as_deref(), Some("m"));
        assert_eq!(strip_quant_tag("m-iq2_xxs").as_deref(), Some("m"));
        assert_eq!(strip_quant_tag("m-latest"), None);
        assert_eq!(strip_quant_tag("m-7b"), None);
        assert_eq!(strip_quant_tag("flatname"), None);
    }

    #[test]
    fn unit__model_from_row__empty_mmproj_dialect_reads_as_no_projector() {
        let (_t, s) = tmp_store();
        s.upsert_model(&base_model("text-only")).unwrap();
        // Simulate the empty-string dialect (hand-edited store / older
        // writer): both NULL and '' must read back as None so profile
        // never classifies the model as multimodal.
        s.conn()
            .execute(
                "UPDATE models SET mmproj_path = '' WHERE name = 'text-only'",
                [],
            )
            .unwrap();
        assert_eq!(s.get_model("text-only").unwrap().unwrap().mmproj_path, None);
        s.conn()
            .execute(
                "UPDATE models SET mmproj_path = NULL WHERE name = 'text-only'",
                [],
            )
            .unwrap();
        assert_eq!(s.get_model("text-only").unwrap().unwrap().mmproj_path, None);
        // A real projector path survives normalization.
        s.conn()
            .execute(
                "UPDATE models SET mmproj_path = '/tmp/mmproj-X.gguf' WHERE name = 'text-only'",
                [],
            )
            .unwrap();
        assert_eq!(
            s.get_model("text-only").unwrap().unwrap().mmproj_path,
            Some("/tmp/mmproj-X.gguf".into())
        );
    }

    fn base_model(name: &str) -> ModelRow {
        ModelRow {
            name: name.into(),
            repo: "o/x".into(),
            quant: "Q4_K_M".into(),
            path: "/tmp/x.gguf".into(),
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
        }
    }

    #[test]
    fn unit__upsert_model__rejects_a_projector_registered_as_weights() {
        let (_t, s) = tmp_store();
        for arch in ["clip", "CLIP"] {
            let mut m = base_model(&format!("ocr-{arch}"));
            m.arch = Some(arch.into());
            let err = s.upsert_model(&m).unwrap_err();
            assert!(
                err.to_string().contains("is a vision projector"),
                "teaching error, got: {err}"
            );
            assert!(s.get_model(&m.name).unwrap().is_none());
        }
        let mut lane = base_model("clip-vit");
        lane.arch = Some("CLIPModel".into());
        s.upsert_model(&lane).unwrap();
        s.upsert_model(&base_model("ocr-unknown")).unwrap();
    }

    #[test]
    fn unit__upsert_model__rejects_hash_in_name() {
        let (_t, s) = tmp_store();
        let err = s.upsert_model(&base_model("x#2")).unwrap_err();
        assert!(
            err.to_string().contains("reserved for replica keys"),
            "teaching error, got: {err}"
        );
        // The rejected row never lands.
        assert!(s.get_model("x#2").unwrap().is_none());
        // Normal names still work.
        s.upsert_model(&base_model("x")).unwrap();
        assert!(s.get_model("x").unwrap().is_some());
    }

    #[test]
    fn unit__engine_upsert_activate_cycle() {
        let (_t, s) = tmp_store();
        for tag in ["b100", "b200"] {
            s.upsert_engine(&EngineRow {
                tag: tag.into(),
                asset: "ubuntu-vulkan-x64".into(),
                sha256: format!("{tag}deadbeef"),
                installed_at: 1,
                active: false,
                manifest: "{}".into(),
                kind: EngineKind::LlamaCpp,
            })
            .unwrap();
        }
        assert!(s.active_engine().unwrap().is_none());
        s.set_active_engine("b100").unwrap();
        assert_eq!(s.active_engine().unwrap().unwrap().tag, "b100");
        s.set_active_engine("b200").unwrap();
        assert_eq!(s.active_engine().unwrap().unwrap().tag, "b200");
        // Re-activating an unknown tag errors AND leaves state untouched.
        assert!(s.set_active_engine("b999").is_err());
        assert_eq!(
            s.active_engine().unwrap().unwrap().tag,
            "b200",
            "failed activation must not clear the active engine"
        );
        assert_eq!(s.list_engines().unwrap().len(), 2);
    }

    fn engine_row_of(tag: &str, kind: EngineKind, installed_at: i64) -> EngineRow {
        EngineRow {
            tag: tag.into(),
            asset: "ubuntu-vulkan-x64".into(),
            sha256: format!("{tag}deadbeef"),
            installed_at,
            active: false,
            manifest: "{}".into(),
            kind,
        }
    }

    #[test]
    fn unit__heal_active_engine__venv_text_lanes_succeed_the_slot() {
        // The tier list predates mlx and the litert lane; this pin
        // holds them in the serving-succession tier the heal doc
        // promises (text lanes claim the slot, newest within tier).
        let (_t, s) = tmp_store();
        s.upsert_engine(&engine_row_of("mlx-0.32.2", EngineKind::Mlx, 20))
            .unwrap();
        s.upsert_engine(&engine_row_of("master-890", EngineKind::SdCpp, 50))
            .unwrap();
        s.upsert_engine(&engine_row_of("litert-0.19.1", EngineKind::OpenAiHost, 40))
            .unwrap();
        assert_eq!(
            s.heal_active_engine().unwrap().as_deref(),
            Some("litert-0.19.1"),
            "newest venv text lane heals; the newer sdcpp row never does"
        );
        assert_eq!(
            s.active_engine().unwrap().unwrap().kind,
            EngineKind::OpenAiHost
        );

        // An ACTIVE venv row is a healthy holder, and the native
        // llama.cpp lane still outranks a newer venv lane on heal.
        let (_t2, s2) = tmp_store();
        s2.upsert_engine(&engine_row(
            "litert-0.19.1",
            40,
            true,
            EngineKind::OpenAiHost,
        ))
        .unwrap();
        assert_eq!(s2.heal_active_engine().unwrap(), None);
        let (_t3, s3) = tmp_store();
        s3.upsert_engine(&engine_row_of("litert-0.19.1", EngineKind::OpenAiHost, 90))
            .unwrap();
        s3.upsert_engine(&engine_row_of("b100", EngineKind::LlamaCpp, 10))
            .unwrap();
        assert_eq!(
            s3.heal_active_engine().unwrap().as_deref(),
            Some("b100"),
            "the native llama.cpp lane outranks a newer litert row"
        );
    }

    #[test]
    #[allow(non_snake_case)]
    fn unit__heal_active_engine__zero_active_prefers_llamacpp_then_newest() {
        let (_t, s) = tmp_store();
        // llamacpp older than mistral.rs, whisper newest of all: kind
        // preference beats recency, and the lazy whisper lane never
        // claims the serving slot.
        s.upsert_engine(&engine_row_of("v0.9.3", EngineKind::MistralRs, 20))
            .unwrap();
        s.upsert_engine(&engine_row_of("b5130", EngineKind::Whisper, 30))
            .unwrap();
        s.upsert_engine(&engine_row_of("b100", EngineKind::LlamaCpp, 10))
            .unwrap();
        let healed = s.heal_active_engine().unwrap();
        assert_eq!(healed.as_deref(), Some("b100"));
        assert_eq!(s.active_engine().unwrap().unwrap().tag, "b100");
        // Without a llamacpp lane the newest serving engine wins; the
        // lazy whisper row still never does.
        let (_t2, s2) = tmp_store();
        s2.upsert_engine(&engine_row_of("v0.9.3", EngineKind::MistralRs, 20))
            .unwrap();
        s2.upsert_engine(&engine_row_of("sglang-0.5", EngineKind::Sglang, 40))
            .unwrap();
        s2.upsert_engine(&engine_row_of("b5130", EngineKind::Whisper, 60))
            .unwrap();
        assert_eq!(
            s2.heal_active_engine().unwrap().as_deref(),
            Some("sglang-0.5")
        );
    }

    #[test]
    fn unit__heal_active_engine__active_present_is_noop() {
        let (_t, s) = tmp_store();
        s.upsert_engine(&engine_row_of("b100", EngineKind::LlamaCpp, 10))
            .unwrap();
        s.set_active_engine("b100").unwrap();
        assert_eq!(s.heal_active_engine().unwrap(), None);
        assert_eq!(s.active_engine().unwrap().unwrap().tag, "b100");
    }

    #[test]
    fn unit__heal_active_engine__lazy_only_store_stays_unhealed() {
        // Only lazy lanes installed: the serving error path must stay
        // honest (activating whisper as the serving adapter would
        // regress the whisper-dethroning bug this store already fixed).
        let (_t, s) = tmp_store();
        s.upsert_engine(&engine_row_of("b5130", EngineKind::Whisper, 30))
            .unwrap();
        s.upsert_engine(&engine_row_of("master-890", EngineKind::SdCpp, 40))
            .unwrap();
        assert_eq!(s.heal_active_engine().unwrap(), None);
        assert!(s.active_engine().unwrap().is_none());
    }

    /// Forward-written row shape (2026-09-27 incident): a kind only a
    /// newer blazar understands must quarantine the row, not fail the
    /// roster read for every caller.
    #[test]
    fn unit__list_engines__unknown_kind_row_quarantined_not_fatal() {
        let (_t, s) = tmp_store();
        s.upsert_engine(&engine_row_of("b100", EngineKind::LlamaCpp, 10))
            .unwrap();
        s.conn()
            .execute(
                "INSERT INTO engines (tag, asset, sha256, installed_at, active, manifest, kind)
                 VALUES ('warp-9', 'overlay', 'deadbeef', 20, 0, '{}', 'warpdrive')",
                [],
            )
            .unwrap();
        let tags: Vec<String> = s
            .list_engines()
            .unwrap()
            .into_iter()
            .map(|e| e.tag)
            .collect();
        assert_eq!(tags, ["b100".to_string()]);
        assert_eq!(
            s.unknown_kind_engine_rows().unwrap(),
            [("warp-9".to_string(), "warpdrive".to_string())]
        );
    }

    /// The brick path itself: an unknown-kind row squatting on the
    /// active flag reads as absent, healing reclaims the slot for a
    /// known lane, and the forward row survives deactivated for the
    /// newer binary to reclaim.
    #[test]
    fn unit__active_engine__unknown_kind_row_treated_absent_and_heals() {
        let (_t, s) = tmp_store();
        s.conn()
            .execute(
                "INSERT INTO engines (tag, asset, sha256, installed_at, active, manifest, kind)
                 VALUES ('warp-9', 'overlay', 'deadbeef', 20, 1, '{}', 'warpdrive')",
                [],
            )
            .unwrap();
        s.upsert_engine(&engine_row_of("b100", EngineKind::LlamaCpp, 10))
            .unwrap();
        assert!(s.active_engine().unwrap().is_none());
        assert_eq!(s.heal_active_engine().unwrap().as_deref(), Some("b100"));
        assert_eq!(s.active_engine().unwrap().unwrap().tag, "b100");
        let warp_active: i64 = s
            .conn()
            .query_row("SELECT active FROM engines WHERE tag = 'warp-9'", [], |r| {
                r.get(0)
            })
            .unwrap();
        assert_eq!(warp_active, 0);
    }

    #[test]
    fn unit__model_roundtrip_and_delete() {
        let (_t, s) = tmp_store();
        let m = ModelRow {
            name: "qwen3-0.6b".into(),
            repo: "ggml-org/Qwen3-0.6B-GGUF".into(),
            quant: "Q4_K_M".into(),
            path: "/models/qwen3-0.6b-q4_k_m.gguf".into(),
            bytes: 500_000_000,
            sha256: Some("abc".into()),
            mmproj_path: None,
            components: vec![],
            shards: 2,
            arch: Some("qwen3".into()),
            params: Some(0.6),
            ctx_train: Some(32_768),
            pulled_at: 42,
            last_used_at: 42,

            license: None,
        };
        s.upsert_model(&m).unwrap();
        let got = s.get_model("qwen3-0.6b").unwrap().unwrap();
        assert_eq!(got, m);
        assert_eq!(s.list_models().unwrap().len(), 1);
        assert!(s.delete_model("qwen3-0.6b").unwrap());
        assert!(!s.delete_model("qwen3-0.6b").unwrap());
        assert!(s.get_model("qwen3-0.6b").unwrap().is_none());
    }

    #[test]
    fn unit__model_roundtrip__license_round_trips_and_replaces() {
        let (_t, s) = tmp_store();
        let m = ModelRow {
            name: "qwen3-0.6b".into(),
            repo: "ggml-org/Qwen3-0.6B-GGUF".into(),
            quant: "Q4_K_M".into(),
            path: "/models/qwen3-0.6b-q4_k_m.gguf".into(),
            bytes: 500_000_000,
            sha256: Some("abc".into()),
            mmproj_path: None,
            components: vec![],
            shards: 1,
            arch: Some("qwen3".into()),
            params: Some(0.6),
            ctx_train: Some(32_768),
            pulled_at: 42,
            last_used_at: 42,
            license: Some("apache-2.0".into()),
        };
        s.upsert_model(&m).unwrap();
        assert_eq!(
            s.get_model("qwen3-0.6b")
                .unwrap()
                .unwrap()
                .license
                .as_deref(),
            Some("apache-2.0")
        );
        assert_eq!(
            s.list_models().unwrap()[0].license.as_deref(),
            Some("apache-2.0")
        );
        // A re-pull replaces the licence (excluded.license wins on
        // conflict, same as every other captured fact).
        let mut re = m.clone();
        re.license = Some("mit".into());
        s.upsert_model(&re).unwrap();
        assert_eq!(
            s.get_model("qwen3-0.6b")
                .unwrap()
                .unwrap()
                .license
                .as_deref(),
            Some("mit")
        );
    }

    #[test]
    fn unit__profile_upsert_replaces() {
        let (_t, s) = tmp_store();
        let p = ProfileRow {
            model_name: "m".into(),
            engine_tag: "b1".into(),
            args_hash: "h1".into(),
            args_json: "[\"--jinja\"]".into(),
            benchmark_json: None,
            updated_at: 1,
        };
        s.upsert_profile(&p).unwrap();
        let mut p2 = p.clone();
        p2.args_hash = "h2".into();
        p2.updated_at = 2;
        s.upsert_profile(&p2).unwrap();
        let got = s.get_profile("m", "b1").unwrap().unwrap();
        assert_eq!((got.args_hash.as_str(), got.updated_at), ("h2", 2));
    }

    #[test]
    fn unit__lora_add_list_delete() {
        let (_t, s) = tmp_store();
        let id = s
            .add_lora("m", "/loras/a.bin", 0.8, Some("aaa111"))
            .unwrap();
        s.add_lora("other", "/loras/b.bin", 1.0, None).unwrap();
        let for_m = s.list_loras(Some("m")).unwrap();
        assert_eq!(for_m.len(), 1);
        assert!((for_m[0].scale - 0.8).abs() < f64::EPSILON);
        assert_eq!(for_m[0].sha256.as_deref(), Some("aaa111"));
        let other = s.list_loras(Some("other")).unwrap();
        assert_eq!(other[0].sha256, None);
        assert_eq!(s.list_loras(None).unwrap().len(), 2);
        assert!(s.delete_lora(id).unwrap());
        assert_eq!(s.list_loras(Some("m")).unwrap().len(), 0);
    }

    #[test]
    fn unit__migrate_v23__adds_loras_sha256_to_legacy_stores() {
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        // Hand-build a v22 store: loras WITHOUT the sha256 column and
        // one legacy row, exactly the shape pre-v23 databases had.
        std::fs::create_dir_all(&dirs.data_dir).unwrap();
        {
            let raw = rusqlite::Connection::open(dirs.data_dir.join("blazar.db")).unwrap();
            raw.execute_batch(
                "CREATE TABLE loras (
                    id         INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_name TEXT NOT NULL,
                    path       TEXT NOT NULL,
                    scale      REAL NOT NULL DEFAULT 1.0
                );
                 INSERT INTO loras (model_name, path, scale)
                 VALUES ('m', '/loras/legacy.gguf', 1.0);
                 PRAGMA user_version = 22;",
            )
            .unwrap();
        }
        // Opening runs the migration ladder: guarded ALTER adds the
        // column, the ladder stamps the CURRENT schema version (v23
        // added the column; v24 added usage_workload), and the legacy
        // row survives with its honest NULL.
        let s = Store::open(&dirs).unwrap();
        let version: i32 = s
            .conn
            .query_row("PRAGMA user_version", [], |r| r.get(0))
            .unwrap();
        assert_eq!(version, SCHEMA_VERSION);
        let rows = s.list_loras(Some("m")).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].path, "/loras/legacy.gguf");
        assert_eq!(rows[0].sha256, None);
        // New writes carry the digest; both live side-by-side.
        s.add_lora("m", "/loras/new.gguf", 1.0, Some("bbb222"))
            .unwrap();
        let rows = s.list_loras(Some("m")).unwrap();
        assert_eq!(rows[1].sha256.as_deref(), Some("bbb222"));
    }

    #[test]
    fn unit__migrate_v25__adds_models_license_to_legacy_stores() {
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        // Hand-build a v24 store: models WITHOUT the license column and
        // one legacy row, exactly the shape pre-v25 databases had.
        std::fs::create_dir_all(&dirs.data_dir).unwrap();
        {
            let raw = rusqlite::Connection::open(dirs.data_dir.join("blazar.db")).unwrap();
            raw.execute_batch(
                "CREATE TABLE models (
                    name        TEXT PRIMARY KEY,
                    repo        TEXT NOT NULL,
                    quant       TEXT NOT NULL,
                    path        TEXT NOT NULL,
                    bytes       INTEGER NOT NULL,
                    sha256      TEXT,
                    mmproj_path TEXT,
                    components  TEXT NOT NULL DEFAULT '[]',
                    shards      INTEGER NOT NULL DEFAULT 1,
                    arch        TEXT,
                    params      REAL,
                    ctx_train   INTEGER,
                    pulled_at   INTEGER NOT NULL,
                    last_used_at INTEGER NOT NULL DEFAULT 0
                );
                 INSERT INTO models (name, repo, quant, path, bytes, pulled_at)
                 VALUES ('legacy', 'o/m', 'Q4_K_M', '/models/legacy.gguf', 10, 1);
                 PRAGMA user_version = 24;",
            )
            .unwrap();
        }
        // Opening runs the migration ladder: the guarded ALTER adds the
        // column, the ladder stamps the CURRENT schema version, and the
        // legacy row survives with its honest NULL. New writes persist.
        let s = Store::open(&dirs).unwrap();
        let version: i32 = s
            .conn
            .query_row("PRAGMA user_version", [], |r| r.get(0))
            .unwrap();
        assert_eq!(version, SCHEMA_VERSION);
        let legacy = s.get_model("legacy").unwrap().unwrap();
        assert_eq!(legacy.license, None);
        let mut fresh = legacy.clone();
        fresh.name = "fresh".into();
        fresh.license = Some("apache-2.0".into());
        s.upsert_model(&fresh).unwrap();
        assert_eq!(
            s.get_model("fresh").unwrap().unwrap().license.as_deref(),
            Some("apache-2.0")
        );
    }

    /// The quantized-safetensors routing signal: pull-convention dir
    /// names carry the quant-method token; `quant` column values never
    /// enter it (awq rows pull as `4BIT`, fp8-dynamic as `BF16`).
    #[test]
    fn unit__quantized_safetensors_signal__tokens_and_boundaries() {
        let row = |name: &str, repo: &str, path: &str| ModelRow {
            name: name.into(),
            repo: repo.into(),
            quant: "BF16".into(), // unreliable on purpose - never read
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
        // The live incident rows: awq/gptq/fp8 dirs quantize true.
        assert!(
            row(
                "qwen2.5-0.5b-instruct-awq",
                "qwen/qwen2.5-0.5b-instruct-awq",
                "/models/qwen2.5-0.5b-instruct-awq.d"
            )
            .is_quantized_safetensors()
        );
        assert!(row("m-gptq", "r", "/models/m-gptq.d").is_quantized_safetensors());
        assert!(row("m-fp8-dynamic", "r", "/models/m-fp8-dynamic.d").is_quantized_safetensors());
        // Word boundary: 'hawk' embeds awq as a substring but splits
        // into its own token - stays a normal lane.
        assert!(!row("hawk", "r", "/models/hawk.d").is_quantized_safetensors());
        // Plain BF16 dir: the lane mistral.rs serves perfectly.
        assert!(
            !row(
                "qwen2.5-0.5b-instruct",
                "qwen/qwen2.5-0.5b-instruct",
                "/models/qwen2.5-0.5b-instruct.d"
            )
            .is_quantized_safetensors()
        );
        // GGUF never counts, even when the filename carries a token.
        assert!(!row("m-awq", "r", "/models/m-awq-q4_k_m.gguf").is_quantized_safetensors());
        // Repo token alone (a dir renamed clean) still signals.
        assert!(quantized_safetensors_signal(
            "renamed",
            "qwen/qwen2.5-0.5b-instruct-awq",
            "/models/renamed.d"
        ));
    }

    /// The MLX routing signal: token marker first, then the on-disk
    /// layout probe for dirs renamed away from every `mlx` token (the
    /// mlx-community misroute class). Fixture fingerprints mirror the
    /// real layouts pulled on this box: MLX quant dirs carry
    /// numeric `bits`+`group_size` with no `quant_method`; AWQ/GPTQ
    /// dirs stamp `quant_method`; plain bf16 dirs carry no block.
    #[test]
    fn unit__mlx_signal__token_and_layout_probe_fallback() {
        let tmp = tempfile::tempdir().unwrap();
        let write_cfg = |dir: &str, json: &str| {
            let d = tmp.path().join(dir);
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join("config.json"), json).unwrap();
            d.to_string_lossy().into_owned()
        };

        // Token signal (no disk access needed).
        assert!(mlx_signal(
            "qwen3-4b-4bit",
            "mlx-community/qwen3-4b-4bit",
            "/x"
        ));
        assert!(mlx_signal("m-mlx", "r", "/models/m-mlx.d"));
        // 'hawkmxl' splits into hawk + mxl - not the mlx token.
        assert!(!mlx_signal("hawkmxl", "r", "/models/hawkmxl.d"));

        // MLX quant layout, no token anywhere: the probe routes it.
        let mlx = write_cfg(
            "renamed-4bit",
            r#"{"quantization":{"bits":4,"group_size":64},"quantization_config":{"bits":4,"group_size":64}}"#,
        );
        assert!(mlx_signal("renamed-4bit", "someorg/renamed-4bit", &mlx));

        // quant_method present (torchao/AWQ/GPTQ stamps) - NOT mlx.
        let awq = write_cfg(
            "m-awq",
            r#"{"quantization_config":{"bits":4,"group_size":128,"quant_method":"torchao"}}"#,
        );
        assert!(!mlx_signal("m", "someorg/m", &awq));

        // bits/group_size under quantization but quant_method under the
        // mirrored key: still a quant-method-stamped dir.
        let gptq = write_cfg(
            "m-gptq",
            r#"{"quantization":{"bits":4,"group_size":128},"quantization_config":{"quant_method":"gptq"}}"#,
        );
        assert!(!mlx_signal("m", "someorg/m", &gptq));

        // Plain bf16 dir: no quantization block at all.
        let plain = write_cfg("m-bf16", r#"{"model_type":"qwen3"}}"#);
        assert!(!mlx_signal("m", "someorg/m", &plain));

        // Missing numeric fields do not probe true.
        let half = write_cfg("m-half", r#"{"quantization":{"bits":4}}"#);
        assert!(!mlx_signal("m", "someorg/m", &half));

        // No config.json / not a dir: token-only behavior preserved.
        assert!(!mlx_signal("m", "someorg/m", "/nonexistent/m"));
        let gguf = tmp.path().join("m.gguf");
        std::fs::write(&gguf, b"gguf").unwrap();
        assert!(!mlx_signal("m", "someorg/m", gguf.to_str().unwrap()));
    }

    #[test]
    fn unit__reopen_migrates_idempotently() {
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        {
            let s = Store::open(&dirs).unwrap();
            s.upsert_model(&ModelRow {
                name: "m".into(),
                repo: "r".into(),
                quant: "Q4_K_M".into(),
                path: "p".into(),
                bytes: 1,
                sha256: None,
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
            .unwrap();
        }
        // Second open must not lose or duplicate data.
        let s2 = Store::open(&dirs).unwrap();
        assert_eq!(s2.list_models().unwrap().len(), 1);
        let v: i32 = s2
            .conn()
            .query_row("PRAGMA user_version", [], |r| r.get(0))
            .unwrap();
        assert_eq!(v, SCHEMA_VERSION);
    }

    #[test]
    fn unit__migrate_v4_db__adds_components_col_and_keeps_rows() {
        // A database last written by a v4 daemon: models table without
        // any diffusion columns. Opening it must add the components
        // column in place, keep every existing row, and read the set as
        // empty (that emptiness is the text-model domain marker).
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        std::fs::create_dir_all(&dirs.data_dir).unwrap();
        {
            let conn = Connection::open(dirs.db_file()).unwrap();
            conn.execute_batch(
                "CREATE TABLE models (
                    name       TEXT PRIMARY KEY,
                    repo       TEXT NOT NULL,
                    quant      TEXT NOT NULL,
                    path       TEXT NOT NULL,
                    bytes      INTEGER NOT NULL,
                    sha256     TEXT,
                    mmproj_path TEXT,
                    shards     INTEGER NOT NULL DEFAULT 1,
                    arch       TEXT,
                    params     REAL,
                    ctx_train  INTEGER,
                    pulled_at  INTEGER NOT NULL
                );
                INSERT INTO models (name, repo, quant, path, bytes, shards, pulled_at)
                VALUES ('old-m', 'r', 'Q4_K_M', 'p', 7, 1, 1);
                PRAGMA user_version = 4;",
            )
            .unwrap();
        }
        let s = Store::open(&dirs).unwrap();
        let mut cols = s
            .conn()
            .prepare_cached("PRAGMA table_info(models)")
            .unwrap();
        let mut rows = cols.query([]).unwrap();
        let mut names: Vec<String> = Vec::new();
        while let Some(r) = rows.next().unwrap() {
            names.push(r.get::<_, String>(1).unwrap());
        }
        names.sort_unstable();
        assert!(
            names.iter().any(|n| n == "components"),
            "missing components: {names:?}"
        );
        let old = s.get_model("old-m").unwrap().unwrap();
        assert_eq!(old.bytes, 7);
        assert_eq!(old.components.len(), 0);
        assert!(!old.has_component_set());
        // And the new field roundtrips through the migrated table.
        s.upsert_model(&ModelRow {
            name: "qwen-image-2.1".into(),
            repo: "abenzerps/Qwen-Image-2.1-GGUF".into(),
            quant: "Q4_K_M".into(),
            path: "p.gguf".into(),
            bytes: 4_608_000_000,
            sha256: None,
            mmproj_path: None,
            components: vec![
                ComponentFile::new("--vae", "vae.safetensors"),
                ComponentFile::new("--llm", "te.gguf"),
            ],
            shards: 1,
            arch: None,
            params: None,
            ctx_train: None,
            pulled_at: 2,
            last_used_at: 2,

            license: None,
        })
        .unwrap();
        let set = s.get_model("qwen-image-2.1").unwrap().unwrap();
        assert_eq!(set.component("--vae"), Some("vae.safetensors"));
        assert_eq!(set.component("--llm"), Some("te.gguf"));
        assert!(set.has_component_set());
        assert!(!set.serves_image_edits());
        assert_eq!(s.list_models().unwrap().len(), 2);
    }

    #[test]
    fn unit__migrate_v5_db__folds_legacy_component_cols_and_drops_them() {
        // v5 wrote three fixed columns (--vae/--llm/--llm_vision paths).
        // v6 folds them into the flag-keyed components JSON and drops
        // the legacy columns - FLUX needs --t5xxl/--clip_l, which the
        // fixed shape could never carry.
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        std::fs::create_dir_all(&dirs.data_dir).unwrap();
        {
            let conn = Connection::open(dirs.db_file()).unwrap();
            conn.execute_batch(
                "CREATE TABLE models (
                    name       TEXT PRIMARY KEY,
                    repo       TEXT NOT NULL,
                    quant      TEXT NOT NULL,
                    path       TEXT NOT NULL,
                    bytes      INTEGER NOT NULL,
                    sha256     TEXT,
                    mmproj_path TEXT,
                    vae_path     TEXT,
                    llm_path     TEXT,
                    llm_vision_path TEXT,
                    shards     INTEGER NOT NULL DEFAULT 1,
                    arch       TEXT,
                    params     REAL,
                    ctx_train  INTEGER,
                    pulled_at  INTEGER NOT NULL
                );
                INSERT INTO models (name, repo, quant, path, bytes, shards, pulled_at,
                                    vae_path, llm_path, llm_vision_path)
                VALUES ('qwen', 'r', 'Q4_K_M', 'p', 7, 1, 1,
                        'vae.safetensors', 'te.gguf', 'vis.gguf'),
                       ('text-m', 'r', 'Q4_K_M', 't', 8, 1, 1, NULL, NULL, NULL);
                PRAGMA user_version = 5;",
            )
            .unwrap();
        }
        let s = Store::open(&dirs).unwrap();
        let qwen = s.get_model("qwen").unwrap().unwrap();
        assert_eq!(
            qwen.components,
            vec![
                ComponentFile::new("--vae", "vae.safetensors"),
                ComponentFile::new("--llm", "te.gguf"),
                ComponentFile::new("--llm_vision", "vis.gguf"),
            ]
        );
        assert!(qwen.serves_image_edits());
        let text = s.get_model("text-m").unwrap().unwrap();
        assert_eq!(text.components.len(), 0);
        let mut cols = s
            .conn()
            .prepare_cached("PRAGMA table_info(models)")
            .unwrap();
        let mut rows = cols.query([]).unwrap();
        while let Some(r) = rows.next().unwrap() {
            let name: String = r.get(1).unwrap();
            assert!(
                !name.ends_with("_path") || name == "mmproj_path",
                "legacy column {name} survived the fold"
            );
        }
    }
}
