//! Ollama-compat surface (drop-in `OLLAMA_HOST` replacement). Shapes
//! mirrored from ollama's upstream `api/types.go`; divergences are
//! deliberate and documented:
//! - `options.num_ctx` restarts the instance at the requested size (never
//!   silently truncates - complaint #13)
//! - `keep_alive` honored: number>0 pins N s, 0 evicts after this request,
//!   -1 pins forever (complaint #12)
//! - unknown options -> 400 listing them (no silent drops)

use std::sync::Arc;

use axum::Extension;
use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};
use std::fmt::Write as _;
use tokio_stream::StreamExt as TsExt;

use crate::TraceId;
use crate::proxy::{affinity_hash, child_auth, child_base, ensure_with_admission, resolve_model};
use crate::queue::Priority;
use crate::semcache;
use crate::sentinel;
use crate::state::AppState;
use crate::translate as tr;

pub(crate) fn api_error(status: u16, message: &str) -> Response {
    (
        StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
        axum::Json(json!({"error": message})),
    )
        .into_response()
}

/// Ollama API level this gateway's surface emulates. Version-gated
/// clients (open-webui, ollama SDK feature probes) compare `version`
/// against upstream ollama releases — reporting our own package version
/// here makes them mis-detect capability. Bump when the emulated surface
/// gains/changes ollama features.
const OLLAMA_API_COMPAT_VERSION: &str = "0.34.4";

/// GET /api/version
pub async fn version() -> Response {
    // `name` is the daemon's identity marker: doctor (and anything else
    // probing a bound port) must distinguish a blazar daemon from a
    // pre-rename one or a foreign server that happens to answer HTTP.
    // `version` reports the emulated ollama API level (see const above);
    // `blazar_version` carries the daemon's own package version.
    axum::Json(json!({
        "name": "blazar",
        "version": OLLAMA_API_COMPAT_VERSION,
        "blazar_version": env!("CARGO_PKG_VERSION"),
    }))
    .into_response()
}

/// POST /api/tokenize — exact token count via the live engine.
///
/// Ollama-compat shape: `{"model": "...", "prompt": "..."}` -> `{"count": N}`.
/// `model` resolves through the store ladder like a chat request (tag,
/// alias or canonical name). The gateway holds no in-process tokenizer
/// (exact counts come from the running child engine, same source
/// `enforce_prompt_fits` uses); a model that is not resident answers 503
/// with a warm-up hint rather than silently spawning a multi-GiB load
/// from a counting probe. Engines without a tokenize route answer 501.
pub async fn tokenize(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    use serde_json::json;

    let req: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return api_error(400, &format!("invalid JSON: {e}")),
    };
    let model = req["model"].as_str().unwrap_or_default();
    let prompt = req["prompt"].as_str().unwrap_or_default();
    if model.is_empty() {
        return api_error(400, "missing `model` field");
    }
    let engine = match crate::tokenize::resolve_resident(&state, model) {
        Ok(engine) => engine,
        Err((status, message)) => return api_error(status, &message),
    };

    match crate::tokenize::count_prompt(&state, &engine, prompt).await {
        Ok(count) => axum::Json(json!({ "count": count })).into_response(),
        Err(e @ crate::tokenize::TokenizeError::Unsupported(_)) => api_error(501, &e.to_string()),
        Err(e) => api_error(502, &e.to_string()),
    }
}

/// GET /api/watch - live SSE tail of sentinel records (`blazar watch`).
/// Each committed record arrives as `data: {record json}`; a lagged
/// consumer gets a resync note and keeps streaming. History is `why`'s
/// job; this is strictly live.
pub async fn watch(State(state): State<Arc<AppState>>) -> Response {
    let scrub = state.cfg().pii_scrub;
    let rx = state.sentinel.watch();
    let stream = futures::stream::unfold((rx, scrub), |(mut rx, scrub)| async move {
        match rx.recv().await {
            Ok(record) => {
                let mut j = record.to_json();
                if scrub {
                    j = crate::scrub::scrub_value(&j);
                }
                Some((
                    Ok::<Bytes, std::io::Error>(Bytes::from(format!("data: {j}\n\n"))),
                    (rx, scrub),
                ))
            }
            Err(tokio::sync::broadcast::error::RecvError::Lagged(n)) => Some((
                Ok(Bytes::from(format!(
                    "data: {{\"note\":\"watch lagged, {n} records skipped\"}}\n\n"
                ))),
                (rx, scrub),
            )),
            Err(tokio::sync::broadcast::error::RecvError::Closed) => None,
        }
    });
    Response::builder()
        .status(200)
        .header("content-type", "text/event-stream")
        .header("cache-control", "no-cache")
        .body(Body::from_stream(stream))
        .unwrap_or_else(|e| api_error(500, &format!("watch body: {e}")))
}

/// GET /api/why - the sentinel ring: what the model returned,
/// what was wrong with it, which knob fixes it. Powers `blazar why`.
/// `sentinel: false` reports the kill-switch state instead of an error:
/// silent-empty is the exact failure mode this exists to expose.
/// Params: `trace=<id>` (exact match), `model=<substr>`,
/// `code=<substr>` (detection code), `flagged=1` (detection-carrying
/// records only), `limit=<n>` (default 10, capped at the ring size) -
/// filters apply before the newest-first cut so flagged records older
/// than the latest clean batch stay reachable.
/// Minimal percent-decoding for hand-parsed query values (F19: model
/// names like `Qwen3%2F0.6` must round-trip; `+` is left alone since
/// path-shaped values never use the form-encoding space convention).
/// Deterministic-isolation intent for an ollama-shaped request body
/// (F4): `options.temperature <= 0` with `options.seed` present on a
/// model that enabled `deterministic_isolate`. `req` is the already
/// parsed JSON every ollama handler holds before admission.
fn isolate_call(state: &std::sync::Arc<crate::state::AppState>, model: &str, req: &Value) -> bool {
    crate::proxy::exclusive_intent(
        state,
        model,
        req.pointer("/options/temperature").and_then(Value::as_f64),
        req.pointer("/options/seed").and_then(Value::as_i64),
    )
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            let hi = (b[i + 1] as char).to_digit(16);
            let lo = (b[i + 2] as char).to_digit(16);
            if let (Some(hi), Some(lo)) = (hi, lo) {
                // to_digit(16) caps each at 0xF, so the sum is always <= 255.
                out.push(u8::try_from(hi * 16 + lo).expect("hex digit pair <= 0xFF"));
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub async fn why(State(state): State<Arc<AppState>>, uri: Uri) -> Response {
    let q = uri.query().unwrap_or_default();
    let mut trace = None;
    let mut model = None;
    let mut code = None;
    let mut flagged_only = false;
    let mut limit = 10usize;
    for pair in q.split('&') {
        if let Some(v) = pair.strip_prefix("trace=") {
            trace = Some(percent_decode(v));
        } else if let Some(v) = pair.strip_prefix("model=") {
            model = Some(percent_decode(v));
        } else if let Some(v) = pair.strip_prefix("code=") {
            code = Some(percent_decode(v));
        } else if pair == "flagged=1" {
            flagged_only = true;
        } else if let Some(v) = pair.strip_prefix("limit=") {
            limit = v.parse().unwrap_or(10);
        }
    }
    // Scan the full ring (not a fixed 100) so filtered views reach older
    // records; the cap + take live in filter_why_records. `limit` above
    // RING_CAP would just return the whole ring - clamp for honesty.
    let records = sentinel::filter_why_records(
        state.sentinel.why(trace.as_deref(), sentinel::RING_CAP),
        model.as_deref(),
        code.as_deref(),
        flagged_only,
        limit.min(sentinel::RING_CAP),
    );
    let records_json: Vec<_> = records
        .iter()
        .map(sentinel::SentinelRecord::to_json)
        .collect::<Vec<_>>();
    let records_json = if state.cfg().pii_scrub {
        records_json.iter().map(crate::scrub::scrub_value).collect()
    } else {
        records_json
    };
    // Active engine-child degrades (flash-attention KV conversion etc.),
    // model-resolved against live children - the per-request view is the
    // `engine_slow_attn` detection on each record above; this array is
    // the "what is degraded RIGHT NOW" console view.
    let live: Vec<(String, String)> = state
        .sup
        .live_http_endpoints()
        .into_iter()
        .map(|e| (e.name, blazar_runtime::degrades::endpoint_id(&e.endpoint)))
        .collect();
    let engine_degrades: Vec<_> = blazar_runtime::degrades::snapshot()
        .into_iter()
        .filter_map(|d| {
            live.iter()
                .find(|(_, id)| *id == d.child)
                .map(|(model, _)| {
                    serde_json::json!({
                        "model": model,
                        "child": d.child,
                        "line": d.line,
                        "note": d.note,
                        "since": d.since,
                    })
                })
        })
        .collect();
    axum::Json(json!({
        "sentinel": state.cfg().sentinel,
        "records": records_json,
        "engine_degrades": engine_degrades,
    }))
    .into_response()
}

/// Model resolution for Ollama-dialect handlers: the row, or the
/// response to return - 404 with the ladder's teaching message when the
/// store answered and no unique row exists, 503 when the store could not
/// answer (a broken store is never reported as "model not found").
#[allow(clippy::result_large_err)] // Response is the handlers' currency here
pub(crate) fn resolve_model_ollama(
    state: &AppState,
    model: &str,
) -> Result<blazar_core::ModelRow, Response> {
    match crate::proxy::resolve_model_for_handler(state, model) {
        Ok(Ok(row)) => Ok(row),
        Ok(Err(message)) => Err(api_error(404, &message)),
        Err(message) => Err(api_error(
            503,
            &format!(
                "store could not resolve model {model:?} ({message}) - retry once the store recovers"
            ),
        )),
    }
}

/// The `/api/tags` spelling of a model row: `name:quant`, without a
/// second quant suffix when the stored name already carries one (imports
/// accept both spellings and routing resolves either, so the display name
/// must not double the suffix).
fn tags_name(name: &str, quant: &str) -> String {
    let quant = quant.to_lowercase();
    if name.to_lowercase().ends_with(&format!(":{quant}")) {
        name.to_string()
    } else {
        format!("{name}:{quant}")
    }
}

/// GET /api/tags
pub async fn tags(State(state): State<Arc<AppState>>) -> Response {
    let models = match state.read_store_list("models.list", blazar_core::Store::list_models) {
        Ok(list) => list,
        Err(message) => {
            return api_error(
                503,
                &format!("store unavailable ({message}) - retry once the store recovers"),
            );
        }
    };
    let rows: Vec<Value> = models
        .iter()
        .map(|m| {
            // One logical model = LLM + projector: the reported size is the
            // Sub-ms std::fs metadata/series reads in these show/list
            // handlers are accepted on the async path (local FS, no
            // network); payload-sized I/O goes through spawn_blocking
            // (see batch.rs).
            // full on-disk footprint (multimodal models ship both).
            let mm_bytes = m
                .mmproj_path
                .as_ref()
                .and_then(|p| std::fs::metadata(p).ok())
                .map_or(0, |md| i64::try_from(md.len()).unwrap_or(i64::MAX));
            let details_vision = m.mmproj_path.as_ref().map(|p| {
                json!({
                    "mmproj": p,
                    "mmproj_bytes": mm_bytes,
                })
            });
            // Weights-intrinsic vision (safetensors lanes): no projector
            // sidecar exists to report, but clients deserve the same
            // "this model sees images" signal the mmproj rows carry.
            let details_vision = details_vision.or_else(|| {
                blazar_core::hfmeta::lane_vision_capable(&m.path).then(|| {
                    json!({
                        "intrinsic": true,
                        "arch": m.arch.clone().unwrap_or_default(),
                    })
                })
            });
            // Which engine row WOULD serve this model right now (routed
            // lane, or the global active row in manual mode). null =
            // nothing can serve it - the spawn path teaches on use.
            let engine =
                crate::proxy::resolve_serving(&state, &m.name, &m.path).and_then(|lane| lane.tag);
            json!({
                "name": tags_name(&m.name, &m.quant),
                "model": tags_name(&m.name, &m.quant),
                "modified_at": iso(m.pulled_at),
                "size": m.bytes.saturating_add(mm_bytes),
                "vision": details_vision,
                "digest": m.sha256.clone().unwrap_or_default(),
                "engine": engine,
                "details": {
                    "family": m.arch.clone().unwrap_or_default(),
                    "parameter_size": format_params(m.params),
                    "quantization_level": m.quant,
                    "context_length": m.ctx_train.unwrap_or(0),
                },
            })
        })
        .collect();
    axum::Json(json!({"models": rows})).into_response()
}

/// Civil date from days-since-epoch (Howard Hinnant's `civil_from_days`,
/// proleptic Gregorian; same integer math as `keys::utc_day`). Feeds
/// [`iso`].
pub(crate) fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (y, m, d)
}

/// RFC3339 UTC stamp from epoch seconds (ollama emits full date-time
/// strings, not bare epoch ints - F16).
pub(crate) fn iso(secs: i64) -> String {
    let secs = secs.max(0);
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let (y, m, d) = civil_from_days(days);
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        rem / 3600,
        (rem / 60) % 60,
        rem % 60
    )
}

fn format_params(p: Option<f64>) -> String {
    match p {
        Some(v) if v >= 1.0 => format!("{v:.1}B"),
        Some(v) => format!("{:.0}M", v * 1000.0),
        None => "unknown".into(),
    }
}

/// POST /api/show - GGUF metadata + active profile + last benchmark.
pub async fn show(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let req: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return api_error(400, &format!("invalid JSON: {e}")),
    };
    let name = req["model"].as_str().unwrap_or_default().to_string();
    // One cached-connection visit gathers row + profile: the guard lives
    // and drops inside this sync block (never across await).
    let row = match state.read_store("models.resolve", |s| {
        crate::proxy::resolve_model_checked(s, &name).map(crate::proxy::ModelResolution::found)
    }) {
        Ok(Some(row)) => Ok(row),
        Ok(None) => match state.read_store_or_absent(
            "models.resolve_message",
            |s| -> Result<Option<String>, blazar_core::CoreError> {
                Ok(resolve_model(s, &name).err())
            },
        ) {
            Some(message) => Err(message),
            None => return api_error(503, "store unavailable - retry once the store recovers"),
        },
        Err(message) => {
            return api_error(
                503,
                &format!("store unavailable ({message}) - retry once the store recovers"),
            );
        }
    };
    let profile = match &row {
        Ok(r) => state
            .read_store_or_absent("engines.active", blazar_core::Store::active_engine)
            .and_then(|e| {
                state.read_store_or_absent("models.profile", |s| s.get_profile(&r.name, &e.tag))
            }),
        Err(_) => None,
    };
    let row = match row {
        Ok(r) => r,
        Err(e) => return api_error(404, &e),
    };
    let gguf = blazar_core::read_metadata_file(std::path::Path::new(&row.path)).ok();
    let mut details = json!({
        "family": row.arch.clone().unwrap_or_default(),
        "parameter_size": format_params(row.params),
        "quantization_level": row.quant,
        "context_length": gguf.as_ref().and_then(|g| g.context_length).or(row.ctx_train.and_then(|c| u64::try_from(c).ok())).unwrap_or(0),
    });
    if let Some(g) = &gguf {
        details["block_count"] = json!(g.block_count.unwrap_or(0));
        details["expert_count"] = json!(g.expert_count.unwrap_or(0));
    }
    // ollama-parity capability discovery (vision clients read this):
    // vision iff the model can actually serve images - an attached
    // mmproj projector (llama.cpp) or a weights-intrinsic vision tower
    // (safetensors lanes) - evidence from the store/disk, never a
    // filename guess.
    let mut capabilities = vec!["completion"];
    if row.mmproj_path.is_some() || blazar_core::hfmeta::lane_vision_capable(&row.path) {
        capabilities.push("vision");
    }
    // Thinking capability is template-evidenced - the same marker sniff
    // the think:true request gate uses. Downstream tooling reads this
    // to decide whether the `think` request key is legal; an
    // unreadable row never claims the capability (fail-closed).
    if gguf
        .as_ref()
        .and_then(|g| g.chat_template.as_deref())
        .is_some_and(template_supports_thinking)
    {
        capabilities.push("thinking");
    }
    let mut resp = json!({
        // E5: real licence when the pull captured one (registry licence
        // layer / HF cardData); the honest upstream pointer only for
        // rows with none on record (imported, adopted).
        "license": row
            .license
            .clone()
            .unwrap_or_else(|| "see upstream model card".to_string()),
        "modelfile": format!("# blazar: plain GGUF at {}", row.path),
        "parameters": "see config overlay",
        "capabilities": capabilities,
        "details": details,
        "model_info": {
            "general.architecture": row.arch.clone().unwrap_or_default(),
            "general.context_length": row.ctx_train.unwrap_or(0),
            "blazar.path": row.path,
            "blazar.repo": row.repo,
            "blazar.shards": row.shards,
        },
    });
    if let Some(p) = profile {
        resp["blazar_profile"] = json!({
            "args": serde_json::from_str::<Value>(&p.args_json).unwrap_or(json!([])),
            "benchmark": serde_json::from_str::<Value>(p.benchmark_json.as_deref().unwrap_or("null")).unwrap_or(Value::Null),
            "updated_at": p.updated_at,
        });
    }
    axum::Json(resp).into_response()
}

/// POST /api/delete - refuses while running (409).
pub async fn delete(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let req: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return api_error(400, &format!("invalid JSON: {e}")),
    };
    let name = req["model"]
        .as_str()
        .or(req["name"].as_str())
        .unwrap_or_default();
    // Resolve through the shared ladder (exact -> colon-swap -> bare stem
    // -> unique prefix -> suggestion) so a client can delete by the very
    // `name:quant` string GET /api/tags rendered - a raw store-key probe
    // here 404'd on the tags-displayed name. Same rule the CLI's
    // `blazar rm` applies before removing.
    let row = match resolve_model_ollama(&state, name) {
        Ok(row) => row,
        Err(response) => return response,
    };
    let key = row.name;
    // F22: classify from typed state, not error-string substrings - an
    // unrelated io error whose text contains "running" must not 409.
    if blazar_runtime::instance_running(&state.dirs, &key) {
        return api_error(
            409,
            &format!(
                "model {key} is currently running; stop it first (`blazar stop {key}` or wait for eviction)"
            ),
        );
    }
    // Model removal is fs + child-process work (the litert lane shells
    // out to `litert-lm delete`): run it on the blocking pool under an
    // explicit ceiling so a wedged vendor CLI cannot pin a runtime
    // thread or hang the request forever.
    let rm_dirs = state.dirs.clone();
    let rm_key = key.clone();
    let removal =
        tokio::task::spawn_blocking(move || blazar_runtime::remove_model(&rm_dirs, &rm_key));
    let Ok(removal) = tokio::time::timeout(std::time::Duration::from_secs(120), removal).await
    else {
        return api_error(
            504,
            &format!(
                "model {key} removal exceeded 120s - the engine CLI may be unresponsive; retry"
            ),
        );
    };
    match removal {
        Ok(Ok(())) => StatusCode::OK.into_response(),
        // A panicked removal task is a server-side failure, not a model
        // state change - classify as 500 without touching live state.
        Ok(Err(_join)) => api_error(500, &format!("model {key} removal task crashed")),
        Err(e) => {
            // State may shift between pre-checks and removal (race) -
            // classify from live state again, never from the message text.
            if blazar_runtime::instance_running(&state.dirs, &key) {
                api_error(409, &format!("{e:#}"))
            } else {
                match state.read_store("models.get", |s| s.get_model(&key)) {
                    Ok(None) => api_error(404, &format!("{e:#}")),
                    Ok(Some(_)) => api_error(500, &format!("{e:#}")),
                    Err(store_message) => api_error(
                        503,
                        &format!(
                            "store could not confirm the removal ({store_message}) - retry once the store recovers"
                        ),
                    ),
                }
            }
        }
    }
}

/// GET /api/ps - live slots: name, state, ctx, idle countdown, endpoint.
/// Admission-accuracy surface (suggestion #13): the predicted floor the
/// fit gate charged vs the driver-reported usage of each resident
/// engine child, joined by the 30s poller. Read-only observation - the
/// gate itself never reads this back.
#[allow(clippy::cast_possible_wrap)] // MiB deltas fit i64 by construction
pub async fn admission_accuracy(State(state): State<Arc<AppState>>) -> Response {
    let rows = state.admission.snapshot();
    let samples: Vec<_> = rows
        .iter()
        .map(|r| {
            let mut v = json!({
                "model": r.model,
                "pid": r.pid,
                "predicted_mib": r.predicted_mib,
                "sampled_unix": r.sampled_unix,
            });
            if let Some(dev) = &r.device {
                v["device"] = json!(dev);
            }
            if let Some(actual) = r.actual_mib {
                v["actual_mib"] = json!(actual);
                v["delta_mib"] = json!(actual as i64 - r.predicted_mib as i64);
                #[allow(clippy::cast_precision_loss)] // display-only ratio
                let error_pct = if r.predicted_mib > 0 {
                    (actual as f64 - r.predicted_mib as f64) / r.predicted_mib as f64 * 100.0
                } else {
                    0.0
                };
                v["error_pct"] = json!(error_pct);
            }
            v
        })
        .collect();
    axum::Json(json!({
        "object": "blazar.admission_accuracy",
        "count": samples.len(),
        "samples": samples,
    }))
    .into_response()
}

/// One diagnose leg: keep the body only when the leg answered 2xx AND it
/// parses as JSON. Anything else degrades to `null` so a missing leg
/// never blanks the card (same contract as the CLI's n/a sections).
async fn diagnose_leg(resp: Response) -> Option<serde_json::Value> {
    let ok = resp.status().is_success();
    let bytes = axum::body::to_bytes(resp.into_body(), 4 << 20).await.ok()?;
    if !ok {
        return None;
    }
    serde_json::from_slice(&bytes).ok()
}

/// GET /api/diagnose/{model} - the unified operational card for one
/// model, server-side in a single round trip: residency, 7-day usage,
/// decision trace (why), route, explain, doctor certificate, plus the
/// admission-accuracy calibration sample when the poller has one for
/// this model. Each leg runs through its real endpoint handler - tenant
/// scoping (usage, route, doctor) keeps the exact semantics it has when
/// called directly; residency/why/explain stay management-wide like
/// their own endpoints.
#[allow(clippy::too_many_lines)] // seven legs, one card; splitting would hide the degrade contract
#[allow(clippy::cast_possible_wrap, clippy::cast_precision_loss)] // MiB math: u64 counters into signed deltas
pub async fn diagnose(
    State(state): State<Arc<AppState>>,
    axum::extract::Path(model): axum::extract::Path<String>,
    key_ext: Option<Extension<crate::keys::KeyCtx>>,
) -> Response {
    let model = model.trim().to_string();
    if model.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            "diagnose needs a model name: GET /api/diagnose/{model}",
        )
            .into_response();
    }

    // Residency: full ps snapshot filtered to this model (exact display
    // name or its LoRA base), remotes passthrough for peer context.
    let residency = diagnose_leg(ps(State(state.clone())).await)
        .await
        .map(|mut v| {
            let matches = |row: &serde_json::Value| {
                row.get("name")
                    .and_then(serde_json::Value::as_str)
                    .is_some_and(|n| n == model || n.split('+').next() == Some(&model))
            };
            if let Some(models) = v
                .get_mut("models")
                .and_then(serde_json::Value::as_array_mut)
            {
                models.retain(|row| matches(row));
            }
            v
        });

    let usage = diagnose_leg(
        crate::usage::usage_api(
            State(state.clone()),
            axum::extract::Query(crate::usage::UsageQuery { days: Some(7) }),
            key_ext.clone(),
        )
        .await,
    )
    .await;

    let why = match "/api/why?limit=10".parse::<Uri>() {
        Ok(uri) => diagnose_leg(why(State(state.clone()), uri).await).await,
        Err(_) => None,
    };

    let route = diagnose_leg(
        crate::federation::route(
            State(state.clone()),
            axum::extract::Path(model.clone()),
            key_ext.clone(),
        )
        .await,
    )
    .await;

    let explain = diagnose_leg(
        crate::explain::explain(State(state.clone()), axum::extract::Path(model.clone())).await,
    )
    .await;

    let certificate = diagnose_leg(
        crate::model_doctor::cert(
            State(state.clone()),
            axum::extract::Path(model.clone()),
            key_ext,
        )
        .await,
    )
    .await;

    // Calibration joins on the full display name (LoRA variants carry
    // their own sample rows); absent poller data stays null, never 0.
    let calibration = state
        .admission
        .snapshot()
        .into_iter()
        .find(|r| r.model == model)
        .map(|r| {
            let predicted = r.predicted_mib;
            r.actual_mib.map_or_else(
                || {
                    json!({
                        "predicted_mib": predicted,
                        "actual_mib": serde_json::Value::Null,
                        "sampled_unix": r.sampled_unix,
                    })
                },
                |actual| {
                    let delta = actual as i64 - predicted as i64;
                    let error_pct = if predicted == 0 {
                        0.0
                    } else {
                        (delta as f64 / predicted as f64) * 100.0
                    };
                    json!({
                        "predicted_mib": predicted,
                        "actual_mib": actual,
                        "delta_mib": delta,
                        "error_pct": error_pct,
                        "sampled_unix": r.sampled_unix,
                    })
                },
            )
        });

    axum::Json(json!({
        "object": "blazar.diagnose",
        "model": model,
        "residency": residency,
        "usage": usage,
        "why": why,
        "route": route,
        "explain": explain,
        "certificate": certificate,
        "calibration": calibration,
    }))
    .into_response()
}

/// Router mode: translate the child's GET /models (per-model load state
/// from the engine's own supervisor) instead of blazar instance rows.
#[allow(clippy::too_many_lines)] // row assembly + sleep probes + remote capacity fold
pub async fn ps(State(state): State<Arc<AppState>>) -> Response {
    if state.cfg().router {
        return ps_router(&state).await;
    }
    let entries = state.sup.ps();
    // Sleep surfacing (llama.cpp children): `/props` carries `is_sleeping`
    // once the child enters its `--sleep-idle-seconds` rest - VRAM
    // released, next request pays the wake. Probes ride the engine-level
    // fetch list (`live_http_endpoints`, the same seam the metrics
    // merger uses) with the per-child auth stamped, concurrently under a
    // tight cap so `ps` stays fast. The field is ABSENT when the child
    // does not report sleeping state (non-llama engine, probe failure) -
    // absence means unknown, never guessed.
    let engines = state.sup.live_http_endpoints();
    let probe_futs: Vec<_> = engines
        .iter()
        .filter(|e| e.kind == blazar_core::engine_kind::EngineKind::LlamaCpp)
        .map(|e| {
            let state = &state;
            async move {
                let base = crate::proxy::child_base(&e.endpoint);
                let url = format!("{base}/props");
                let req = crate::proxy::child_auth(
                    crate::state::child_client(state, &e.endpoint).get(&url),
                    e,
                );
                match tokio::time::timeout(std::time::Duration::from_millis(1200), req.send()).await
                {
                    Ok(Ok(resp)) if resp.status().is_success() => {
                        let body = resp.json::<serde_json::Value>().await.ok();
                        let ep_key = match &e.endpoint {
                            blazar_core::Endpoint::Tcp { host, port } => format!("{host}:{port}"),
                            blazar_core::Endpoint::Unix { socket } => socket.clone(),
                        };
                        body.and_then(|v| v["is_sleeping"].as_bool())
                            .map(|flag| (ep_key, flag))
                    }
                    _ => None,
                }
            }
        })
        .collect();
    let sleeping: std::collections::HashMap<String, bool> = futures::future::join_all(probe_futs)
        .await
        .into_iter()
        .flatten()
        .collect();
    let rows: Vec<Value> = entries
        .iter()
        .map(|p| {
            let idle_remaining = state.cfg()
                .idle_timeout_secs
                .saturating_sub(p.idle_secs);
            // keep_alive pin extends the visible countdown past the idle
            // timeout (F12 + README "ps shows the countdown").
            let remaining = idle_remaining.max(p.keep_alive_secs.unwrap_or(0));
            let now_secs = i64::try_from(
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs(),
            )
            .unwrap_or(i64::MAX);
            let mut row = json!({
                "name": p.name,
                "model": p.name,
                "size": p.bytes,
                "blazar_replica": p.replica,
                "blazar_engine": p.engine,
                "blazar_state": p.state,
                "blazar_ctx": p.ctx,
                "blazar_slots": p.slots,
                "blazar_slots_configured": p.slots_configured,
                "blazar_slots_source": p.slots_source,
                "blazar_gpu": p.gpu,
                "blazar_device": p.device,
                "blazar_device_id": p.device_id,
                "blazar_warnings": p.warnings,
                "blazar_spec": p.spec_mode,
                "blazar_spec_effective": p.spec_effective,
                "blazar_draft": p.draft,
                "blazar_cache_hit": state.obs.hit_ratio(&p.name),
                "blazar_in_flight": p.in_flight,
                "blazar_endpoint": p.endpoint,
                "blazar_heat": p.heat,
                "host_rss_mib": p.host_rss_mib,
                "host_charge_bytes": p.host_charge_bytes,
                "expires_at": iso(now_secs.saturating_add(i64::try_from(remaining).unwrap_or(i64::MAX))),
            });
            if let Some(flag) = sleeping.get(&p.endpoint) {
                row["blazar_sleeping"] = json!(flag);
            }
            // Runtime-managed lanes only: states HOW ctx/kv must be read
            // there (engine owns memory; ctx is the trained-window fit
            // ceiling, not a compiled allocation). Compiled lanes stay
            // byte-identical - their reading is already the default.
            if let Some(cap) = p.capacity {
                row["blazar_capacity"] = json!(cap);
            }
            // Last post-spawn effective-config verification for this
            // model (planned-vs-observed reconciliation snapshot).
            // ABSENT when this daemon never verified a spawn of it -
            // absence means unknown, never guessed (same contract as
            // blazar_sleeping).
            if let Some(snap) = state.sup.effective_config_for(&p.name) {
                row["blazar_effective_config"] = json!({
                    "surface": snap.surface,
                    "findings": snap.findings,
                    "verified_at": snap.verified_at,
                });
            }
            row
        })
        .collect();
    let rows = expand_openaihost_ps(&state, rows).await;
    // Remotes: probed concurrently (3s cap each) so `ps` stays fast
    // even with a dead remote on the list (F15: collected futures are
    // NOT concurrent under a sequential await loop - join them).
    let remotes: Vec<Value> = if state.cfg().remotes.is_empty() {
        Vec::new()
    } else {
        let state_for_probe = Arc::clone(&state);
        let cfg = state.cfg();
        let futs: Vec<_> = cfg
            .remotes
            .iter()
            .map(|r| {
                let s = &state_for_probe;
                async move {
                    // Presence probe and capacity-cache refresh ride
                    // together (max(3s, 3s) wall): `ps` populates the
                    // capacity signals a fresh gateway would otherwise
                    // only gain from routing traffic.
                    let (probe, ()) = tokio::join!(
                        crate::remotes::probe(s, r),
                        crate::remotes::refresh_capacity_cache(s, r)
                    );
                    (r, probe)
                }
            })
            .collect();
        let mut out = Vec::new();
        for (r, (ok, note)) in futures::future::join_all(futs).await {
            let mut entry = json!({"name": r.name, "ok": ok, "note": note});
            // v0.16: cached capacity summary per remote. The field is
            // ABSENT when there is no snapshot (non-Blazar peer, or not
            // yet fetched) - absence is the degrade signal, matching
            // the parse_capacity contract.
            if let Some(c) = crate::remotes::cached_capacity(&state, r) {
                let free: u64 = c.devices.iter().map(|d| d.free_vram_bytes).sum();
                let total: u64 = c.devices.iter().map(|d| d.total_vram_bytes).sum();
                entry["capacity"] = json!({
                    "devices": c.devices.len(),
                    "total_vram_bytes": total,
                    "free_vram_bytes": free,
                    "residents": c.residents.len(),
                    "age_secs": c.fetched.elapsed().as_secs(),
                });
            }
            out.push(entry);
        }
        out
    };
    axum::Json(json!({"models": rows, "remotes": remotes})).into_response()
}

/// openaihost lane: the `_openaihost` instance is ONE child serving the
/// whole vendor registry - expand the synthetic row into per-model rows
/// (store litert rows the child's /v1/models confirms) so `ps` reads
/// like every other lane. Plain GET: the lane mints no child auth
/// (loopback + random port boundary). On any fetch/parse failure the
/// synthetic row stays as-is - `ps` never invents model rows it could
/// not confirm.
async fn expand_openaihost_ps(state: &Arc<AppState>, rows: Vec<Value>) -> Vec<Value> {
    let Some(lane) = rows
        .iter()
        .find(|r| r["name"].as_str() == Some(blazar_runtime::supervisor::OPENAIHOST_KEY))
        .cloned()
    else {
        return rows;
    };
    let Some(ep) = lane["blazar_endpoint"].as_str() else {
        return rows;
    };
    let Some((host, port)) = ep.rsplit_once(':') else {
        return rows;
    };
    // The lane endpoint is always loopback Tcp (pick_endpoint); a port
    // that fails to parse means a shape change upstream - keep the raw
    // row rather than guessing.
    let Ok(port) = port.parse::<u16>() else {
        return rows;
    };
    let endpoint = blazar_core::Endpoint::Tcp {
        host: host.to_string(),
        port,
    };
    let url = format!("{}/v1/models", crate::proxy::child_base(&endpoint));
    let ids: Vec<String> = match crate::state::child_client(state, &endpoint)
        .get(&url)
        .timeout(std::time::Duration::from_secs(3))
        .send()
        .await
    {
        Ok(resp) if resp.status().is_success() => match resp.json::<Value>().await {
            Ok(v) => v["data"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|m| m["id"].as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default(),
            Err(_) => return rows,
        },
        _ => return rows,
    };
    // A store read failure degrades to "no expansion", same as an
    // unavailable store - the synthetic lane row stays visible and the
    // failure is counted in blazar_store_read_errors_total.
    let litert_rows = state.read_store_list_or_empty("models.list", |s| {
        s.list_models().map(|ms| {
            ms.into_iter()
                .filter(blazar_core::ModelRow::is_litert_bundle)
                .collect::<Vec<_>>()
        })
    });
    let engine_tag = lane["blazar_engine"].clone();
    let gpu = lane["blazar_gpu"].clone();
    let expires = lane["expires_at"].clone();
    let mut expanded: Vec<Value> = Vec::new();
    for row in &litert_rows {
        if !ids.contains(&row.name) {
            continue;
        }
        expanded.push(json!({
            "name": row.name,
            "model": row.name,
            "size": row.bytes,
            "blazar_engine": engine_tag,
            "blazar_state": "ready",
            "blazar_gpu": gpu,
            "blazar_endpoint": ep,
            "expires_at": expires,
        }));
    }
    if expanded.is_empty() {
        return rows;
    }
    rows.into_iter()
        .filter(|r| r["name"].as_str() != Some(blazar_runtime::supervisor::OPENAIHOST_KEY))
        .chain(expanded)
        .collect()
}

/// Router-mode ps: one process, N engine-managed models. The child's
/// GET /models reports per-model status (downloading/downloaded/unloaded/
/// loading/loaded/sleeping); `loaded_info` merges child fields when running.
async fn ps_router(state: &Arc<AppState>) -> Response {
    let engine = match crate::proxy::ensure_router_detached(&state.sup).await {
        Ok(e) => e,
        Err(e) => return api_error(503, &e.to_string()),
    };
    let url = format!("{}/models", child_base(&engine.endpoint));
    let resp = child_auth(
        crate::state::child_client(state, &engine.endpoint).get(&url),
        &engine,
    )
    .send()
    .await;
    let Ok(resp) = resp else {
        return api_error(502, "router /models unreachable");
    };
    if !resp.status().is_success() {
        return api_error(502, "router /models non-success");
    }
    let v: Value = match resp.json().await {
        Ok(v) => v,
        Err(e) => return api_error(502, &format!("router /models parse: {e}")),
    };
    let idle_remaining = state.cfg().idle_timeout_secs;
    let rows: Vec<Value> = v["data"]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .iter()
        .filter_map(|m| {
            let name = m["id"].as_str()?.to_string();
            let status = m["status"]["value"].as_str().unwrap_or("unknown");
            // Only engine-managed load states surface as rows; unloaded
            // presets are store rows, not live ones.
            if matches!(status, "unloaded" | "downloaded" | "downloading") {
                return None;
            }
            let blazar_state = match status {
                "loading" => "loading",
                "sleeping" => "sleeping",
                _ => "ready",
            };
            let now_secs = i64::try_from(
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs(),
            )
            .unwrap_or(i64::MAX);
            Some(json!({
                "name": name,
                "model": name,
                "size": 0,
                "blazar_state": blazar_state,
                "blazar_ctx": 0,
                "blazar_spec": "",
                "blazar_draft": null,
                "blazar_in_flight": 0,
                "blazar_endpoint": "router",
                "expires_at": iso(now_secs.saturating_add(i64::try_from(idle_remaining).unwrap_or(i64::MAX))),
            }))
        })
        .collect();
    axum::Json(json!({"models": rows})).into_response()
}

/// Names a /api/pull stream must match. The puller publishes under the
/// normalized registry name ("ggml-org/Qwen3-0.6B-GGUF:Q4_K_M" ->
/// "qwen3-0.6b"), while early failures (parse/lock/client) are published
/// by the handler under the raw request target. Match both so every
/// terminal path reaches the client.
fn pull_stream_names(target: &str) -> Vec<String> {
    let mut names = vec![target.to_string()];
    if let Ok(parsed) = blazar_runtime::hf::parse_pull_target(target) {
        names.push(blazar_runtime::hf::registry_name(&parsed.repo));
    }
    names
}

/// POST /api/pull - NDJSON progress straight from the event bus; a
/// duplicate pull errors and closes the stream (ollama semantics).
#[allow(clippy::similar_names)] // pull_request vs target distinguish intent
/// The /api/pull NDJSON body as a stream: emit-then-STOP semantics.
/// The terminal line (success/error) must reach the client AND the
/// stream must end right after it. `take_while` drops the item that
/// trips the predicate (silencing bogus-repo failures into empty
/// 200s); a bare `filter_map` never ends the body. The unfold state
/// machine gives both guarantees - including the bus-closed arm: when
/// every sender drops (a daemon shutdown mid-pull), the body ends with
/// a terminal error frame instead of a silent EOF (live receipt:
/// 2026-09-30 /api/pull ended cleanly at 31% during a restart window).
fn pull_ndjson_stream(
    events: tokio_stream::wrappers::BroadcastStream<blazar_runtime::BlazarEvent>,
    stream_names: Vec<String>,
) -> impl futures::Stream<Item = Result<Bytes, std::io::Error>> {
    futures::stream::unfold(
        (events, false, stream_names),
        |(mut events, done, names)| async move {
            if done {
                return None;
            }
            loop {
                match events.next().await {
                    Some(Ok(e)) => {
                        let (line, terminal) = pull_event_line(&names, &e);
                        // F17: non-matching bus events produce no frame -
                        // skip them instead of yielding empty DATA chunks.
                        if line.is_empty() && !terminal {
                            continue;
                        }
                        return Some((
                            Ok::<_, std::io::Error>(Bytes::from(line)),
                            (events, terminal, names),
                        ));
                    }
                    // Broadcast lag yields Err: skip it, keep streaming.
                    Some(Err(_)) => {}
                    None => {
                        let line = format!(
                            "{}\n",
                            json!({"error": "event bus closed before terminal status - the daemon shut down mid-pull; retry the pull (resume keeps completed chunks)"})
                        );
                        return Some((
                            Ok::<_, std::io::Error>(Bytes::from(line)),
                            (events, true, names),
                        ));
                    }
                }
            }
        },
    )
}

pub async fn pull(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let req: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return api_error(400, &format!("invalid JSON: {e}")),
    };
    let target = req["model"]
        .as_str()
        .or(req["name"].as_str())
        .unwrap_or_default()
        .to_string();
    if target.is_empty() {
        return api_error(400, "missing field: model");
    }

    let dirs = state.dirs.clone();
    let bus = state.bus.clone();
    let rx2 = bus.subscribe();
    let stream_names = pull_stream_names(&target);
    let events = tokio_stream::wrappers::BroadcastStream::new(rx2);
    let stream = pull_ndjson_stream(events, stream_names);

    // Drive the pull on a task; stream events until ModelPulled/PullFailed.
    let pull_request = target.clone();
    let dl_conns = state.cfg().download_connections;
    let dl_limit = state.cfg().download_speed_limit_mb;
    tokio::spawn(async move {
        let token = std::env::var("HF_TOKEN").ok();
        let client = match blazar_runtime::hf::HfClient::new(token).map(|c| {
            c.with_download_connections(dl_conns)
                .with_download_speed_limit(dl_limit)
        }) {
            Ok(c) => c,
            Err(e) => {
                bus.publish(blazar_runtime::BlazarEvent::PullFailed {
                    name: pull_request.clone(),
                    error: format!("{e:#}"),
                });
                return;
            }
        };
        // API pulls never force: a format flip needs the CLI's explicit
        // --force (the refusal message teaches it).
        let puller = blazar_runtime::Puller {
            dirs,
            client,
            bus: bus.clone(),
            force: false,
        };
        match puller.route_pull(&pull_request).await {
            Ok(outcome) => tracing::info!(
                model = %outcome.row.name,
                already_present = outcome.already_present,
                "pull finished"
            ),
            Err(e) => {
                tracing::warn!("pull {pull_request}: {e:#}");
                bus.publish(blazar_runtime::BlazarEvent::PullFailed {
                    name: pull_request.clone(),
                    error: format!("{e:#}"),
                });
            }
        }
    });

    Response::builder()
        .status(200)
        .header("content-type", "application/x-ndjson")
        .body(Body::from_stream(stream))
        .unwrap()
}

/// One NDJSON line per pull event; terminal=true ends the stream.
/// `names` holds both the raw request target and the normalized registry
/// name (see `pull_stream_names`).
fn pull_event_line(names: &[String], e: &blazar_runtime::BlazarEvent) -> (String, bool) {
    use blazar_runtime::BlazarEvent::{ModelPulled, PullFailed, PullProgress};
    let matches = |n: &str| names.iter().any(|nm| n == nm);
    match e {
        PullProgress {
            name: n,
            downloaded,
            total,
        } if matches(n) => (
            format!(
                "{}\n",
                json!({"status": "pulling", "total": total, "completed": downloaded})
            ),
            false,
        ),
        ModelPulled { name: n, warning } if matches(n) => {
            // ollama NDJSON parity + the health warning when the GGUF
            // header did not parse (quant alternatives included).
            let mut payload = json!({"status": "success"});
            if let Some(w) = warning {
                payload["warning"] = json!(w);
            }
            (format!("{payload}\n"), true)
        }
        PullFailed { name: n, error } if matches(n) => {
            (format!("{}\n", json!({"error": error})), true)
        }
        _ => (String::new(), false),
    }
}

/// GET /api/events - SSE of every `BlazarEvent` (dashboards).
/// Connects get the bus's bounded replay backlog FIRST (a browser
/// refresh must not look like "nothing happened while I was away"),
/// then the live stream. Record-before-send ordering in the bus makes
/// this no-gap; a microsecond boundary duplicate is possible and
/// harmless for an observability strip.
pub async fn events(State(state): State<Arc<AppState>>) -> Response {
    let rx2 = state.bus.subscribe();
    // F18: scrub parity with /api/watch - event payloads today carry
    // names/counts only, but error strings can surface remote URLs.
    let scrub = state.cfg().pii_scrub;
    let frame = move |e: blazar_runtime::BlazarEvent| {
        let body = serde_json::to_value(&e).unwrap_or_default();
        let body = if scrub {
            crate::scrub::scrub_value(&body)
        } else {
            body
        };
        Bytes::from(format!("event: {}\ndata: {body}\n\n", event_kind(&e)))
    };
    let backlog: Vec<Bytes> = state.bus.recent().into_iter().map(frame).collect();
    let events = tokio_stream::wrappers::BroadcastStream::new(rx2);
    let mapped = TsExt::filter_map(events, move |ev| match ev {
        Ok(e) => Some(Ok::<_, std::io::Error>(frame(e))),
        Err(_) => None,
    });
    let combined = futures::stream::iter(
        backlog
            .into_iter()
            .map(Ok::<_, std::io::Error>)
            .collect::<Vec<_>>(),
    )
    .chain(mapped);
    Response::builder()
        .status(200)
        .header("content-type", "text/event-stream")
        .body(Body::from_stream(combined))
        .unwrap()
}

fn event_kind(e: &blazar_runtime::BlazarEvent) -> &'static str {
    use blazar_runtime::BlazarEvent::{
        AdmissionHoldReleased, AutotuneAdvice, AutotuneRace, BenchmarkDone, ConfigReloadFailed,
        ConfigReloaded, EngineRemoved, EngineRolledBack, EngineUpdated, FailoverSwitched,
        FleetWorkerDeparted, FleetWorkerJoined, InstanceReleased, InstanceStateChanged,
        ModelPreloaded, ModelPulled, ModelRemoved, PullFailed, PullProgress, QueueDepth,
        SlotsAutoAdopted, SlotsCtxAutoFit, SlotsDecodeBound, SlotsDrainCutover,
        SlotsPinnedPressure, SlotsPrewarmCutover, SlotsReshaped, SpecGovernorOff,
        SpecGovernorRecovered,
    };
    match e {
        AdmissionHoldReleased { .. } => "admission_hold_released",
        EngineUpdated { .. } => "engine_updated",
        EngineRemoved { .. } => "engine_removed",
        EngineRolledBack { .. } => "engine_rolled_back",
        ModelPreloaded { .. } => "model_preloaded",
        SlotsAutoAdopted { .. } => "slots_auto_adopted",
        SlotsCtxAutoFit { .. } => "slots_ctx_auto_fit",
        SlotsReshaped { .. } => "slots_reshaped",
        SlotsPinnedPressure { .. } => "slots_pinned_pressure",
        SlotsDrainCutover { .. } => "slots_drain_cutover",
        SlotsDecodeBound { .. } => "slots_decode_bound",
        SlotsPrewarmCutover { .. } => "slots_prewarm_cutover",
        SpecGovernorOff { .. } => "spec_governor_off",
        SpecGovernorRecovered { .. } => "spec_governor_recovered",
        AutotuneAdvice { .. } => "autotune_advice",
        ModelPulled { .. } => "model_pulled",
        ModelRemoved { .. } => "model_removed",
        PullProgress { .. } => "pull_progress",
        PullFailed { .. } => "pull_failed",
        InstanceReleased { .. } => "instance_released",
        InstanceStateChanged { .. } => "instance_state_changed",
        BenchmarkDone { .. } => "benchmark_done",
        QueueDepth { .. } => "queue_depth",
        FailoverSwitched { .. } => "failover_switched",
        FleetWorkerJoined { .. } => "fleet_worker_joined",
        FleetWorkerDeparted { .. } => "fleet_worker_departed",
        ConfigReloaded { .. } => "config_reloaded",
        ConfigReloadFailed { .. } => "config_reload_failed",
        AutotuneRace { .. } => "autotune_race",
    }
}

/// ollama unload idiom: `{model, keep_alive: 0}` with no inference
/// payload is a load-state ping, not a request - real ollama answers
/// 200 (harnesses release models with exactly this shape; a 400 here
/// broke `_unload_all`-style sweeps). Evict-if-running, session pins
/// still win (R3, same contract as the serve-then-evict path), then a
/// minimal lane-shaped done body.
async fn unload_ping(state: &Arc<AppState>, model: &str, chat_shape: bool) -> Response {
    let row = match resolve_model_ollama(state, model) {
        Ok(row) => row,
        Err(response) => return response,
    };
    let pinned = state
        .sup
        .sessions
        .pins(
            &row.name,
            std::time::Duration::from_secs(state.cfg().session_keep_secs),
        )
        .live;
    if !pinned {
        match state.sup.evict_model(&row.name).await {
            Ok(()) => crate::pools::on_model_evicted(state, &row.name),
            Err(e) => tracing::warn!(
                "idle-recycle evict failed for {}: {e}; idle evictor will retry",
                row.name
            ),
        }
    }
    let body = if chat_shape {
        serde_json::json!({
            "model": row.name,
            "created_at": tr::iso_now(),
            "message": {"role": "assistant", "content": ""},
            "done": true,
        })
    } else {
        serde_json::json!({
            "model": row.name,
            "created_at": tr::iso_now(),
            "response": "",
            "done": true,
        })
    };
    (
        StatusCode::OK,
        [(axum::http::header::CONTENT_TYPE, "application/json")],
        body.to_string(),
    )
        .into_response()
}

/// POST /api/chat - full translation incl. `num_ctx` + `keep_alive`.
#[allow(clippy::too_many_lines)] // one cohesive translation + admission path
pub async fn chat(
    State(state): State<Arc<AppState>>,
    trace_ext: Option<Extension<TraceId>>,
    key_ext: Option<Extension<crate::keys::KeyCtx>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let mut req: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return api_error(400, &format!("invalid JSON: {e}")),
    };
    // Gateway-wide adaptive inference (v3 §1): the request header wins
    // over the `[adaptive]` switch, and `off` from either source keeps
    // the legacy path byte-for-byte - one header lookup and one config
    // read, nothing else. Streaming is accepted on this lane (v3 §3):
    // a plan that may leave the first answer buffers internally and
    // the finished answer is re-rendered as the ollama NDJSON stream.
    let header_mode = match crate::adaptive::mode_from_headers(&headers) {
        Ok(mode) => mode,
        Err(msg) => return api_error(400, &msg),
    };
    // An unset `[adaptive]` switch follows the lane: local chat runs
    // `auto`, a remote-prefixed ask stays off (its extra calls are paid
    // tokens, and this lane's adaptive path does not serve remotes).
    let model_field = req["model"].as_str().unwrap_or_default().to_string();
    let remote_model = crate::remotes::split_remote(&model_field, &state.cfg()).is_some();
    let effective_mode = crate::adaptive::router::effective_mode(
        header_mode,
        crate::adaptive::configured_mode(state.cfg().adaptive.mode, remote_model),
    );
    let adaptive_mode = crate::adaptive::lane_mode_of(effective_mode);
    // A pinned ollama-compat spelling renders a single child completion
    // the runtime cannot re-enter: the unset default demotes before the
    // budget parse so the whole path stays legacy - the recheck seam
    // below included. The lookup keys on the request spelling, the same
    // fact the pre-admission fit check keys on; the execution gate
    // inside proxy_core_chat demotes what the spelling alone hides (a
    // pinned alias, an mlx-tools body). An explicit ask keeps the honest
    // 400. A local `model+adapter` variant spelling stays armed: the
    // runtime's child rounds carry the spelling to the proxy's LoRA
    // stamp, so every round rides the adapters.
    let adaptive_mode = if adaptive_mode.is_some()
        && state.cfg().effective_prompt_recipe(&model_field) == crate::prompt_recipe::OLLAMA_COMPAT
        && crate::adaptive::default_armed(header_mode, state.cfg().adaptive.mode)
    {
        None
    } else {
        adaptive_mode
    };
    // Router rule 1 parity with the OpenAI lane (`routable`): the
    // controller never serves a tool-carrying or multi-choice request -
    // The choice fan stays on its legacy path. Tool-bearing requests
    // ride the router's validation-only ladder on every dialect (the
    // OpenAI lane enforces the same), so the same request takes the
    // same path per dialect (controller wrapping, receipt, sentinel
    // route tags). Applies to explicit asks as to the unset default.
    let adaptive_mode = if adaptive_mode.is_some() && {
        let features = crate::adaptive::router::features::inspect(&req);
        features.n != 1 || (features.stream && features.caller_tools)
    } {
        None
    } else {
        adaptive_mode
    };
    // The caller's budget ceilings may only tighten the server's; a
    // malformed header is a 400 before any admission is spent.
    let budget_ceilings = if adaptive_mode.is_some() {
        match headers
            .get(crate::adaptive::BUDGET_HEADER)
            .and_then(|value| value.to_str().ok())
        {
            None => None,
            Some(raw) => match crate::adaptive::budget::parse_budget_header(raw) {
                Ok(ceilings) => Some(ceilings),
                Err(msg) => return api_error(400, &msg),
            },
        }
    } else {
        None
    };
    // A3 cascade routing: a chain ask re-enters this handler per
    // candidate (each pays its own admission against its resolved row)
    // and serves the first answer that passes the judge; no chain ask
    // falls through to the single-model path untouched.
    if let Some(resp) = crate::cascade::run(
        &state,
        trace_ext.clone(),
        key_ext.clone(),
        headers.clone(),
        &req,
    )
    .await
    {
        return resp;
    }
    // Model pools: a pool name resolves to the strategy-picked member
    // (local row or `remote:model`) BEFORE any lane decision below -
    // scope, admission, reservation, occupancy and charging all key
    // off the member string. Placed before the failover block so a
    // member that is itself a chain alias escalates through it; the
    // guard keeps a self-named member (refused at boot) from looping.
    let (model_field, body, pool_member) = {
        let wf = crate::pools::workflow_hint(&headers).map(|h| h.id);
        match crate::pools::expand_request(&state, &model_field, &body, wf.as_deref()) {
            Some((effective, rewritten)) if effective != model_field => {
                tracing::info!(target: "blazar::pools", pool = %model_field, member = %effective, "ollama chat: pool routed to member");
                req["model"] = serde_json::Value::String(effective.clone());
                let member = effective.clone();
                (effective, rewritten, Some(member))
            }
            _ => (model_field, body, None),
        }
    };
    // Failover chains (ollama dialect): a virtual alias resolves to a
    // concrete target - local model or `remote:<name>:<model>` (the
    // pool-aware remote branch above serves the latter). A failing
    // target is benched (anti-flap) and the request escalates.
    if !state.failover.is_empty()
        && !headers.contains_key(crate::failover::ATTEMPT_HEADER)
        && let Some(mut attempt) = state.failover.plan(&model_field)
    {
        loop {
            let mut chain_headers = headers.clone();
            if let Ok(v) =
                axum::http::HeaderValue::from_str(&format!("{}:{}", attempt.chain, attempt.index))
            {
                chain_headers.insert(crate::failover::ATTEMPT_HEADER, v);
            }
            let chain_body = crate::remotes::rewrite_model(body.clone(), &attempt.serve_model);
            let mut resp = Box::pin(chat(
                State(state.clone()),
                trace_ext.clone(),
                key_ext.clone(),
                chain_headers,
                chain_body,
            ))
            .await;
            if crate::failover::escalate_response(&mut resp).await {
                if let Some(sw) = state.failover.record_failure(&model_field, attempt.index) {
                    state
                        .bus
                        .publish(blazar_runtime::BlazarEvent::FailoverSwitched {
                            chain: sw.attempt.chain.clone(),
                            from: sw.benched_index,
                            to: sw.attempt.index,
                            reason: format!(
                                "target {} failed with HTTP {} - benched, escalating",
                                attempt.label,
                                resp.status().as_u16()
                            ),
                        });
                    attempt = sw.attempt;
                    continue;
                }
            } else if let Some((from, to)) =
                state.failover.record_success(&model_field, attempt.index)
            {
                state
                    .bus
                    .publish(blazar_runtime::BlazarEvent::FailoverSwitched {
                        chain: attempt.chain.clone(),
                        from,
                        to,
                        reason: format!("served by target {} ({})", attempt.index, attempt.label),
                    });
            }
            crate::failover::stamp(&mut resp, &attempt);
            return resp;
        }
    }
    // Key admission resolved ONCE, before any lane decision (F11): the
    // remote branch below needs it too - previously `remote:<model>`
    // requests bypassed scope/rate/request-count entirely.
    let key_entry = key_ext
        .as_ref()
        .map(|Extension(k)| k.name.clone())
        .and_then(|name| state.keys.entry(&name).map(|e| (name, e)));
    // ollama unload idiom: no messages + keep_alive 0 = release ping.
    // Hoisted above the strict-lane reservation: a release ping does no
    // generation and must never be refused (or momentarily charged)
    // against a token budget.
    let is_unload_ping = parse_keep_alive(req.get("keep_alive")) == Some(0)
        && req
            .get("messages")
            .and_then(Value::as_array)
            .is_none_or(|m: &Vec<Value>| m.is_empty());
    // Strict token-budget lane (`reserve_budgets`): hold the completion
    // ceiling (options.num_predict / max_tokens, else the configured
    // default) before any lane runs. Every charge_outgoing wrap below
    // settles it from the sniffed tail; pre-wrap exits drop it -> full
    // release.
    let mut budget_lease = None;
    if state.cfg().reserve_budgets
        && !is_unload_ping
        && let Some((_name, entry)) = &key_entry
    {
        let estimate = crate::keys::completion_ceiling(&req, state.cfg().reserve_default_tokens);
        match state.keys.reserve(entry, estimate) {
            Ok(l) => budget_lease = l,
            Err(rej) => return rej.to_response(),
        }
    }
    // Remote routing: `<remote>:<model>` on the ollama API too -
    // POOL-aware (C4): select among same-named remotes with prefix
    // stickiness + circuit health, not just the first configured entry.
    if crate::remotes::split_remote(&model_field, &state.cfg()).is_some() {
        // The unset default can arm adaptive on a raw spelling that a
        // pool then routed to a remote member: nobody asked for the
        // controller here, so the ask keeps its legacy remote forward.
        // An explicit header or `mode` still earns the teaching error.
        let adaptive_mode = if adaptive_mode.is_some()
            && crate::adaptive::default_armed(header_mode, state.cfg().adaptive.mode)
        {
            None
        } else {
            adaptive_mode
        };
        if adaptive_mode.is_some() {
            return api_error(
                400,
                "X-Blazar-Adaptive for remote models is currently supported through OpenAI-compatible /v1/chat/completions; the Ollama remote lane preserves its existing byte/dialect contract",
            );
        }
        // F11: remote lanes pay key admission against the full
        // `remote:model` string (same semantics as the OpenAI lane's
        // split: a scope entry like `my-remote:*` admits, anything
        // else rejects).
        if let Some((_name, entry)) = &key_entry
            && let Err(rej) = state.keys.admit(entry, &model_field)
        {
            return rej.to_response();
        }
        let prefix = crate::proxy::affinity_hash(&req);
        let mut out = match crate::remotes::select_remote(&state, &model_field, prefix.as_ref()) {
            Ok((remote, remote_model, lease, akey)) => {
                let remote = remote.clone();
                let resp =
                    crate::remotes::ollama_chat_remote(&state, &remote, remote_model, &req).await;
                let resp = crate::remotes::tag_remote_result(&state, &remote, akey, resp);
                // Remote occupancy rides the NDJSON body to completion
                // (stream decode continues past headers); error-class
                // responses release the slot eagerly.
                if resp.status().as_u16() < 500 {
                    crate::remotes::lease_to_eof(lease, resp)
                } else {
                    drop(lease);
                    resp
                }
            }
            Err(resp) => resp,
        };
        // Pool attribution on the remote lane too: the pool-aware
        // branch serves `remote:model` members (the pool expand above
        // rewrote the ask), so the member must ride the response the
        // same way the local tail stamps it - clients and the usage
        // meter cannot see past the alias otherwise.
        if let Some(member) = &pool_member
            && let Ok(v) = axum::http::HeaderValue::from_str(member)
        {
            out.headers_mut()
                .insert(crate::pools::EFFECTIVE_MODEL_HEADER, v);
        }
        // Token budgets ride the remote NDJSON exactly like the local
        // lane (final line carries eval counts).
        if (budget_lease.is_some()
            || key_entry
                .as_ref()
                .is_some_and(|(_, e)| e.tpm > 0 || e.daily_tokens > 0))
            && let Some((name, _entry)) = &key_entry
        {
            out = crate::keys::charge_outgoing(
                out,
                name,
                Arc::clone(&state.keys),
                budget_lease,
                None,
            );
        }
        return out;
    }
    if is_unload_ping {
        return unload_ping(&state, &model_field, true).await;
    }
    let row = match crate::proxy::resolve_model_for_handler(&state, &model_field) {
        Ok(Ok(r)) => r,
        Ok(Err(e)) => {
            // Federation fallback on the ollama lane too: a bare name
            // no local row owns routes to a live peer that lists it
            // (ollama shape preserved by the remote chat translator).
            // Pure not-found only - the ambiguous/local-teaching 404
            // below is untouched when no peer claims it.
            if let Some(mut out) = crate::remotes::try_fallback_forward(
                &state,
                &model_field,
                crate::remotes::FallbackLane::OllamaChat {
                    req: &req,
                    prefix: crate::proxy::affinity_hash(&req),
                },
            )
            .await
            {
                // Token budgets ride the remote NDJSON exactly like the
                // explicit-prefix lane above.
                if (budget_lease.is_some()
                    || key_entry
                        .as_ref()
                        .is_some_and(|(_, e)| e.tpm > 0 || e.daily_tokens > 0))
                    && let Some((name, _entry)) = &key_entry
                {
                    out = crate::keys::charge_outgoing(
                        out,
                        name,
                        std::sync::Arc::clone(&state.keys),
                        budget_lease,
                        None,
                    );
                }
                return out;
            }
            return api_error(404, &e);
        }
        Err(message) => {
            return api_error(
                503,
                &format!(
                    "store could not resolve model {model_field:?} ({message}) - retry once the store recovers"
                ),
            );
        }
    };

    // Key admission already ran above (F11 hoist) - scope check against
    // the RESOLVED row name + request-count charge for the local lane.
    if let Some((_name, entry)) = &key_entry
        && let Err(rej) = state.keys.admit(entry, &row.name)
    {
        return rej.to_response();
    }
    // Agent-client cache teaching (advisory, never mutates `req`): flag
    // a conversation whose system-prompt/tools fingerprint churns turn
    // over turn - that client silently re-prefills from scratch every
    // request. Runs on the local lane only (remote hops manage their
    // own cache).
    crate::cache_bust::note_request(
        &state.sentinel,
        &state.cache_bust,
        &row.name,
        &req,
        "api/chat",
        &trace_ext
            .as_ref()
            .map(|Extension(t)| t.0.clone())
            .unwrap_or_default(),
    );
    // Think-capability gate (ollama parity): refuse `think: true` on a
    // provably non-thinking template instead of silently ignoring it.
    // Both think gates run BEFORE translation - the translator maps
    // `think` to engine kwargs, so a post-translate mutation would never
    // reach the child (live-caught: injected `think:false` was a no-op
    // while explicit `think:false` worked).
    if let Some(resp) = refuse_unsupported_think(&row, &req) {
        return resp;
    }
    // Ollama parity for the absent toggle (local lane only - remote
    // forwards carry the caller's own bytes to the remote's policy),
    // gated by the lane-aware `reasoning` knob: full-resident lanes
    // keep model-native thinking (quality), slow lanes default OFF.
    if think_default_off_for_lane(&state, &row.name) {
        default_think_off(&row, &mut req);
    }
    let (mut openai_req, num_ctx) = match tr::chat_to_openai(&req) {
        Ok(r) => r,
        Err(e) => return api_error(400, &e),
    };
    // Per-engine child model contract (see proxy.rs): mistral.rs
    // children answer `default`, sglang children need the exact
    // `--served-model-name` (its `model:tail` parsing would turn a
    // quant tag into a phantom LoRA ask), llamacpp keeps the caller's
    // spelling. Pre-spawn: predict the routed lane (engine not
    // resolved yet).
    if let Some(stamp) = crate::proxy::child_model_stamp_predicted(&state, &row.name, &row.path) {
        crate::proxy::set_child_model(&mut openai_req, &stamp);
    }
    // Think-dialect bridge for mistral.rs children: the translated body
    // carries the kwargs dialect, which mistral.rs ignores - mirror it
    // into the top-level fields it actually reads (chat lane only).
    if let Some(lane) = crate::proxy::resolve_serving(&state, &row.name, &row.path) {
        crate::proxy::normalize_think_in_value(lane.kind, &mut openai_req);
    }
    // Strict tool-def lint (tools arrive in OpenAI shape after translate).
    if let Some(err) = state.sentinel.strict_tool_def_error_cached(&req) {
        return api_error(400, &format!("invalid tools: {err}"));
    }
    // Structured-output lint (R9): malformed format/grammar fails fast
    // before admission instead of dying at the child (or being ignored).
    if let Some(err) = state.sentinel.structured_output_error_cached(&req) {
        return api_error(400, &format!("invalid structured output: {err}"));
    }
    // Capability-certificate gate: refuse what the model's own VERIFIED
    // probe says it cannot do - a fresh matching FAIL only; absent or
    // stale certificates fail open (the sentinel still watches every
    // response live).
    let cap_needs = crate::preflight::capability_needs(&req, true);
    if cap_needs.any()
        && !crate::preflight::is_capability_probe(&headers)
        && let Some(msg) = crate::preflight::capability_cert_refusal(&state, &row.name, cap_needs)
    {
        return api_error(400, &msg);
    }
    // Prompt-fit preflight (num_ctx request override counts). A cold
    // model with a straddling estimate is counted exactly once loaded.
    let mut recheck_prompt = {
        let request_pin = req
            .pointer("/options/num_ctx")
            .and_then(serde_json::Value::as_u64)
            .map(|v| (v, "options.num_ctx"));
        let eff = match request_pin {
            Some((v, _)) => v,
            // Live limit when resident (auto-fit may have narrowed it,
            // unified KV widened it); config estimate only for cold lanes.
            None => u64::from(crate::preflight::admission_ctx(&state, &row.name)),
        };
        // A pinned options.num_ctx is the caller's own context
        // choice: the refusal is honest feedback about that choice,
        // not an input to route around. Only the admission-ctx
        // bound (the one the router reads) may be absorbed by the
        // decomposition lead.
        if req.pointer("/options/num_ctx").is_none()
            && crate::adaptive::decompose_absorbs_refusal(
                adaptive_mode,
                state.cfg().adaptive.decompose,
                &req,
            )
        {
            false
        } else {
            match crate::preflight::enforce_prompt_fits(
                &state,
                &row.name,
                &req,
                u32::try_from(eff).unwrap_or(u32::MAX),
                request_pin,
            )
            .await
            {
                Ok(needed) => needed,
                Err(resp) => return *resp,
            }
        }
    };

    // F27: validate num_ctx BEFORE the semantic cache - a hit must not
    // skip the validation a miss enforces (miss->400, hit->200 asymmetry).
    // The restart itself stays on the miss path (a hit needs no model).
    if let Some(want) = num_ctx
        && want <= 0
    {
        return api_error(400, "options.num_ctx must be positive");
    }
    // R4 semantic cache (ollama lane, non-stream only). A hit skips model
    // admission entirely; embed failures bypass (never fail the request);
    // malformed override headers fail fast (400). Key-scoped keys whose
    // scope excludes the embed model bypass silently (the embed admission
    // would be rejected anyway - no point failing the chat for it).
    // Structured-output requests (grammar or any non-null format) bypass
    // in BOTH directions: a constraint narrows the valid response space,
    // so serving a cached unconstrained answer - or storing a constrained
    // one for later unconstrained reuse - violates the constraint
    // (live-pinned 11499: a malformed-grammar request was served a
    // semantic-cache 200 instead of the child's 400).
    let constrained = req
        .get("grammar")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|s| !s.is_empty())
        || req.get("format").is_some_and(|v| !v.is_null());
    // Voice reply tee (blazar extension): "voice": "<piper-voice-id>"
    // synthesizes the reply through the local piper lane - stream replies
    // interleave audio NDJSON lines after each sentence's text deltas,
    // buffered replies carry one "audio" object beside the text.
    // Validated before any queue slot or cache lookup is spent; the
    // ollama->OpenAI translator never forwards the field to the child.
    let voice = match req.get("voice").and_then(serde_json::Value::as_str) {
        Some(v) if !v.is_empty() => {
            let installed = blazar_runtime::piper::list_voices(&state.dirs);
            if installed.is_empty() {
                return api_error(
                    400,
                    "no voices installed - pull one with `blazar voice pull <id>` (see `blazar voice search`) and retry",
                );
            }
            if !installed.iter().any(|id| id == v) {
                return api_error(
                    400,
                    &format!(
                        "unknown voice \"{v}\" - installed: {} (more: `blazar voice search`)",
                        installed.join(", ")
                    ),
                );
            }
            Some(v.to_string())
        }
        _ => None,
    };
    let mut sem_ctx: Option<semcache::SemCtx> = None;
    // Tool-result gate: requests carrying role=tool messages bypass the
    // cache in both directions (lookup above, store below) - tool outputs
    // are not in the serving fingerprint, so a prompt-similarity hit could
    // serve an answer computed against different tool results. Voice
    // requests bypass too: a cached body carries no audio and the synth
    // must track the live reply.
    let tool_gate = semcache::has_tool_result_messages(&req);
    if tool_gate {
        state
            .sem
            .tool_bypasses
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    if !req["stream"].as_bool().unwrap_or(true) && !constrained && !tool_gate && voice.is_none() {
        let sc = &state.cfg().semantic_cache;
        match semcache::directive(
            sc.enabled,
            sc.model.is_some(),
            sc.ttl_secs,
            sc.threshold,
            |h| {
                headers
                    .get(h)
                    .and_then(|v| v.to_str().ok().map(str::to_string))
            },
        ) {
            Err(msg) => return api_error(400, &msg),
            Ok(Some(directive)) => {
                let embed_model = sc.model.clone().unwrap_or_default();
                let scope_ok = key_entry
                    .as_ref()
                    .is_none_or(|(_, e)| e.models.is_empty() || e.models.contains(&embed_model));
                if scope_ok {
                    let prompt_text = emb_prompt_text(&req);
                    // Class key: sampling/tools/think/system differences
                    // must not see this prompt's cached responses.
                    let fingerprint = semcache::serving_fingerprint(&row.name, &req);
                    match semcache::embed_prompt(&state, &embed_model, &prompt_text).await {
                        Ok(emb) => {
                            let key_name = key_entry.as_ref().map(|(n, _)| n.clone());
                            if let Some((id, sim, cached)) = state.semcache.lookup(
                                semcache::LANE_OLLAMA,
                                &row.name,
                                key_name.as_deref(),
                                &emb,
                                directive.threshold,
                                fingerprint,
                            ) {
                                state
                                    .sem
                                    .hits
                                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                return semcache_hit_response(&row.name, &cached, id, sim);
                            }
                            state
                                .sem
                                .misses
                                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            sem_ctx = Some(semcache::SemCtx {
                                emb,
                                directive,
                                key: key_name,
                                fingerprint,
                            });
                        }
                        Err(_) => {
                            state
                                .sem
                                .embed_failures
                                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                }
            }
            Ok(None) => {}
        }
    }

    let priority = Priority::from_header(
        headers
            .get("x-blazar-priority")
            .and_then(|v| v.to_str().ok()),
    );
    let keep_alive = parse_keep_alive(req.get("keep_alive"));

    // Complaint #13: honor num_ctx - restart instance once at requested
    // size when idle (no in-flight requests). Router mode has one shared
    // child: per-request restarts are impossible - fail fast with the
    // overlay fix instead of silently ignoring (H1).
    if let Some(want) = num_ctx {
        if state.cfg().router {
            return api_error(
                400,
                &format!(
                    "router mode serves all models from one child; per-request num_ctx is not available - set [model_overrides.{}] ctx = {} in config.toml and restart the daemon",
                    row.name, want
                ),
            );
        }
        let below_pin = match apply_num_ctx(&state, &row.name, want).await {
            Ok(below_pin) => below_pin,
            Err(resp) => return *resp,
        };
        // A pin the resident could not take now leaves this request on its
        // narrower window: the exact fit recheck below is the only thing
        // standing between it and the engine's bare context refusal.
        recheck_prompt |= below_pin;
    }
    // Per-request spec mode (`options.spec`): same restart-once shape
    // as num_ctx, and router mode refuses it for the same reason - one
    // shared child has no per-model spawn shape to override.
    if let Some(mode) = req
        .pointer("/options/spec")
        .and_then(serde_json::Value::as_str)
    {
        if state.cfg().router {
            return api_error(
                400,
                &format!(
                    "router mode serves all models from one child; per-request spec is not available - set [model_overrides.{}] spec = \"{mode}\" in config.toml and restart the daemon",
                    row.name
                ),
            );
        }
        if let Err(resp) = apply_spec(&state, &row.name, mode).await {
            return *resp;
        }
    }

    // Best-of-N fan-out knob (blazar extension): validate before
    // admission - garbage must never occupy queue slots. Non-streaming
    // only: a winner cannot be judged before completion.
    let best_of = match crate::bestof::resolve_best_of(&headers, req.get("best_of")) {
        Ok(n) => n,
        Err(msg) => return api_error(400, &msg),
    };
    if best_of.is_some() && req["stream"].as_bool().unwrap_or(true) {
        return api_error(
            400,
            "best_of requires stream=false - a winner cannot be judged before completion",
        );
    }
    // The unset default never arms adaptive on a best-of ask: the
    // fan-out and the controller each select their own strategy, and
    // combining them is an explicit-only contract. Demote here so the
    // proxy round below runs the fan-out legacy; an explicit ask keeps
    // the honest combine 400.
    let adaptive_mode = if adaptive_mode.is_some()
        && best_of.is_some()
        && crate::adaptive::default_armed(header_mode, state.cfg().adaptive.mode)
    {
        None
    } else {
        adaptive_mode
    };

    // WorkClass: raw-lane classification follows the LANE the request
    // will actually take - image requests fall back to the child lane
    // even under ollama_compat, so they keep their interactive class
    // (and are exactly the mixed traffic that makes reserved capacity
    // reachable on a compat model).
    let class = crate::workload::classify_for(
        &state,
        &model_field,
        crate::workload::WorkloadSurface::Chat,
        req.get("tools").is_some_and(serde_json::Value::is_array),
        state.cfg().effective_prompt_recipe(&model_field) == crate::prompt_recipe::OLLAMA_COMPAT
            && !crate::prompt_recipe::has_images(&req),
    );
    // Request-level admission BEFORE the ensure path (same contract as
    // the OpenAI surface): ceiling check, fair queue, reshape-drain park.
    // Keyed on the resolved row name so ps()/is_reshaping lookups match.
    // Greedy+seeded calls on isolate-enabled models take the child
    // exclusively (F4).
    let guard = match crate::proxy::admission_gate_ollama(
        &state,
        &row.name,
        priority,
        class,
        body.len(),
        isolate_call(&state, &row.name, &req),
    )
    .await
    {
        Ok(g) => g,
        Err(boxed) => return *boxed,
    };
    let (engine, load_ms) = match ensure_with_admission(
        &state,
        &model_field,
        priority,
        class,
        affinity_hash(&req),
        crate::proxy::body_needs_vision(&req, true),
        false, // text surface: diffusion rows teach the images lane
        false,
        true, // chat: generation surface (llama.cpp variant ride)
    )
    .await
    {
        Ok(ok) => ok,
        Err(resp) => return *resp,
    };
    if recheck_prompt
        && let Err(resp) = crate::preflight::recheck_prompt_fits(
            &state,
            &row.name,
            &req,
            &engine,
            req.pointer("/options/num_ctx")
                .and_then(serde_json::Value::as_u64)
                .map(|v| (v, "options.num_ctx")),
        )
        .await
    {
        return *resp;
    }
    let guard = match crate::proxy::hold_kv_pool(
        guard,
        &state,
        &row.name,
        &engine,
        Some(&req),
        req.pointer("/options/num_predict")
            .and_then(serde_json::Value::as_i64),
    )
    .await
    {
        Ok(guard) => guard,
        Err(resp) => return *resp,
    };
    // llama.cpp LoRA-variant ride (generation surface): a `base+adapter`
    // spelling resolved to the resident base child selects the adapter
    // per request through the completion-schema `lora` field. The
    // pre-spawn stamp keeps the caller's spelling for llamacpp; re-stamp
    // the engine's own name so the body names the base model, and
    // surface the ride teaching instead of silently serving base
    // weights (the wrong-answer failure mode the ride exists to
    // prevent).
    match crate::proxy::llamacpp_variant_lora(&state, &engine, Some(&model_field)).await {
        Some(Ok(pairs)) => {
            crate::proxy::set_child_lora(&mut openai_req, &pairs);
            crate::proxy::set_child_model(&mut openai_req, &engine.name);
        }
        Some(Err(teach)) => return api_error(502, &teach),
        None => {}
    }
    // F12: full keep_alive contract - >0 pins the instance for N s,
    // -1 pins "forever", 0 clears any prior pin (the body-ridden
    // unload below then owns teardown). Applied at admission so the pin
    // covers the generation itself.
    if let Some(secs) = keep_alive {
        state.sup.set_keep_alive(&engine.name, secs);
    }
    // Heat under the INSTANCE key (model or model#N): replica victim
    // choice and idle tracking are key-scoped (B1).
    state.sup.note_prefix_hit(&engine.name);

    let stream = req["stream"].as_bool().unwrap_or(true);
    // MCP tool catalog (opt-in): resolve the selector while the ollama
    // body is still in hand - the core chat path takes it from here.
    // The mediated MCP loop stays buffered by design, so a streaming
    // request that selects it is taught instead of degraded; adaptive
    // streaming is accepted above.
    let mcp_sel = match state.mcp.resolve(crate::mcp::selector_read(&headers, &req)) {
        Ok(sel) => sel,
        Err(msg) => return api_error(400, &msg),
    };
    if stream && mcp_sel.is_some() {
        return api_error(
            400,
            "MCP execution requires stream:false - the gateway mediates buffered execution rounds",
        );
    }
    let model_name = row.name.clone();
    // keep_alive 0: the instance goes once this response has been
    // DELIVERED (complaint #12) - the unload rides the body, so a
    // streamed answer runs to its last chunk before the child is taken
    // down.
    let unload = UnloadAfterResponse::for_keep_alive(keep_alive, &state, &model_name);
    let openai_bytes = serde_json::to_vec(&openai_req).unwrap_or_default();
    let state2 = state.clone();
    let engine2 = engine.clone();

    // F29: accounting rides the response BODY (begin at admission,
    // release when the body drains or the client aborts) - not the
    // handler future, which resolves at headers-ready for streams and
    // can be dropped mid-flight on client disconnects. The guard began
    // at the admission gate above.
    let model_stamp = model_name.clone();
    // Full-service clock: starts BEFORE generation (the wrap at the
    // end only carries it to stream completion).
    let service = crate::keys::LocalServiceStamp::new(
        std::sync::Arc::clone(&state.service_ewma_local),
        &model_stamp,
    );
    let mut out = crate::proxy::hold_body(
        guard,
        (async move {
            let enforce =
                state2.cfg().sentinel && sentinel::enforce_enabled(&state2.cfg(), &headers);
            let resp = proxy_core_chat(
                &state2,
                &engine2,
                &model_name,
                openai_bytes,
                stream,
                load_ms,
                trace_ext.map(|Extension(t)| t.0),
                enforce,
                sem_ctx,
                OutputShape::Chat,
                best_of,
                mcp_sel,
                voice,
                key_ext.as_ref().map(|Extension(k)| k.clone()),
                key_ext.as_ref().map(|Extension(k)| k.clone()),
                adaptive_mode,
                budget_ceilings,
                headers.clone(),
            )
            .await;
            // keep_alive=0: the unload rides the body (the same rule as
            // the OpenAI chat lanes) - a streamed answer is delivered
            // whole before the child is taken down.
            unload_after_response(resp, unload.as_ref())
        })
        .await,
    );
    // Token accounting rides the outgoing ollama body (the final NDJSON
    // line / JSON carries eval counts); constructed only for keys with
    // token budgets. The strict-lane reservation settles through the
    // same wrap.
    if (budget_lease.is_some()
        || key_entry
            .as_ref()
            .is_some_and(|(_, e)| e.tpm > 0 || e.daily_tokens > 0))
        && let Some((name, _entry)) = &key_entry
    {
        out = crate::keys::charge_outgoing(
            out,
            name,
            Arc::clone(&state.keys),
            budget_lease,
            Some(service),
        );
    } else {
        out = crate::keys::stamp_service_body(out, service);
    }
    // Pool attribution: the serving member rides the response for the
    // usage meter and client transparency.
    if let Some(member) = &pool_member
        && let Ok(v) = axum::http::HeaderValue::from_str(member)
    {
        out.headers_mut()
            .insert(crate::pools::EFFECTIVE_MODEL_HEADER, v);
    }
    out
}

/// The `keep_alive: 0` unload, one rule for every lane that honors the
/// field (`/api/chat`, `/api/generate` and the `OpenAI` chat lanes - they
/// must behave the same): evict the model, banking the KV checkpoint
/// first (complaint #12), then drop the pool affinity entries that
/// pointed at it. A live session pin wins (R3): the client asked to keep
/// the model for its session - the pin's TTL (or an explicit close /
/// force stop) ends the protection. A failed evict is warned about, not
/// swallowed.
pub(crate) async fn evict_unless_session_pinned(state: &Arc<AppState>, model: &str) {
    let keep = std::time::Duration::from_secs(state.cfg().session_keep_secs);
    if state.sup.sessions.pins(model, keep).live {
        return;
    }
    match state.sup.evict_model(model).await {
        Ok(()) => crate::pools::on_model_evicted(state, model),
        Err(e) => {
            tracing::warn!("keep-alive-0 evict failed for {model}: {e}; idle evictor will retry");
        }
    }
}

/// `keep_alive: 0`: the model unloaded once this response is over.
/// Shared machinery for every lane that honors the field - the ollama
/// lanes and the `OpenAI` chat lanes must behave the same.
pub(crate) struct UnloadAfterResponse {
    state: Arc<AppState>,
    /// Store model behind the serving instance: the evict takes down
    /// every instance key of that model (replicas, projector lane) -
    /// the model-level stop.
    model: String,
}

impl UnloadAfterResponse {
    /// `Some` only for `keep_alive: 0`; `None` for every other request.
    /// The model is the resolved store name the lane's evict targets.
    pub(crate) fn for_keep_alive(
        secs: Option<i64>,
        state: &Arc<AppState>,
        model: &str,
    ) -> Option<Self> {
        (secs == Some(0)).then(|| Self {
            state: Arc::clone(state),
            model: model.to_string(),
        })
    }
}

/// Hands `resp` to `unload`: under `keep_alive: 0` the instance is
/// unloaded once the body is over. The lanes relay the child's bytes
/// lazily - streaming and buffered alike - so the unload cannot run
/// when the handler returns (headers-ready for a stream): it would cut
/// the body the client is still reading. The hook rides the body and
/// fires when the body is done, on a clean drain or a client abort;
/// the teardown runs as its own task so it outlives the connection
/// (the same reason `/api/evict` spawns its own). A live session pin
/// still wins (R3).
pub(crate) fn unload_after_response(
    resp: Response,
    unload: Option<&UnloadAfterResponse>,
) -> Response {
    // TsExt (tokio_stream) over the raw body: the module already keeps
    // that extension in scope, so a local futures::StreamExt would be
    // ambiguous here.
    let Some(unload) = unload else {
        return resp;
    };
    let hook = Arc::new(UnloadWhenDropped {
        state: Arc::clone(&unload.state),
        model: unload.model.clone(),
    });
    let (parts, body) = resp.into_parts();
    let stream = body.into_data_stream().map(move |chunk| {
        // Naming the hook keeps it inside the stream: it drops when the
        // stream does.
        let _hold = Arc::clone(&hook);
        chunk.map_err(|e| std::io::Error::other(e.to_string()))
    });
    axum::http::Response::from_parts(parts, Body::from_stream(stream))
}

/// Body-ridden half of [`UnloadAfterResponse`]: its drop - the body
/// ended, or the client went away - starts the teardown.
struct UnloadWhenDropped {
    state: Arc<AppState>,
    model: String,
}

impl Drop for UnloadWhenDropped {
    fn drop(&mut self) {
        // A body can be dropped while the runtime itself goes away; the
        // daemon's shutdown then evicts the instance anyway, so the miss
        // is said, not panicked over.
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            tracing::warn!(
                model = %self.model,
                "keep_alive 0: no runtime left to unload the model; the idle ladder applies"
            );
            return;
        };
        let state = Arc::clone(&self.state);
        let model = self.model.clone();
        runtime.spawn(async move {
            // Same rule as every lane's own unload site, so the sites
            // cannot drift apart.
            evict_unless_session_pinned(&state, &model).await;
        });
    }
}

/// `keep_alive` as the ollama API spells it: bare seconds or a Go
/// duration string. Shared with the `OpenAI` chat lanes, which honor the
/// same field. `None` = absent, `null`, or unparseable.
pub(crate) fn parse_keep_alive(v: Option<&Value>) -> Option<i64> {
    let v = v?;
    v.as_i64()
        .or_else(|| v.as_str().and_then(parse_keep_alive_str))
}

/// Ollama duration strings: Go format (`"5m"`, `"1h30m"`, `"45s"`,
/// bare `"300"`). Malformed -> `None` (request then follows the daemon's
/// default idle policy - same silent fallback as before, now reachable
/// only for genuinely unparseable input).
fn parse_keep_alive_str(s: &str) -> Option<i64> {
    let s = s.trim();
    if let Ok(n) = s.parse::<i64>() {
        return Some(n);
    }
    let mut total: i64 = 0;
    let mut rest = s;
    let mut matched = false;
    while !rest.is_empty() {
        let digits = rest
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(rest.len());
        if digits == 0 {
            return None; // unit without a number, or stray char
        }
        let (num, tail) = rest.split_at(digits);
        let n: i64 = num.parse().ok()?;
        let unit_len = tail.chars().next().map_or(0, char::len_utf8);
        let mult = match &tail[..unit_len] {
            "s" => 1,
            "m" => 60,
            "h" => 3_600,
            "d" => 86_400,
            "w" => 604_800,
            _ => return None,
        };
        total = total.saturating_add(n.saturating_mul(mult));
        rest = &tail[unit_len..];
        matched = true;
    }
    matched.then_some(total)
}

/// Text fed to the embed model for the semantic cache: role-tagged
/// message contents, so "write code: X" and "review code: X" embed
/// differently. System + user + assistant history all participate.
fn emb_prompt_text(req: &Value) -> String {
    let mut out = String::new();
    if let Some(msgs) = req["messages"].as_array() {
        for m in msgs {
            let role = m["role"].as_str().unwrap_or("user");
            if let Some(content) = m["content"].as_str() {
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push_str(role);
                out.push_str(": ");
                out.push_str(content);
            }
        }
    }
    out
}

/// Serve a semantic-cache hit: translate the stored `OpenAI` shape back to
/// ollama (same code path as a live response), attach `cache_debug` and
/// F36: `remote:` routing exists only on /api/chat - on every other
/// ollama lane the prefix would fall through to model resolution and
/// return a confusing 404. Teaching 400 instead.
fn refuse_remote_prefix(state: &AppState, model: &str) -> Option<Response> {
    if model
        .split_once(':')
        .is_some_and(|(name, _)| state.cfg().remotes.iter().any(|r| r.name == name))
    {
        return Some(api_error(
            400,
            "`remote:` routing is only supported on /api/chat; use the OpenAI-compatible /v1 lanes for other verbs on remote models",
        ));
    }
    None
}

/// Whether a GGUF chat template carries thinking machinery. Template
/// dialects vary (`enable_thinking` switch, `<think>` tags, `reasoning`
/// blocks); any marker counts. Same evidence class the engine itself
/// uses when deciding whether to emit reasoning content.
fn template_supports_thinking(template: &str) -> bool {
    template.contains("enable_thinking")
        || template.contains("<think>")
        || template.contains("reasoning")
}

/// Think-capability gate (ollama parity): `think: true` on a model whose
/// chat template provably lacks thinking markers is a teaching 400, not
/// a silent no-op. Fail-open on unreadable/absent templates - safetensors
/// lanes and legacy GGUFs without `tokenizer.chat_template` keep today's
/// behavior; refuse only on evidence.
/// Ollama thinking parity for the *absent* `think` key: qwen3-dialect
/// templates render thinking ON when the kwarg is missing, so an unbounded
/// reasoning trace eats the whole `num_predict` budget and the answer never
/// arrives (70k-char `reasoning_no_answer` spirals observed live). Ollama's
/// documented default for thinking-capable models is OFF unless `think` is
/// set - inject the explicit off-toggle when the template carries a thinking
/// switch. Evidence rule matches the refuse gate: no readable template =
/// no injection (fail-open). Explicit user `chat_template_kwargs` still win
/// - the translate layer fills only missing keys.
fn default_think_off(row: &blazar_core::ModelRow, req: &mut Value) {
    if !req.get("think").is_none_or(Value::is_null) {
        return;
    }
    if template_supports_thinking_cached(row) {
        req["think"] = Value::Bool(false);
    }
}

/// Lane-aware think-default policy (the `reasoning` config knob, wired).
/// Decides whether the think-off default injection applies when the
/// caller said nothing about thinking:
/// - `"off"`  - always inject (ollama-parity default, fastest answers).
/// - `"on"`   - never inject: model-native thinking, the quality-first
///   pin for templates that think by default (qwen3 dialects).
/// - `""`/`"auto"` - HARDWARE-ADAPTIVE: inject only when the serving
///   lane's offload label says decode runs at the host-bandwidth
///   multiple ("cpu" | "partial"). A full-resident lane serves a think
///   trace at native decode speed (live receipt 2026-11-21, 8 GiB
///   AWQ: 47 tok/s full vs 2.6 tok/s offloaded - a 330-token trace
///   costs ~7s vs ~2min), so native thinking stays ON and answers
///   gain correctness (same box: "100 days from Tuesday" answered
///   Thursday think-off, Friday think-on). Not-resident or unknown
///   lane: no injection - the planner now derives full residency
///   whenever the card can hold it, and quality wins ties.
pub(crate) fn lane_aware_think_off(effective_reasoning: &str, lane_gpu: Option<&str>) -> bool {
    match effective_reasoning {
        "off" => true,
        "on" => false,
        _ => matches!(lane_gpu, Some("cpu" | "partial")),
    }
}

/// State-resolved wrapper: config knob (per-model overlay beats global)
/// + the resident instance's offload label.
pub(crate) fn think_default_off_for_lane(state: &AppState, model: &str) -> bool {
    lane_aware_think_off(
        state.cfg().effective_reasoning(model),
        state.sup.resident_gpu_label(model).as_deref(),
    )
}

/// Per-path cache for the template-capability verdicts, validated by
/// file length + mtime. The think gates run on every request that omits
/// `think`, and a full GGUF metadata parse walks the whole tokenizer
/// vocabulary - live-measured ~60ms on a 5.7 GiB model, the single
/// largest first-token latency component on the ollama lane (parity
/// probes: explicit `think:false` 74-80ms vs absent key 133-141ms).
/// Model files are immutable once pulled; the stat guard keeps the
/// cache honest if a path is ever replaced on disk.
static TEMPLATE_SUPPORT_CACHE: std::sync::OnceLock<
    dashmap::DashMap<String, (u64, std::time::SystemTime, TemplateVerdicts)>,
> = std::sync::OnceLock::new();

/// Both capabilities one template read settles: whether the chat
/// template carries thinking machinery, and whether it renders tool
/// calls. The adaptive router asks for the pair together, so one
/// stat-guarded probe answers both.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TemplateVerdicts {
    /// The template has a thinking switch, `<think>` tags, or a
    /// reasoning block.
    pub(crate) thinks: bool,
    /// The template renders tool definitions and tool-call turns.
    pub(crate) calls_tools: bool,
    /// The toggle variables the template itself reads to turn thinking
    /// off, in the order the template mentions them. A template that
    /// always thinks (bare `<think>` tags, no switch) has none.
    pub(crate) toggles: &'static [&'static str],
}

/// The toggle variables `template` mentions as whole words, mapped onto
/// the static tables so the verdict stays `Copy`. `enable_thinking`
/// never counts as a mention of `thinking`: the boundary rule rejects
/// the underscore that precedes the suffix.
fn template_thinking_toggles(template: &str) -> &'static [&'static str] {
    const NONE: &[&str] = &[];
    const ENABLE_THINKING: &[&str] = &["enable_thinking"];
    const THINKING: &[&str] = &["thinking"];
    const BOTH: &[&str] = &["enable_thinking", "thinking"];
    match (
        mentions_variable(template, "enable_thinking"),
        mentions_variable(template, "thinking"),
    ) {
        (true, true) => BOTH,
        (true, false) => ENABLE_THINKING,
        (false, true) => THINKING,
        (false, false) => NONE,
    }
}

/// Whether `template` mentions `name` as a whole identifier: every
/// neighbour of the match must be outside `[A-Za-z0-9_]`.
fn mentions_variable(template: &str, name: &str) -> bool {
    template.match_indices(name).any(|(at, _)| {
        let before = template[..at].chars().next_back();
        let after = template[at + name.len()..].chars().next();
        let word_char = |c: char| c.is_ascii_alphanumeric() || c == '_';
        !before.is_some_and(word_char) && !after.is_some_and(word_char)
    })
}

/// Cached verdicts for a model row, `None` when the probe cannot be
/// read (unknown - deliberately uncached so a later successful read
/// can flip the answer).
fn template_verdicts_cached(row: &blazar_core::ModelRow) -> Option<TemplateVerdicts> {
    let cache = TEMPLATE_SUPPORT_CACHE.get_or_init(dashmap::DashMap::new);
    // HF-layout lanes (sglang safetensors dirs) carry the chat template
    // in tokenizer_config.json; GGUF rows keep the metadata read. The
    // cache keys on the probe file that actually backs the template so
    // both layouts stay honest under the same stat guard.
    let is_dir = std::fs::metadata(&row.path).is_ok_and(|m| m.is_dir());
    let probe: std::path::PathBuf = if is_dir {
        std::path::Path::new(&row.path).join("tokenizer_config.json")
    } else {
        std::path::PathBuf::from(&row.path)
    };
    let key = probe.to_string_lossy().to_string();
    let meta = std::fs::metadata(&probe).ok()?;
    let mtime = meta.modified().ok()?;
    if let Some(entry) = cache.get(&key) {
        let (len, seen_mtime, verdicts) = *entry;
        if len == meta.len() && seen_mtime == mtime {
            return Some(verdicts);
        }
    }
    let template = if is_dir {
        // Read/parse failure is UNKNOWN, not "no template": return
        // uncached so a later successful read can flip the answer.
        hf_chat_template(&probe)?
    } else {
        match blazar_core::read_metadata_file(std::path::Path::new(&row.path)) {
            // A readable GGUF with no chat_template field is a REAL
            // "does not support" answer - safe to cache. A read failure
            // is unknown and must not poison the entry with false.
            Ok(gguf) => gguf.chat_template.unwrap_or_default(),
            Err(_) => return None,
        }
    };
    let verdicts = TemplateVerdicts {
        thinks: template_supports_thinking(&template),
        calls_tools: crate::sentinel::template_has_tools(&template),
        toggles: template_thinking_toggles(&template),
    };
    cache.insert(key, (meta.len(), mtime, verdicts));
    Some(verdicts)
}

/// The thinking toggles the model's own template reads, `None` when the
/// probe cannot be read. A retry that must switch thinking off states
/// these names; a template without a switch has nothing to state.
pub(crate) fn template_thinking_toggles_cached(
    row: &blazar_core::ModelRow,
) -> &'static [&'static str] {
    template_verdicts_cached(row).map_or(&[], |verdicts| verdicts.toggles)
}

/// Thinking-support gate (fail-open: an unreadable probe reads as
/// "cannot think", never a refusal).
pub(crate) fn template_supports_thinking_cached(row: &blazar_core::ModelRow) -> bool {
    template_verdicts_cached(row).is_some_and(|verdicts| verdicts.thinks)
}

/// Tool-calling-support gate for the adaptive router's agent
/// decomposition (same fail-open direction: unreadable means no).
pub(crate) fn template_calls_tools_cached(row: &blazar_core::ModelRow) -> bool {
    template_verdicts_cached(row).is_some_and(|verdicts| verdicts.calls_tools)
}

/// Chat template text out of an HF `tokenizer_config.json`: the field is
/// either a single Jinja string or a list of named variants - both are
/// marker-scanned so think gating sees the same evidence class the
/// engine's renderer uses. `None` = the file could not be read/parsed
/// (unknown); `Some("")` = read fine, no template field (real answer).
fn hf_chat_template(path: &std::path::Path) -> Option<String> {
    let raw = std::fs::read_to_string(path).ok()?;
    let val = serde_json::from_str::<serde_json::Value>(&raw).ok()?;
    match val.get("chat_template") {
        Some(serde_json::Value::String(s)) => Some(s.clone()),
        Some(serde_json::Value::Array(items)) => Some(
            items
                .iter()
                .filter_map(|it| it.get("template").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join("\n"),
        ),
        _ => Some(String::new()),
    }
}

fn refuse_unsupported_think(row: &blazar_core::ModelRow, req: &Value) -> Option<Response> {
    if req["think"].as_bool() != Some(true) {
        return None;
    }
    if template_supports_thinking_cached(row) {
        return None;
    }
    // Distinguish "read the template and it lacks markers" (refuse) from
    // "could not read" (fail-open): an empty template never reaches the
    // cache with `true`, so re-derive emptiness only on the slow path.
    let template = blazar_core::gguf::read_metadata_file(std::path::Path::new(&row.path))
        .ok()
        .and_then(|meta| meta.chat_template)
        .unwrap_or_default();
    if template.is_empty() {
        return None;
    }
    Some(api_error(
        400,
        &format!(
            "model {} does not support thinking: its chat template has no thinking markers (enable_thinking/<think>/reasoning); omit \"think\" or use a thinking-capable model",
            row.name
        ),
    ))
}

/// A child can answer HTTP 200 with an empty `choices` array and an
/// `error` object attached (live-proven: mistral.rs returns
/// `service_unavailable` this way when a prompt exceeds the
/// paged-attention batch step). Mapping that to an empty 200 hides the
/// failure from clients; the sentinel logs it but the caller still sees
/// "success". Surface it as a 502 instead.
fn child_error_body(v: &Value) -> Option<String> {
    let choices_empty = match v.get("choices").and_then(Value::as_array) {
        Some(a) => a.is_empty(),
        None => true,
    };
    if !choices_empty {
        return None;
    }
    v.get("error").map(|e| match e {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    })
}

/// hit headers. Eval counts come from the original generation.
fn semcache_hit_response(model: &str, cached: &Value, id: u64, sim: f32) -> Response {
    let mut ollama = tr::openai_chat_to_ollama(model, cached);
    // Entries cached before raw-think suppression may carry think
    // blocks in content; stripping again is idempotent for clean ones.
    tr::suppress_raw_think_response(&mut ollama);
    ollama["cache_debug"] = serde_json::json!({
        "cache_hit": true,
        "hit_type": "semantic",
        "similarity": sim,
        "cache_id": id,
    });
    let mut resp = axum::Json(ollama).into_response();
    let headers = resp.headers_mut();
    if let Ok(v) = HeaderValue::from_str(&format!("hit; similarity={sim:.3}")) {
        headers.insert(semcache::HDR_CACHE, v);
    }
    resp
}

/// Scale the f16 KV estimate by the effective `cache_type` quant the
/// spawn will actually use (mirrors the compiler's kv ladder), so the
/// preflight judges the buffer the child allocates - the 400's own
/// teaching (`cache_type = "q8_0" halves KV`) must not be a dead end
/// when the user applies it. Per-phase pairs scale via
/// `profile::scale_kv_pair` (K and V each hold half the f16 bytes).
// `Ok(true)` means the request will run on a window narrower than its
// pin: the caller owes the prompt an exact fit recheck against the
// live window, because the engine's own refusal is a bare 400.
pub(crate) async fn apply_num_ctx(
    state: &Arc<AppState>,
    model: &str,
    want: i64,
) -> Result<bool, Box<Response>> {
    if want <= 0 {
        return Err(Box::new(api_error(400, "options.num_ctx must be positive")));
    }
    // The OpenAI path feeds the raw body name (X-Blazar-Num-Ctx); ride
    // the shared ladder so the tags-rendered alias (`m1:q4_k_m`) gets
    // the same recycle + ctx queue as the exact name, instead of
    // silently skipping the preflight and queueing a phantom ctx under
    // the display alias. Unknown names fail fast with the ladder's
    // teaching message - the serving path would 404 identically.
    let model = match resolve_model_ollama(state, model) {
        Ok(row) => row.name,
        Err(response) => return Err(Box::new(response)),
    };
    // ctx preflight (I5): refuse a num_ctx no spawn could host, BEFORE
    // the evict below can take a healthy instance down. One placement
    // model for both lanes (device truth): the KV pool is device-backed
    // under `--kv-unified` too, so both judge empty-GPU VRAM through
    // the same shared 2b verdict. Conservative by design (no live-free
    // query exists across backends): anything that passes still gets
    // the engine's own fit juggling at spawn.
    {
        let row = state.read_store_or_absent("models.get", |s| s.get_model(&model));
        if let Some(row) = row
            && let Ok(meta) = blazar_core::read_metadata_file(std::path::Path::new(&row.path))
        {
            let total_vram = state.sup.hardware.total_vram_mib();
            if total_vram > 0 {
                // KV must be judged at the quant the spawn will run.
                // An EXPLICIT config/overlay pair (per-phase k/v or
                // legacy symmetric) is sovereign (single shot,
                // mirroring the compiler's explicit-beats-ladder
                // doctrine); an unpinned one LADDERS
                // f16 -> q8_0 -> q8_0/q4_0 -> q4_0 like the spawn
                // compiler's kv_quant_ladder (which additionally
                // skips the mixed rung on CUDA+FA spawns - no
                // symmetric-pair flash-attention kernel in stock
                // builds; the mixed rung here stays feasibility-
                // equivalent: anything it fits, the smaller q4_0
                // rung fits too), so the preflight never refuses a
                // pin the spawn itself would host (split-brain
                // observed live: a 65536 vision pin refused at f16
                // math while the spawn laddered to q8_0 happily).
                let (eff_k, eff_v) = state.cfg().effective_cache_type_kv(&model);
                let pair_set = !eff_k.is_empty() || !eff_v.is_empty();
                let ladder: Vec<Option<(String, String)>> = if pair_set {
                    vec![Some((eff_k, eff_v))]
                } else {
                    vec![
                        None,
                        Some(("q8_0".to_string(), "q8_0".to_string())),
                        Some(("q8_0".to_string(), "q4_0".to_string())),
                        Some(("q4_0".to_string(), "q4_0".to_string())),
                    ]
                };
                let kv_f16 =
                    crate::preflight::kv_f16_mib(&meta, u64::try_from(want).unwrap_or(u64::MAX))
                        * 1024
                        * 1024;
                let mut refuse: Option<String> = None;
                for pair in ladder {
                    let kv_bytes = match &pair {
                        Some((k, v)) => blazar_core::profile::scale_kv_pair(kv_f16, k, v),
                        None => kv_f16,
                    };
                    match blazar_core::profile::unified_ctx_verdict(
                        u64::try_from(row.bytes.max(0)).unwrap_or(u64::MAX),
                        kv_bytes,
                        total_vram * 1024 * 1024,
                        u32::try_from(want).unwrap_or(u32::MAX),
                    ) {
                        blazar_core::profile::UnifiedCtxVerdict::Fit => {
                            refuse = None;
                            break;
                        }
                        blazar_core::profile::UnifiedCtxVerdict::Refuse(msg) => {
                            refuse = Some(msg);
                        }
                    }
                }
                if let Some(msg) = refuse {
                    return Err(Box::new(api_error(400, &msg)));
                }
            }
        }
    }
    // If an instance exists at a smaller ctx and is idle: recycle it; the
    // next ensure recompiles with the config/overlay ctx. To honor the
    // per-request value, set the runtime ctx via the supervisor seam.
    // Split-brain guard (2026-11-30, live-reproduced): the refuse ladder
    // above judges BOOT-total VRAM ("could this pin ever fit"), but the
    // spawn compiler judges the LIVE free share - so an idle-upgrade evict
    // can chase a pin the very next spawn will refuse, and the fallback
    // respawns at the default ctx only for the next request to evict
    // again: a 5-9s flip-flop loop that ate 51 evicts and 39 request
    // failures in one harness run. Before evicting, re-judge the same
    // ladder against the post-evict budget (live free + the resident's
    // measured settled VRAM). A verdict of Refuse keeps the warm resident
    // (the pin is honored at the next spawn where free VRAM allows).
    let running = state.sup.ps().into_iter().find(|p| p.name == model);
    let below_pin = if let Some(p) = running {
        // A unified-pool resident serves the pin with its whole pool; judging the
        // pin against one slot's share evicted and respawned a resident that
        // already served it on every idle request.
        let pool = state.sup.prompt_ctx(&model);
        crate::preflight::pin_outgrows_resident(want, p.ctx, pool)
            && reshape_resident_to_pin(state, &model, want, p.ctx, p.in_flight == 0).await
    } else {
        state
            .sup
            .set_next_ctx(&model, u32::try_from(want).unwrap_or(u32::MAX));
        false
    };
    Ok(below_pin)
}

/// Reshapes a resident whose window is below `want`; `true` when the request
/// is left on that narrower window.
async fn reshape_resident_to_pin(
    state: &Arc<AppState>,
    model: &str,
    want: i64,
    resident_ctx: u32,
    idle: bool,
) -> bool {
    // A busy resident is never recycled under a live request, but the
    // pin above its window is what this request needs: wait for the
    // in-flight work to drain, then reshape. Dispatching on the
    // narrower child only moves the failure into the engine
    // ("Context size has been exceeded").
    match wait_for_idle_resident(state, model, resident_ctx, idle).await {
        None => {
            tracing::info!(
                model = %model,
                want,
                "resident busy past the reshape wait: ctx {want} queues for the next spawn"
            );
            state
                .sup
                .set_next_ctx(model, u32::try_from(want).unwrap_or(u32::MAX));
            true
        }
        Some(resident_ctx) if idle_upgrade_would_refuse_post_evict(state, model, want) => {
            tracing::info!(
                model = %model,
                want,
                resident_ctx,
                "idle-upgrade to ctx {want} would refuse on the post-evict free share - keeping the warm resident (ctx clamps to the pinned ask); honored at the next spawn where free VRAM allows"
            );
            true
        }
        Some(_) => {
            if let Err(e) = state.sup.evict_model(model).await {
                tracing::warn!(
                    "idle-recycle evict failed for {model}: {e}; idle evictor will retry"
                );
            }
            state
                .sup
                .set_next_ctx(model, u32::try_from(want).unwrap_or(u32::MAX));
            false
        }
    }
}

/// How long a request that pins more ctx than its busy resident waits for
/// that resident to go idle before it settles for the next spawn. The engine
/// runs one slot, so this has to outlast a typical in-flight call: a shorter
/// wait sends the request to the narrow child, where the engine refuses it.
const CTX_RESHAPE_WAIT: std::time::Duration = std::time::Duration::from_secs(45);

/// Waits for the resident to go idle; returns its ctx, or `None` while it is
/// still busy after `CTX_RESHAPE_WAIT`.
async fn wait_for_idle_resident(
    state: &AppState,
    model: &str,
    resident_ctx: u32,
    idle: bool,
) -> Option<u32> {
    let mut resident_ctx = resident_ctx;
    let mut idle = idle;
    let wait_started = std::time::Instant::now();
    while !idle && wait_started.elapsed() < CTX_RESHAPE_WAIT {
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        match state.sup.ps().into_iter().find(|q| q.name == model) {
            Some(q) => {
                resident_ctx = q.ctx;
                idle = q.in_flight == 0;
            }
            None => idle = true,
        }
    }
    idle.then_some(resident_ctx)
}

/// Would the idle-upgrade evict leave the NEXT spawn a budget the pinned
/// ctx would refuse? Re-judges the same kv ladder the preflight refuse
/// pass used, but against the post-evict free share (live census free
/// VRAM plus the resident's measured settled VRAM - what actually comes
/// back when the resident is evicted). `false` means the gate is inert
/// (no live GPU census): the caller keeps today's evict behavior.
fn idle_upgrade_would_refuse_post_evict(state: &AppState, model: &str, want: i64) -> bool {
    let live_free = state.sup.live_free_vram_mib();
    if live_free == 0 {
        return false;
    }
    let settled = state.sup.settled_vram_mib(model).unwrap_or(0);
    let Some(row) = state.read_store_or_absent("models.get", |s| s.get_model(model)) else {
        return false;
    };
    let Ok(meta) = blazar_core::read_metadata_file(std::path::Path::new(&row.path)) else {
        return false;
    };
    let kv_f16 =
        crate::preflight::kv_f16_mib(&meta, u64::try_from(want).unwrap_or(u64::MAX)) * 1024 * 1024;
    let weights = u64::try_from(row.bytes.max(0)).unwrap_or(u64::MAX);
    let (eff_k, eff_v) = state.cfg().effective_cache_type_kv(model);
    let budget = blazar_core::profile::post_evict_budget_mib(live_free, settled);
    !blazar_core::profile::kv_ladder_fits(weights, kv_f16, &eff_k, &eff_v, budget, want)
}

/// Per-request spec-mode override (`options.spec`, `X-Blazar-Spec`,
/// and the REPL's `--no-draft`): queue the mode for the model's NEXT
/// spawn; a live instance spawned under a DIFFERENT mode is recycled
/// first when idle (same restart-once shape as `apply_num_ctx`). Same
/// shape = no-op, so a REPL re-sending `spec: "off"` every turn never
/// churns a matching instance. Draft availability/manifest gates stay
/// in `profile::compile` - queueing `eagle3` without the draft pulled
/// fails at spawn exactly like config-pinned eagle3 does.
pub(crate) async fn apply_spec(
    state: &Arc<AppState>,
    model: &str,
    want: &str,
) -> Result<(), Box<Response>> {
    if !blazar_core::is_valid_spec_mode(want) {
        return Err(Box::new(api_error(
            400,
            &format!(
                "options.spec must be one of \"off\", \"auto\", \"ngram\", \"ngram-map-k\", \
                 \"ngram-map-k4v\", \"ngram-mod\", \"ngram-cache\", \"mtp\", \"eagle3\", \
                 \"dflash\" or \"dspark\", got {want:?} (see `spec` in config.toml)"
            ),
        )));
    }
    // Same ladder rule as `apply_num_ctx`: resolve so the spec-queue key
    // matches the instance key (the OpenAI header path feeds the raw
    // body name) and unknown names fail fast instead of queuing a
    // phantom spec under the display alias.
    let model = match resolve_model_ollama(state, model) {
        Ok(row) => row.name,
        Err(response) => return Err(Box::new(response)),
    };
    if let Some(p) = state.sup.ps().into_iter().find(|p| p.name == model) {
        if p.spec_mode != want && p.in_flight == 0 {
            if let Err(e) = state.sup.evict_model(&model).await {
                tracing::warn!(
                    "idle-recycle evict failed for {model}: {e}; idle evictor will retry"
                );
            }
            state.sup.set_next_spec(&model, want);
        }
    } else {
        state.sup.set_next_spec(&model, want);
    }
    Ok(())
}

/// Output wire-shape for the unified chat-bus pipeline: /api/chat emits
/// `message` objects, /api/generate emits `response` objects. Everything
/// else (sentinel, TTFT/TPOT, admission, usage accounting) is shared.
#[derive(Clone, Copy, PartialEq, Eq)]
enum OutputShape {
    Chat,
    Generate,
}

impl OutputShape {
    fn lane(self) -> &'static str {
        match self {
            Self::Chat => "ollama-chat",
            Self::Generate => "ollama-generate",
        }
    }
}

/// Per-stream voice-tee state: sentence extractor, resolved voice and
/// key, the audio-line sequence number, and the degradation note the
/// final chunk carries when TTS failed mid-stream.
struct VoiceStream {
    tee: crate::voice_tee::VoiceTee,
    voice: String,
    key: Option<crate::keys::KeyCtx>,
    seq: usize,
    audio_error: Option<String>,
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)] // one cohesive translation path
async fn proxy_core_chat(
    state: &Arc<AppState>,
    engine: &blazar_runtime::EngineRef,
    model: &str,
    openai_body: Vec<u8>,
    stream: bool,
    load_ms: u128,
    trace: Option<String>,
    enforce: bool,
    sem: Option<semcache::SemCtx>,
    shape: OutputShape,
    best_of: Option<u64>,
    mcp_sel: Option<String>,
    voice: Option<String>,
    voice_key: Option<crate::keys::KeyCtx>,
    // Requester identity for the MCP tool loop's per-key server
    // allowlist (api_keys.mcp_servers). Distinct from `voice_key`: the
    // generate lane has no voice tee yet its MCP calls are still
    // authorization-checked.
    mcp_key: Option<crate::keys::KeyCtx>,
    adaptive_mode: Option<crate::adaptive::Mode>,
    // Caller-stated budget ceilings from `X-Blazar-Adaptive-Budget`,
    // parsed and validated by the lane.
    budget_ceilings: Option<crate::adaptive::budget::BudgetCeilings>,
    adaptive_headers: axum::http::HeaderMap,
) -> Response {
    let base = child_base(&engine.endpoint);
    // Pre-render recipe lane: the gateway owns the prompt (chatml wrap
    // + JSON tool-call grammar) and drives the child through the raw
    // completion lane, adapting the response back to chat shape at the
    // two translation seams below. Image requests always ride the
    // child's native multimodal template lane.
    let ollama_compat = {
        let parsed: Option<serde_json::Value> = serde_json::from_slice(&openai_body).ok();
        let recipe_pinned =
            state.cfg().effective_prompt_recipe(model) == crate::prompt_recipe::OLLAMA_COMPAT;
        // mlx-lm 0.32.0 reports `finish_reason: "tool_calls"` but drops
        // `message.tool_calls` at serialization (live receipt: 23
        // completion tokens, finish tool_calls, message absent + content
        // null) - native tool calls die inside the child. The
        // gateway-rendered tool grammar on the raw completion lane never
        // enters that code path, so tool requests on the mlx lane route
        // here even under the default `child` recipe. (sglang's
        // equivalent marker-as-prose bug is fixed at the spawn instead -
        // `--tool-call-parser auto` - because the recipe's GBNF grammar
        // is llama.cpp-only and native parsing is the stronger lane.)
        let mlx_tools = engine.kind == blazar_core::engine_kind::EngineKind::Mlx
            && parsed
                .as_ref()
                .and_then(|v| v.get("tools"))
                .and_then(serde_json::Value::as_array)
                .is_some_and(|a| !a.is_empty());
        (recipe_pinned || mlx_tools)
            && parsed
                .as_ref()
                .is_some_and(|v| !crate::prompt_recipe::has_images(v))
    };
    // The unset default never arms the recipe-rendered completion lane:
    // demote what the request-spelling lookup at lane entry could not
    // see (a pinned alias, an mlx-tools body the spelling alone does
    // not reveal). An explicit ask keeps the honest 400s at the
    // execution gate below. `adaptive_headers` carries the caller's
    // original header spelling (malformed values already 400'd at lane
    // entry, so the fallback here never hides one).
    let adaptive_mode = if ollama_compat
        && adaptive_mode.is_some()
        && crate::adaptive::default_armed(
            crate::adaptive::mode_from_headers(&adaptive_headers)
                .ok()
                .flatten(),
            state.cfg().adaptive.mode,
        ) {
        None
    } else {
        adaptive_mode
    };
    // Tool names the recipe adapters may lift a marker-less JSON call
    // for - read from the PRE-render chat body: `to_completion_request`
    // bakes the descriptors into the prompt text, so the re-rendered
    // bytes no longer carry a machine-readable `tools` array.
    let recipe_tool_names = if ollama_compat {
        serde_json::from_slice::<serde_json::Value>(&openai_body)
            .ok()
            .and_then(|v| crate::prompt_recipe::extract_tool_names(&v))
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    // JSON demand fact, captured from the FINAL pre-render chat body:
    // recipe re-rendering bakes descriptors into prompt text and drops
    // `response_format`, and the ollama-dialect translator has already
    // normalized `format`/`structured_outputs` into the OpenAI field by
    // this point. Read BEFORE the re-render below, applied at the
    // response seam after `raw_json_to_chat`.
    let structured_json = serde_json::from_slice::<serde_json::Value>(&openai_body)
        .ok()
        .and_then(|v| {
            crate::proxy::structured_output_kind(Some(&v))
                .map(|k| k == "json_schema" || k == "json_object")
        })
        .unwrap_or(false);
    // v3 §3 (the ollama lane): a streaming request enters the buffered
    // controller only when its plan may leave the first attempt; the
    // finished answer is then re-rendered as the ollama NDJSON stream
    // (the early return below the adaptive dispatch). A Direct-only
    // plan keeps the legacy streaming path untouched - same lines,
    // same timing, no receipt, byte-identical. Drawn before the compat
    // re-render bakes tool descriptors into prompt text, so the router
    // still sees the chat-shaped request.
    let adaptive_stream_buffers = stream
        && adaptive_mode.is_some_and(|mode| {
            // Gateway-serialized JSON cannot fail to parse; if it ever
            // did, not entering only falls back to the legacy stream,
            // which fails loudly at the child on its own terms.
            let request =
                serde_json::from_slice::<serde_json::Value>(&openai_body).unwrap_or_default();
            // The opt-in optimistic lane keeps this lane's own stream
            // too: the answer is held from its first content token and
            // judged at the tail like the OpenAI lanes.
            !crate::adaptive::controller::optimistic_stream_applies(
                state,
                mode,
                &engine.name,
                &request,
                budget_ceilings,
            ) && crate::adaptive::controller::streaming_enters_controller(
                state,
                mode,
                &engine.name,
                &request,
                budget_ceilings,
            )
        });
    let openai_body: Vec<u8> = if ollama_compat {
        let parsed = serde_json::from_slice::<serde_json::Value>(&openai_body)
            .unwrap_or(serde_json::Value::Null);
        let strict = state.cfg().effective_decode_policy(model) == "strict";
        serde_json::to_vec(&crate::prompt_recipe::to_completion_request(
            &parsed,
            stream,
            state.cfg().effective_raw_lane_max_tokens(&engine.name),
            strict,
        ))
        .unwrap_or_default()
    } else {
        openai_body
    };
    let url = if ollama_compat {
        format!("{base}/v1/completions")
    } else {
        format!("{base}/v1/chat/completions")
    };
    let req = child_auth(
        crate::state::child_client(state, &engine.endpoint)
            .post(&url)
            .header("content-type", "application/json"),
        engine,
    );
    if !stream || adaptive_stream_buffers {
        // We translate the non-stream response into ollama shape. A
        // streaming adaptive request that entered here is answered
        // buffered by the controller and returned as the NDJSON render
        // before this translation ever runs.
        let t0 = std::time::Instant::now();
        // D5 class-routing anchor: the guard is held from here through
        // the note, so both live counts include this request.
        let entry_live = state.sup.model_live_streams(model);
        let ttft_secs;
        // Gateway-mediated MCP tools: the loop owns every child round,
        // so it takes precedence over the best-of fan on requests that
        // opt in. The recipe-rendered completion lane speaks a
        // different wire shape - teach instead of guessing.
        if adaptive_mode.is_some() && best_of.is_some() {
            return api_error(
                400,
                "X-Blazar-Adaptive and best_of cannot be combined; adaptive mode selects its own bounded strategy",
            );
        }
        if adaptive_mode.is_some() && ollama_compat {
            return api_error(
                400,
                "X-Blazar-Adaptive is unavailable on the recipe-rendered completion lane; use a native chat lane",
            );
        }
        let mcp_child = if let Some(mode) = adaptive_mode {
            let Ok(mut v) = serde_json::from_slice::<serde_json::Value>(&openai_body) else {
                return api_error(400, "adaptive loop could not parse the translated body");
            };
            // v3 §3: the controller mediates buffered rounds, so the
            // child never sees stream:true - a streaming caller gets
            // the finished answer re-rendered as NDJSON below instead.
            v["stream"] = serde_json::Value::Bool(false);
            match crate::adaptive::execute_chat(
                state,
                engine,
                &mut v,
                mode,
                crate::adaptive::ChatExecutionContext {
                    mcp_selector: mcp_sel.as_deref(),
                    key: mcp_key.as_ref(),
                    headers: &adaptive_headers,
                    acquire_slo_guard: false,
                    budget_ceilings,
                    sentinel_route: "ollama-chat",
                },
            )
            .await
            {
                Ok(child) => Some(child),
                Err(resp) => return resp,
            }
        } else if let Some(sel) = &mcp_sel {
            if ollama_compat {
                return api_error(
                    400,
                    "mcp is not available on the recipe-rendered completion lane \
                     (pinned recipe or mlx tool grammar) - clear the pin or use the chat lane",
                );
            }
            let Ok(mut v) = serde_json::from_slice::<serde_json::Value>(&openai_body) else {
                return api_error(400, "mcp loop could not parse the translated body");
            };
            match crate::mcp::chat_via_mcp(state, engine, &mut v, sel, mcp_key.as_ref(), None).await
            {
                Ok(child) => Some(child),
                Err(resp) => return resp,
            }
        } else {
            None
        };
        // v3 §3 (the ollama lane): a streaming request whose plan may
        // leave the first attempt was answered buffered above; hand
        // the finished answer back as the ollama NDJSON stream the
        // caller asked for. The receipts ride as real headers on the
        // child already, stamped before the first byte; a non-2xx
        // status or an unparseable body passes through unchanged (an
        // error is an error before any stream byte exists). TTFT is
        // the child-completion wall: the answer, and the first stream
        // byte, exist the moment the buffered round lands.
        if adaptive_stream_buffers {
            let Some(child) = mcp_child else {
                // Gate math: the flag requires an adaptive mode, and
                // the adaptive branch above either produced the
                // controller's child or failed the request. Reaching
                // here without one means a refactor broke that
                // invariant - fail loud instead of streaming garbage.
                return api_error(
                    500,
                    "streaming adaptive dispatch reached without a buffered answer",
                );
            };
            let s = t0.elapsed().as_secs_f64();
            state.ttft.observe_secs(s);
            return crate::adaptive::ndjson::as_ndjson(child, model, t0).await;
        }
        // Best-of-N: judge N candidates, return the winner as a normal
        // child response (usage summed across candidates). Degrades to
        // the single-send path below on saturation, oversize bodies, or
        // a first-copy transport failure (that path's respawn retry
        // then owns crash recovery); a guard degrade still stamps the
        // reason header so the client sees the ask was heard.
        let mut bestof_hdr: Option<String> = None;
        // MCP receipt survives the dialect rebuild via this capture (see
        // `mcp::stamp`).
        let mut mcp_hdr: Option<String> = None;
        let mut adaptive_hdr: Option<String> = None;
        // The search receipt rides the same capture: the translation
        // below rebuilds the response from the ollama-shaped JSON, so
        // the controller's headers must be re-stamped at each return.
        let mut adaptive_search_hdr: Option<String> = None;
        let fan = match best_of.filter(|n| *n >= 2) {
            Some(want) => crate::bestof::fan_out(state, engine, &url, &openai_body, want).await,
            None => crate::bestof::FanOut::Skip,
        };
        if let crate::bestof::FanOut::Degraded(h) = &fan {
            bestof_hdr = Some(h.clone());
        }
        let resp = match mcp_child {
            Some(child) => {
                let s = t0.elapsed().as_secs_f64();
                state.ttft.observe_secs(s);
                ttft_secs = Some(s);
                mcp_hdr = child
                    .headers()
                    .get("x-blazar-mcp")
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_string);
                adaptive_hdr = child
                    .headers()
                    .get("x-blazar-adaptive-result")
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_string);
                adaptive_search_hdr = child
                    .headers()
                    .get("x-blazar-adaptive-search")
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_string);
                child
            }
            None => match fan {
                crate::bestof::FanOut::Ran(outcome) => {
                    let s = outcome.elapsed.as_secs_f64();
                    state.ttft.observe_secs(s);
                    ttft_secs = Some(s);
                    bestof_hdr = Some(outcome.hdr);
                    outcome.resp
                }
                _ => {
                    match crate::proxy::child_send(
                        state,
                        engine,
                        req.body(openai_body.clone()).send(),
                    )
                    .await
                    {
                        Ok(r) => {
                            let s = t0.elapsed().as_secs_f64();
                            state.ttft.observe_secs(s);
                            ttft_secs = Some(s);
                            r
                        }
                        Err(e) => {
                            tracing::warn!(
                                model,
                                "nonstream upstream failed: {e} - respawning lane, retrying once in-band"
                            );
                            // Same crash-recovery contract as the proxy path:
                            // `child_send` already evicted a wedged child; the
                            // respawn reaps the dead ones. Exactly one in-band
                            // retry so single-shot clients don't eat the 502/504
                            // for a child they never got to talk to.
                            match crate::proxy::respawn_lane(state, &engine.key, &engine.endpoint)
                                .await
                            {
                                Ok(fresh) => {
                                    let fresh_url = if ollama_compat {
                                        format!("{}/v1/completions", child_base(&fresh.endpoint))
                                    } else {
                                        format!(
                                            "{}/v1/chat/completions",
                                            child_base(&fresh.endpoint)
                                        )
                                    };
                                    let fresh_req = child_auth(
                                        crate::state::child_client(state, &fresh.endpoint)
                                            .post(&fresh_url)
                                            .header("content-type", "application/json"),
                                        &fresh,
                                    );
                                    match crate::proxy::child_send(
                                        state,
                                        &fresh,
                                        fresh_req.body(openai_body.clone()).send(),
                                    )
                                    .await
                                    {
                                        Ok(r) => {
                                            let s = t0.elapsed().as_secs_f64();
                                            state.ttft.observe_secs(s);
                                            ttft_secs = Some(s);
                                            r
                                        }
                                        Err(e2) => {
                                            return api_error(
                                                e2.status_u16(),
                                                &format!(
                                                    "engine request failed: {e}; retry on respawned child: {e2}"
                                                ),
                                            );
                                        }
                                    }
                                }
                                Err(re) => {
                                    return crate::proxy::revive_failure(
                                        state,
                                        &engine.key,
                                        &e,
                                        &re,
                                    )
                                    .ollama_response();
                                }
                            }
                        }
                    }
                }
            },
        };
        if !resp.status().is_success() {
            let status = resp.status().as_u16();
            // A paced child (an open lane circuit, a throttling engine)
            // tells the caller how long to wait via the standard
            // `Retry-After` header. The dialect rebuild below must not
            // eat it: the OpenAI lane forwards child headers verbatim,
            // and the ollama caller deserves the same pacing hint.
            let retry_after = resp.headers().get(axum::http::header::RETRY_AFTER).cloned();
            let text = resp.text().await.unwrap_or_default();
            // Constraint-pinned chat failure: append the pin + workaround
            // teaching (signature-gated; see proxy::constraint_chat_failure_text).
            let text = crate::proxy::constraint_chat_failure_teaching(state, model, &text)
                .map(|teach| format!("{text} - {teach}"))
                .unwrap_or(text);
            let mut r = api_error(status, &format!("engine error: {text}"));
            if let Some(wait) = retry_after {
                r.headers_mut()
                    .insert(axum::http::header::RETRY_AFTER, wait);
            }
            crate::bestof::stamp(&mut r, bestof_hdr.as_deref());
            crate::mcp::stamp(&mut r, mcp_hdr.as_deref());
            crate::adaptive::stamp(&mut r, adaptive_hdr.as_deref());
            crate::adaptive::stamp_search(&mut r, adaptive_search_hdr.as_deref());
            return r;
        }
        let openai: Value = match resp.json().await {
            Ok(v) => v,
            Err(e) => {
                // The receipts still ride out: an adaptive child that
                // answered unparseable bytes was already judged by the
                // controller, and a receipt vanishing on the last hop
                // would hide the stop reason from the client.
                let mut r = api_error(502, &format!("bad engine response: {e}"));
                crate::bestof::stamp(&mut r, bestof_hdr.as_deref());
                crate::mcp::stamp(&mut r, mcp_hdr.as_deref());
                crate::adaptive::stamp(&mut r, adaptive_hdr.as_deref());
                crate::adaptive::stamp_search(&mut r, adaptive_search_hdr.as_deref());
                return r;
            }
        };
        // Raw-completion lane: adapt the text completion into the chat
        // shape before every downstream concern (cache observability,
        // enforce, translation) - they see a native chat response.
        let mut openai = if ollama_compat {
            crate::prompt_recipe::raw_json_to_chat(&openai, &recipe_tool_names)
        } else {
            openai
        };
        // JSON-fence normalization: lanes without decoder-level grammar
        // (recipe raw lane, mlx/mistralrs native) decorate JSON with a
        // markdown fence even under a strict `response_format` demand -
        // strip it so the content contract (parses as JSON) holds on
        // every lane. Only under the demand; plain chat fences stay.
        if structured_json {
            crate::proxy::normalize_json_fences(&mut openai);
        }
        // Cache observability (R6): classify this completed response
        // warm/cold from its usage object before translation.
        match openai.get("usage") {
            Some(u) => state.obs.record(
                model,
                u.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0),
                tr::cached_prompt_tokens(openai.get("usage")),
                ttft_secs,
            ),
            None => state.obs.miss(),
        }
        // A2: blend this completion's decode rate into the model's EWMA
        // (completion tokens over child-send wall time - t0 predates the
        // fan/single send, so queue wait upstream of it stays excluded).
        if let Some(n) = openai
            .pointer("/usage/completion_tokens")
            .and_then(Value::as_u64)
        {
            state.sup.note_model_throughput(
                model,
                n,
                t0.elapsed().as_secs_f64(),
                crate::proxy::others_peak(entry_live, state.sup.model_live_streams(model)),
            );
        }
        // Non-stream + enforce: judge before translation (streaming stays
        // warn-only - bytes are already on the wire).
        if enforce {
            let (ctx, _) =
                sentinel::request_ctx(state, shape.lane(), model, &openai_body, trace, false);
            let hard =
                state
                    .sentinel
                    .judge(&ctx, &serde_json::to_vec(&openai).unwrap_or_default(), 200);
            if !hard.is_empty() {
                let detail = hard
                    .iter()
                    .map(|d| format!("[{}] {}", d.code.as_str(), d.detail))
                    .collect::<Vec<_>>()
                    .join("; ");
                return api_error(422, &format!("sentinel enforce: {detail}"));
            }
        } else {
            let (feed, _) = sentinel::begin_chat_observation(
                state,
                shape.lane(),
                model,
                &openai_body,
                trace,
                200,
                false,
            );
            feed.value(openai.clone());
            // Drop fires End: the analyzer finalizes off the response path.
            drop(feed);
        }
        if let Some(msg) = child_error_body(&openai) {
            let mut r = api_error(502, &format!("engine error: {msg}"));
            crate::bestof::stamp(&mut r, bestof_hdr.as_deref());
            crate::mcp::stamp(&mut r, mcp_hdr.as_deref());
            crate::adaptive::stamp(&mut r, adaptive_hdr.as_deref());
            crate::adaptive::stamp_search(&mut r, adaptive_search_hdr.as_deref());
            return r;
        }
        let mut ollama = match shape {
            OutputShape::Chat => tr::openai_chat_to_ollama(model, &openai),
            OutputShape::Generate => tr::openai_chat_to_generate(model, &openai),
        };
        // Venv lanes (litert, sglang) emit no `timings`: fall back to the
        // gateway-measured wall so total_duration never lies with a 0.
        tr::apply_total_duration_fallback(
            &mut ollama,
            u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
        );
        // Templates that ignore the thinking-off kwargs still emit raw
        // <think> blocks; hide them when the request did not ask for
        // thinking (already-split content is unaffected - idempotent).
        if !tr::request_think_on(&openai_body) {
            tr::suppress_raw_think_response(&mut ollama);
        }
        // Cold-load wall (only when a spawn actually happened) for ollama
        // parity: clients read load_duration after first requests.
        if load_ms > 100 {
            ollama["load_duration"] = json!(u64::try_from(load_ms).unwrap_or(u64::MAX) * 1_000_000);
        }
        // Voice reply (blazar extension): with the full reply in hand,
        // synthesize it once - buffered requests carry one "audio" object
        // beside the text. TTS failure degrades to a visible note, never
        // a dropped request (the text reply is already complete).
        if let Some(voice) = &voice {
            let text = ollama
                .pointer("/message/content")
                .and_then(Value::as_str)
                .unwrap_or_default();
            if !text.trim().is_empty() {
                match crate::voice_tee::synthesize_wav(state, voice_key.as_ref(), voice, text).await
                {
                    Ok(wav) => ollama["audio"] = crate::voice_tee::audio_field(&wav),
                    Err(e) => ollama["blazar_audio_error"] = json!(e),
                }
            }
        }
        // R4: file the response for future semantic hits (miss path from
        // chat()). Decorates with cache_debug + miss header so clients can
        // distinguish "computed now" from "served from cache".
        if let Some(sem) = sem {
            let id = state.semcache.store(
                semcache::LANE_OLLAMA,
                model,
                sem.key.as_deref(),
                sem.emb,
                openai,
                sem.directive.ttl,
                state.cfg().semantic_cache.max_entries,
                sem.fingerprint,
            );
            state
                .sem
                .stores
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            ollama["cache_debug"] = serde_json::json!({"cache_hit": false, "cache_id": id});
            let mut resp = axum::Json(ollama).into_response();
            resp.headers_mut()
                .insert(semcache::HDR_CACHE, HeaderValue::from_static("miss"));
            crate::bestof::stamp(&mut resp, bestof_hdr.as_deref());
            crate::mcp::stamp(&mut resp, mcp_hdr.as_deref());
            crate::adaptive::stamp(&mut resp, adaptive_hdr.as_deref());
            crate::adaptive::stamp_search(&mut resp, adaptive_search_hdr.as_deref());
            stamp_so_receipt(&mut resp, &openai_body);
            return resp;
        }
        let mut resp = axum::Json(ollama).into_response();
        crate::bestof::stamp(&mut resp, bestof_hdr.as_deref());
        crate::mcp::stamp(&mut resp, mcp_hdr.as_deref());
        crate::adaptive::stamp(&mut resp, adaptive_hdr.as_deref());
        crate::adaptive::stamp_search(&mut resp, adaptive_search_hdr.as_deref());
        stamp_so_receipt(&mut resp, &openai_body);
        return resp;
    }
    // Stream: child SSE -> ollama NDJSON with final counts. Force the
    // usage chunk so the final ollama line carries eval counts.
    let mut body_with_usage: Value = serde_json::from_slice(&openai_body).unwrap_or_default();
    body_with_usage["stream"] = json!(true);
    body_with_usage["stream_options"] = json!({"include_usage": true});
    // v3 §3, this lane: a streaming Direct-only plan keeps the legacy
    // path above, and the same tail recovery as the OpenAI lane now
    // sits on the engine stream ahead of the translator below. The arm
    // is built before the body is serialized because an engine with
    // live reasoning control is armed in the request itself, and after
    // the usage chunk is forced so a repaired tail carries it too.
    // Recipe lanes are a pinned legacy dialect and stay out of scope.
    let mut stream_recover_arm = match adaptive_mode {
        Some(mode) if !ollama_compat && mcp_sel.is_none() && best_of.is_none() => {
            let (mut arm, _) = crate::adaptive::stream_recover::RecoverArm::local_stream(
                state,
                engine,
                &mut body_with_usage,
                mode,
                model,
                &adaptive_headers,
                // The caller's identity: the same one the buffered
                // adaptive path hands its rounds with.
                mcp_key.as_ref(),
                budget_ceilings,
            );
            // The repair round is buffered: it must not carry the
            // stream-only option this lane added for itself.
            if let Some(arm) = &mut arm
                && let Some(request) = arm.request.as_object_mut()
            {
                request.remove("stream_options");
            }
            // The optimistic tail-check lane, when its plan qualifies:
            // the checks arm from the request's own response_format and
            // the gateway's configured verifier and code checker.
            let optimistic = crate::adaptive::controller::optimistic_stream_applies(
                state,
                mode,
                model,
                &body_with_usage,
                budget_ceilings,
            );
            if optimistic && let Some(arm) = &mut arm {
                arm.optimistic = crate::adaptive::stream_recover::RecoverArm::optimistic_checks(
                    state,
                    &body_with_usage,
                );
            }
            arm
        }
        _ => None,
    };
    let openai_body = serde_json::to_vec(&body_with_usage).unwrap_or_default();
    let resp = match crate::proxy::child_send(
        state,
        engine,
        child_auth(
            crate::state::child_client(state, &engine.endpoint)
                .post(&url)
                .header("content-type", "application/json"),
            engine,
        )
        .body(openai_body.clone())
        .send(),
    )
    .await
    {
        Ok(r) => r,
        Err(e) => {
            tracing::warn!(
                model,
                "stream upstream failed: {e} - respawning lane, retrying once in-band"
            );
            match crate::proxy::respawn_lane(state, &engine.key, &engine.endpoint).await {
                Ok(fresh) => {
                    // A repair round must travel the lane that serves
                    // this stream: after a crash-window retry that is
                    // the respawned child.
                    if let Some(arm) = stream_recover_arm.as_mut() {
                        arm.lane = crate::adaptive::stream_recover::Lane::Local(fresh.clone());
                    }
                    let fresh_url = if ollama_compat {
                        format!("{}/v1/completions", child_base(&fresh.endpoint))
                    } else {
                        format!("{}/v1/chat/completions", child_base(&fresh.endpoint))
                    };
                    match crate::proxy::child_send(
                        state,
                        &fresh,
                        child_auth(
                            crate::state::child_client(state, &fresh.endpoint)
                                .post(&fresh_url)
                                .header("content-type", "application/json"),
                            &fresh,
                        )
                        .body(openai_body.clone())
                        .send(),
                    )
                    .await
                    {
                        Ok(r) => r,
                        Err(e2) => {
                            return api_error(
                                e2.status_u16(),
                                &format!(
                                    "engine request failed: {e}; retry on respawned child: {e2}"
                                ),
                            );
                        }
                    }
                }
                Err(re) => {
                    return crate::proxy::revive_failure(state, &engine.key, &e, &re)
                        .ollama_response();
                }
            }
        }
    };
    if !resp.status().is_success() {
        let status = resp.status().as_u16();
        // A raw child 500 on an armed Direct-only stream is a transient
        // engine fault, not a typed gateway error (those are the
        // 502/503/504 family) - relaying it verbatim would waste the
        // ladder the ask armed. Re-enter the buffered controller path
        // with the same translated body and hand the finished answer
        // back as the NDJSON stream the caller asked for; if the ladder
        // fails too, its own typed error and receipt return. Legacy
        // (unarmed) streams keep the verbatim relay below.
        if status == 500
            && stream_recover_arm.is_some()
            && let Some(mode) = adaptive_mode
        {
            tracing::warn!(
                model,
                "adaptive stream first attempt answered a child 500; re-entering the buffered ladder"
            );
            let mut buffered = body_with_usage.clone();
            buffered["stream"] = json!(false);
            // The stream-only option above was forced for the live
            // stream this lane was about to run, not for the caller; a
            // buffered round must not carry it (same rule as the arm's
            // repair copy).
            if let Some(request) = buffered.as_object_mut() {
                request.remove("stream_options");
            }
            let began = std::time::Instant::now();
            match crate::adaptive::execute_chat(
                state,
                engine,
                &mut buffered,
                mode,
                crate::adaptive::ChatExecutionContext {
                    // The arm only exists when no MCP selector and no
                    // best-of fan claimed this request.
                    mcp_selector: None,
                    key: mcp_key.as_ref(),
                    headers: &adaptive_headers,
                    acquire_slo_guard: false,
                    budget_ceilings,
                    sentinel_route: "ollama-chat",
                },
            )
            .await
            {
                Ok(child) => {
                    state.ttft.observe_secs(began.elapsed().as_secs_f64());
                    return crate::adaptive::ndjson::as_ndjson(child, model, began).await;
                }
                Err(resp) => return resp,
            }
        }
        let text = resp.text().await.unwrap_or_default();
        return api_error(status, &text);
    }
    // Tail recovery rides the engine's own SSE, ahead of the
    // translator, whenever the lane armed one and the child answers
    // SSE; any other framing is handed over as before.
    let child_is_sse = resp
        .headers()
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.starts_with("text/event-stream"));
    let upstream: std::pin::Pin<
        Box<dyn futures::Stream<Item = std::io::Result<axum::body::Bytes>> + Send>,
    > = if let (Some(arm), true) = (stream_recover_arm, child_is_sse) {
        Box::pin(crate::adaptive::stream_recover::recover(
            *arm,
            Box::pin(
                resp.bytes_stream()
                    .map(|chunk| chunk.map_err(|e| std::io::Error::other(e.to_string()))),
            ),
        ))
    } else if ollama_compat {
        Box::pin(crate::prompt_recipe::raw_sse_to_chat_sse(
            resp.bytes_stream()
                .map(|chunk| chunk.map_err(|e| std::io::Error::other(e.to_string()))),
            recipe_tool_names.clone(),
        ))
    } else {
        Box::pin(
            resp.bytes_stream()
                .map(|chunk| chunk.map_err(|e| std::io::Error::other(e.to_string()))),
        )
    };
    let model_c = model.to_string();
    let load_hdr = load_ms > 100;
    // Sentinel: same side-channel tap as the OpenAI path - bytes cloned
    // in the observation closure, analyzer parses off the hot path.
    let (sentinel_feed, _) = sentinel::begin_chat_observation(
        state,
        shape.lane(),
        model,
        &openai_body,
        trace,
        200,
        true,
    );
    // Evidence loop: TTFT on first upstream byte, inter-chunk cadence after.
    let t0 = std::time::Instant::now();
    let mut first = true;
    let mut last = t0;
    let hist_state = std::sync::Arc::clone(state);
    // Shared clock: the map closure stamps first/last-byte offsets, the
    // unfold closure reads them for the final NDJSON line (streaming
    // children report no timings - durations are gateway-measured).
    let clock = std::sync::Arc::new(std::sync::Mutex::new((None::<u64>, 0u64)));
    let clock_map = std::sync::Arc::clone(&clock);
    let stream = futures::StreamExt::map(upstream, move |chunk| {
        let now = std::time::Instant::now();
        if first {
            hist_state.ttft.observe_secs((now - t0).as_secs_f64());
            first = false;
        } else {
            hist_state.tpot.observe_secs((now - last).as_secs_f64());
        }
        last = now;
        {
            let mut c = clock_map.lock().unwrap();
            let elapsed = u64::try_from((now - t0).as_nanos()).unwrap_or(u64::MAX);
            if c.0.is_none() {
                c.0 = Some(elapsed);
            }
            c.1 = elapsed;
        }
        if let Ok(bytes) = chunk.as_ref() {
            sentinel_feed.bytes(bytes.clone());
        }
        chunk.map_err(|e| std::io::Error::other(e.to_string()))
    });
    // Translate SSE -> NDJSON incrementally. F70: bytes accumulate in a
    // boundary-safe LineBuffer - a multi-byte UTF-8 char split across
    // chunks never decodes to twin U+FFFD.
    let buf = String::new();
    let lines = tr::LineBuffer::new();
    let model_owned = model_c.clone();
    // Voice tee: captured Arc keeps synthesis on the same AppState
    // (admission, voices, accounting) as the text lane.
    let voice_state = std::sync::Arc::clone(state);
    let voice_stream_init = voice.as_ref().map(|v| VoiceStream {
        tee: crate::voice_tee::VoiceTee::new(),
        voice: v.clone(),
        key: voice_key.clone(),
        seq: 0,
        audio_error: None,
    });
    let ndjson = futures::stream::unfold(
        (
            stream,
            buf,
            lines,
            model_owned,
            false,
            None::<Value>,
            None::<String>,
            false,
            std::sync::Arc::clone(&clock),
            std::sync::Arc::clone(&state.obs),
            shape,
            tr::ToolCallAccum::default(),
            (!tr::request_think_on(&openai_body)).then(tr::ThinkSplitter::new),
            voice_state,
            voice_stream_init,
        ),
        |(
            mut stream,
            mut buf,
            mut lines,
            model,
            mut done,
            mut usage,
            mut finish,
            mut usage_sent,
            clock,
            obs,
            shape,
            mut tool_accum,
            mut think_split,
            voice_state,
            mut voice_stream,
        )| async move {
            loop {
                if done && !usage_sent {
                    // Decode window = last - first byte; total = full wall.
                    let (eval_ns, total_ns) = {
                        let c = clock.lock().unwrap();
                        match c.0 {
                            Some(f) => (Some(c.1.saturating_sub(f)), Some(c.1)),
                            None => (None, (c.1 > 0).then_some(c.1)),
                        }
                    };
                    // Cache observability (R6): classify exactly once at
                    // completion - first-byte time is the TTFT evidence.
                    let ttft_secs = {
                        let c = clock.lock().unwrap();
                        c.0.map(|ns| std::time::Duration::from_nanos(ns).as_secs_f64())
                    };
                    match usage.as_ref() {
                        Some(u) => obs.record(
                            &model,
                            u.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0),
                            tr::cached_prompt_tokens(usage.as_ref()),
                            ttft_secs,
                        ),
                        None => obs.miss(),
                    }
                    let final_chunk = match shape {
                        OutputShape::Chat => tr::ollama_final_chunk(
                            &model,
                            usage.as_ref(),
                            finish.as_deref(),
                            eval_ns,
                            total_ns,
                        ),
                        OutputShape::Generate => tr::ollama_generate_final_chunk(
                            &model,
                            usage.as_ref(),
                            finish.as_deref(),
                            eval_ns,
                            total_ns,
                        ),
                    };
                    usage_sent = true;
                    // A stream that ended mid-call (no post-fragment chunk)
                    // still owes the client its merged tool_calls line.
                    let flush_prefix = tool_accum.flush_line(&model).unwrap_or_default();
                    // The think suppressor may still hold a literal tail
                    // (an unterminated marker prefix is plain text); ship
                    // it as one last content line before the final chunk.
                    let think_tail = match think_split.as_mut() {
                        Some(splitter) => {
                            let tail = splitter.finish();
                            if tail.is_empty() {
                                String::new()
                            } else {
                                let ev = json!({"choices": [{"delta": {"content": tail}}]});
                                let lines = match shape {
                                    OutputShape::Chat => {
                                        tr::openai_chunk_to_ollama(&mut tool_accum, &model, &ev)
                                    }
                                    OutputShape::Generate => {
                                        tr::openai_chunk_to_generate(&model, &ev)
                                    }
                                };
                                let mut rendered = String::new();
                                for line in lines {
                                    rendered.push_str(&line.to_string());
                                    rendered.push('\n');
                                }
                                rendered
                            }
                        }
                        None => String::new(),
                    };
                    // Voice tee: speak the trailing sentence (if any)
                    // after the last text line, before the final chunk.
                    // The suppressed-think tail fragment is not spoken -
                    // it is a degenerate marker remainder, usually empty.
                    let mut audio_tail = String::new();
                    if let Some(vs) = voice_stream.as_mut()
                        && let Some(sentence) = vs.tee.finish()
                    {
                        match crate::voice_tee::synthesize_wav(
                            &voice_state,
                            vs.key.as_ref(),
                            &vs.voice,
                            &sentence,
                        )
                        .await
                        {
                            Ok(wav) => {
                                vs.seq += 1;
                                audio_tail =
                                    crate::voice_tee::ollama_audio_line(&model, vs.seq, &wav);
                            }
                            Err(e) => vs.audio_error = Some(e),
                        }
                    }
                    // Mid-stream TTS failure: one visible note line so
                    // clients can tell "audio ended" from "audio broke".
                    let audio_note = voice_stream
                        .as_ref()
                        .and_then(|vs| vs.audio_error.as_ref())
                        .map(|e| format!("{{\"model\":{model:?},\"blazar_audio_error\":{e:?}}}\n"))
                        .unwrap_or_default();
                    return Some((
                        Ok(Bytes::from(format!(
                            "{flush_prefix}{think_tail}{audio_tail}{audio_note}{final_chunk}\n"
                        ))),
                        (
                            stream,
                            buf,
                            lines,
                            model,
                            done,
                            usage,
                            finish,
                            usage_sent,
                            clock,
                            obs,
                            shape,
                            tool_accum,
                            think_split,
                            voice_state,
                            voice_stream,
                        ),
                    ));
                }
                match futures::StreamExt::next(&mut stream).await {
                    Some(Ok(bytes)) => {
                        buf.push_str(&lines.feed(&bytes));
                        let (events, saw_done, consumed) = tr::parse_sse(&buf);
                        buf.drain(..consumed);
                        for ev in &events {
                            if let Some(u) = ev.get("usage").filter(|u| !u.is_null()) {
                                // Usage chunk: store the NESTED usage object
                                // (the event itself also carries choices:[]).
                                usage = Some(u.clone());
                            }
                            if let Some(fr) = ev["choices"][0]["finish_reason"].as_str() {
                                finish = Some(fr.to_string());
                            }
                        }
                        if saw_done {
                            done = true;
                        }
                        // Raw <think> suppression: rewrite the content
                        // delta in place; an emptied delta renders no
                        // ollama line (both translators skip empty
                        // content).
                        let mut events = events;
                        if let Some(splitter) = think_split.as_mut() {
                            for ev in &mut events {
                                let Some(delta) = ev
                                    .get_mut("choices")
                                    .and_then(Value::as_array_mut)
                                    .and_then(|c| c.first_mut())
                                    .and_then(|c| c.get_mut("delta"))
                                    .and_then(|d| d.get_mut("content"))
                                else {
                                    continue;
                                };
                                if let Value::String(content) = delta {
                                    *content = splitter.feed(content.as_str());
                                }
                            }
                        }
                        // Voice tee: feed the post-think-rewrite deltas
                        // (exactly what the client reads) to the sentence
                        // extractor; synthesize whatever completed and
                        // append the audio lines after the text deltas
                        // that formed them. TTS failure stands the tee
                        // down - the text stream is the primary product.
                        let mut audio_body = String::new();
                        if let Some(vs) = voice_stream.as_mut() {
                            for ev in &events {
                                let Some(delta) = ev["choices"][0]["delta"]["content"].as_str()
                                else {
                                    continue;
                                };
                                if delta.is_empty() {
                                    continue;
                                }
                                for sentence in vs.tee.feed(delta) {
                                    match crate::voice_tee::synthesize_wav(
                                        &voice_state,
                                        vs.key.as_ref(),
                                        &vs.voice,
                                        &sentence,
                                    )
                                    .await
                                    {
                                        Ok(wav) => {
                                            vs.seq += 1;
                                            audio_body.push_str(
                                                &crate::voice_tee::ollama_audio_line(
                                                    &model, vs.seq, &wav,
                                                ),
                                            );
                                            vs.tee.note_spoken();
                                        }
                                        Err(e) => {
                                            vs.audio_error = Some(e);
                                            vs.tee.degrade();
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                        let ndjson_lines: Vec<String> = events
                            .iter()
                            .flat_map(|ev| match shape {
                                OutputShape::Chat => {
                                    tr::openai_chunk_to_ollama(&mut tool_accum, &model, ev)
                                }
                                OutputShape::Generate => tr::openai_chunk_to_generate(&model, ev),
                            })
                            .map(|v| format!("{v}\n"))
                            .collect();
                        if ndjson_lines.is_empty() && audio_body.is_empty() {
                            continue; // need more data
                        }
                        let body = format!("{}{}", ndjson_lines.join(""), audio_body);
                        return Some((
                            Ok(Bytes::from(body)),
                            (
                                stream,
                                buf,
                                lines,
                                model,
                                done,
                                usage,
                                finish,
                                usage_sent,
                                clock,
                                obs,
                                shape,
                                tool_accum,
                                think_split,
                                voice_state,
                                voice_stream,
                            ),
                        ));
                    }
                    Some(Err(e)) => {
                        // Mid-body upstream failure (wedged child evicted
                        // by the sentinel stall, conn churn, respawn
                        // race): once headers are committed the only
                        // legal close is a clean one. Surface the
                        // truncation as a semantic terminal error line,
                        // then let the done lane finish the stream -
                        // an Err item here aborts the HTTP body and the
                        // client eats a RemoteProtocolError instead.
                        let line = serde_json::json!({
                            "model": model,
                            "error": {
                                "code": "stream_truncated",
                                "message": e.to_string(),
                            },
                        });
                        return Some((
                            // Newline-terminated like every other NDJSON
                            // line: a frame glued to the next would make
                            // the body unparseable for line readers.
                            Ok::<axum::body::Bytes, std::io::Error>(axum::body::Bytes::from(
                                format!("{line}\n"),
                            )),
                            (
                                stream,
                                buf,
                                lines,
                                model,
                                true, // done: next poll emits the final chunk
                                usage,
                                // Honest terminal reason: the child died
                                // mid-body, so the closing frame must not
                                // claim a clean "stop" it never saw.
                                Some("error".to_string()),
                                usage_sent,
                                clock,
                                obs,
                                shape,
                                tool_accum,
                                think_split,
                                voice_state,
                                voice_stream,
                            ),
                        ));
                    }
                    None => {
                        if !done {
                            done = true; // upstream closed without [DONE]
                            continue;
                        }
                        return None;
                    }
                }
            }
        },
    );
    let mut builder = Response::builder()
        .status(200)
        .header("content-type", "application/x-ndjson");
    if load_hdr {
        builder = builder.header("x-blazar-status", "loading");
    }
    let mut resp = builder
        .body(Body::from_stream(ndjson))
        .unwrap_or_else(|e| api_error(500, &e.to_string()));
    stamp_so_receipt(&mut resp, &openai_body);
    resp
}

/// Structured-output receipt (E2-δ), ollama lane: the translated
/// request's constraint stamped on completed responses (success paths
/// only - this helper runs at response assembly, after the child
/// answered). Same header/kind vocabulary as the `OpenAI` lane.
fn stamp_so_receipt(resp: &mut Response, openai_body: &[u8]) {
    let parsed = serde_json::from_slice::<Value>(openai_body).ok();
    if let Some(kind) = crate::proxy::structured_output_kind(parsed.as_ref())
        && let Ok(v) = kind.parse()
    {
        resp.headers_mut().insert("x-blazar-structured-output", v);
    }
}

/// POST /api/embeddings (legacy ollama shape).
#[allow(clippy::too_many_lines)] // one cohesive translation path (gate + ensure + late-chunk fork)
pub async fn embeddings(
    State(state): State<Arc<AppState>>,
    key_ext: Option<Extension<crate::keys::KeyCtx>>,
    body: Bytes,
) -> Response {
    let req: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return api_error(400, &format!("invalid JSON: {e}")),
    };
    let mut openai_req = match tr::embeddings_to_openai(&req) {
        Ok(v) => v,
        Err(e) => return api_error(400, &e),
    };
    let model = openai_req["model"].as_str().unwrap_or_default().to_string();
    // F14: resolve first, scope-check the RESOLVED name - alias/quant-tag
    // parity with /api/chat.
    if let Some(resp) = refuse_remote_prefix(&state, &model) {
        return resp;
    }
    let row = match resolve_model_ollama(&state, &model) {
        Ok(row) => row,
        Err(response) => return response,
    };
    // Scope + request count (plain embeds carry no token usage, so budgets
    // apply on request counts; late-chunking embeds additionally charge
    // their exact token count below).
    if let Some(Extension(k)) = &key_ext
        && let Some(entry) = state.keys.entry(&k.name)
        && let Err(rej) = state.keys.admit(&entry, &row.name)
    {
        return rej.to_response();
    }
    let class = crate::workload::classify_for(
        &state,
        &model,
        crate::workload::WorkloadSurface::Embeddings,
        false,
        false,
    );
    // Request-level admission (chat parity): embeddings are cheap but
    // still occupy child slots - park at the ceiling instead of piling
    // onto the engine's internal queue.
    let guard = match crate::proxy::admission_gate_ollama(
        &state,
        &row.name,
        Priority::Normal,
        class,
        body.len(),
        false, // no sampling on this surface: exclusivity never applies
    )
    .await
    {
        Ok(g) => g,
        Err(boxed) => return *boxed,
    };
    let (engine, _) = match ensure_with_admission(
        &state,
        &model,
        Priority::Normal,
        class,
        None,
        false,
        false, // text surface: diffusion rows teach the images lane
        false,
        false, // embeddings: dedicated child
    )
    .await
    {
        Ok(ok) => ok,
        Err(resp) => return *resp,
    };
    crate::proxy::hold_body(
        guard,
        (async {
            // R1 late chunking: gateway-terminated embed for opted-in models.
            if state.cfg().effective_late_chunking(&engine.name) {
                let prompt = req["prompt"].as_str().unwrap_or_default().to_string();
                return match crate::latechunk::late_embed(&state, &engine, &model, &[prompt]).await
                {
                    Ok(out) => {
                        if let Some(Extension(k)) = &key_ext {
                            state.keys.charge_tokens(&k.name, out.total_tokens);
                        }
                        axum::Json(json!({
                            "model": model,
                            "embedding": out.embeddings.into_iter().next().unwrap_or_default(),
                            "prompt_eval_count": out.total_tokens,
                            "late_chunking": true,
                        }))
                        .into_response()
                    }
                    Err((code, msg)) => api_error(code, &msg),
                };
            }
            let url = format!("{}/v1/embeddings", child_base(&engine.endpoint));
            // Per-engine child stamp with the sglang `base:adapter`
            // variant override (see proxy.rs::child_model_stamp_for).
            if let Some(stamp) = crate::proxy::child_model_stamp_for(
                &state,
                &engine,
                openai_req.get("model").and_then(Value::as_str),
            ) {
                crate::proxy::set_child_model(&mut openai_req, &stamp);
            }
            let resp = match crate::proxy::child_send(
                &state,
                &engine,
                child_auth(
                    crate::state::child_client(&state, &engine.endpoint).post(&url),
                    &engine,
                )
                .json(&openai_req)
                .send(),
            )
            .await
            {
                Ok(r) => r,
                Err(e) => return api_error(e.status_u16(), &format!("engine request failed: {e}")),
            };
            if !resp.status().is_success() {
                let status = resp.status().as_u16();
                let text = resp.text().await.unwrap_or_default();
                // sglang refuses embeddings on generative spawns with a
                // server-side hint; the client also needs the blazar
                // knob that produces a dedicated embedding spawn.
                let text = if text.contains("is-embedding") {
                    format!(
                        "{text} - blazar: the sglang lane serves embeddings via a \
                         dedicated spawn; set model_overrides.<model>.sglang.is_embedding \
                         = true on an embedding-specific entry (that child no longer \
                         generates). The llamacpp lane co-serves chat and embeddings \
                         on one child."
                    )
                } else {
                    text
                };
                return api_error(status, &text);
            }
            let openai: Value = match resp.json().await {
                Ok(v) => v,
                Err(e) => return api_error(502, &format!("bad engine response: {e}")),
            };
            axum::Json(tr::openai_embeddings_to_ollama(&model, &openai)).into_response()
        })
        .await,
    )
}

/// POST /api/embed - ollama new-style embeddings (input: str | [str]);
/// same engine lane as /api/embeddings, array-friendly shape.
// ollama-embed batch fan-out: one request shape, one handler. Splitting the
// batch loop out is queued with the parallel gateway wave.
#[allow(clippy::too_many_lines)]
pub async fn embed(
    State(state): State<Arc<AppState>>,
    key_ext: Option<Extension<crate::keys::KeyCtx>>,
    body: Bytes,
) -> Response {
    let req: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return api_error(400, &format!("invalid JSON: {e}")),
    };
    let model = req["model"].as_str().unwrap_or_default().to_string();
    if model.is_empty() {
        return api_error(400, "missing \"model\"");
    }
    // Normalize input to the OpenAI array shape (str -> [str]).
    let inputs: Vec<Value> = match &req["input"] {
        Value::String(s) => vec![Value::String(s.clone())],
        Value::Array(a) if !a.is_empty() => a.clone(),
        _ => {
            return api_error(
                400,
                "\"input\" must be a string or a non-empty array of strings",
            );
        }
    };
    // F14: resolve first, scope-check the RESOLVED name (chat parity).
    if let Some(resp) = refuse_remote_prefix(&state, &model) {
        return resp;
    }
    let row = match resolve_model_ollama(&state, &model) {
        Ok(row) => row,
        Err(response) => return response,
    };
    if let Some(Extension(k)) = &key_ext
        && let Some(entry) = state.keys.entry(&k.name)
        && let Err(rej) = state.keys.admit(&entry, &row.name)
    {
        return rej.to_response();
    }
    let class = crate::workload::classify_for(
        &state,
        &model,
        crate::workload::WorkloadSurface::Embeddings,
        false,
        false,
    );
    // Request-level admission (chat parity): embeddings are cheap but
    // still occupy child slots - park at the ceiling instead of piling
    // onto the engine's internal queue.
    let guard = match crate::proxy::admission_gate_ollama(
        &state,
        &row.name,
        Priority::Normal,
        class,
        body.len(),
        false, // no sampling on this surface: exclusivity never applies
    )
    .await
    {
        Ok(g) => g,
        Err(boxed) => return *boxed,
    };
    let (engine, _) = match ensure_with_admission(
        &state,
        &model,
        Priority::Normal,
        class,
        None,
        false,
        false, // text surface: diffusion rows teach the images lane
        false,
        false, // embed: dedicated child
    )
    .await
    {
        Ok(ok) => ok,
        Err(resp) => return *resp,
    };
    crate::proxy::hold_body(
        guard,
        (async {
            // R1 late chunking: embed the joined document once (per-token
            // matrix from the pooling=none child), mean-pool per chunk span.
            if state.cfg().effective_late_chunking(&engine.name) {
                let strings: Option<Vec<String>> = inputs
                    .iter()
                    .map(|v| v.as_str().map(str::to_string))
                    .collect();
                let Some(strings) = strings else {
                    return api_error(
                        400,
                        "late chunking: \"input\" array must contain only strings",
                    );
                };
                return match crate::latechunk::late_embed(&state, &engine, &model, &strings).await {
                    Ok(out) => {
                        if let Some(Extension(k)) = &key_ext {
                            state.keys.charge_tokens(&k.name, out.total_tokens);
                        }
                        axum::Json(json!({
                            "model": model,
                            "embeddings": out.embeddings,
                            "prompt_eval_count": out.total_tokens,
                            "total_tokens": out.total_tokens,
                            "late_chunking": true,
                        }))
                        .into_response()
                    }
                    Err((code, msg)) => api_error(code, &msg),
                };
            }
            let url = format!("{}/v1/embeddings", child_base(&engine.endpoint));
            let mut openai_req = json!({"model": model, "input": inputs});
            // Per-engine child stamp with the sglang `base:adapter`
            // variant override (see proxy.rs::child_model_stamp_for).
            if let Some(stamp) = crate::proxy::child_model_stamp_for(
                &state,
                &engine,
                openai_req.get("model").and_then(Value::as_str),
            ) {
                crate::proxy::set_child_model(&mut openai_req, &stamp);
            }
            let resp = match crate::proxy::child_send(
                &state,
                &engine,
                child_auth(
                    crate::state::child_client(&state, &engine.endpoint).post(&url),
                    &engine,
                )
                .json(&openai_req)
                .send(),
            )
            .await
            {
                Ok(r) => r,
                Err(e) => return api_error(e.status_u16(), &format!("engine request failed: {e}")),
            };
            if !resp.status().is_success() {
                let status = resp.status().as_u16();
                let text = resp.text().await.unwrap_or_default();
                // Same sglang embedding-posture teaching as /api/embeddings.
                let text = if text.contains("is-embedding") {
                    format!(
                        "{text} - blazar: the sglang lane serves embeddings via a \
                         dedicated spawn; set model_overrides.<model>.sglang.is_embedding \
                         = true on an embedding-specific entry (that child no longer \
                         generates). The llamacpp lane co-serves chat and embeddings \
                         on one child."
                    )
                } else {
                    text
                };
                return api_error(status, &text);
            }
            let openai: Value = match resp.json().await {
                Ok(v) => v,
                Err(e) => return api_error(502, &format!("bad engine response: {e}")),
            };
            // ollama /api/embed shape: {model, embeddings: [[f32]]}
            let embeddings: Vec<Value> = openai["data"]
                .as_array()
                .map(|d| d.iter().map(|e| e["embedding"].clone()).collect())
                .unwrap_or_default();
            axum::Json(json!({"model": model, "embeddings": embeddings})).into_response()
        })
        .await,
    )
}

/// POST /api/rerank - ollama-lane rerank: forwards to the child's
/// /v1/rerank. Accepts `documents` as strings or {text} objects
/// (normalizes to the `OpenAI` string shape); response passes through
/// verbatim (results + usage).
/// `{text: "..."}` documents normalize to plain strings (the `OpenAI`
/// rerank shape); strings and other values pass through untouched.
fn rerank_doc_text(doc: &Value) -> Value {
    match doc {
        Value::String(s) => Value::String(s.clone()),
        Value::Object(_) => Value::String(doc["text"].as_str().unwrap_or_default().to_string()),
        other => other.clone(),
    }
}

#[allow(clippy::too_many_lines)] // one cohesive translation path (gate + ensure + forward fork)
pub async fn rerank(
    State(state): State<Arc<AppState>>,
    key_ext: Option<Extension<crate::keys::KeyCtx>>,
    body: Bytes,
) -> Response {
    let req: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return api_error(400, &format!("invalid JSON: {e}")),
    };
    let model = req["model"].as_str().unwrap_or_default().to_string();
    if model.is_empty() {
        return api_error(400, "missing \"model\"");
    }
    if req
        .get("query")
        .and_then(Value::as_str)
        .unwrap_or("")
        .is_empty()
    {
        return api_error(400, "missing \"query\"");
    }
    let Some(docs) = req.get("documents").and_then(Value::as_array) else {
        return api_error(400, "\"documents\" must be an array");
    };
    // {text: "..."} objects -> plain strings.
    let normalized: Vec<Value> = docs.iter().map(rerank_doc_text).collect();
    let forward = json!({
        "model": model,
        "query": req["query"],
        "documents": normalized,
        "top_n": req.get("top_n").cloned().unwrap_or(json!(docs.len())),
    });
    // F14: resolve first, scope-check the RESOLVED name (chat parity).
    if let Some(resp) = refuse_remote_prefix(&state, &model) {
        return resp;
    }
    let row = match resolve_model_ollama(&state, &model) {
        Ok(row) => row,
        Err(response) => return response,
    };
    if let Some(Extension(k)) = &key_ext
        && let Some(entry) = state.keys.entry(&k.name)
        && let Err(rej) = state.keys.admit(&entry, &row.name)
    {
        return rej.to_response();
    }
    let class = crate::workload::classify_for(
        &state,
        &model,
        crate::workload::WorkloadSurface::Rerank,
        false,
        false,
    );
    // Request-level admission (chat parity): embeddings are cheap but
    // still occupy child slots - park at the ceiling instead of piling
    // onto the engine's internal queue.
    let guard = match crate::proxy::admission_gate_ollama(
        &state,
        &row.name,
        Priority::Normal,
        class,
        body.len(),
        false, // no sampling on this surface: exclusivity never applies
    )
    .await
    {
        Ok(g) => g,
        Err(boxed) => return *boxed,
    };
    let (engine, _) = match ensure_with_admission(
        &state,
        &model,
        Priority::Normal,
        class,
        None,
        false,
        false, // text surface: diffusion rows teach the images lane
        false,
        false, // rerank: dedicated child (per-request lora skips rerank)
    )
    .await
    {
        Ok(ok) => ok,
        Err(resp) => return *resp,
    };
    let mut forward = forward;
    crate::proxy::hold_body(
        guard,
        (async {
            let url = format!("{}/v1/rerank", child_base(&engine.endpoint));
            // Per-engine child stamp with the sglang `base:adapter`
            // variant override (see proxy.rs::child_model_stamp_for)
            // - F28: rerank lane rewrites like every other.
            if let Some(stamp) = crate::proxy::child_model_stamp_for(
                &state,
                &engine,
                forward.get("model").and_then(Value::as_str),
            ) {
                crate::proxy::set_child_model(&mut forward, &stamp);
            }
            let resp = match crate::proxy::child_send(
                &state,
                &engine,
                child_auth(
                    crate::state::child_client(&state, &engine.endpoint).post(&url),
                    &engine,
                )
                .json(&forward)
                .send(),
            )
            .await
            {
                Ok(r) => r,
                Err(e) => return api_error(e.status_u16(), &format!("engine request failed: {e}")),
            };
            let status = resp.status().as_u16();
            let text = resp.text().await.unwrap_or_default();
            // Engine error text (e.g. non-rerank model) passes through with
            // its status - teaching, not masking.
            if status == 200 {
                match serde_json::from_str::<Value>(&text) {
                    Ok(v) => return axum::Json(v).into_response(),
                    Err(e) => return api_error(502, &format!("bad engine response: {e}")),
                }
            }
            api_error(status, &text)
        })
        .await,
    )
}

/// POST /api/generate - chat-bus translation (system/prompt/images/think
/// map onto /v1/chat/completions exactly like ollama's templated
/// generate); template/suffix stay rejected (400 + pointer).
#[allow(clippy::too_many_lines)] // one cohesive translation path
pub async fn generate(
    State(state): State<Arc<AppState>>,
    trace_ext: Option<Extension<TraceId>>,
    key_ext: Option<Extension<crate::keys::KeyCtx>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let mut req: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return api_error(400, &format!("invalid JSON: {e}")),
    };
    // ollama unload idiom: no/empty prompt + keep_alive 0 = release
    // ping - must short-circuit before the translator's required-field
    // 400 (real ollama is an idempotent 200).
    if parse_keep_alive(req.get("keep_alive")) == Some(0)
        && req
            .get("prompt")
            .and_then(Value::as_str)
            .is_none_or(str::is_empty)
    {
        let ping_model = req["model"].as_str().unwrap_or_default().to_string();
        return unload_ping(&state, &ping_model, false).await;
    }
    let model = req["model"].as_str().unwrap_or_default().to_string();
    // Model pools before any lane decision (same seam as /api/chat).
    // This lane is local-only (refuse_remote_prefix below), so a pool
    // whose picked member is remote refuses exactly like a directly
    // remote-prefixed ask - the generate translator never forwards.
    let (model, body, pool_member) = {
        let wf = crate::pools::workflow_hint(&headers).map(|h| h.id);
        match crate::pools::expand_request(&state, &model, &body, wf.as_deref()) {
            Some((effective, rewritten)) if effective != model => {
                tracing::info!(target: "blazar::pools", pool = %model, member = %effective, "ollama generate: pool routed to member");
                req["model"] = serde_json::Value::String(effective.clone());
                let member = effective.clone();
                (effective, rewritten, Some(member))
            }
            _ => (model, body, None),
        }
    };
    let key_entry = key_ext
        .as_ref()
        .map(|Extension(k)| k.name.clone())
        .and_then(|name| state.keys.entry(&name).map(|e| (name, e)));
    // F14: resolve FIRST, scope-check the RESOLVED name - alias and
    // quant-tag requests behave identically to /api/chat.
    if let Some(resp) = refuse_remote_prefix(&state, &model) {
        return resp;
    }
    let row = match resolve_model_ollama(&state, &model) {
        Ok(row) => row,
        Err(response) => return response,
    };
    if let Some((_name, entry)) = &key_entry
        && let Err(rej) = state.keys.admit(entry, &row.name)
    {
        return rej.to_response();
    }
    // Strict token-budget lane (`reserve_budgets`): same contract as
    // /api/chat - the completion ceiling (options.num_predict, else the
    // configured default) is held before generation and settles through
    // the charge wrap at the handler tail. The unload ping already
    // returned above, so every path past here generates.
    let mut budget_lease = None;
    if state.cfg().reserve_budgets
        && let Some((_name, entry)) = &key_entry
    {
        let estimate = crate::keys::completion_ceiling(&req, state.cfg().reserve_default_tokens);
        match state.keys.reserve(entry, estimate) {
            Ok(l) => budget_lease = l,
            Err(rej) => return rej.to_response(),
        }
    }
    // Think-capability gate (ollama parity), same as /api/chat. Both
    // think gates run BEFORE translation - the translator maps `think`
    // to engine kwargs, so a post-translate mutation would never reach
    // the child (live-caught on /api/chat; same ordering here).
    if let Some(resp) = refuse_unsupported_think(&row, &req) {
        return resp;
    }
    // Ollama parity for the absent toggle (local lane), same gate as
    // /api/chat: the lane-aware `reasoning` knob decides.
    if think_default_off_for_lane(&state, &row.name) {
        default_think_off(&row, &mut req);
    }
    let mut openai_req = match tr::generate_to_openai(&req) {
        Ok(Some(v)) => v,
        Ok(None) => {
            return api_error(
                400,
                "template/suffix in /api/generate are not supported; the engine applies the model's own template (use /api/chat for full message control)",
            );
        }
        Err(msg) => return api_error(400, &msg),
    };
    let priority = Priority::from_header(
        headers
            .get("x-blazar-priority")
            .and_then(|v| v.to_str().ok()),
    );
    let keep_alive = parse_keep_alive(req.get("keep_alive"));
    // F13: prompt-fit preflight (num_ctx request override counts) - the
    // same pre-hoc contract /api/chat enforces.
    let mut recheck_prompt = {
        let request_pin = req
            .pointer("/options/num_ctx")
            .and_then(serde_json::Value::as_u64)
            .map(|v| (v, "options.num_ctx"));
        let eff = request_pin.map_or(
            u64::from(crate::preflight::admission_ctx(&state, &row.name)),
            |(v, _)| v,
        );
        match crate::preflight::enforce_prompt_fits(
            &state,
            &row.name,
            &req,
            u32::try_from(eff).unwrap_or(u32::MAX),
            request_pin,
        )
        .await
        {
            Ok(needed) => needed,
            Err(resp) => return *resp,
        }
    };
    // F13: honor options.num_ctx - restart once at the requested size;
    // router mode cannot (one shared child), fail fast with the overlay
    // fix instead of silently ignoring (complaint #13, chat parity).
    if let Some(want) = req
        .pointer("/options/num_ctx")
        .and_then(serde_json::Value::as_u64)
        .map(|v| u32::try_from(v.min(u64::from(u32::MAX))).unwrap_or(u32::MAX))
    {
        if state.cfg().router {
            return api_error(
                400,
                &format!(
                    "router mode serves all models from one child; per-request num_ctx is not available - set [model_overrides.{}] ctx = {} in config.toml and restart the daemon",
                    row.name, want
                ),
            );
        }
        let below_pin = match apply_num_ctx(&state, &row.name, i64::from(want)).await {
            Ok(below_pin) => below_pin,
            Err(resp) => return *resp,
        };
        // A pin the resident could not take now leaves this request on its
        // narrower window: the exact fit recheck below is the only thing
        // standing between it and the engine's bare context refusal.
        recheck_prompt |= below_pin;
    }
    // options.spec parity on /api/generate (chat above explains the
    // router refusal).
    if let Some(mode) = req
        .pointer("/options/spec")
        .and_then(serde_json::Value::as_str)
    {
        if state.cfg().router {
            return api_error(
                400,
                &format!(
                    "router mode serves all models from one child; per-request spec is not available - set [model_overrides.{}] spec = \"{mode}\" in config.toml and restart the daemon",
                    row.name
                ),
            );
        }
        if let Err(resp) = apply_spec(&state, &row.name, mode).await {
            return *resp;
        }
    }
    // Best-of-N fan-out knob (blazar extension): validate before
    // admission - garbage must never occupy queue slots. Non-streaming
    // only: a winner cannot be judged before completion.
    let best_of = match crate::bestof::resolve_best_of(&headers, req.get("best_of")) {
        Ok(n) => n,
        Err(msg) => return api_error(400, &msg),
    };
    if best_of.is_some() && req["stream"].as_bool().unwrap_or(true) {
        return api_error(
            400,
            "best_of requires stream=false - a winner cannot be judged before completion",
        );
    }
    let class = crate::workload::classify_for(
        &state,
        &model,
        crate::workload::WorkloadSurface::Chat,
        req.get("tools").is_some_and(serde_json::Value::is_array),
        state.cfg().effective_prompt_recipe(&model) == crate::prompt_recipe::OLLAMA_COMPAT,
    );
    // Request-level admission before the ensure path, identical to the
    // /api/chat contract above (resolved-name keying, fair queue, park
    // while an adopted reshape drains, greedy+seeded exclusivity).
    let guard = match crate::proxy::admission_gate_ollama(
        &state,
        &row.name,
        priority,
        class,
        body.len(),
        isolate_call(&state, &row.name, &req),
    )
    .await
    {
        Ok(g) => g,
        Err(boxed) => return *boxed,
    };
    let (engine, load_ms) = match ensure_with_admission(
        &state,
        &model,
        priority,
        class,
        affinity_hash(&req),
        crate::proxy::body_needs_vision(&req, true),
        false, // text surface: diffusion rows teach the images lane
        false,
        true, // generate: generation surface (llama.cpp variant ride)
    )
    .await
    {
        Ok(ok) => ok,
        Err(resp) => return *resp,
    };
    if recheck_prompt
        && let Err(resp) = crate::preflight::recheck_prompt_fits(
            &state,
            &row.name,
            &req,
            &engine,
            req.pointer("/options/num_ctx")
                .and_then(serde_json::Value::as_u64)
                .map(|v| (v, "options.num_ctx")),
        )
        .await
    {
        return *resp;
    }
    let guard = match crate::proxy::hold_kv_pool(
        guard,
        &state,
        &row.name,
        &engine,
        Some(&req),
        req.pointer("/options/num_predict")
            .and_then(serde_json::Value::as_i64),
    )
    .await
    {
        Ok(guard) => guard,
        Err(resp) => return *resp,
    };
    // F12: keep_alive parity with /api/chat - pin window at admission,
    // body-ridden unload after the response on 0 (session pins still
    // win).
    if let Some(secs) = keep_alive {
        state.sup.set_keep_alive(&engine.name, secs);
    }
    state.sup.note_prefix_hit(&engine.name);
    let model_name = row.name.clone();
    // keep_alive 0: the instance goes once this response has been
    // DELIVERED - the unload rides the body, so a streamed answer runs
    // to its last chunk before the child is taken down.
    let unload = UnloadAfterResponse::for_keep_alive(keep_alive, &state, &model_name);
    // llama.cpp LoRA-variant ride (see /api/chat): `base+adapter` on the
    // resident base child carries the per-request `lora` field and the
    // engine's own model name.
    match crate::proxy::llamacpp_variant_lora(&state, &engine, Some(&model)).await {
        Some(Ok(pairs)) => {
            crate::proxy::set_child_lora(&mut openai_req, &pairs);
            crate::proxy::set_child_model(&mut openai_req, &engine.name);
        }
        Some(Err(teach)) => return api_error(502, &teach),
        None => {}
    }
    // Per-engine child stamp with the sglang `base:adapter` variant
    // override (see proxy.rs::child_model_stamp_for).
    if let Some(stamp) = crate::proxy::child_model_stamp_for(
        &state,
        &engine,
        openai_req.get("model").and_then(Value::as_str),
    ) {
        crate::proxy::set_child_model(&mut openai_req, &stamp);
    }
    // Think-dialect bridge (see /api/chat): generate rides the same child
    // chat-completions lane, so mistral.rs needs the top-level fields too.
    crate::proxy::normalize_think_in_value(engine.kind, &mut openai_req);
    let openai_bytes = serde_json::to_vec(&openai_req).unwrap_or_default();
    // ollama defaults stream=true on generate; the chat bus mirrors it.
    let stream = req["stream"].as_bool().unwrap_or(true);
    // MCP tool catalog (opt-in), generate-lane parity with /api/chat.
    let mcp_sel = match state.mcp.resolve(crate::mcp::selector_read(&headers, &req)) {
        Ok(sel) => sel,
        Err(msg) => return api_error(400, &msg),
    };
    if stream && mcp_sel.is_some() {
        return api_error(
            400,
            "mcp tool loop requires stream:false in this release - the gateway mediates buffered tool rounds",
        );
    }
    let state_ej = state.clone();
    let model_stamp = model_name.clone();
    // Full-service clock: starts BEFORE generation (the wrap at the
    // end only carries it to stream completion).
    let service = crate::keys::LocalServiceStamp::new(
        std::sync::Arc::clone(&state.service_ewma_local),
        &model_stamp,
    );
    let mut out = crate::proxy::hold_body(
        guard,
        (async move {
            let enforce =
                state_ej.cfg().sentinel && sentinel::enforce_enabled(&state_ej.cfg(), &headers);
            let resp = proxy_core_chat(
                &state_ej,
                &engine,
                &model_name,
                openai_bytes,
                stream,
                load_ms,
                trace_ext.map(|Extension(t)| t.0),
                enforce,
                None, // semantic cache is chat-lane only (response-shape keyed)
                OutputShape::Generate,
                best_of,
                mcp_sel,
                None, // voice tee is chat-lane only (generate has no reply object)
                None,
                key_ext.as_ref().map(|Extension(k)| k.clone()),
                None, // the generate lane offers no adaptive mode
                None, // ...and therefore no caller budget ceilings
                headers.clone(),
            )
            .await;
            // keep_alive=0: the unload rides the body (the same rule as
            // the /api/chat lane) - a streamed answer is delivered whole
            // before the child is taken down.
            unload_after_response(resp, unload.as_ref())
        })
        .await,
    );
    if (budget_lease.is_some()
        || key_entry
            .as_ref()
            .is_some_and(|(_, e)| e.tpm > 0 || e.daily_tokens > 0))
        && let Some((name, _entry)) = &key_entry
    {
        out = crate::keys::charge_outgoing(
            out,
            name,
            Arc::clone(&state.keys),
            budget_lease,
            Some(service),
        );
    } else {
        out = crate::keys::stamp_service_body(out, service);
    }
    // Pool attribution (see the chat lane).
    if let Some(member) = &pool_member
        && let Ok(v) = axum::http::HeaderValue::from_str(member)
    {
        out.headers_mut()
            .insert(crate::pools::EFFECTIVE_MODEL_HEADER, v);
    }
    out
}

/// POST /api/evict {"model": name} - blazar-internal (ollama has no REST
/// equivalent): unload a model now. Powers `blazar stop <model>`.
pub async fn evict(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let v: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return api_error(400, &e.to_string()),
    };
    let Some(model) = v["model"].as_str() else {
        return api_error(400, "missing 'model'");
    };
    // Resolve through the shared ladder (exact -> colon-swap -> bare stem
    // -> unique prefix -> suggestion) so a client can evict by the very
    // `name:quant` string GET /api/tags renders - instance keys hold
    // bare store names, and a raw passthrough here no-op'd 200 on the
    // tags form while the model kept serving (live-repro'd against
    // bge-reranker-v2-m3:q8_0). Same rule /api/delete applies.
    let key = match crate::proxy::resolve_model_for_handler(&state, model) {
        Ok(Ok(row)) => row.name,
        Ok(Err(msg)) => return evict_unresolved(&state, model, &msg).await,
        Err(message) => {
            return api_error(
                503,
                &format!(
                    "store could not confirm what {model:?} names ({message}) - retry once the store recovers"
                ),
            );
        }
    };
    // Router mode: the engine owns per-model lifecycle - forward the
    // unload to the router child (models stay preset-listed, just unloaded).
    // The child's preset list is built from store rows, so the resolved
    // bare name is what it keys on too.
    if state.cfg().router {
        let engine = match crate::proxy::ensure_router_detached(&state.sup).await {
            Ok(e) => e,
            Err(e) => return api_error(503, &e.to_string()),
        };
        let url = format!("{}/models/unload", child_base(&engine.endpoint));
        return match child_auth(
            crate::state::child_client(&state, &engine.endpoint).post(&url),
            &engine,
        )
        .json(&json!({"model": key}))
        .send()
        .await
        {
            Ok(r) if r.status().is_success() => {
                crate::pools::on_model_evicted(&state, &key);
                axum::Json(json!({"status": "ok"})).into_response()
            }
            Ok(r) => {
                let code = r.status().as_u16();
                let text = r.text().await.unwrap_or_default();
                api_error(code, &text)
            }
            Err(e) => api_error(502, &format!("router unload: {e}")),
        };
    }
    // The teardown outlives the connection. A client that hangs up (the
    // CLI's bounded request, a proxy timeout) used to cancel it
    // half-way, and with it the code that cleared the evict mark - the
    // model then deferred every later spawn until the daemon restarted.
    // A spawned task keeps the teardown running to its end whatever the
    // caller does; this handler only reports its outcome.
    // Sampled before the teardown runs: the count is what the caller is
    // told it took down, and the teardown removes the entries.
    let unloaded = state.sup.resident_instances(&key);
    let unload = {
        let supervisor = std::sync::Arc::clone(&state.sup);
        let key = key.clone();
        tokio::spawn(async move { supervisor.evict_model(&key).await })
    };
    match unload.await {
        Ok(Ok(())) => {
            crate::pools::on_model_evicted(&state, &key);
            axum::Json(json!({"status": "ok", "unloaded": unloaded})).into_response()
        }
        Ok(Err(e)) => api_error(404, &e.to_string()),
        Err(e) => api_error(503, &format!("unload task did not finish: {e}")),
    }
}

/// Store-miss resolution for /api/evict: two name spaces the store
/// ladder cannot see - the lazy whisper lane (its child keys by the
/// whisper size name, e.g. "base", never a store row) and supervised
/// instances outliving their store row. A lane hit tears that lane
/// down; otherwise the 404 teaches with BOTH the store suggestion and
/// the live candidates. (Live-repro'd before this ladder: evicting
/// "base" while the whisper child was loaded returned a store-shaped
/// 404 suggesting "laya" - a levenshtein artifact - and the audio
/// child stayed resident.)
async fn evict_unresolved(state: &Arc<AppState>, model: &str, store_msg: &str) -> Response {
    // Whisper lane first: its names never exist in the store, so this
    // is their ONLY resolution path. Case-insensitive - the size name
    // is a CLI convention, not a store key.
    if let Some((_, loaded)) = state.whisper.status().await
        && loaded.eq_ignore_ascii_case(model)
    {
        state.whisper.shutdown().await;
        tracing::info!(model = %loaded, "whisper lane evicted by size name");
        return axum::Json(json!({
            "status": "ok",
            "lane": "whisper",
            "model": loaded,
        }))
        .into_response();
    }
    // Live supervised instances whose store row is gone (or whose name
    // the store ladder could not expand): match by the instance's own
    // base-name grammar, evict every key grammar of that model.
    let live_base = state.sup.ps().into_iter().find_map(|row| {
        let base = blazar_runtime::supervisor::model_of_key(&row.name);
        (base.eq_ignore_ascii_case(model) || row.name.eq_ignore_ascii_case(model))
            .then(|| base.to_string())
    });
    if let Some(base) = live_base {
        return match state.sup.evict_model(&base).await {
            Ok(()) => {
                crate::pools::on_model_evicted(state, &base);
                axum::Json(json!({
                    "status": "ok",
                    "lane": "supervised",
                    "model": base,
                }))
                .into_response()
            }
            Err(e) => api_error(500, &format!("evict {base}: {e}")),
        };
    }
    // Nothing matched anywhere: enrich the store's 404 with whatever
    // IS live so the suggestion cannot point past a loaded lane again.
    let mut live_names: Vec<String> = state
        .sup
        .ps()
        .into_iter()
        .map(|row| blazar_runtime::supervisor::model_of_key(&row.name).to_string())
        .collect();
    if let Some((_, loaded)) = state.whisper.status().await {
        live_names.push(format!("whisper:{loaded}"));
    }
    let msg = if live_names.is_empty() {
        store_msg.to_string()
    } else {
        format!("{store_msg} - live now: {}", live_names.join(", "))
    };
    api_error(404, &msg)
}

/// A session checkpoint filename: alphanumerics, dot, underscore, dash.
/// Mirrors upstream `fs_validate_filename` - no path separators, ever.
fn valid_session_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 128
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '_' || c == '-')
        && !name.starts_with('.')
}

/// POST /api/session {"model", "action": "save|restore|erase",
/// "filename", "slot": 0} - blazar-internal: slot KV-cache
/// checkpoints via upstream `--slot-save-path` + `POST /slots/{id}`.
/// Ensures the model is loaded first (save needs live slot state).
#[allow(clippy::too_many_lines)] // save/restore/erase/list + identity pre-flight; precedent: chat()
pub async fn session(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let v: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return api_error(400, &format!("invalid JSON: {e}")),
    };
    let Some(action) = v["action"].as_str() else {
        return api_error(400, "missing 'action' (save | restore | erase | close)");
    };
    if !matches!(action, "save" | "restore" | "erase" | "close") {
        return api_error(400, "action must be save, restore, erase or close");
    }
    // Slot KV checkpoints ride llama-server's --slot-save-path + POST
    // /slots/{id}; non-llamacpp children (mistralrs, sglang) have no slot
    // surface. Keyed on the ROUTED lane for this model, not the global
    // active row - auto-routing serves GGUF models on a llamacpp child
    // regardless of which engine is globally active. `close` stays open -
    // it only releases a gateway-side session pin.
    let engine_kind = v["model"]
        .as_str()
        .and_then(|m| crate::proxy::routed_kind_for(&state, m))
        .or_else(|| {
            state
                .read_store_or_absent("engines.active", blazar_core::Store::active_engine)
                .map(|e| e.kind)
        });
    if let Some(kind) = engine_kind
        && action != "close"
        && kind != blazar_core::engine_kind::EngineKind::LlamaCpp
    {
        return api_error(
            400,
            &format!(
                "slot KV checkpoints are llama-server-only; the {kind} lane that \
                     serves this request does not implement /slots - switch with \
                     `blazar engine use <tag>` or a model_overrides engine pin",
            ),
        );
    }
    // Close releases a session PIN (R3) - no model, slot or checkpoint
    // involved; safe to run while children are asleep or absent.
    if action == "close" {
        let Some(session) = v["session"].as_str() else {
            return api_error(
                400,
                "missing 'session' (the x-blazar-session name to close)",
            );
        };
        if !valid_session_name(session) {
            return api_error(
                400,
                "session must be [A-Za-z0-9._-], not start with '.', max 128 chars",
            );
        }
        let released = state.sup.sessions.release(session);
        return axum::Json(json!({
            "status": "ok", "session": session, "released": released
        }))
        .into_response();
    }
    let Some(model) = v["model"].as_str() else {
        return api_error(400, "missing 'model'");
    };
    let Some(filename) = v["filename"].as_str() else {
        return api_error(400, "missing 'filename'");
    };
    if !valid_session_name(filename) {
        return api_error(
            400,
            "filename must be [A-Za-z0-9._-], not start with '.', max 128 chars",
        );
    }
    let slot = v["slot"].as_u64().unwrap_or(0);
    // F21: a slot beyond u32 range is a client bug (often a typo'd
    // 4_294_967_296) - silently clamping to slot 0 would clobber the
    // wrong slot's checkpoint.
    let Ok(slot) = u32::try_from(slot) else {
        return api_error(400, "slot out of range (max u32)");
    };

    // Erase is a FILE deletion, owned by the daemon (it owns the sessions
    // dir). Upstream's slot-erase action clears live KV state, not the
    // checkpoint file - forwarding would report success and delete nothing.
    if action == "erase" {
        let path = state
            .dirs
            .sessions_dir()
            .join(blazar_core::profile::path_safe(model))
            .join(filename);
        // Sibling identity manifest dies with the checkpoint (H19: no
        // orphaned metadata).
        let _ = std::fs::remove_file(blazar_core::session_identity::manifest_path(&path));
        return match std::fs::remove_file(&path) {
            Ok(()) => axum::Json(json!({"status": "ok", "filename": filename})).into_response(),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                api_error(404, &format!("no such checkpoint: {filename}"))
            }
            Err(e) => api_error(500, &format!("delete {filename}: {e}")),
        };
    }

    let (engine, _load_ms) = match ensure_with_admission(
        &state,
        model,
        Priority::Normal,
        crate::queue::WorkClass::Interactive,
        None,
        false,
        false, // text surface: diffusion rows teach the images lane
        false,
        false, // session checkpoints ride /slots, not the completion
               // schema - the per-request `lora` field cannot follow, so
               // variant checkpoints keep their dedicated child (spawn
               // posture at save time == posture at restore)
    )
    .await
    {
        Ok(ok) => ok,
        Err(resp) => return *resp,
    };
    // #20 identity: the LIVE instance ctx wins over config (tuned or
    // overridden instances - same precedence as the prompt-fit gate).
    let live_ctx = state
        .sup
        .ps()
        .into_iter()
        .find(|p| p.name == engine.name)
        .map_or_else(|| state.cfg().effective_ctx(&engine.name), |p| p.ctx);
    let ckpt_dir = state
        .dirs
        .sessions_dir()
        .join(blazar_core::profile::path_safe(model));
    // RESTORE pre-flight: a checkpoint from a different runtime shape is
    // silent garbage, not a warm start. Missing manifest = unverifiable
    // (pre-#20 checkpoint): warn and let the caller decide to proceed.
    if action == "restore" {
        let ckpt = ckpt_dir.join(filename);
        match blazar_core::session_identity::read_manifest(&ckpt) {
            Some(saved) => {
                let current =
                    blazar_core::session_identity::build(&state.dirs, &state.cfg(), &engine.name)
                        .map(|mut id| {
                            id.ctx = live_ctx;
                            id
                        });
                if let Some(cur) = current {
                    let diffs = blazar_core::session_identity::verify(&saved, &cur);
                    if !diffs.is_empty() {
                        return api_error(
                            400,
                            &format!(
                                "checkpoint {filename} was saved under a different runtime \
                                 shape; restoring it would inject stale KV. Diff: {}. \
                                 Re-save the session under the current shape first",
                                diffs.join("; ")
                            ),
                        );
                    }
                }
            }
            None => {
                tracing::warn!(
                    target: "blazar::session",
                    model = %engine.name,
                    "restoring checkpoint {filename} with no identity manifest (pre-#20?) - unverified"
                );
            }
        }
    }
    crate::proxy::hold_body(
        crate::proxy::begin_accounting(&state, &engine.name),
        (async {
        let url = format!(
            "{}/slots/{}?action={action}&filename={filename}",
            child_base(&engine.endpoint),
            slot
        );
        // `model` rides along for router mode (upstream proxy_post routes
        // by body model); classic children already run per-model dirs and
        // never see the extra key.
        let body_json = if state.cfg().router {
            json!({"filename": filename, "model": model})
        } else {
            json!({"filename": filename})
        };
        let resp = child_auth(crate::state::child_client(&state, &engine.endpoint).post(&url), &engine)
            .json(&body_json)
            .send()
            .await;
        match resp {
            Ok(r) => {
                let status =
                    StatusCode::from_u16(r.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
                let body = r.text().await.unwrap_or_default();
                // SAVE post-success: stamp the identity manifest beside
                // the checkpoint so future restores can verify shape.
                if status.is_success() && action == "save" {
                    let ckpt = ckpt_dir.join(filename);
                    match blazar_core::session_identity::build(
                        &state.dirs,
                        &state.cfg(),
                        &engine.name,
                    )
                    .map(|mut id| {
                        id.ctx = live_ctx;
                        id
                    }) {
                        Some(id) => {
                            if let Err(e) =
                                blazar_core::session_identity::write_manifest(&ckpt, &id)
                            {
                                tracing::warn!(
                                    target: "blazar::session",
                                    "identity manifest write failed: {e}"
                                );
                            }
                        }
                        None => {
                            tracing::warn!(
                                target: "blazar::session",
                                "could not determine runtime shape - checkpoint saved WITHOUT identity manifest"
                            );
                        }
                    }
                }
                (status, body).into_response()
            }
            Err(e) => api_error(502, &format!("child slot action failed: {e}")),
        }
    }).await,
    )
}

/// GET /api/session?model=NAME - list checkpoint files for a model from
/// the sessions dir the daemon owns (no child required).
pub async fn session_list(
    State(state): State<Arc<AppState>>,
    axum::extract::RawQuery(query): axum::extract::RawQuery,
) -> Response {
    let model = query
        .as_deref()
        .and_then(|q| q.split('&').find_map(|p| p.strip_prefix("model=")))
        .map(percent_decode)
        .unwrap_or_default();
    if model.is_empty() {
        return api_error(400, "missing ?model=");
    }
    let dir = state
        .dirs
        .sessions_dir()
        .join(blazar_core::profile::path_safe(&model));
    let mut files: Vec<Value> = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&dir) {
        for entry in rd.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            // F26: `.identity.json` sidecars (session-identity manifests)
            // are bookkeeping, not checkpoints - don't list them.
            if name.ends_with(".identity.json") {
                continue;
            }
            let size = entry.metadata().map_or(0, |m| m.len());
            files.push(json!({"filename": name, "bytes": size}));
        }
    }
    files.sort_by(|a, b| a["filename"].as_str().cmp(&b["filename"].as_str()));
    axum::Json(json!({"model": model, "sessions": files})).into_response()
}

/// Prometheus text-format label escaping (F25): key names are admin
/// free-text - backslash, quote and newline must not break the scrape.
fn escape_label(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

/// Append the adaptive-lane block to a `/metrics` scrape: exact
/// lifetime totals for the fleet, then the per-pair view the learned
/// gate itself reads. The per-pair shares are decaying averages, so
/// they are typed as gauges and documented as such - only the fleet
/// lines are counters. A poisoned recorder lock reads as
/// availability 0 with the fleet totals still live.
#[allow(clippy::too_many_lines)] // one block per metrics family, in scrape order
fn write_adaptive_metrics(out: &mut String, runtime: &crate::adaptive::runtime::AdaptiveRuntime) {
    use crate::adaptive::stats::FamilySnapshot;

    let totals = runtime.totals();
    for (name, help, value) in [
        (
            "blazar_adaptive_requests_total",
            "Terminal adaptive requests recorded",
            totals.requests,
        ),
        (
            "blazar_adaptive_first_pass_total",
            "Requests whose first attempt passed every applicable check",
            totals.first_pass,
        ),
        (
            "blazar_adaptive_repairs_total",
            "Repair rounds run across requests",
            totals.repairs,
        ),
        (
            "blazar_adaptive_repair_gained_total",
            "Requests where a repair produced a passing answer",
            totals.repair_gained,
        ),
        (
            "blazar_adaptive_rescued_total",
            "Requests a stage rescued (repair accepted or resample won)",
            totals.rescued,
        ),
        (
            "blazar_adaptive_samples_total",
            "Extra samples issued across requests",
            totals.samples,
        ),
        (
            "blazar_adaptive_extra_calls_total",
            "Model calls beyond the first attempt, across requests",
            totals.extra_calls,
        ),
        (
            "blazar_adaptive_think_reasks_total",
            "Requests that ran a thinking re-ask",
            totals.think_reasks,
        ),
        (
            "blazar_adaptive_decompose_runs_total",
            "Requests that decomposed their input",
            totals.decompose_runs,
        ),
        (
            "blazar_adaptive_search_runs_total",
            "Requests that ran the tree search",
            totals.search_runs,
        ),
        (
            "blazar_adaptive_reasoning_cuts_total",
            "First attempts whose reasoning was cut",
            totals.reasoning_cuts,
        ),
    ] {
        let _ = write!(
            out,
            "# HELP {name} {help}\n# TYPE {name} counter\n{name} {value}\n"
        );
    }
    let pairs = runtime.snapshot();
    let _ = write!(
        out,
        "# HELP blazar_adaptive_stats_available 1 while the learned per-pair statistics are readable\n# TYPE blazar_adaptive_stats_available gauge\nblazar_adaptive_stats_available {}\n",
        u8::from(pairs.is_some())
    );
    let Some(pairs) = pairs else {
        return;
    };
    let pair_lines = |out: &mut String,
                      name: &str,
                      help: &str,
                      kind: &str,
                      value_of: &dyn Fn(&FamilySnapshot) -> String| {
        let _ = write!(out, "# HELP {name} {help}\n# TYPE {name} {kind}\n");
        for pair in &pairs {
            let _ = writeln!(
                out,
                "{name}{{model=\"{}\",family=\"{}\"}} {}",
                escape_label(&pair.model),
                escape_label(&pair.task_family),
                value_of(pair)
            );
        }
    };
    pair_lines(
        out,
        "blazar_adaptive_pair_requests",
        "Requests recorded for the pair (plain total, not an average)",
        "counter",
        &|pair| pair.stats.requests.to_string(),
    );
    pair_lines(
        out,
        "blazar_adaptive_pair_first_pass",
        "Decaying share of the pair's first attempts that passed every check",
        "gauge",
        &|pair| format!("{}", pair.stats.first_pass),
    );
    pair_lines(
        out,
        "blazar_adaptive_pair_repair_gained",
        "Decaying share of the pair's requests where a repair produced a passing answer",
        "gauge",
        &|pair| format!("{}", pair.stats.repair_gained),
    );
    pair_lines(
        out,
        "blazar_adaptive_pair_gain",
        "Decaying share of the pair's adaptive requests that a stage rescued",
        "gauge",
        &|pair| format!("{}", pair.stats.gain),
    );
    pair_lines(
        out,
        "blazar_adaptive_pair_extra_calls",
        "Decaying average of the pair's extra model calls per request",
        "gauge",
        &|pair| format!("{}", pair.stats.extra_calls),
    );
    pair_lines(
        out,
        "blazar_adaptive_pair_search_gain",
        "Decaying share of the pair's search runs that ended with the search's own answer",
        "gauge",
        &|pair| format!("{}", pair.stats.search_gain),
    );
}

/// GET /metrics - merged children prometheus text + blazar_* gauges.
/// Emit a poller-fed gauge iff it has been measured at least once.
fn hint_gauge(out: &mut String, rate: Option<f64>, name: &str, help: &str) {
    if let Some(rate) = rate {
        let _ = write!(
            out,
            "# HELP {name} {help}\n# TYPE {name} gauge\n{name} {rate}\n"
        );
    }
}

/// Sum one `llamacpp:<name>` counter across the merged child scrapes.
/// Sample-value lines only (`name <v>`); `_bucket`/`_sum` histogram
/// suffixes cannot collide with the trailing space.
fn sum_child_counter(text: &str, name: &str) -> u64 {
    let prefix = format!("llamacpp:{name} ");
    text.lines()
        .filter_map(|l| l.strip_prefix(&prefix))
        .filter_map(|v| v.split(' ').next())
        .filter_map(|v| v.parse::<u64>().ok())
        .sum()
}

/// Prompt-cache hit ratio from scrape-summed counters. `prompt_processed`
/// EXCLUDES cached tokens upstream, so the denominator is the sum; returns
/// `None` when no prompt traffic has been seen yet.
#[allow(clippy::cast_precision_loss)] // integer counters -> ratio
fn cache_hit_ratio(cached: u64, prompt_processed: u64) -> Option<f64> {
    let seen = cached + prompt_processed;
    (seen > 0).then_some(cached as f64 / seen as f64)
}

/// Prompt-cache economics block (R6/R7-lite): scrape-summed child
/// counters as the authoritative hit ratio + the gateway-observed
/// per-response split (counters + warm/cold TTFT histograms).
fn cache_metrics(state: &AppState, merged: &mut String) {
    let cached_total = sum_child_counter(merged, "prompt_tokens_cached_total");
    // Upstream `prompt_tokens_total` counts tokens PROCESSED, excluding cached
    // ones (server-task.cpp metric help), so the hit ratio denominator is the
    // sum - cached/processed alone can exceed 1.
    let prompt_processed = sum_child_counter(merged, "prompt_tokens_total");
    if let Some(ratio) = cache_hit_ratio(cached_total, prompt_processed) {
        let _ = write!(
            merged,
            "# HELP blazar_cache_hit_ratio Reused prompt tokens / all prompt tokens seen (cached + processed), summed from live engine scrapes (authoritative)\n# TYPE blazar_cache_hit_ratio gauge\nblazar_cache_hit_ratio {ratio:.4}\n"
        );
    }
    let _ = write!(
        merged,
        "# HELP blazar_prompt_cached_tokens_observed_total Prompt tokens reported REUSED by completed responses observed at the gateway (per-response usage sum, not the scrape)\n# TYPE blazar_prompt_cached_tokens_observed_total counter\nblazar_prompt_cached_tokens_observed_total {}\n# HELP blazar_prompt_tokens_observed_total Prompt tokens reported by completed responses observed at the gateway\n# TYPE blazar_prompt_tokens_observed_total counter\nblazar_prompt_tokens_observed_total {}\n# HELP blazar_ttft_unclassified_total Completed responses whose usage never surfaced (aborted before usage chunk or upstream omission) - excluded from the warm/cold split\n# TYPE blazar_ttft_unclassified_total counter\nblazar_ttft_unclassified_total {}\n",
        state
            .obs
            .cached_tokens
            .load(std::sync::atomic::Ordering::Relaxed),
        state
            .obs
            .prompt_tokens
            .load(std::sync::atomic::Ordering::Relaxed),
        state
            .obs
            .unclassified
            .load(std::sync::atomic::Ordering::Relaxed),
    );
    state.obs.ttft_warm.render(merged);
    state.obs.ttft_cold.render(merged);
    state.obs.render_per_model(merged);
    let live_sessions = state.sup.sessions.live_len(std::time::Duration::from_secs(
        state.cfg().session_keep_secs,
    ));
    let _ = write!(
        merged,
        "# HELP blazar_sessions_live Sessions with an unexpired eviction pin (x-blazar-session)\n# TYPE blazar_sessions_live gauge\nblazar_sessions_live {live_sessions}\n"
    );
    let _ = write!(
        merged,
        "# HELP blazar_semantic_cache_hits_total Responses served from the semantic cache (x-blazar-cache)\n# TYPE blazar_semantic_cache_hits_total counter\nblazar_semantic_cache_hits_total {}\n# HELP blazar_semantic_cache_misses_total Cache-eligible requests that missed (and were stored)\n# TYPE blazar_semantic_cache_misses_total counter\nblazar_semantic_cache_misses_total {}\n# HELP blazar_semantic_cache_stores_total Responses filed into the semantic cache\n# TYPE blazar_semantic_cache_stores_total counter\nblazar_semantic_cache_stores_total {}\n# HELP blazar_semantic_cache_embed_failures_total Embed-model failures that bypassed the cache (request still served live)\n# TYPE blazar_semantic_cache_embed_failures_total counter\nblazar_semantic_cache_embed_failures_total {}\n# HELP blazar_semantic_cache_tool_bypasses_total Tool-result requests that skipped lookup+store (fingerprint does not cover tool outputs)\n# TYPE blazar_semantic_cache_tool_bypasses_total counter\nblazar_semantic_cache_tool_bypasses_total {}\n# HELP blazar_semantic_cache_entries Live (non-expired) semantic cache entries\n# TYPE blazar_semantic_cache_entries gauge\nblazar_semantic_cache_entries {}\n",
        state.sem.hits.load(std::sync::atomic::Ordering::Relaxed),
        state.sem.misses.load(std::sync::atomic::Ordering::Relaxed),
        state.sem.stores.load(std::sync::atomic::Ordering::Relaxed),
        state
            .sem
            .embed_failures
            .load(std::sync::atomic::Ordering::Relaxed),
        state
            .sem
            .tool_bypasses
            .load(std::sync::atomic::Ordering::Relaxed),
        state.semcache.live_len(),
    );
}

/// Active engine build gauge; absent when the store is not readable.
fn engine_build_gauge(state: &AppState, out: &mut String) {
    if let Some(Ok(Some(engine))) = state.with_store(blazar_core::Store::active_engine)
        && let Ok(m) = blazar_runtime::Manifest::from_row(&engine)
    {
        let _ = write!(
            out,
            "# HELP blazar_engine_build Active engine build number\n# TYPE blazar_engine_build gauge\nblazar_engine_build {}\n",
            m.build_number
        );
    }
}

// exported metric families in one responder
// Prometheus exposition: one flat text buffer write per metric family.
// Extracting families into helpers is queued with the parallel gateway wave.
#[allow(clippy::too_many_lines)]
#[allow(clippy::cast_possible_wrap)] // MiB gauges fit i64 by construction
pub async fn metrics(State(state): State<Arc<AppState>>) -> Response {
    let mut merged = String::new();
    for e in state.sup.live_http_endpoints() {
        let url = format!("{}/metrics", crate::proxy::child_base(&e.endpoint));
        if let Ok(resp) = child_auth(
            crate::state::child_client(&state, &e.endpoint).get(&url),
            &e,
        )
        .send()
        .await
            && resp.status().is_success()
            && let Ok(text) = resp.text().await
        {
            merged.push_str(&text);
            merged.push('\n');
        }
    }
    // Prompt-cache economics (R6/R7-lite): authoritative child-side
    // counters summed across live engines (scrape time = truth), plus
    // the gateway-observed warm/cold split.
    cache_metrics(&state, &mut merged);
    // F25: router mode serves N models through ONE blazar instance -
    // count the router child's loaded models, not supervisor rows.
    let models_loaded = if state.cfg().router {
        match crate::proxy::ensure_router_detached(&state.sup).await {
            Ok(engine) => {
                let url = format!("{}/models", child_base(&engine.endpoint));
                match child_auth(
                    crate::state::child_client(&state, &engine.endpoint).get(&url),
                    &engine,
                )
                .send()
                .await
                {
                    Ok(r) if r.status().is_success() => match r.json::<Value>().await {
                        Ok(v) => v["data"].as_array().map_or_else(
                            || state.sup.ps().len(),
                            |a| {
                                a.iter()
                                    .filter(|m| {
                                        !matches!(
                                            m["status"]["value"].as_str().unwrap_or(""),
                                            "unloaded" | "downloaded" | "downloading"
                                        )
                                    })
                                    .count()
                            },
                        ),
                        Err(_) => state.sup.ps().len(),
                    },
                    _ => state.sup.ps().len(),
                }
            }
            Err(_) => state.sup.ps().len(),
        }
    } else {
        state.sup.ps().len()
    };
    let _ = write!(
        merged,
        "# HELP blazar_models_loaded Models currently loaded\n# TYPE blazar_models_loaded gauge\nblazar_models_loaded {models_loaded}\n"
    );
    let _ = write!(
        merged,
        "# HELP blazar_queue_depth Waiting requests\n# TYPE blazar_queue_depth gauge\nblazar_queue_depth {}\n",
        state.queue.depth()
    );
    // Audit MM9: the local audio lane (transcriptions/translations async
    // jobs) has no queue of its own - this gauge is its only footprint
    // in /metrics.
    let _ = write!(
        merged,
        "# HELP blazar_audio_jobs_active Local audio transcription jobs (queued+running)\n# TYPE blazar_audio_jobs_active gauge\nblazar_audio_jobs_active {}\n",
        state.audio_jobs.active_count()
    );
    // Durable ledger view: non-terminal rows across ALL lanes (audio,
    // image, video) - after a restart this drops to zero via the boot
    // sweep, which is exactly the signal an operator wants.
    let durable_jobs_active = state
        .read_store_list_or_empty("jobs.metrics_active", |s| {
            s.list_jobs(Some("queued"), None, 1000, None)
        })
        .len()
        + state
            .read_store_list_or_empty("jobs.metrics_active", |s| {
                s.list_jobs(Some("running"), None, 1000, None)
            })
            .len();
    let _ = write!(
        merged,
        "# HELP blazar_jobs_active Durable job rows not yet terminal (all lanes)\n# TYPE blazar_jobs_active gauge\nblazar_jobs_active {durable_jobs_active}\n"
    );
    let _ = write!(
        merged,
        "# HELP blazar_requests_inflight Tracked generation requests in flight (this boot)\n# TYPE blazar_requests_inflight gauge\nblazar_requests_inflight {}\n",
        state.requests.inflight_count()
    );
    let _ = write!(
        merged,
        "# HELP blazar_evictions_total Total instance evictions\n# TYPE blazar_evictions_total counter\nblazar_evictions_total {}\n",
        state
            .sup
            .evictions
            .load(std::sync::atomic::Ordering::Relaxed)
    );
    // Host-suspend telemetry (heartbeat wall-vs-monotonic detector): a
    // frozen-with-host daemon is otherwise indistinguishable from a
    // wedged one. "approx" because a forward wall-clock step (NTP
    // correction) registers the same as a suspend at this layer.
    let _ = write!(
        merged,
        "# HELP blazar_host_suspend_ms_total Approx wall-clock ms the host spent suspended (or the wall clock stepped forward) across daemon lifetime\n# TYPE blazar_host_suspend_ms_total counter\nblazar_host_suspend_ms_total {}\n",
        state
            .sup
            .host_suspend_ms_total
            .load(std::sync::atomic::Ordering::Relaxed)
    );
    let _ = write!(
        merged,
        "# HELP blazar_host_suspend_events_total Suspend/step occurrences detected at heartbeat boundaries\n# TYPE blazar_host_suspend_events_total counter\nblazar_host_suspend_events_total {}\n",
        state
            .sup
            .host_suspend_events_total
            .load(std::sync::atomic::Ordering::Relaxed)
    );
    // Session-bank health: slot saves that failed (lifetime counter)
    // and instances whose sweep has surrendered to a persistent
    // failure (gauge - stuck children restore sessions cold until
    // new traffic re-arms or eviction replaces them).
    let _ = write!(
        merged,
        "# HELP blazar_bank_save_failures_total Slot saves that failed across the session bank (per-slot, lifetime)\n# TYPE blazar_bank_save_failures_total counter\nblazar_bank_save_failures_total {}\n",
        state
            .sup
            .bank_save_failures_total
            .load(std::sync::atomic::Ordering::Relaxed)
    );
    let _ = write!(
        merged,
        "# HELP blazar_bank_save_stuck Instances whose slot-save sweep surrendered after repeated failures\n# TYPE blazar_bank_save_stuck gauge\nblazar_bank_save_stuck {}\n",
        state.sup.bank_save_stuck()
    );
    // Adaptive-lane effectiveness as a scrape: exact lifetime totals
    // for the fleet, plus the learned per-pair view the router itself
    // reads (decaying averages, so shares move with recent behavior).
    write_adaptive_metrics(&mut merged, &state.adaptive_runtime);
    // Sentinel quality telemetry: committed records, per-code
    // detections, and the D6 verdict-cache economics - the ring's
    // content stays on /api/why; this is the scrape-time summary.
    let (sent_records, sent_detections) = state.sentinel.metrics_counts();
    let (verdict_hits, verdict_misses) = state.sentinel.verdict_stats();
    let _ = write!(
        merged,
        "# HELP blazar_sentinel_records_total Sentinel records committed (finished observed generations)\n# TYPE blazar_sentinel_records_total counter\nblazar_sentinel_records_total {sent_records}\n"
    );
    let _ = write!(
        merged,
        "# HELP blazar_sentinel_detections_total Detections per sentinel code\n# TYPE blazar_sentinel_detections_total counter\n"
    );
    for (code, count) in &sent_detections {
        let _ = writeln!(
            merged,
            "blazar_sentinel_detections_total{{code=\"{code}\"}} {count}"
        );
    }
    let _ = write!(
        merged,
        "# HELP blazar_sentinel_verdict_cache_hits Structured-output verdict LRU hits (D6)\n# TYPE blazar_sentinel_verdict_cache_hits counter\nblazar_sentinel_verdict_cache_hits {verdict_hits}\n# HELP blazar_sentinel_verdict_cache_misses Structured-output verdict LRU misses (D6)\n# TYPE blazar_sentinel_verdict_cache_misses counter\nblazar_sentinel_verdict_cache_misses {verdict_misses}\n"
    );
    // E4: audit lines dropped (writer saturated / IO failure). Non-zero
    // while `audit_log = true` means the trail has gaps.
    let _ = write!(
        merged,
        "# HELP blazar_audit_dropped_total Audit lines dropped (writer saturated or IO failure)\n# TYPE blazar_audit_dropped_total counter\nblazar_audit_dropped_total {}\n",
        state
            .audit_dropped
            .load(std::sync::atomic::Ordering::Relaxed)
    );
    // Store reads that could not answer (per operation). Non-zero means
    // persisted state is being served without; the matching warn-once
    // line "store read failed (<op>)" names the failing query.
    merged.push_str(&state.store_read_error_metrics());
    // Engine view builds: flat while the installed engines are
    // unchanged; climbing under steady traffic would mean the rows
    // keep changing.
    merged.push_str(&state.engine_view_metrics());
    // Issue 012: tracing sink accounting (events enabled vs lines
    // written per sink), the sentinel.jsonl arm, and the stall detector.
    merged.push_str(&blazar_core::telemetry::sink_metrics());
    let (sentinel_lines, sentinel_failures) = state.sentinel.persist_counts();
    let _ = write!(
        merged,
        "blazar_log_sink_writes_total{{sink=\"sentinel\"}} {sentinel_lines}\nblazar_log_sink_write_failures_total{{sink=\"sentinel\"}} {sentinel_failures}\n"
    );
    let stalls = state
        .log_sinks
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    merged.push_str(&crate::log_health::stall_metrics(&stalls));
    merged.push_str(&crate::preflight::verdict_metrics());
    merged.push_str(&state.preempt.metrics());
    merged.push_str(&crate::proxy::context_pool_failure_metrics());
    // F81: spans never exported (channel saturated or POST failed) -
    // same honesty contract as the audit drop counter.
    let _ = write!(
        merged,
        "# HELP blazar_otlp_dropped_total OTLP spans dropped (channel saturated or export failure)\n# TYPE blazar_otlp_dropped_total counter\nblazar_otlp_dropped_total {}\n",
        state
            .otlp
            .dropped
            .load(std::sync::atomic::Ordering::Relaxed)
    );
    // Per-key usage today (the [[keys]] tier's live accounting).
    let _ = write!(
        merged,
        "# HELP blazar_key_usage_requests Requests today per key\n# TYPE blazar_key_usage_requests counter\n"
    );
    for (name, _, req, _) in state.keys.usage_snapshot() {
        let _ = writeln!(
            merged,
            "blazar_key_usage_requests{{key=\"{}\"}} {req}",
            escape_label(&name)
        );
    }
    let _ = write!(
        merged,
        "# HELP blazar_key_usage_tokens Tokens today per key\n# TYPE blazar_key_usage_tokens counter\n"
    );
    for (name, _, _, tok) in state.keys.usage_snapshot() {
        let _ = writeln!(
            merged,
            "blazar_key_usage_tokens{{key=\"{}\"}} {tok}",
            escape_label(&name)
        );
    }
    // Spec-under-saturation: speculative drafting costs compute the
    // batch needs; flag it so operators flip spec=off under load.
    {
        let spec_on = !state.cfg().spec.is_empty() && state.cfg().spec != "off";
        let saturated = state.queue.depth() > 0;
        let _ = write!(
            merged,
            "# HELP blazar_spec_saturation 1 = spec decoding active while requests are queued (drafting competes with the batch)\n# TYPE blazar_spec_saturation gauge\nblazar_spec_saturation {}\n",
            u8::from(spec_on && saturated)
        );
    }
    // Workload mix per kind (B6): request counts by the dialect-neutral
    // descriptor every admission site derives.
    let _ = write!(
        merged,
        "# HELP blazar_workload_requests_total Requests admitted per workload kind\n# TYPE blazar_workload_requests_total counter\n"
    );
    crate::workload::render(&state, &mut merged);
    // Prefix heat per loaded model (why a capacity eviction chose its
    // victim - hot caches survive).
    let _ = write!(
        merged,
        "# HELP blazar_model_prefix_heat Recency-weighted prefix heat (capacity-eviction bias)\n# TYPE blazar_model_prefix_heat gauge\n"
    );
    for p in state.sup.ps() {
        let _ = writeln!(
            merged,
            "blazar_model_prefix_heat{{model=\"{}\"}} {}",
            p.name, p.heat
        );
    }
    state.ttft.render(&mut merged);
    state.tpot.render(&mut merged);
    // Request stage timing (F5): gateway-overhead split per stage.
    state.stage.render(&mut merged);
    // SLO burn (F4): waiters admitted past their deadline class.
    let _ = write!(
        merged,
        "# HELP blazar_slo_deadline_exceeded_total Requests admitted AFTER their SLO deadline expired (served late: queue burn)\n# TYPE blazar_slo_deadline_exceeded_total counter\nblazar_slo_deadline_exceeded_total {}\n",
        state.queue.slo_deadline_exceeded()
    );
    // Scheduler observability (suggestion #14): how long admitted
    // requests WAITED for a slot (only contended requests enter the
    // histogram), how many gave up, and why admissions were refused.
    state.queue.wait_secs().render(&mut merged);
    let _ = write!(
        merged,
        "# HELP blazar_queue_wait_timeouts_total Waiters that hit the queue-timeout arm instead of being admitted\n# TYPE blazar_queue_wait_timeouts_total counter\nblazar_queue_wait_timeouts_total {}\n",
        state.queue.timeouts()
    );
    let _ = write!(
        merged,
        "# HELP blazar_gateway_admission_rejections_total Requests refused at the gateway, by teaching kind\n# TYPE blazar_gateway_admission_rejections_total counter\n"
    );
    for (kind, n) in state.keys.rejection_snapshot() {
        let _ = writeln!(
            merged,
            "blazar_gateway_admission_rejections_total{{kind=\"{}\"}} {}",
            escape_label(kind),
            n
        );
    }
    // Admission accuracy (suggestion #13): per-resident predicted floor
    // vs driver-reported usage. Gauges (not histograms): the population
    // is "resident engines", not events - one sample per live child per
    // poller tick, last-write-wins with `sampled_unix` staleness on the
    // JSON surface.
    let _ = write!(
        merged,
        "# HELP blazar_admission_predicted_mib Admission floor the fit gate charged, per resident model (MiB)\n# TYPE blazar_admission_predicted_mib gauge\n"
    );
    for row in state.admission.snapshot() {
        let _ = writeln!(
            merged,
            "blazar_admission_predicted_mib{{model=\"{}\"}} {}",
            escape_label(&row.model),
            row.predicted_mib
        );
    }
    let _ = write!(
        merged,
        "# HELP blazar_admission_actual_mib Driver-reported compute usage of the engine child pid, per resident model (MiB)\n# TYPE blazar_admission_actual_mib gauge\n"
    );
    for row in state.admission.snapshot() {
        if let Some(actual) = row.actual_mib {
            let _ = writeln!(
                merged,
                "blazar_admission_actual_mib{{model=\"{}\"}} {}",
                escape_label(&row.model),
                actual
            );
        }
    }
    let _ = write!(
        merged,
        "# HELP blazar_admission_delta_mib actual minus predicted VRAM per resident model - negative = gate overcharged (conservative), positive = undercharged (investigate)\n# TYPE blazar_admission_delta_mib gauge\n"
    );
    for row in state.admission.snapshot() {
        if let Some(actual) = row.actual_mib {
            let _ = writeln!(
                merged,
                "blazar_admission_delta_mib{{model=\"{}\"}} {}",
                escape_label(&row.model),
                actual as i64 - row.predicted_mib as i64
            );
        }
    }
    // Measured prompt-cache hit rate (A16): drives the adaptive
    // --cache-ram clamp. Absent until the poller has a full window.
    hint_gauge(
        &mut merged,
        state.sup.cache_hint.get(),
        "blazar_prefix_cache_hit_rate",
        "Windowed prompt-cache hit rate (cache_n / (cache_n + prompt_n))",
    );
    // Speculative-decoding acceptance (G3): accepted / drafted tokens,
    // EWMA'd. Absent while no spec-decoding child is live.
    hint_gauge(
        &mut merged,
        state.sup.spec_accept.get(),
        "blazar_spec_accept_rate",
        "Windowed speculative-decoding acceptance rate (accepted / drafted tokens)",
    );
    // C1 per-model split: the same rates keyed by the engine-reported
    // model name (multi-model boxes steer --cache-ram and spec policy per
    // model; the unlabeled merged lines above remain the box-wide truth).
    let rows = state.sup.model_hint_snapshot();
    if rows.iter().any(|(_, cache, ..)| cache.is_some()) {
        merged.push_str(
            "# HELP blazar_prefix_cache_hit_rate_per_model Windowed prompt-cache hit rate per model\n# TYPE blazar_prefix_cache_hit_rate_per_model gauge\n",
        );
        for (model, cache, ..) in &rows {
            if let Some(rate) = cache {
                let _ = writeln!(
                    merged,
                    "blazar_prefix_cache_hit_rate_per_model{{model=\"{model}\"}} {rate:.4}"
                );
            }
        }
    }
    if rows.iter().any(|(_, _, accept, _)| accept.is_some()) {
        merged.push_str(
            "# HELP blazar_spec_accept_rate_per_model Windowed speculative-decoding acceptance rate per model\n# TYPE blazar_spec_accept_rate_per_model gauge\n",
        );
        for (model, _, accept, _) in &rows {
            if let Some(rate) = accept {
                let _ = writeln!(
                    merged,
                    "blazar_spec_accept_rate_per_model{{model=\"{model}\"}} {rate:.4}"
                );
            }
        }
    }
    // A2 per-model decode throughput (EWMA of completion tokens per
    // wall-second). Feeds route_cost ordering for cascade/routing
    // decisions; absent until the model has served a completion.
    if rows.iter().any(|(.., decode)| decode.is_some()) {
        merged.push_str(
            "# HELP blazar_model_decode_tokens_per_second EWMA of completion tokens per wall-second per model\n# TYPE blazar_model_decode_tokens_per_second gauge\n",
        );
        for (model, .., decode) in &rows {
            if let Some(rate) = decode {
                let _ = writeln!(
                    merged,
                    "blazar_model_decode_tokens_per_second{{model=\"{model}\"}} {rate:.3}"
                );
            }
        }
    }
    // D4 adaptive-slots telemetry: the queueing floor behind a pinned
    // or under-provisioned lane, visible without offline log scraping.
    let slots_rows = state.sup.slots_gauge_snapshot();
    if !slots_rows.is_empty() {
        merged.push_str(
            "# HELP blazar_slot_pressure_per_model Requests currently parked on admission per model (the adaptive-slots queueing floor)\n# TYPE blazar_slot_pressure_per_model gauge\n",
        );
        for (model, pressure, ..) in &slots_rows {
            let _ = writeln!(
                merged,
                "blazar_slot_pressure_per_model{{model=\"{model}\"}} {pressure}"
            );
        }
        merged.push_str(
            "# HELP blazar_slots_adopted_per_model Adaptive slot target adopted for this model (absent = natural shape)\n# TYPE blazar_slots_adopted_per_model gauge\n",
        );
        for (model, _, adopted, _) in &slots_rows {
            if let Some(slots) = adopted {
                let _ = writeln!(
                    merged,
                    "blazar_slots_adopted_per_model{{model=\"{model}\"}} {slots}"
                );
            }
        }
        merged.push_str(
            "# HELP blazar_slots_effective_per_model Effective live slot cap per model (adopted, else child argv -np, else config)\n# TYPE blazar_slots_effective_per_model gauge\n",
        );
        for (model, .., effective) in &slots_rows {
            let _ = writeln!(
                merged,
                "blazar_slots_effective_per_model{{model=\"{model}\"}} {effective}"
            );
        }
    }
    // B2 governor state: which models the spec governor is watching
    // (streak building) or has parked dense (override active). Only
    // present when spec_auto_manage is on and a model has state.
    let gov = state.sup.spec_governor_snapshot();
    if !gov.is_empty() {
        merged.push_str(
            "# HELP blazar_spec_governor Spec-governor state per model (watching = streak building, parked_off = speculation disabled by the governor)\n# TYPE blazar_spec_governor gauge\n",
        );
        for (model, parked) in &gov {
            let state_label = if *parked { "parked_off" } else { "watching" };
            let _ = writeln!(
                merged,
                "blazar_spec_governor{{model=\"{model}\",state=\"{state_label}\"}} 1"
            );
        }
    }
    // D1 ubatch governor: per-model shaped prefill micro-batch tier
    // (`auto` = engine default). Only present when ubatch_auto is on
    // and a model is shaped.
    let ubatch = state.sup.ubatch_governor_snapshot();
    if !ubatch.is_empty() {
        merged.push_str(
            "# HELP blazar_ubatch_governor Prefill micro-batch ceiling the ubatch governor shaped per model (auto = engine default)\n# TYPE blazar_ubatch_governor gauge\n",
        );
        for (model, tier) in &ubatch {
            let tier_label = if *tier == 0 {
                "auto"
            } else {
                &tier.to_string()
            };
            let _ = writeln!(
                merged,
                "blazar_ubatch_governor{{model=\"{model}\",tier=\"{tier_label}\"}} 1"
            );
        }
    }
    // E3 best-of-N fan-out totals: engaged fan-outs and how many were
    // degraded to a smaller candidate count (saturation, slot
    // headroom, oversize bodies).
    let _ = writeln!(
        merged,
        "# HELP blazar_bestof_fanouts_total Best-of-N request fan-outs engaged\n# TYPE blazar_bestof_fanouts_total counter\nblazar_bestof_fanouts_total {}\n# HELP blazar_bestof_degraded_total Best-of-N fan-outs degraded below the asked candidate count\n# TYPE blazar_bestof_degraded_total counter\nblazar_bestof_degraded_total {}",
        crate::bestof::FANOUT_ACTIVE.load(std::sync::atomic::Ordering::Relaxed),
        crate::bestof::FANOUT_DEGRADED.load(std::sync::atomic::Ordering::Relaxed),
    );
    // A3 cascade routing totals: chains run and chains that had to
    // escalate past their first candidate.
    let _ = writeln!(
        merged,
        "# HELP blazar_cascade_runs_total Cascade chains run\n# TYPE blazar_cascade_runs_total counter\nblazar_cascade_runs_total {}\n# HELP blazar_cascade_escalations_total Cascade chains served past their first candidate\n# TYPE blazar_cascade_escalations_total counter\nblazar_cascade_escalations_total {}\n# HELP blazar_cascade_degrades_total Cascade chains aborted mid-run with a teaching error instead of silently downgrading\n# TYPE blazar_cascade_degrades_total counter\nblazar_cascade_degrades_total {}",
        crate::cascade::CASCADE_RUNS.load(std::sync::atomic::Ordering::Relaxed),
        crate::cascade::CASCADE_ESCALATIONS.load(std::sync::atomic::Ordering::Relaxed),
        crate::cascade::CASCADE_DEGRADES.load(std::sync::atomic::Ordering::Relaxed),
    );
    engine_build_gauge(&state, &mut merged);
    (
        [(
            axum::http::header::CONTENT_TYPE,
            "text/plain; version=0.0.4",
        )],
        merged,
    )
        .into_response()
}

#[cfg(test)]
// `unit__name__scenario` triple-underscore test names violate the
// consecutive-underscores snake_case lint by design (audit naming spec).
#[allow(non_snake_case)]
mod tests {
    use super::*;

    #[test]
    fn unit__tags_name__never_doubles_the_quant_suffix() {
        // The bare name appends once (the ordinary import spelling).
        assert_eq!(tags_name("qwen3.5:9b", "Q4_K_M"), "qwen3.5:9b:q4_k_m");
        // A name that already carries the quant suffix stays as-is:
        // the doubled `q4_k_m:q4_k_m` tag broke ollama clients that
        // delete or pull by the exact rendered name.
        assert_eq!(
            tags_name("qwen3.5:9b:q4_k_m", "Q4_K_M"),
            "qwen3.5:9b:q4_k_m"
        );
        // The match is case-insensitive on both sides.
        assert_eq!(tags_name("m:Q4_K_M", "q4_k_m"), "m:Q4_K_M");
        // A DIFFERENT trailing suffix is not the row's quant - append.
        assert_eq!(
            tags_name("qwen3.5:9b:fp16", "Q4_K_M"),
            "qwen3.5:9b:fp16:q4_k_m"
        );
    }
    use blazar_runtime::BlazarEvent;

    #[test]
    fn unit__adaptive_metrics__zero_traffic_scrape_is_well_formed() {
        let runtime = crate::adaptive::runtime::AdaptiveRuntime::new();
        let mut out = String::new();
        write_adaptive_metrics(&mut out, &runtime);
        // Every fleet counter is present, zeroed, with its headers.
        for name in [
            "blazar_adaptive_requests_total",
            "blazar_adaptive_first_pass_total",
            "blazar_adaptive_repairs_total",
            "blazar_adaptive_repair_gained_total",
            "blazar_adaptive_rescued_total",
            "blazar_adaptive_samples_total",
            "blazar_adaptive_extra_calls_total",
            "blazar_adaptive_think_reasks_total",
            "blazar_adaptive_decompose_runs_total",
            "blazar_adaptive_search_runs_total",
            "blazar_adaptive_reasoning_cuts_total",
        ] {
            assert!(
                out.contains(&format!("# TYPE {name} counter\n{name} 0\n")),
                "{name} must render zeroed with its header"
            );
        }
        // A readable empty map is available with no pair lines yet.
        assert!(out.contains(
            "# TYPE blazar_adaptive_stats_available gauge\nblazar_adaptive_stats_available 1\n"
        ));
        assert!(!out.contains("blazar_adaptive_pair_requests{"));
    }

    #[test]
    fn unit__post_evict_budget__census_shapes() {
        use blazar_core::profile::post_evict_budget_mib;
        // Post-evict budget = live free + the resident's settled footprint.
        assert_eq!(post_evict_budget_mib(1500, 6651), Some(8151));
        assert_eq!(post_evict_budget_mib(1500, 2000), Some(3500));
        // Cold resident (unsettled, settles at 0) judges the live share alone.
        assert_eq!(post_evict_budget_mib(1500, 0), Some(1500));
        // No live GPU census: the gate must go inert, not "zero budget".
        assert_eq!(post_evict_budget_mib(0, 6651), None);
        assert_eq!(post_evict_budget_mib(0, 0), None);
    }

    #[test]
    fn unit__kv_ladder_fits__post_evict_shapes() {
        use blazar_core::profile::kv_ladder_fits;
        // The 2026-11-30 live oscillation, verbatim: a 9B Q4_K_M resident
        // (weights 5366 MiB) pinned to num_ctx 32768 (KV 1024 MiB at f16)
        // on a card with 8188 MiB total. The preflight ladder passed on
        // boot-total VRAM, but the post-evict free share could not host
        // the upgrade the evict was about to force.
        let weights = 5366 * 1024 * 1024;
        let kv_f16 = 1024 * 1024 * 1024;
        // Post-evict budget of 3500 MiB (tight co-tenancy): no rung fits -
        // weights alone exceed the budget - so the evict must be skipped.
        assert!(!kv_ladder_fits(weights, kv_f16, "", "", Some(3500), 32768));
        // A roomy post-evict budget hosts the f16 rung: evict proceeds.
        assert!(kv_ladder_fits(weights, kv_f16, "", "", Some(8151), 32768));
        // Inert gate (headless census): the ladder "fits" so the caller
        // keeps today's evict behavior.
        assert!(kv_ladder_fits(weights, kv_f16, "", "", None, 32768));
        // An explicit cache pair is sovereign - judged as configured, no
        // ladder: a pair that does not fit the budget skips the evict.
        assert!(!kv_ladder_fits(
            weights,
            kv_f16,
            "f16",
            "f16",
            Some(3500),
            32768
        ));
        assert!(kv_ladder_fits(
            weights,
            kv_f16,
            "f16",
            "f16",
            Some(8151),
            32768
        ));
    }

    #[test]
    fn unit__adaptive_metrics__counts_and_pair_lines_render_with_escaped_labels() {
        let runtime = crate::adaptive::runtime::AdaptiveRuntime::new();
        runtime.record(
            crate::adaptive::stats::StatsKey {
                model: "qwen3-0.6b:q4_0".into(),
                task_family: "arithmetic".into(),
            },
            crate::adaptive::stats::RequestOutcome {
                first_pass: false,
                repairs: 1,
                repair_gained: true,
                rescued: true,
                extra_calls: 3,
                ..crate::adaptive::stats::RequestOutcome::default()
            },
        );
        let mut out = String::new();
        write_adaptive_metrics(&mut out, &runtime);
        assert!(out.contains("blazar_adaptive_requests_total 1\n"));
        assert!(out.contains("blazar_adaptive_repairs_total 1\n"));
        assert!(out.contains("blazar_adaptive_repair_gained_total 1\n"));
        assert!(out.contains("blazar_adaptive_extra_calls_total 3\n"));
        assert!(
            out.contains(
                "blazar_adaptive_pair_requests{model=\"qwen3-0.6b:q4_0\",family=\"arithmetic\"} 1"
            ),
            "the pair line must carry the escaped model and family labels"
        );
        // Six pair metrics, headers emitted once each.
        for name in [
            "blazar_adaptive_pair_requests",
            "blazar_adaptive_pair_first_pass",
            "blazar_adaptive_pair_repair_gained",
            "blazar_adaptive_pair_gain",
            "blazar_adaptive_pair_extra_calls",
            "blazar_adaptive_pair_search_gain",
        ] {
            let headers = out.matches(&format!("# TYPE {name}")).count();
            assert_eq!(headers, 1, "{name} header must appear exactly once");
        }
    }

    #[tokio::test]
    async fn unit__pull_ndjson__bus_closed_emits_terminal_error_frame() {
        // O1 contract: a daemon shutdown mid-pull (every bus sender
        // dropped) must end the NDJSON body with a terminal error
        // frame, never a silent EOF at a partial percent (receipt:
        // 2026-09-30 /api/pull ended cleanly at 31%).
        let (tx, rx) = tokio::sync::broadcast::channel::<BlazarEvent>(16);
        let events = tokio_stream::wrappers::BroadcastStream::new(rx);
        drop(tx); // simulate the daemon going away
        let mut stream = Box::pin(pull_ndjson_stream(events, vec!["m".into()]));
        let frame = stream.next().await;
        let body = frame.expect("bus close must yield a terminal frame, not silence");
        let bytes = body.expect("infallible io");
        let text = String::from_utf8_lossy(&bytes);
        assert!(
            text.contains("event bus closed before terminal status"),
            "terminal frame must name the shutdown, got: {text}"
        );
        assert!(text.starts_with('{') && text.contains("\"error\""));
        assert!(
            stream.next().await.is_none(),
            "stream ends after the terminal frame"
        );
    }

    /// Minimal GGUF with `general.architecture` + optional
    /// `tokenizer.chat_template` - just enough header for
    /// `read_metadata_file` to reach the template field.
    fn write_gguf_with_template(path: &std::path::Path, template: Option<&str>) {
        let mut b: Vec<u8> = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes()); // version
        b.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
        let mut kvs: Vec<(&str, String)> = vec![("general.architecture", "qwen3".into())];
        if let Some(t) = template {
            kvs.push(("tokenizer.chat_template", t.to_string()));
        }
        b.extend_from_slice(&u64::try_from(kvs.len()).unwrap().to_le_bytes());
        for (k, v) in kvs {
            b.extend_from_slice(&u64::try_from(k.len()).unwrap().to_le_bytes());
            b.extend_from_slice(k.as_bytes());
            b.extend_from_slice(&8u32.to_le_bytes()); // GgufValue::String
            b.extend_from_slice(&u64::try_from(v.len()).unwrap().to_le_bytes());
            b.extend_from_slice(v.as_bytes());
        }
        std::fs::write(path, b).unwrap();
    }

    fn row_with_path(path: &str) -> blazar_core::ModelRow {
        blazar_core::ModelRow {
            name: "m1".into(),
            repo: "registry.ollama.ai/library/m1".into(),
            quant: "Q4_K_M".into(),
            path: path.into(),
            bytes: 500,
            sha256: None,
            mmproj_path: None,
            components: vec![],
            shards: 1,
            arch: None,
            params: None,
            ctx_train: Some(40960),
            pulled_at: 0,
            last_used_at: 0,

            license: None,
        }
    }

    fn think_req(think: Option<bool>) -> Value {
        let mut v = serde_json::json!({"model": "m1", "messages": []});
        if let Some(t) = think {
            v["think"] = serde_json::Value::Bool(t);
        }
        v
    }

    #[test]
    fn unit__template_supports_thinking_cached__read_failure_leaves_cache_unpoisoned() {
        let tmp = tempfile::tempdir().unwrap();
        let model_dir = tmp.path().join("model");
        std::fs::create_dir_all(&model_dir).unwrap();
        // `tokenizer_config.json` exists (stat guard passes) but is a
        // DIRECTORY: the read fails with EISDIR - an unknown answer.
        let probe = model_dir.join("tokenizer_config.json");
        std::fs::create_dir_all(&probe).unwrap();
        let row = row_with_path(model_dir.to_str().unwrap());
        assert!(!template_supports_thinking_cached(&row));
        let key = probe.to_string_lossy().to_string();
        let cache = TEMPLATE_SUPPORT_CACHE.get_or_init(dashmap::DashMap::new);
        assert!(
            cache.get(&key).is_none(),
            "read failure must not cache supports=false (stat key: {key})"
        );
        // Positive control: a readable thinking template caches true.
        std::fs::remove_dir(&probe).unwrap();
        std::fs::write(&probe, r#"{"chat_template": "yes <think> here"}"#).unwrap();
        assert!(template_supports_thinking_cached(&row));
        assert!(cache.get(&key).is_some_and(|e| e.value().2.thinks));
    }

    #[test]
    fn unit__template_supports_thinking__marker_dialects() {
        assert!(template_supports_thinking(
            "{%- if enable_thinking -%}<think>"
        ));
        assert!(template_supports_thinking("{{- '<think>' -}}"));
        assert!(template_supports_thinking("{{ reasoning }}"));
        assert!(!template_supports_thinking(
            "You are a helpful assistant.<|im_end|>"
        ));
        assert!(!template_supports_thinking(""));
    }

    #[test]
    fn unit__template_thinking_toggles__names_the_variables_the_template_reads() {
        assert_eq!(
            template_thinking_toggles("{%- if enable_thinking -%}<think>"),
            &["enable_thinking"]
        );
        assert_eq!(
            template_thinking_toggles("{% if thinking %}<think>{% endif %}"),
            &["thinking"]
        );
        assert_eq!(template_thinking_toggles("<think>"), &[] as &[&str]);
        assert_eq!(
            template_thinking_toggles("{% if enable_thinking %}{% if thinking %}"),
            &["enable_thinking", "thinking"]
        );
        assert_eq!(
            template_thinking_toggles("{{ enable_thinking_label }}"),
            &[] as &[&str],
            "a longer identifier is not a mention of the toggle"
        );
    }

    #[test]
    fn unit__child_error_body__empty_choices_with_error_surfaced() {
        // The exact live failure shape: mistral.rs 200s with an empty
        // choices array and a service_unavailable error object when a
        // prompt exceeds the paged-attention batch step.
        let body = serde_json::json!({
            "id": "x",
            "choices": [],
            "error": {"message": "service_unavailable", "code": 503}
        });
        let msg = child_error_body(&body).expect("empty-choices error must surface");
        assert!(msg.contains("service_unavailable"));
        // String-typed error works too.
        let str_err = serde_json::json!({"choices": [], "error": "boom"});
        assert_eq!(child_error_body(&str_err).as_deref(), Some("boom"));
        // Normal responses and error-free empties stay None.
        assert!(child_error_body(&serde_json::json!({"choices": [{"i": 0}]})).is_none());
        assert!(child_error_body(&serde_json::json!({"choices": []})).is_none());
        assert!(child_error_body(&serde_json::json!({})).is_none());
    }

    #[test]
    fn unit__refuse_unsupported_think__gates_on_evidence_fail_open_without() {
        let tmp = tempfile::tempdir().unwrap();
        // Plain template + think:true -> teaching 400.
        let plain = tmp.path().join("plain.gguf");
        write_gguf_with_template(&plain, Some("You are a helpful assistant."));
        let resp = refuse_unsupported_think(
            &row_with_path(plain.to_str().unwrap()),
            &think_req(Some(true)),
        )
        .expect("plain template + think:true must refuse");
        assert_eq!(resp.status(), axum::http::StatusCode::BAD_REQUEST);
        // Thinking template + think:true -> pass.
        let thinker = tmp.path().join("thinker.gguf");
        write_gguf_with_template(&thinker, Some("{%- if enable_thinking -%}"));
        assert!(
            refuse_unsupported_think(
                &row_with_path(thinker.to_str().unwrap()),
                &think_req(Some(true))
            )
            .is_none()
        );
        // Template absent -> fail-open (legacy GGUFs).
        let bare = tmp.path().join("bare.gguf");
        write_gguf_with_template(&bare, None);
        assert!(
            refuse_unsupported_think(
                &row_with_path(bare.to_str().unwrap()),
                &think_req(Some(true))
            )
            .is_none()
        );
        // Unreadable path -> fail-open (safetensors lanes).
        assert!(
            refuse_unsupported_think(
                &row_with_path("/nonexistent/m1.gguf"),
                &think_req(Some(true))
            )
            .is_none()
        );
        // Gate dormant without an explicit think:true.
        assert!(
            refuse_unsupported_think(&row_with_path(plain.to_str().unwrap()), &think_req(None))
                .is_none()
        );
        assert!(
            refuse_unsupported_think(
                &row_with_path(plain.to_str().unwrap()),
                &think_req(Some(false))
            )
            .is_none()
        );
    }

    #[test]
    fn unit__default_think_off__injects_false_only_for_thinking_templates() {
        let tmp = tempfile::tempdir().unwrap();
        let thinker = tmp.path().join("thinker.gguf");
        write_gguf_with_template(&thinker, Some("{%- if enable_thinking -%}"));
        let plain = tmp.path().join("plain.gguf");
        write_gguf_with_template(&plain, Some("You are a helpful assistant."));
        let bare = tmp.path().join("bare.gguf");
        write_gguf_with_template(&bare, None);

        // Thinking template + absent think -> injected false (ollama parity).
        let mut req = think_req(None);
        default_think_off(&row_with_path(thinker.to_str().unwrap()), &mut req);
        assert_eq!(req["think"], serde_json::Value::Bool(false));
        // null think is treated as absent -> injected false.
        let mut req: Value = serde_json::json!({"model": "m1", "messages": [], "think": null});
        default_think_off(&row_with_path(thinker.to_str().unwrap()), &mut req);
        assert_eq!(req["think"], serde_json::Value::Bool(false));
        // Explicit user toggles are never touched.
        let mut req = think_req(Some(true));
        default_think_off(&row_with_path(thinker.to_str().unwrap()), &mut req);
        assert_eq!(req["think"], serde_json::Value::Bool(true));
        let mut req = think_req(Some(false));
        default_think_off(&row_with_path(thinker.to_str().unwrap()), &mut req);
        assert_eq!(req["think"], serde_json::Value::Bool(false));
        // Non-thinking template: template default (off) already correct -> untouched.
        let mut req = think_req(None);
        default_think_off(&row_with_path(plain.to_str().unwrap()), &mut req);
        assert!(req.get("think").is_none());
        // Template-less GGUF -> fail-open, no injection.
        let mut req = think_req(None);
        default_think_off(&row_with_path(bare.to_str().unwrap()), &mut req);
        assert!(req.get("think").is_none());
        // Unreadable path -> fail-open (safetensors lanes).
        let mut req = think_req(None);
        default_think_off(&row_with_path("/nonexistent/m1.gguf"), &mut req);
        assert!(req.get("think").is_none());
    }

    #[test]
    fn unit__lane_aware_think_off__config_and_lane_matrix() {
        // Explicit pins always win, both directions.
        assert!(lane_aware_think_off("off", None));
        assert!(lane_aware_think_off("off", Some("full")));
        assert!(!lane_aware_think_off("on", Some("cpu")));
        assert!(!lane_aware_think_off("on", None));
        // ""/auto = hardware-adaptive: inject only on lanes decoded at
        // the host-bandwidth multiple; full-resident and unknown lanes
        // keep model-native thinking (quality-first tie-break).
        assert!(lane_aware_think_off("", Some("cpu")));
        assert!(lane_aware_think_off("", Some("partial")));
        assert!(lane_aware_think_off("auto", Some("partial")));
        assert!(!lane_aware_think_off("", Some("full")));
        assert!(!lane_aware_think_off("auto", Some("full")));
        assert!(!lane_aware_think_off("", None));
        assert!(!lane_aware_think_off("auto", None));
        // Legacy/unknown offload labels read as unknown -> quality-first.
        assert!(!lane_aware_think_off("", Some("auto")));
    }

    #[test]
    fn unit__pull_stream_names__raw_target_includes_registry_name() {
        // Regression pin (2026-09-09 /api/pull stream starvation): events
        // publish under the registry name, the client asked by raw target.
        let names = pull_stream_names("ggml-org/Qwen3-0.6B-GGUF:Q4_K_M");
        assert!(names.contains(&"ggml-org/Qwen3-0.6B-GGUF:Q4_K_M".to_string()));
        assert!(names.contains(&"qwen3-0.6b".to_string()));
    }

    #[test]
    fn unit__parse_keep_alive_str__go_durations_and_rejects() {
        // F12/F20: ollama clients send Go-duration keep_alive strings.
        assert_eq!(parse_keep_alive_str("0"), Some(0));
        assert_eq!(parse_keep_alive_str("300"), Some(300));
        assert_eq!(parse_keep_alive_str("-1"), Some(-1));
        assert_eq!(parse_keep_alive_str("10m"), Some(600));
        assert_eq!(parse_keep_alive_str("1h30m"), Some(5400));
        assert_eq!(parse_keep_alive_str("2d"), Some(172_800));
        assert_eq!(parse_keep_alive_str("1w"), Some(604_800));
        assert_eq!(parse_keep_alive_str("abc"), None);
        assert_eq!(parse_keep_alive_str("m10"), None);
        assert_eq!(parse_keep_alive_str("1x"), None);
        assert_eq!(parse_keep_alive_str(""), None);
    }

    #[test]
    fn unit__iso__rfc3339_utc_shape() {
        // F16: ollama clients expect RFC3339 strings, not epoch ints.
        assert_eq!(iso(0), "1970-01-01T00:00:00Z");
        assert_eq!(iso(1_700_000_000), "2023-11-14T22:13:20Z");
        // day/month/year rollups land on real calendar boundaries
        assert_eq!(iso(86_399), "1970-01-01T23:59:59Z");
        assert_eq!(iso(86_400), "1970-01-02T00:00:00Z");
    }

    #[test]
    fn unit__pull_stream_names__bogus_target_keeps_raw() {
        let names = pull_stream_names("::no such repo::");
        assert_eq!(names, vec!["::no such repo::".to_string()]);
    }

    #[test]
    fn unit__pull_event_line__normalized_event_matches_raw_request_filter() {
        // The exact lane that hung: request by raw HF coordinate, events
        // arrive under the normalized registry name -> must terminate.
        let names = pull_stream_names("ggml-org/Qwen3-0.6B-GGUF:Q4_K_M");
        let (line, progress) = pull_event_line(
            &names,
            &BlazarEvent::PullProgress {
                name: "qwen3-0.6b".into(),
                downloaded: 1,
                total: 10,
            },
        );
        assert!(!progress);
        assert!(
            line.contains("\"status\":\"pulling\"") || line.contains("\"status\": \"pulling\"")
        );
        let (line, done) = pull_event_line(
            &names,
            &BlazarEvent::ModelPulled {
                name: "qwen3-0.6b".into(),
                warning: None,
            },
        );
        assert!(done);
        let v: Value = serde_json::from_str(line.trim()).unwrap();
        assert_eq!(v["status"], "success");
    }

    #[test]
    fn unit__pull_event_line__handler_failure_path_matches_raw_target() {
        // Parse/lock failures publish PullFailed under the RAW target.
        let names = pull_stream_names("ggml-org/Qwen3-0.6B-GGUF:Q4_K_M");
        let (line, done) = pull_event_line(
            &names,
            &BlazarEvent::PullFailed {
                name: "ggml-org/Qwen3-0.6B-GGUF:Q4_K_M".into(),
                error: "pull already in flight".into(),
            },
        );
        assert!(done);
        assert!(line.contains("already in flight"));
    }

    #[test]
    fn unit__pull_event_line__warning_rides_success_ndjson() {
        let (line, done) = pull_event_line(
            &["m1".to_string()],
            &BlazarEvent::ModelPulled {
                name: "m1".into(),
                warning: Some("GGUF metadata unreadable: try Q8_0".into()),
            },
        );
        assert!(done);
        let v: Value = serde_json::from_str(line.trim()).unwrap();
        assert_eq!(v["status"], "success");
        assert_eq!(v["warning"], "GGUF metadata unreadable: try Q8_0");
    }

    #[test]
    fn unit__pull_event_line__clean_pull_has_no_warning_field() {
        let (line, done) = pull_event_line(
            &["m1".to_string()],
            &BlazarEvent::ModelPulled {
                name: "m1".into(),
                warning: None,
            },
        );
        assert!(done);
        let v: Value = serde_json::from_str(line.trim()).unwrap();
        assert_eq!(v["status"], "success");
        assert!(v.get("warning").is_none());
    }

    #[test]
    fn unit__sum_child_counter__sums_samples_and_ignores_collisions() {
        // Two children merged into one scrape: sample values sum.
        let scrape = "llamacpp:prompt_tokens_cached_total 96\n\
                      # HELP llamacpp:prompt_tokens_cached_total tokens\n\
                      llamacpp:prompt_tokens_cached_total 24\n\
                      llamacpp:prompt_tokens_total 240\n\
                      llamacpp:prompt_tokens_cached_total_bucket{le=\"1\"} 7\n";
        assert_eq!(sum_child_counter(scrape, "prompt_tokens_cached_total"), 120);
        assert_eq!(sum_child_counter(scrape, "prompt_tokens_total"), 240);
        // Distinct name must not match the longer counter's lines.
        assert_eq!(
            sum_child_counter(
                "llamacpp:prompt_tokens_cached_total 5\n",
                "prompt_tokens_total"
            ),
            0
        );
        // Missing name, non-numeric sample, empty text: zero.
        assert_eq!(sum_child_counter("", "prompt_tokens_total"), 0);
        assert_eq!(sum_child_counter("llamacpp:x nan\n", "x"), 0);
    }

    #[test]
    fn unit__cache_hit_ratio__denominator_includes_cached() {
        // Pin (live 11499, 2026-09-09): upstream `prompt_tokens_total` counts
        // processed tokens EXCLUDING cached ones, so cached/processed hit
        // 2.27 > 1 on a warm sandbox. The ratio must be cached/(cached+processed).
        let ratio = cache_hit_ratio(157, 69).expect("traffic seen -> ratio");
        assert!((ratio - 157.0 / 226.0).abs() < 1e-12, "got {ratio}");
        // All-cached and all-processed extremes stay inside [0, 1].
        assert_eq!(cache_hit_ratio(100, 0), Some(1.0));
        assert_eq!(cache_hit_ratio(0, 100), Some(0.0));
        // No prompt traffic yet: no gauge.
        assert_eq!(cache_hit_ratio(0, 0), None);
    }
}
