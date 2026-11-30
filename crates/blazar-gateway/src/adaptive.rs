//! Gateway-wide adaptive inference control for normalized chat requests.
//!
//! One controller (see `adaptive::controller`) drives every lane: the
//! first attempt is the lane's existing buffered round, later calls go
//! through one transport (`adaptive::transport`) under the router's
//! plan (`adaptive::router`), the budget (`adaptive::budget`), the
//! trusted checks (`adaptive::checks`) and the request deadline. MCP
//! is optional: when selected, its independent tool-round,
//! server-timeout, and per-key authorization limits remain
//! authoritative.
//!
//! Mode resolution (v3 §1): the request header `X-Blazar-Adaptive`
//! wins over the `[adaptive]` switch, and `off` from either source
//! keeps the legacy path byte-for-byte - one header lookup and one
//! config read, nothing else.

use axum::http::HeaderMap;
use serde_json::Value;

use blazar_core::AdaptiveMode;

pub mod arithmetic;
pub mod budget;
pub mod capabilities;
pub mod checks;
pub mod code;
pub mod controller;
pub mod cost;
pub mod decompose;
pub mod eval;
pub mod ndjson;
pub mod reasoning_control;
pub mod recurse;
pub mod router;
pub mod runtime;
pub mod search;
pub mod sse;
pub mod stats;
pub mod stream_recover;
pub mod transport;
pub mod verifier;
pub(crate) const HEADER: &str = "x-blazar-adaptive";
/// Per-request budget ceilings (`X-Blazar-Adaptive-Budget`): the caller
/// may tighten the server's ceilings, never loosen them.
pub(crate) const BUDGET_HEADER: &str = "x-blazar-adaptive-budget";

/// The escalation modes a lane can run once it has entered the
/// controller. `Off` is resolved before this point: it never reaches
/// the controller.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Mode {
    Auto,
    Deep,
}

impl Mode {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Deep => "deep",
        }
    }
}

impl From<Mode> for AdaptiveMode {
    fn from(mode: Mode) -> Self {
        match mode {
            Mode::Auto => Self::Auto,
            Mode::Deep => Self::Deep,
        }
    }
}

/// The lane mode for an effective `AdaptiveMode`: `None` for `off`.
pub(crate) fn lane_mode_of(mode: AdaptiveMode) -> Option<Mode> {
    match mode {
        AdaptiveMode::Off => None,
        AdaptiveMode::Auto => Some(Mode::Auto),
        AdaptiveMode::Deep => Some(Mode::Deep),
    }
}

/// The `[adaptive]` switch as one lane sees it. An unset switch follows
/// the evidence-backed default: a local chat lane runs `auto`, a remote
/// lane stays off (its extra calls are paid tokens). An explicit value
/// is honored on every lane, and the header still wins over both.
pub(crate) fn configured_mode(configured: Option<AdaptiveMode>, remote: bool) -> AdaptiveMode {
    match configured {
        Some(mode) => mode,
        None if remote => AdaptiveMode::Off,
        None => AdaptiveMode::Auto,
    }
}

/// Whether adaptive support on this request rides on the *unset* default
/// rather than an explicit ask (header or config). The unset default must
/// never arm the adaptive runtime on a lane that structurally cannot
/// serve it - streaming-only contracts, `best_of`, recipe-rendered
/// completion lanes, PD disaggregation - so those lanes demote to the
/// legacy path instead of teaching a 400 nobody asked for. An explicit
/// `off` header reads as unset here; combined with an unset config the
/// mode is `Off` already, so the demotion is a no-op in practice.
pub(crate) fn default_armed(
    header: Option<AdaptiveMode>,
    configured: Option<AdaptiveMode>,
) -> bool {
    header.is_none_or(|mode| mode == AdaptiveMode::Off) && configured.is_none()
}

/// Resolve the opt-in header. `Ok(None)` means no header; an explicit
/// `off` is `Ok(Some(AdaptiveMode::Off))`, so the caller can let the
/// header override a configured switch with `off`.
pub(crate) fn mode_from_headers(headers: &HeaderMap) -> Result<Option<AdaptiveMode>, String> {
    let Some(raw) = headers.get(HEADER) else {
        return Ok(None);
    };
    let value = raw
        .to_str()
        .map_err(|_| format!("{HEADER} must be valid ASCII: off, auto, or deep"))?;
    match value {
        "off" => Ok(Some(AdaptiveMode::Off)),
        "auto" => Ok(Some(AdaptiveMode::Auto)),
        "deep" => Ok(Some(AdaptiveMode::Deep)),
        _ => Err(format!(
            "{HEADER} must be one of off, auto, or deep; got {value:?}"
        )),
    }
}

/// The header's opt-in for plumbing that predates the config switch:
/// an explicit `off` (like no header at all) means the legacy path.
pub(crate) fn lane_mode(headers: &HeaderMap) -> Result<Option<Mode>, String> {
    Ok(mode_from_headers(headers)?.and_then(lane_mode_of))
}

/// Whether a prompt-fit refusal should fall through into the adaptive
/// controller instead of returning to the caller. The overflow the
/// preflight gate refuses is exactly the input the decomposition stage
/// exists for: with routing on and decomposition enabled the request
/// flows on and the router draws the decomposition lead before any
/// model call, so no truncation reaches the engine. Caller tools and
/// multi-choice requests keep the refusal - they run the single legacy
/// path (router rule 1), which cannot absorb an overflow.
pub(crate) fn decompose_absorbs_refusal(
    adaptive_mode: Option<Mode>,
    decompose_enabled: bool,
    body: &serde_json::Value,
) -> bool {
    let caller_tools = body
        .get("tools")
        .and_then(serde_json::Value::as_array)
        .is_some_and(|tools| !tools.is_empty());
    let choices = body
        .get("n")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(1);
    adaptive_mode.is_some() && decompose_enabled && !caller_tools && choices <= 1
}

pub(crate) fn stamp(response: &mut axum::response::Response, receipt: Option<&str>) {
    if let Some(value) = receipt.and_then(|v| axum::http::HeaderValue::from_str(v).ok()) {
        response
            .headers_mut()
            .insert("x-blazar-adaptive-result", value);
    }
}

/// Re-stamp the search receipt after a lane rebuilds the child's
/// response around its own dialect: the controller's child carried
/// `x-blazar-adaptive-search`, the rebuild drops it, and the lane's
/// capture path feeds this. Present only when the search stage ran.
pub(crate) fn stamp_search(response: &mut axum::response::Response, receipt: Option<&str>) {
    if let Some(value) = receipt.and_then(|v| axum::http::HeaderValue::from_str(v).ok()) {
        response
            .headers_mut()
            .insert("x-blazar-adaptive-search", value);
    }
}

/// One adaptive-lane error, in the gateway's structured envelope:
/// `message` is the stable summary a client reads, `details` the
/// trigger-specific extra (which header, which stage, which ceiling)
/// that can be keyed on without parsing prose. The wire shape is the
/// lanes' `error.message` / `type` / `code` / `blazar_code` family;
/// adaptive owns this builder so `mcp::teaching_error` stops being its
/// generic error currency.
pub(crate) fn error(
    status: axum::http::StatusCode,
    message: &str,
    details: &str,
) -> axum::response::Response {
    let body = serde_json::json!({
        "error": {
            "message": message,
            "type": "blazar_error",
            "code": status.as_u16(),
            "blazar_code": crate::error_codes::generic_for_status(status.as_u16()).as_str(),
            "details": details,
        }
    });
    axum::response::Response::builder()
        .status(status)
        .header("content-type", "application/json")
        .body(axum::body::Body::from(
            serde_json::to_vec(&body).expect("a JSON error body always serializes"),
        ))
        .expect("the status and content-type are constant, valid header values")
}

/// `GET /api/adaptive/stats`: the adaptive runtime as JSON (v2 §9) -
/// the per-(model, task family) averages the learned gate reads, plus
/// the evaluator-endpoint breaker states. Model names and evaluator
/// endpoints are control-plane data, so this follows `/api/mcp`'s key
/// policy: an unscoped admin key when keys exist, the open gateway
/// otherwise. Bearer authentication itself rides the shared `/api`
/// middleware like every sibling endpoint.
pub async fn stats_api(
    axum::extract::State(state): axum::extract::State<std::sync::Arc<crate::state::AppState>>,
    key_ext: Option<axum::extract::Extension<crate::keys::KeyCtx>>,
) -> axum::response::Response {
    use axum::response::IntoResponse as _;
    if let Err((code, msg)) = crate::keys::control_plane_authorized(&state.keys, key_ext.as_deref())
    {
        return crate::error_response(code, &msg);
    }
    // A poisoned recorder lock is a failure to observe, not an empty
    // statistic: an empty list would read as "no adaptive traffic
    // ever", which is the one thing this endpoint must never claim
    // when it did not look.
    let Some(pairs) = state.adaptive_runtime.snapshot() else {
        return crate::error_response(
            500,
            "adaptive statistics are unavailable: a panic left the recorder lock poisoned",
        );
    };
    let breakers: std::collections::BTreeMap<String, Value> = state
        .adaptive_runtime
        .eval()
        .breakers()
        .into_iter()
        .map(|(endpoint, snapshot)| {
            (
                endpoint,
                serde_json::to_value(snapshot).unwrap_or_else(|_| serde_json::json!({})),
            )
        })
        .collect();
    axum::Json(serde_json::json!({
        "object": "blazar.adaptive.stats",
        "pairs": pairs,
        "breakers": breakers,
    }))
    .into_response()
}

#[allow(clippy::result_large_err)] // Admission failures use the gateway's standard Axum response.
async fn adaptive_admission_guard(
    state: &std::sync::Arc<crate::state::AppState>,
    engine: &blazar_runtime::EngineRef,
    request: &Value,
    headers: &HeaderMap,
    key: Option<&crate::keys::KeyCtx>,
) -> Result<crate::proxy::InFlightGuard, axum::response::Response> {
    // A `Value` is always serializable and the Vec writer never fails;
    // an empty admission body would silently mis-classify the request.
    let body = serde_json::to_vec(request).expect("a JSON value always serializes");
    let has_tools = request
        .get("tools")
        .and_then(Value::as_array)
        .is_some_and(|tools| !tools.is_empty());
    let class = crate::workload::classify_for(
        state,
        &engine.name,
        crate::workload::WorkloadSurface::Chat,
        has_tools,
        false,
    );
    let priority = crate::queue::Priority::from_header(
        headers
            .get("x-blazar-priority")
            .and_then(|value| value.to_str().ok()),
    );
    let deadline_ms = headers
        .get("x-blazar-deadline-ms")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<u64>().ok());
    let wfq = key.map(|key| (key.name.as_str(), key.weight));
    let exclusive = crate::proxy::exclusive_intent_bytes(state, &engine.name, &body);
    crate::proxy::admission_gate_slo(
        state,
        &engine.name,
        priority,
        class,
        deadline_ms,
        body.len(),
        wfq,
        exclusive,
    )
    .await
    .map_err(|response| *response)
}

/// The identity of the model file a lane serves: its path, size and
/// modification time, hashed into one number. A re-pull or a file swap
/// under the same lane name changes it; a restart of the same file
/// never does. Unreadable path: nothing is known, nothing changes.
pub(crate) fn engine_fingerprint(engine: &blazar_runtime::EngineRef) -> Option<u64> {
    use std::hash::{Hash, Hasher};
    let metadata = std::fs::metadata(&engine.model_path).ok()?;
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    engine.model_path.hash(&mut hasher);
    metadata.len().hash(&mut hasher);
    metadata.modified().ok().hash(&mut hasher);
    Some(hasher.finish())
}

/// Stamp what a lane serves so its learned record tracks the weights
/// actually in play. Called wherever a local engine enters the
/// adaptive path; the stamp itself is one `stat` call.
pub(crate) fn note_engine_identity(
    state: &std::sync::Arc<crate::state::AppState>,
    engine: &blazar_runtime::EngineRef,
) {
    if let Some(fingerprint) = engine_fingerprint(engine) {
        state
            .adaptive_runtime
            .note_model_identity(&engine.name, fingerprint);
    }
}

/// Run an adaptive chat task on any locally resolved Blazar engine. All
/// local rounds use the same OpenAI-compatible child chat endpoint.
///
/// The request argument is a private working copy. Intermediate drafts,
/// evaluator prompts and tool transcripts are never committed to the
/// caller's conversation store. Caller-owned tool calls remain handoffs;
/// only an authorized MCP selector can enable gateway-side tool execution.
#[allow(clippy::result_large_err)] // Axum Response is the gateway handler's error currency.
#[allow(clippy::too_many_arguments)] // the lane entry threads the request's whole context
pub(crate) async fn run_local_chat(
    state: &std::sync::Arc<crate::state::AppState>,
    engine: &blazar_runtime::EngineRef,
    openai_body: &Value,
    mode: Mode,
    ceilings: Option<budget::BudgetCeilings>,
    headers: &HeaderMap,
    key: Option<&crate::keys::KeyCtx>,
    sentinel_route: &'static str,
) -> Result<reqwest::Response, axum::response::Response> {
    let transport = transport::LocalRounds::new(state, engine, headers, key, sentinel_route);
    // The learned pair is keyed on the engine the request resolved to,
    // not on how the caller spelled the model.
    let model = engine.name.clone();
    note_engine_identity(state, engine);
    let headroom = router::headroom::snapshot(state, &engine.name);
    let outcome = controller::run(
        state,
        &transport,
        mode,
        &model,
        openai_body,
        ceilings,
        headroom,
        sentinel_route,
    )
    .await?;
    // The local lane stamps the structured-output receipt the way its
    // legacy loop did, so schema-auditing clients see the same marker.
    let so_kind = crate::proxy::structured_output_kind(Some(openai_body)).map(str::to_string);
    Ok(transport::rebuild_response(outcome, so_kind))
}

/// Adaptive execution for an explicitly configured OpenAI-compatible remote.
/// Local engines and remotes share the same controller, checks and
/// receipts; remote selection/health/affinity remain owned by Blazar's
/// existing remote forwarder.
#[allow(clippy::too_many_arguments)] // one remote dispatch; a struct would only relocate it
pub(crate) async fn run_remote_chat(
    state: &std::sync::Arc<crate::state::AppState>,
    model: &str,
    method: &axum::http::Method,
    path_query: &str,
    headers: &axum::http::HeaderMap,
    openai_body: &Value,
    mode: Mode,
    ceilings: Option<budget::BudgetCeilings>,
    sentinel_route: &'static str,
) -> axum::response::Response {
    let mut selector_body = openai_body.clone();
    let selector = match state
        .mcp
        .resolve(crate::mcp::selector_from(headers, Some(&mut selector_body)))
    {
        Ok(selector) => selector,
        Err(message) => {
            return error(
                axum::http::StatusCode::BAD_REQUEST,
                "the request's MCP selection could not be resolved",
                &message,
            );
        }
    };
    if selector.is_some() {
        return error(
            axum::http::StatusCode::BAD_REQUEST,
            "gateway MCP execution is available on local engine lanes; adaptive inference itself supports OpenAI-compatible remotes",
            "lane=remote mcp=selected",
        );
    }
    let transport = transport::RemoteRounds::new(state, model, method, path_query, headers);
    // The remote lane has no local slots to read: its own concurrency
    // limits, breaker state and key budget govern what a burst may
    // spend, so the call budget does the bounding and the receipt says
    // the admission was not applicable rather than green.
    let headroom = router::headroom::Headroom::unbounded();
    match controller::run(
        state,
        &transport,
        mode,
        model,
        openai_body,
        ceilings,
        headroom,
        sentinel_route,
    )
    .await
    {
        Ok(outcome) => transport::rebuild_axum_response(outcome),
        Err(response) => response,
    }
}

/// Per-adapter inputs shared by the normalized gateway execution entry point.
pub(crate) struct ChatExecutionContext<'a> {
    pub(crate) mcp_selector: Option<&'a str>,
    pub(crate) key: Option<&'a crate::keys::KeyCtx>,
    pub(crate) headers: &'a HeaderMap,
    /// `OpenAI` enters before the SLO gate. Anthropic and Ollama arrive with
    /// their protocol-boundary admission guard already held.
    pub(crate) acquire_slo_guard: bool,
    /// Caller-stated budget ceilings from `X-Blazar-Adaptive-Budget`,
    /// parsed and validated by the lane. `None` when the request sent
    /// none (or a lane that has no budget header yet).
    pub(crate) budget_ceilings: Option<budget::BudgetCeilings>,
    /// The client-facing lane's sentinel route tag. The controller
    /// files its records under this name, so a request that arrived
    /// through `/api/chat` is tagged `ollama-chat`, not the internal
    /// `OpenAI` shape it executes as. Defaults to `openai-chat`.
    pub(crate) sentinel_route: &'static str,
}

/// Shared protocol-adapter entry point. MCP is an optional tool provider;
/// ordinary inference uses the same controller without requiring MCP.
#[allow(clippy::result_large_err)] // Axum Response is the gateway handler's error currency.
pub(crate) async fn execute_chat(
    state: &std::sync::Arc<crate::state::AppState>,
    engine: &blazar_runtime::EngineRef,
    openai_body: &mut Value,
    mode: Mode,
    context: ChatExecutionContext<'_>,
) -> Result<reqwest::Response, axum::response::Response> {
    // The guard is held for the WHOLE adaptive request - every stage,
    // every round - and released on every path (Drop).
    let _inflight = if context.acquire_slo_guard {
        Some(
            adaptive_admission_guard(state, engine, openai_body, context.headers, context.key)
                .await?,
        )
    } else {
        None
    };
    if let Some(selector) = context.mcp_selector {
        // The mediated tool loop runs under the router's budget for
        // this request (v3 §10): the same plan the controller would
        // draw, so its tool-round and tool-call ceilings are the
        // server ceilings the caller's budget header tightened - never
        // a request-shape table. The caller's own body is what is
        // inspected here: the MCP catalog is injected inside the loop.
        let plan = controller::pre_answer_plan(
            state,
            mode,
            &engine.name,
            openai_body,
            context.budget_ceilings,
            false,
            state.adaptive_runtime.code_checker().is_some(),
            router::headroom::snapshot(state, &engine.name),
        );
        let framing = crate::mcp::AdaptiveFraming {
            mode,
            budget: plan.budget,
            budget_source: plan.budget_source,
        };
        crate::mcp::chat_via_mcp(
            state,
            engine,
            openai_body,
            selector,
            context.key,
            Some(framing),
        )
        .await
    } else {
        run_local_chat(
            state,
            engine,
            openai_body,
            mode,
            context.budget_ceilings,
            context.headers,
            context.key,
            context.sentinel_route,
        )
        .await
    }
}

#[cfg(test)]
mod tests {
    #![allow(non_snake_case)]
    use super::*;
    use serde_json::json;

    #[test]
    fn unit__engine_fingerprint__follows_the_file_not_the_clock() {
        let dir = tempfile::tempdir().expect("a scratch dir");
        let path = dir.path().join("weights.gguf");
        std::fs::write(&path, b"first bytes").expect("written");
        let engine = |path: &std::path::Path| blazar_runtime::EngineRef {
            name: "m".into(),
            key: "m".into(),
            kind: blazar_core::engine_kind::EngineKind::LlamaCpp,
            endpoint: blazar_core::Endpoint::Tcp {
                host: "127.0.0.1".into(),
                port: 1,
            },
            auth: None,
            model_path: path.display().to_string(),
        };
        let before = engine_fingerprint(&engine(&path)).expect("a fingerprint");
        assert_eq!(
            engine_fingerprint(&engine(&path)),
            Some(before),
            "the same file reads the same"
        );
        std::fs::write(&path, b"first bytes and then a re-pull").expect("rewritten");
        assert_ne!(
            engine_fingerprint(&engine(&path)),
            Some(before),
            "a swapped file gets a new fingerprint"
        );
        let missing = engine(&dir.path().join("absent.gguf"));
        assert_eq!(engine_fingerprint(&missing), None, "nothing is known");
    }

    #[test]
    fn unit__mode_from_headers__explicit_opt_in_only() {
        let mut headers = HeaderMap::new();
        assert_eq!(mode_from_headers(&headers), Ok(None));
        headers.insert(HEADER, "off".parse().unwrap());
        assert_eq!(mode_from_headers(&headers), Ok(Some(AdaptiveMode::Off)));
        headers.insert(HEADER, "auto".parse().unwrap());
        assert_eq!(mode_from_headers(&headers), Ok(Some(AdaptiveMode::Auto)));
        headers.insert(HEADER, "deep".parse().unwrap());
        assert_eq!(mode_from_headers(&headers), Ok(Some(AdaptiveMode::Deep)));
        headers.insert(HEADER, "swarm".parse().unwrap());
        assert!(mode_from_headers(&headers).is_err());
        // The lane-facing spelling treats `off` and no header alike.
        let mut headers = HeaderMap::new();
        assert_eq!(lane_mode(&headers), Ok(None));
        headers.insert(HEADER, "off".parse().unwrap());
        assert_eq!(lane_mode(&headers), Ok(None));
        headers.insert(HEADER, "deep".parse().unwrap());
        assert_eq!(lane_mode(&headers), Ok(Some(Mode::Deep)));
    }

    #[test]
    fn unit__configured_mode__unset_is_local_auto_remote_off() {
        // An explicit switch is honored on every lane, remote or not.
        assert_eq!(
            configured_mode(Some(AdaptiveMode::Deep), false),
            AdaptiveMode::Deep
        );
        assert_eq!(
            configured_mode(Some(AdaptiveMode::Off), true),
            AdaptiveMode::Off
        );
        // Unset: a local lane earns the auto default; a remote lane stays
        // legacy so an upgrade never silently buys paid tokens.
        assert_eq!(configured_mode(None, false), AdaptiveMode::Auto);
        assert_eq!(configured_mode(None, true), AdaptiveMode::Off);
    }

    #[test]
    fn unit__default_armed__only_the_unset_default_rides_the_demotion() {
        // No header and an unset config: the auto default is armed, so
        // structurally-limited lanes demote to legacy instead of a 400.
        assert!(default_armed(None, None));
        // Any explicit config ask keeps its honest errors.
        assert!(!default_armed(None, Some(AdaptiveMode::Auto)));
        assert!(!default_armed(None, Some(AdaptiveMode::Off)));
        // Any explicit header ask (including off) keeps its honest errors;
        // off-unset collapses to Off anyway, so demotion is a no-op there.
        assert!(!default_armed(Some(AdaptiveMode::Auto), None));
        assert!(!default_armed(
            Some(AdaptiveMode::Off),
            Some(AdaptiveMode::Deep)
        ));
    }

    #[tokio::test]
    async fn unit__error__carries_the_structured_envelope_with_details() {
        let response = error(
            axum::http::StatusCode::BAD_GATEWAY,
            "remote adaptive response body failed",
            "round=read transport=remote: connection reset",
        );
        assert_eq!(response.status(), axum::http::StatusCode::BAD_GATEWAY);
        let content_type = response
            .headers()
            .get("content-type")
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default();
        assert_eq!(content_type, "application/json");
        let bytes = axum::body::to_bytes(response.into_body(), 4096)
            .await
            .expect("the error body reads");
        let body: Value = serde_json::from_slice(&bytes).expect("the error body is JSON");
        assert_eq!(
            body["error"]["message"],
            json!("remote adaptive response body failed")
        );
        assert_eq!(body["error"]["type"], json!("blazar_error"));
        assert_eq!(body["error"]["blazar_code"], json!("BAD_GATEWAY"));
        assert_eq!(
            body["error"]["details"],
            json!("round=read transport=remote: connection reset")
        );
    }

    #[test]
    fn unit__usage_merge__adds_nested_token_counters() {
        let mut total = Some(json!({
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
            "prompt_tokens_details": {"cached_tokens": 2}
        }));
        let next = json!({
            "prompt_tokens": 20,
            "completion_tokens": 7,
            "total_tokens": 27,
            "prompt_tokens_details": {"cached_tokens": 3}
        });
        controller::merge_usage(&mut total, &json!({"usage": next}));
        let usage = total.expect("usage counters should be present");
        assert_eq!(usage["prompt_tokens"], 30);
        assert_eq!(usage["completion_tokens"], 12);
        assert_eq!(usage["total_tokens"], 42);
        assert_eq!(usage["prompt_tokens_details"]["cached_tokens"], 5);

        // Best-of-N sums prompt and completion tokens but may leave the
        // winner's original total_tokens untouched. Normalize after merging.
        let mut response = json!({});
        controller::patch_usage(
            &mut response,
            Some(json!({
                "prompt_tokens": 30,
                "completion_tokens": 12,
                "total_tokens": 15
            })),
        );
        assert_eq!(response["usage"]["total_tokens"], 42);
    }

    #[test]
    fn unit__decompose_absorbs_refusal__needs_mode_and_the_switch() {
        let plain = json!({"messages": [{"role": "user", "content": "hi"}]});
        // Off (or no header) keeps the refusal byte-identical.
        assert!(!decompose_absorbs_refusal(None, true, &plain));
        // The switch off keeps the refusal even in deep mode.
        assert!(!decompose_absorbs_refusal(Some(Mode::Deep), false, &plain));
        // Auto and deep both absorb once routing and decomposition are on.
        assert!(decompose_absorbs_refusal(Some(Mode::Auto), true, &plain));
        assert!(decompose_absorbs_refusal(Some(Mode::Deep), true, &plain));
    }

    #[test]
    fn unit__decompose_absorbs_refusal__tools_and_choices_keep_the_refusal() {
        // Caller tools pin the single legacy path (router rule 1).
        let with_tools = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "lookup"}}]
        });
        assert!(!decompose_absorbs_refusal(
            Some(Mode::Deep),
            true,
            &with_tools
        ));
        // An empty tools array is not a caller tool set.
        let empty_tools = json!({"messages": [{"role": "user", "content": "hi"}], "tools": []});
        assert!(decompose_absorbs_refusal(
            Some(Mode::Deep),
            true,
            &empty_tools
        ));
        // Multi-choice requests also keep the legacy path.
        let multi = json!({"messages": [{"role": "user", "content": "hi"}], "n": 3});
        assert!(!decompose_absorbs_refusal(Some(Mode::Deep), true, &multi));
    }
}
