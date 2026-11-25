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

pub mod budget;
pub mod checks;
pub mod controller;
pub mod eval;
pub mod router;
pub mod runtime;
pub mod search;
pub mod sse;
pub mod stats;
pub mod transport;
pub mod verifier;
pub(crate) const HEADER: &str = "x-blazar-adaptive";
/// Per-request budget ceilings (`X-Blazar-Adaptive-Budget`): the caller
/// may tighten the server's ceilings, never loosen them.
pub(crate) const BUDGET_HEADER: &str = "x-blazar-adaptive-budget";
const MAX_TOOL_ROUNDS: usize = 6;
const MAX_TOOL_CALLS: usize = 20;
const MAX_SCHEMA_RETRIES: usize = 1;
const MAX_DEEP_SCHEMA_RETRIES: usize = 3;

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

/// Per-request execution limits. The MCP registry's configured aggregate
/// deadline and every server's configured timeout remain independent hard
/// ceilings; these limits only bound how much work the model may request.
#[derive(Clone, Debug)]
pub(crate) struct Plan {
    pub mode: Mode,
    pub complexity: u8,
    pub max_tool_rounds: usize,
    pub max_tool_calls: usize,
    pub max_schema_retries: usize,
    pub verify_schema: bool,
}

impl Plan {
    pub(crate) fn for_request(mode: Mode, request: &Value) -> Self {
        let complexity = complexity_score(request);
        let (max_tool_rounds, max_tool_calls) = match (mode, complexity) {
            (Mode::Auto, 0..=1) => (2, 4),
            (Mode::Auto, 2..=3) | (Mode::Deep, 0..=1) => (3, 8),
            (Mode::Auto, _) => (4, 12),
            (Mode::Deep, 2..=3) => (5, 16),
            (Mode::Deep, _) => (MAX_TOOL_ROUNDS, MAX_TOOL_CALLS),
        };
        let verify_schema = request
            .pointer("/response_format/json_schema/schema")
            .is_some_and(Value::is_object);
        Self {
            mode,
            complexity,
            max_tool_rounds,
            max_tool_calls,
            max_schema_retries: if verify_schema {
                if mode == Mode::Deep {
                    MAX_DEEP_SCHEMA_RETRIES
                } else {
                    MAX_SCHEMA_RETRIES
                }
            } else {
                0
            },
            verify_schema,
        }
    }

    /// Safe, low-cardinality receipt; never includes prompts, tool arguments,
    /// model reasoning, tool results, or validation details.
    pub(crate) fn receipt(
        &self,
        tool_rounds: usize,
        tool_calls: usize,
        schema_verified: Option<bool>,
        schema_retries: usize,
    ) -> String {
        let schema = match (self.verify_schema, schema_verified) {
            (false, _) => "not_requested",
            (true, Some(true)) => "pass",
            (true, Some(false)) => "fail",
            (true, None) => "not_checked",
        };
        format!(
            "mode={} complexity={} max_rounds={} max_tool_calls={} rounds={} calls={} schema={} repairs={}",
            self.mode.as_str(),
            self.complexity,
            self.max_tool_rounds,
            self.max_tool_calls,
            tool_rounds,
            tool_calls,
            schema,
            schema_retries
        )
    }
}

fn complexity_score(request: &Value) -> u8 {
    let messages = request.get("messages").and_then(Value::as_array);
    let message_count = messages.map_or(0, Vec::len);
    let message_chars = messages.map_or(0, |rows| rows.iter().map(recursive_text_len).sum());
    let text_chars = message_chars
        + request.get("input").map_or(0, recursive_text_len)
        + request.get("instructions").map_or(0, recursive_text_len);
    let tool_count = request
        .get("tools")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    let has_schema = request
        .pointer("/response_format/json_schema/schema")
        .is_some_and(Value::is_object);

    let mut score = 0_u8;
    if text_chars > 12_000 {
        score += 2;
    } else if text_chars > 3_000 {
        score += 1;
    }
    if message_count >= 8 {
        score += 1;
    }
    if tool_count >= 8 {
        score += 2;
    } else if tool_count >= 3 {
        score += 1;
    }
    if has_schema {
        score += 1;
    }
    score.min(6)
}

fn recursive_text_len(value: &Value) -> usize {
    match value {
        Value::String(text) => text.len(),
        Value::Array(items) => items.iter().map(recursive_text_len).sum(),
        Value::Object(fields) => fields.values().map(recursive_text_len).sum(),
        Value::Null | Value::Bool(_) | Value::Number(_) => 0,
    }
}

pub(crate) fn stamp(response: &mut axum::response::Response, receipt: Option<&str>) {
    if let Some(value) = receipt.and_then(|v| axum::http::HeaderValue::from_str(v).ok()) {
        response
            .headers_mut()
            .insert("x-blazar-adaptive-result", value);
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

/// Run an adaptive chat task on any locally resolved Blazar engine. All
/// local rounds use the same OpenAI-compatible child chat endpoint.
///
/// The request argument is a private working copy. Intermediate drafts,
/// evaluator prompts and tool transcripts are never committed to the
/// caller's conversation store. Caller-owned tool calls remain handoffs;
/// only an authorized MCP selector can enable gateway-side tool execution.
#[allow(clippy::result_large_err)] // Axum Response is the gateway handler's error currency.
pub(crate) async fn run_local_chat(
    state: &std::sync::Arc<crate::state::AppState>,
    engine: &blazar_runtime::EngineRef,
    openai_body: &Value,
    mode: Mode,
    ceilings: Option<budget::BudgetCeilings>,
    headers: &HeaderMap,
    key: Option<&crate::keys::KeyCtx>,
) -> Result<reqwest::Response, axum::response::Response> {
    let transport = transport::LocalRounds::new(state, engine, headers, key);
    let model = openai_body
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(&engine.name)
        .to_string();
    let headroom = router::headroom::snapshot(state, &engine.name);
    let outcome = controller::run(
        state,
        &transport,
        mode,
        &model,
        openai_body,
        ceilings,
        headroom,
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
    // spend, so the headroom is unbounded and the call budget does the
    // bounding.
    let headroom = router::headroom::derive(0, u32::MAX, 0, None, "normal");
    match controller::run(
        state,
        &transport,
        mode,
        model,
        openai_body,
        ceilings,
        headroom,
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
        crate::mcp::chat_via_mcp(
            state,
            engine,
            openai_body,
            selector,
            context.key,
            Some(mode),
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
    fn unit__auto_plan__easy_requests_get_small_budget() {
        let request = json!({
            "messages": [{"role": "user", "content": "What is 2 + 2?"}],
            "tools": [{"type": "function", "function": {"name": "lookup"}}]
        });
        let plan = Plan::for_request(Mode::Auto, &request);
        assert_eq!(plan.max_tool_rounds, 2);
        assert_eq!(plan.max_tool_calls, 4);
        assert_eq!(plan.max_schema_retries, 0);
        assert!(!plan.verify_schema);
    }

    #[test]
    fn unit__auto_plan__complex_requests_receive_more_compute() {
        let tools: Vec<Value> = (0..9)
            .map(|i| json!({"type": "function", "function": {"name": format!("tool_{i}")}}))
            .collect();
        let request = json!({
            "messages": [{"role": "user", "content": "x".repeat(13_000)}],
            "tools": tools,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"schema": {"type": "object"}}
            }
        });
        let plan = Plan::for_request(Mode::Auto, &request);
        assert_eq!(plan.max_tool_rounds, 4);
        assert_eq!(plan.max_tool_calls, 12);
        assert_eq!(plan.max_schema_retries, 1);
        assert!(plan.verify_schema);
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
    fn unit__deep_plan__hard_caps_never_exceed_constants() {
        let request = json!({
            "messages": [{"role": "user", "content": "x".repeat(20_000)}],
            "tools": (0..30).map(|i| json!({"name": format!("tool_{i}")})).collect::<Vec<_>>(),
            "response_format": {
                "type": "json_schema",
                "json_schema": {"schema": {"type": "object"}}
            }
        });
        let plan = Plan::for_request(Mode::Deep, &request);
        assert_eq!(plan.max_tool_rounds, MAX_TOOL_ROUNDS);
        assert_eq!(plan.max_tool_calls, MAX_TOOL_CALLS);
        assert!(plan.max_schema_retries <= MAX_DEEP_SCHEMA_RETRIES);
    }

    #[test]
    fn unit__receipt__contains_no_request_content() {
        let plan = Plan::for_request(
            Mode::Auto,
            &json!({
                "messages": [{"role": "user", "content": "private prompt"}]
            }),
        );
        let receipt = plan.receipt(1, 2, None, 0);
        assert!(receipt.contains("mode=auto"));
        assert!(!receipt.contains("private prompt"));
    }
}
