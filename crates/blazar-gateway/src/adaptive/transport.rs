//! One transport for every adaptive model call. The controller's loop
//! is lane-agnostic: local rounds go through the normal proxy pipeline
//! (admission, usage sniffing, Sentinel), remote rounds through the
//! health-checked forwarder. Both produce the same buffered response,
//! so repair, consensus, resampling and search run identically on
//! either lane.

use std::sync::Arc;

use axum::http::HeaderMap;
use serde_json::Value;

use crate::state::AppState;

/// Bodies above this size are refused rather than buffered: a
/// controller that holds every round in memory needs one hard ceiling.
pub(crate) const MAX_ADAPTIVE_RESPONSE_BYTES: usize = 32 * 1024 * 1024;

/// One buffered model round: status, headers and body, read to the end.
#[derive(Debug)]
pub(crate) struct BufferedResponse {
    pub(crate) status: reqwest::StatusCode,
    pub(crate) headers: reqwest::header::HeaderMap,
    pub(crate) body: axum::body::Bytes,
}

/// One buffered model round, protocol-agnostic.
#[async_trait::async_trait]
pub(crate) trait ChatRound: Send + Sync {
    /// Run one OpenAI-format chat request through the lane and buffer
    /// the answer. An `Err` is a lane-level failure the caller surfaces
    /// as the gateway's error response; a non-2xx status inside the
    /// `Ok` is an upstream answer the controller judges.
    async fn round(&self, request: &Value) -> Result<BufferedResponse, axum::response::Response>;

    /// The lane's live headroom right now. `None` where the lane has no
    /// local slots to read (a remote), so the plan's width stands.
    fn live_headroom(&self) -> Option<super::router::headroom::Headroom> {
        None
    }
}

/// A lane's rounds, counted: every round that comes back is added to the
/// run's tally before the caller sees it. Wrapping the lane once around a
/// whole run charges every stage for what it issued - bursts, search
/// expansions, decomposition sub-calls - without threading a counter
/// through each of them.
pub(crate) struct CountedRounds<'a> {
    pub(crate) lane: &'a dyn ChatRound,
    pub(crate) tally: &'a super::cost::RoundTally,
}

#[async_trait::async_trait]
impl ChatRound for CountedRounds<'_> {
    async fn round(&self, request: &Value) -> Result<BufferedResponse, axum::response::Response> {
        let response = self.lane.round(request).await?;
        self.tally.add(&response.body);
        Ok(response)
    }

    fn live_headroom(&self) -> Option<super::router::headroom::Headroom> {
        self.lane.live_headroom()
    }
}

/// Sequence source for adaptive run ids: one counter per process keeps
/// every run's rounds distinguishable in the daemon log across restarts
/// (the log's own timestamps carry the restart).
static RUN_SEQUENCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The correlation id one adaptive run shares across all its rounds.
/// Internal rounds bypass the HTTP request log (they call the proxy
/// pipeline directly), so without this line nothing ties a child call to
/// the run that issued it - the exact evidence gap that left the long
/// stall autopsy blind. Shaped `ar-N` (adaptive round run).
fn new_run_id() -> String {
    let seq = RUN_SEQUENCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    format!("ar-{seq}")
}

/// Local rounds: Blazar's own proxy pipeline with the adaptive direct
/// single-flight gate, so every internal call still participates in key
/// budget reservation, usage sniffing, Sentinel and telemetry. The
/// `InFlightGuard` for the whole adaptive request is held by the caller
/// (the lane's admission), not by individual rounds.
pub(crate) struct LocalRounds<'a> {
    state: &'a Arc<AppState>,
    engine: &'a blazar_runtime::EngineRef,
    headers: &'a HeaderMap,
    key: Option<&'a crate::keys::KeyCtx>,
    run_id: String,
    /// The client-facing lane these rounds file sentinel records under.
    sentinel_route: &'static str,
}

impl<'a> LocalRounds<'a> {
    pub(crate) fn new(
        state: &'a Arc<AppState>,
        engine: &'a blazar_runtime::EngineRef,
        headers: &'a HeaderMap,
        key: Option<&'a crate::keys::KeyCtx>,
        sentinel_route: &'static str,
    ) -> Self {
        Self {
            state,
            engine,
            headers,
            key,
            run_id: new_run_id(),
            sentinel_route,
        }
    }
}

#[async_trait::async_trait]
impl ChatRound for LocalRounds<'_> {
    async fn round(&self, request: &Value) -> Result<BufferedResponse, axum::response::Response> {
        let mut child_headers = self.headers.clone();
        child_headers.remove(crate::adaptive::HEADER);
        child_headers.remove("x-blazar-mcp");
        child_headers.remove("x-blazar-adaptive-result");
        child_headers.remove("x-blazar-adaptive-budget");
        // A `Value` is always serializable and the Vec writer never
        // fails; an empty round body would silently 400 at the child.
        let body = axum::body::Bytes::from(
            serde_json::to_vec(request).expect("a JSON value always serializes"),
        );
        let began = std::time::Instant::now();
        // Intermediate drafts must not create completion metadata cards;
        // the controller persists one card for the final answer. The
        // round body's pre-parse rides along so per-request model
        // spellings (a `model+adapter` LoRA variant) reach the proxy's
        // variant stamps, exactly as a legacy forward of the same body
        // would; every other consumer keys on the resolved engine name.
        let response = crate::proxy::proxy_request(
            self.state,
            self.engine,
            &self.engine.name,
            &axum::http::Method::POST,
            "/v1/chat/completions",
            &child_headers,
            body,
            0,
            None,
            None,
            self.key.cloned(),
            Some(request.clone()),
            crate::proxy::SfGate::AdaptiveDirect,
            None,
            Some(self.sentinel_route),
        )
        .await;
        let buffered = buffer(response).await;
        // One line per internal round: the run it belongs to, the child
        // engine it hit, and how it ended. This is the correlation seam
        // between the adaptive ladder's model calls and the child
        // servers' own per-request logs.
        match &buffered {
            Ok(answer) => tracing::info!(
                run = %self.run_id,
                engine = %self.engine.name,
                status = answer.status.as_u16(),
                elapsed_ms = u64::try_from(began.elapsed().as_millis()).unwrap_or(u64::MAX),
                "adaptive_round"
            ),
            Err(failure) => {
                let status = failure.status().as_u16();
                tracing::info!(
                    run = %self.run_id,
                    engine = %self.engine.name,
                    status,
                    elapsed_ms = u64::try_from(began.elapsed().as_millis()).unwrap_or(u64::MAX),
                    "adaptive_round"
                );
            }
        }
        buffered
    }

    fn live_headroom(&self) -> Option<super::router::headroom::Headroom> {
        Some(super::router::headroom::snapshot(
            self.state,
            &self.engine.name,
        ))
    }
}

/// Remote rounds: the health-checked forwarder with selection, circuit
/// state and affinity owned by the remotes module. Charging happens on
/// the lane around the controller, exactly as it did around the
/// forward.
pub(crate) struct RemoteRounds<'a> {
    state: &'a Arc<AppState>,
    model: &'a str,
    method: &'a axum::http::Method,
    path_query: &'a str,
    headers: &'a HeaderMap,
    run_id: String,
}

impl<'a> RemoteRounds<'a> {
    pub(crate) fn new(
        state: &'a Arc<AppState>,
        model: &'a str,
        method: &'a axum::http::Method,
        path_query: &'a str,
        headers: &'a HeaderMap,
    ) -> Self {
        Self {
            state,
            model,
            method,
            path_query,
            headers,
            run_id: new_run_id(),
        }
    }
}

#[async_trait::async_trait]
impl ChatRound for RemoteRounds<'_> {
    async fn round(&self, request: &Value) -> Result<BufferedResponse, axum::response::Response> {
        let mut outbound = self.headers.clone();
        outbound.remove(crate::adaptive::HEADER);
        outbound.remove("x-blazar-mcp");
        outbound.remove("x-blazar-adaptive-budget");
        // A `Value` is always serializable and the Vec writer never
        // fails; an empty round body would silently fail at the remote.
        let bytes = serde_json::to_vec(request).expect("a JSON value always serializes");
        let began = std::time::Instant::now();
        let response = crate::remotes::forward_with_health(
            self.state,
            self.model,
            self.method,
            self.path_query,
            &outbound,
            axum::body::Bytes::from(bytes),
        )
        .await;
        tracing::info!(
            run = %self.run_id,
            remote = %self.model,
            path = %self.path_query,
            status = response.status().as_u16(),
            elapsed_ms = u64::try_from(began.elapsed().as_millis()).unwrap_or(u64::MAX),
            "adaptive_round"
        );
        let (parts, body) = response.into_parts();
        let bytes = axum::body::to_bytes(body, MAX_ADAPTIVE_RESPONSE_BYTES)
            .await
            .map_err(|error| {
                super::error(
                    axum::http::StatusCode::BAD_GATEWAY,
                    "remote adaptive response body failed",
                    &format!("round=read transport=remote: {error}"),
                )
            })?;
        let status = reqwest::StatusCode::from_u16(parts.status.as_u16())
            .unwrap_or(reqwest::StatusCode::BAD_GATEWAY);
        // Never trust provider-supplied Blazar control-plane receipts:
        // the gateway stamps its own after judging the answer.
        let mut response_headers = parts.headers;
        response_headers.remove("x-blazar-adaptive-result");
        Ok(BufferedResponse {
            status,
            headers: response_headers,
            body: bytes,
        })
    }
}

/// Buffer one local proxy response.
#[allow(clippy::result_large_err)] // Axum Response is the gateway handler's error currency.
async fn buffer(
    response: axum::response::Response,
) -> Result<BufferedResponse, axum::response::Response> {
    let (parts, body) = response.into_parts();
    let bytes = axum::body::to_bytes(body, MAX_ADAPTIVE_RESPONSE_BYTES)
        .await
        .map_err(|error| {
            super::error(
                axum::http::StatusCode::BAD_GATEWAY,
                "adaptive proxy response body failed",
                &format!("round=read transport=local: {error}"),
            )
        })?;
    let status = reqwest::StatusCode::from_u16(parts.status.as_u16())
        .unwrap_or(reqwest::StatusCode::BAD_GATEWAY);
    Ok(BufferedResponse {
        status,
        headers: parts.headers,
        body: bytes,
    })
}

/// Rebuild the local lane's `reqwest` response around the outcome:
/// the winning round's headers, both receipts, and the patched body.
pub(crate) fn rebuild_response(
    outcome: super::controller::RunOutcome,
    structured_output_kind: Option<String>,
) -> reqwest::Response {
    let mut builder = axum::http::Response::builder().status(
        axum::http::StatusCode::from_u16(outcome.response.status.as_u16())
            .unwrap_or(axum::http::StatusCode::INTERNAL_SERVER_ERROR),
    );
    for (name, value) in &outcome.response.headers {
        if name == reqwest::header::CONTENT_LENGTH
            || name == reqwest::header::TRANSFER_ENCODING
            || name == reqwest::header::CONNECTION
            || name.as_str() == "x-blazar-adaptive-result"
            || name.as_str() == "x-blazar-adaptive-search"
        {
            continue;
        }
        builder = builder.header(name, value);
    }
    builder = builder.header("x-blazar-adaptive-result", &outcome.receipt);
    if let Some(search) = &outcome.search_receipt {
        builder = builder.header("x-blazar-adaptive-search", search);
    }
    if let Some(kind) = structured_output_kind {
        builder = builder.header("x-blazar-structured-output", kind);
    }
    let http_response = builder
        .body(outcome.response.body)
        .unwrap_or_else(|_| axum::http::Response::new(axum::body::Bytes::new()));
    reqwest::Response::from(http_response)
}

/// Rebuild the remote lane's axum response around the outcome.
pub(crate) fn rebuild_axum_response(
    outcome: super::controller::RunOutcome,
) -> axum::response::Response {
    let mut builder = axum::http::Response::builder().status(
        axum::http::StatusCode::from_u16(outcome.response.status.as_u16())
            .unwrap_or(axum::http::StatusCode::INTERNAL_SERVER_ERROR),
    );
    for (name, value) in &outcome.response.headers {
        if name == reqwest::header::CONTENT_LENGTH
            || name == reqwest::header::TRANSFER_ENCODING
            || name == reqwest::header::CONNECTION
            || name.as_str() == "x-blazar-adaptive-result"
            || name.as_str() == "x-blazar-adaptive-search"
        {
            continue;
        }
        builder = builder.header(name, value);
    }
    builder = builder.header("x-blazar-adaptive-result", &outcome.receipt);
    if let Some(search) = &outcome.search_receipt {
        builder = builder.header("x-blazar-adaptive-search", search);
    }
    builder
        .body(axum::body::Body::from(outcome.response.body))
        .unwrap_or_else(|_| axum::response::Response::new(axum::body::Body::empty()))
}
