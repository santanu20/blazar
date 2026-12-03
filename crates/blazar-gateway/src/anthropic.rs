//! D7 - Anthropic `/v1/messages` native translate lane.
//!
//! Claude-dialect clients (Claude Code, anthropic SDKs) speak
//! `/v1/messages`: top-level `system`, content-block arrays,
//! `tool_use`/`tool_result` blocks, `stop_reason` semantics and the
//! `message_start` -> `content_block_*` -> `message_delta` `SSE` event
//! family. The engine speaks `OpenAI` chat. This module translates BOTH
//! directions locally: request -> `OpenAI` chat body, child response ->
//! Anthropic shape (`JSON` + `SSE`). Local engine only - a remote-prefixed
//! model gets a teaching error (remote fleet speaks its own dialect).

use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use futures::StreamExt;
use serde_json::{Value, json};
use std::sync::Arc;

use crate::proxy::{admission_gate_slo, child_base, ensure_with_admission};
use crate::queue::Priority;
use crate::translate::image_data_url;

/// POST /v1/messages - full Anthropic Messages API translate.
#[allow(clippy::too_many_lines)]
pub async fn messages(
    State(state): State<Arc<crate::state::AppState>>,
    key_ext: Option<axum::extract::Extension<crate::keys::KeyCtx>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let mut parsed: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => {
            return anthropic_error(400, "invalid_request_error", &format!("invalid JSON: {e}"));
        }
    };
    let mut body = body;
    let mut model = parsed
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    if model.is_empty() {
        return anthropic_error(
            400,
            "invalid_request_error",
            "missing `model` field in request body",
        );
    }
    // Model pools before the translate-lane gates: the member string
    // is what scope/admission and the local translator key off. This
    // lane translates local engines only - a pool pick that lands on a
    // remote member refuses with the pool named (same posture as a
    // directly remote-prefixed ask, one lane, one contract).
    let requested_model = model.clone();
    let wf = crate::pools::workflow_hint(&headers).map(|h| h.id);
    if let Some((effective, rewritten)) =
        crate::pools::expand_request(&state, &model, &body, wf.as_deref())
    {
        if crate::remotes::split_remote(&effective, &state.cfg()).is_some() {
            return anthropic_error(
                400,
                "invalid_request_error",
                &format!(
                    "model pool {model:?} picked remote member {effective:?} - the /v1/messages translate lane serves the local engine only; call the member directly or pin a local member"
                ),
            );
        }
        if effective != model {
            tracing::info!(target: "blazar::pools", member = %effective, "anthropic messages: pool routed to member");
            parsed["model"] = Value::String(effective.clone());
            model = effective;
            body = rewritten;
        }
    }
    if crate::remotes::split_remote(&model, &state.cfg()).is_some() {
        return anthropic_error(
            400,
            "invalid_request_error",
            "the /v1/messages translate lane serves the local engine only; \
             remote-prefixed models are not translated (their dialect is the remote's own)",
        );
    }
    // Pool attribution (see the OpenAI/ollama lanes): stamp the member
    // that actually served so the usage meter double-rows the request.
    let pool_member = (model != requested_model).then(|| model.clone());
    // Failover chains (Anthropic dialect): the translate lane serves
    // LOCAL targets only - a remote hop would need dialect re-translation
    // both ways, which this lane refuses by design (see above). Mixed
    // chains stay fully usable on the OpenAI and ollama lanes.
    if !state.failover.is_empty()
        && !headers.contains_key(crate::failover::ATTEMPT_HEADER)
        && let Some(mut attempt) = state.failover.plan(&model)
    {
        loop {
            if attempt.label.starts_with("remote:") {
                return anthropic_error(
                    400,
                    "invalid_request_error",
                    &format!(
                        "failover chain {:?} includes remote targets; the /v1/messages \
                         translate lane serves local targets only - use the chain on the \
                         OpenAI or ollama lane, or keep its targets local",
                        attempt.chain
                    ),
                );
            }
            let mut chain_headers = headers.clone();
            if let Ok(v) =
                axum::http::HeaderValue::from_str(&format!("{}:{}", attempt.chain, attempt.index))
            {
                chain_headers.insert(crate::failover::ATTEMPT_HEADER, v);
            }
            let chain_body = crate::remotes::rewrite_model(body.clone(), &attempt.serve_model);
            let mut resp = Box::pin(messages(
                axum::extract::State(state.clone()),
                key_ext.clone(),
                chain_headers,
                chain_body,
            ))
            .await;
            if crate::failover::escalate_response(&mut resp).await {
                if let Some(sw) = state.failover.record_failure(&model, attempt.index) {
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
            } else if let Some((from, to)) = state.failover.record_success(&model, attempt.index) {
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
    // F46: the Anthropic schema makes `max_tokens` REQUIRED - accepting
    // requests without an output cap lets a reasoning model burn the
    // whole context before the client learns anything.
    if parsed.get("max_tokens").and_then(Value::as_u64).is_none() {
        return anthropic_error(
            400,
            "invalid_request_error",
            "max_tokens is required and must be a non-negative integer",
        );
    }
    let stream = parsed
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if let Err(msg) = validate_cache_hints(&parsed) {
        return anthropic_error(400, "invalid_request_error", &msg);
    }
    let mut openai_body = match translate_request(&parsed, stream) {
        Ok(b) => b,
        Err(msg) => return anthropic_error(400, "invalid_request_error", &msg),
    };
    // Best-of-N fan-out knob (blazar extension): header is the
    // dialect-universal spelling, body field tolerated. Non-streaming
    // only: a winner cannot be judged before completion.
    let best_of = match crate::bestof::resolve_best_of(&headers, parsed.get("best_of")) {
        Ok(n) => n,
        Err(msg) => return anthropic_error(400, "invalid_request_error", &msg),
    };
    if best_of.is_some() && stream {
        return anthropic_error(
            400,
            "invalid_request_error",
            "best_of requires stream=false - a winner cannot be judged before completion",
        );
    }
    // Gateway-wide adaptive inference (v3 §1): the request header wins
    // over the `[adaptive]` switch, and `off` from either source keeps
    // the legacy path byte-for-byte - one header lookup and one config
    // read, nothing else.
    let header_mode = match crate::adaptive::mode_from_headers(&headers) {
        Ok(mode) => mode,
        Err(msg) => return anthropic_error(400, "invalid_request_error", &msg),
    };
    let effective_mode = crate::adaptive::router::effective_mode(
        header_mode,
        // This lane serves local engines only (remote-prefixed asks are
        // refused before this point), so an unset `[adaptive]` switch
        // resolves to the local default: `auto`.
        crate::adaptive::configured_mode(state.cfg().adaptive.mode, false),
    );
    let mut adaptive_mode = crate::adaptive::lane_mode_of(effective_mode);
    // The unset default never arms a lane that structurally cannot serve
    // it: this lane's adaptive runtime is buffered-only and cannot share
    // a request with `best_of`. Demote to the legacy path; an explicit
    // ask keeps the honest 400s below.
    adaptive_mode = if adaptive_mode.is_some()
        && (stream || best_of.is_some())
        && crate::adaptive::default_armed(header_mode, state.cfg().adaptive.mode)
    {
        None
    } else {
        adaptive_mode
    };
    // The caller's budget ceilings may only tighten the server's; a
    // malformed header is a 400 before any admission is spent (the
    // admission below deliberately runs after validation).
    let budget_ceilings = if adaptive_mode.is_some() {
        match headers
            .get(crate::adaptive::BUDGET_HEADER)
            .and_then(|value| value.to_str().ok())
        {
            None => None,
            Some(raw) => match crate::adaptive::budget::parse_budget_header(raw) {
                Ok(ceilings) => Some(ceilings),
                Err(msg) => return anthropic_error(400, "invalid_request_error", &msg),
            },
        }
    } else {
        None
    };
    if adaptive_mode.is_some() && best_of.is_some() {
        return anthropic_error(
            400,
            "invalid_request_error",
            "X-Blazar-Adaptive and best_of cannot be combined; adaptive mode selects its own bounded strategy",
        );
    }
    if adaptive_mode.is_some() && stream {
        return anthropic_error(
            400,
            "invalid_request_error",
            "X-Blazar-Adaptive requires stream:false; the adaptive runtime uses buffered execution",
        );
    }
    // F53 + BLZ-3: atomic admission AFTER validation so 400s consume
    // no budget, with the gates and the charge in one lock step.
    if let Some(key) = key_ext.as_ref().map(|axum::extract::Extension(k)| k)
        && let Some(entry) = state.keys.entry(&key.name)
        && let Err(rej) = state.keys.admit(&entry, &model)
    {
        return rej.to_response();
    }
    // Strict token-budget lane (`reserve_budgets`): hold the completion
    // ceiling (`max_tokens`, else the configured default; a best-of-N
    // fan scales it by the candidate count) before generation. Settles
    // from the child's raw usage below - both the streaming tap and
    // the buffered parse. This lane previously had NO token accounting
    // at all (rpm/request counts only), which the reservation lane
    // makes structurally impossible to repeat: budget keys now always
    // carry a sniffer or a settlement here.
    let mut anthropic_lease = None;
    if state.cfg().reserve_budgets
        && let Some(key) = key_ext.as_ref().map(|axum::extract::Extension(k)| k)
        && let Some(entry) = state.keys.entry(&key.name)
    {
        let base = crate::keys::completion_ceiling(&parsed, state.cfg().reserve_default_tokens);
        let estimate = base.saturating_mul(best_of.filter(|n| *n >= 2).unwrap_or(1));
        match state.keys.reserve(&entry, estimate) {
            Ok(l) => anthropic_lease = l,
            Err(rej) => return rej.to_response(),
        }
    }
    if let Some(err) = state.sentinel.strict_tool_def_error_cached(&openai_body) {
        return anthropic_error(
            400,
            "invalid_request_error",
            &format!("invalid tools: {err}"),
        );
    }
    let eff = crate::preflight::admission_ctx(&state, &model);
    // With routing and decomposition on, an overflow the gate refuses
    // falls through into the adaptive controller (its decomposition
    // lead runs before any model call). Stream and best-of-N requests
    // were already refused above, so only buffered adaptive traffic
    // reaches this absorption; an absorbed overflow is not rechecked
    // either, because the recheck would refuse it again.
    // A cold model with a straddling estimate is counted exactly once
    // loaded (right after the admission below).
    let recheck_prompt = if crate::adaptive::decompose_absorbs_refusal(
        adaptive_mode,
        state.cfg().adaptive.decompose,
        &openai_body,
    ) {
        false
    } else {
        match crate::preflight::enforce_prompt_fits(&state, &model, &openai_body, eff, None).await {
            Ok(needed) => needed,
            Err(resp) => return *resp,
        }
    };
    let priority = Priority::from_header(
        headers
            .get("x-blazar-priority")
            .and_then(|v| v.to_str().ok()),
    );
    let prefix = crate::proxy::affinity_hash_bytes(
        &serde_json::to_vec(&openai_body).unwrap_or_else(|_| body.to_vec()),
    );
    let class = crate::workload::classify_for(
        &state,
        &model,
        crate::workload::WorkloadSurface::Chat,
        openai_body
            .get("tools")
            .is_some_and(serde_json::Value::is_array),
        false,
    );
    // Request-scope clock for the local service EWMA (both branches).
    let served_t0 = std::time::Instant::now();
    let (engine, _load_ms) = match ensure_with_admission(
        &state,
        &model,
        priority,
        class,
        prefix,
        crate::proxy::body_needs_vision(&openai_body, false),
        false, // text surface: diffusion rows teach the images lane
        false,
        true, // messages: generation surface (llama.cpp variant ride)
    )
    .await
    {
        Ok(ok) => ok,
        Err(resp) => return *resp,
    };
    if recheck_prompt
        && let Err(resp) =
            crate::preflight::recheck_prompt_fits(&state, &model, &openai_body, &engine, None).await
    {
        return *resp;
    }
    // llama.cpp LoRA-variant ride (see proxy.rs::llamacpp_variant_lora):
    // `base+adapter` on the resident base child carries the per-request
    // `lora` field and the engine's own model name in the translated
    // OpenAI body. Teaching surfaces as 502 upstream_error - never a
    // silent fall back to base weights.
    match crate::proxy::llamacpp_variant_lora(&state, &engine, Some(&model)).await {
        Some(Ok(pairs)) => {
            crate::proxy::set_child_lora(&mut openai_body, &pairs);
            crate::proxy::set_child_model(&mut openai_body, &engine.name);
        }
        Some(Err(teach)) => return anthropic_error(502, "api_error", &teach),
        None => {}
    }
    let key_name = engine.name.clone();
    state.sup.note_prefix_hit(&key_name);
    // Think-dialect bridge for mistral.rs children (see proxy.rs): the
    // translated body speaks the kwargs dialect, which mistral.rs ignores
    // - mirror the think state into the top-level fields it reads.
    crate::proxy::normalize_think_in_value(engine.kind, &mut openai_body);
    let deadline_ms = headers
        .get("x-blazar-deadline-ms")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok());
    let guard = match admission_gate_slo(
        &state,
        &key_name,
        priority,
        class,
        deadline_ms,
        body.len(),
        key_ext
            .as_ref()
            .map(|axum::extract::Extension(k)| (k.name.as_str(), k.weight)),
        // Anthropic bodies carry temperature but no seed - nothing to
        // reproduce, exclusivity never applies on this surface.
        false,
    )
    .await
    {
        Ok(g) => g,
        Err(resp) => return *resp,
    };
    let url = format!("{}/v1/chat/completions", child_base(&engine.endpoint));
    // Gateway-mediated MCP tools (opt-in via `mcp` body field or
    // `x-blazar-mcp` header). The loop is buffered this release, so a
    // streaming request that opts in is taught the constraint instead
    // of silently degrading.
    let mcp_sel = match state
        .mcp
        .resolve(crate::mcp::selector_read(&headers, &parsed))
    {
        Err(msg) => return anthropic_error(400, "invalid_request_error", &msg),
        Ok(sel) => sel,
    };
    if stream && mcp_sel.is_some() {
        return anthropic_error(
            400,
            "invalid_request_error",
            "MCP execution requires stream:false - the gateway mediates buffered execution rounds",
        );
    }
    // F44: pooled client (10-min total timeout) instead of a per-request
    // build - same transport every other child lane uses (socket-pinned
    // for unix children).
    let client = crate::state::child_client(&state, &engine.endpoint);
    let send = crate::proxy::child_auth(
        client
            .post(&url)
            .header("content-type", "application/json")
            .body(serde_json::to_vec(&openai_body).unwrap_or_default()),
        &engine,
    );
    if stream {
        let resp = match send.send().await {
            Ok(r) => r,
            Err(e) => return anthropic_error(502, "api_error", &format!("engine: {e}")),
        };
        // F45: a non-2xx child body is a JSON error, not an SSE stream -
        // surfacing it as 200+empty-events hangs clients. Translate the
        // status instead of framing the error bytes as events.
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            let detail = serde_json::from_str::<serde_json::Value>(&body)
                .ok()
                .and_then(|v| v["error"]["message"].as_str().map(str::to_string))
                .unwrap_or_else(|| body.chars().take(200).collect());
            return anthropic_error(502, "api_error", &format!("engine {status}: {detail}"));
        }
        let id = format!("msg_{}", unique_suffix());
        let model_label = model.clone();
        // Token accounting rides the RAW child chunks (openai dialect
        // in the SSE frames - the translated anthropic events carry a
        // different shape the sniffer does not parse): constructed only
        // when the key carries budgets, exactly like the proxy lanes.
        // Frame counting is on: this leg always streams SSE, and a
        // child that never emits a usage chunk still settles budgets
        // from the observed token frames.
        let budget_sniffer = key_ext
            .as_ref()
            .map(|axum::extract::Extension(k)| k.name.clone())
            .and_then(|name| state.keys.entry(&name))
            .filter(|e| e.tpm > 0 || e.daily_tokens > 0)
            .map(|e| crate::keys::UsageSniffer::new(&e.name).with_frame_counting(true));
        let child_stream = if budget_sniffer.is_some() || anthropic_lease.is_some() {
            futures::StreamExt::boxed(crate::keys::tap_usage(
                resp.bytes_stream(),
                budget_sniffer,
                std::sync::Arc::clone(&state.keys),
                anthropic_lease,
                Some(crate::keys::LocalServiceStamp::from_started(
                    std::sync::Arc::clone(&state.service_ewma_local),
                    &engine.name,
                    served_t0,
                )),
            ))
        } else {
            // Keyless traffic still feeds the local service EWMA
            // (stamp-only tap).
            futures::StreamExt::boxed(crate::keys::tap_usage(
                resp.bytes_stream(),
                None,
                std::sync::Arc::clone(&state.keys),
                None,
                Some(crate::keys::LocalServiceStamp::from_started(
                    std::sync::Arc::clone(&state.service_ewma_local),
                    &engine.name,
                    served_t0,
                )),
            ))
        };
        let events = anthropic_sse_stream(child_stream, StreamState::new(&id, &model_label), guard);
        let mut resp = Response::builder()
            .status(StatusCode::OK)
            .header("content-type", "text/event-stream")
            .body(Body::from_stream(events))
            .unwrap_or_else(|e| anthropic_error(500, "api_error", &format!("stream: {e}")));
        if let Some(member) = &pool_member
            && let Ok(v) = axum::http::HeaderValue::from_str(member)
        {
            resp.headers_mut()
                .insert(crate::pools::EFFECTIVE_MODEL_HEADER, v);
        }
        return resp;
    }
    // Best-of-N: judge N candidates on the translated child body, return
    // the winner as a normal child response (usage summed across
    // candidates). Skip/Degraded (knob off, guard collapse, first-copy
    // transport failure) falls through to the single-send path below; a
    // guard degrade still stamps the reason header.
    let mut bestof_hdr: Option<String> = None;
    // MCP receipt survives the dialect rebuild via this capture (see
    // `mcp::stamp`).
    let mut mcp_hdr: Option<String> = None;
    let mut adaptive_hdr: Option<String> = None;
    // The search receipt rides the same capture as the result receipt:
    // the translation below rebuilds the response in the anthropic
    // dialect, so the controller's headers must be re-stamped at each
    // return (see `adaptive::stamp_search`).
    let mut adaptive_search_hdr: Option<String> = None;
    // A2: wall anchor for the decode-throughput observation below -
    // predates both the fan and the single send. Also the D5
    // class-routing anchor: the guard is held from here through the
    // note, so both live counts include this request (`others_peak`).
    let t0 = std::time::Instant::now();
    let entry_live = state.sup.model_live_streams(&model);
    let fan = if let Some(want) = best_of.filter(|n| *n >= 2) {
        crate::bestof::fan_out(
            &state,
            &engine,
            &url,
            &serde_json::to_vec(&openai_body).unwrap_or_default(),
            want,
        )
        .await
    } else {
        crate::bestof::FanOut::Skip
    };
    if let crate::bestof::FanOut::Degraded(h) = &fan {
        bestof_hdr = Some(h.clone());
    }
    // MCP mediation takes precedence over the fan on the requests that
    // opt in (the loop owns every child round; judging candidates on
    // top would double-call the engine).
    let adaptive_child = if let Some(mode) = adaptive_mode {
        match crate::adaptive::execute_chat(
            &state,
            &engine,
            &mut openai_body,
            mode,
            crate::adaptive::ChatExecutionContext {
                mcp_selector: mcp_sel.as_deref(),
                key: key_ext.as_deref(),
                headers: &headers,
                acquire_slo_guard: false,
                budget_ceilings,
                // No anthropic route tag exists in the sentinel's
                // vocabulary yet; the internal execution shape is what
                // these records have always been keyed under.
                sentinel_route: "openai-chat",
            },
        )
        .await
        {
            Ok(child) => Some(child),
            Err(resp) => return resp,
        }
    } else if let Some(sel) = &mcp_sel {
        match crate::mcp::chat_via_mcp(
            &state,
            &engine,
            &mut openai_body,
            sel,
            key_ext.as_deref(),
            None,
        )
        .await
        {
            Ok(child) => Some(child),
            Err(resp) => return resp,
        }
    } else {
        None
    };
    let resp = match adaptive_child {
        Some(child) => {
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
                bestof_hdr = Some(outcome.hdr);
                outcome.resp
            }
            _ => match send.send().await {
                Ok(r) => r,
                Err(e) => return anthropic_error(502, "api_error", &format!("engine: {e}")),
            },
        },
    };
    let status = resp.status();
    let bytes = match resp.bytes().await {
        Ok(b) => b,
        Err(e) => return anthropic_error(502, "api_error", &format!("engine: {e}")),
    };
    // Unparseable child body: the strict-lane lease drops here
    // -> full release (nothing sniffable was generated). The
    // receipts still ride out: an adaptive child reached here
    // with a body the controller already judged unparseable,
    // and a receipt that vanishes on the last hop would hide
    // the stop reason from the client.
    let Ok(openai) = serde_json::from_slice::<Value>(&bytes) else {
        let mut r = anthropic_error(
            status.as_u16(),
            "api_error",
            &String::from_utf8_lossy(&bytes[..bytes.len().min(400)]),
        );
        crate::adaptive::stamp(&mut r, adaptive_hdr.as_deref());
        crate::adaptive::stamp_search(&mut r, adaptive_search_hdr.as_deref());
        return r;
    };
    // Token accounting for the buffered lane (gap fix): charge the
    // child's reported usage - error bodies carry none and settle to
    // zero. The strict-lane reservation settles through the same
    // numbers; best-of fans and MCP loops arrive here with usage
    // already summed by their builders.
    if let Some(key) = key_ext.as_ref().map(|axum::extract::Extension(k)| k) {
        let total = openai
            .pointer("/usage/prompt_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            .saturating_add(
                openai
                    .pointer("/usage/completion_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(0),
            );
        match anthropic_lease.take() {
            Some(l) => l.settle(total),
            None => state.keys.charge_tokens(&key.name, total),
        }
    }
    if !status.is_success() {
        let mut msg = openai
            .pointer("/error/message")
            .and_then(Value::as_str)
            .unwrap_or("engine error")
            .to_string();
        // Constraint-pinned chat failure: append the pin + workaround
        // teaching (signature-gated; see proxy::constraint_chat_failure_text).
        if let Some(teach) = crate::proxy::constraint_chat_failure_teaching(&state, &model, &msg) {
            msg = format!("{msg} - {teach}");
        }
        let mut r = anthropic_error(status.as_u16(), "api_error", &msg);
        crate::bestof::stamp(&mut r, bestof_hdr.as_deref());
        crate::mcp::stamp(&mut r, mcp_hdr.as_deref());
        crate::adaptive::stamp(&mut r, adaptive_hdr.as_deref());
        crate::adaptive::stamp_search(&mut r, adaptive_search_hdr.as_deref());
        return r;
    }
    let translated = translate_response(&openai, &model);
    // Local service-time probe (buffered lane): measures the full
    // round trip from t0, stamps on scope drop when the response
    // hands off complete.
    let _service = crate::keys::LocalServiceStamp::from_started(
        std::sync::Arc::clone(&state.service_ewma_local),
        &engine.name,
        served_t0,
    );
    // A2: blend the completion's decode rate into the model's EWMA.
    if let Some(n) = openai
        .pointer("/usage/completion_tokens")
        .and_then(Value::as_u64)
    {
        state.sup.note_model_throughput(
            &model,
            n,
            t0.elapsed().as_secs_f64(),
            crate::proxy::others_peak(entry_live, state.sup.model_live_streams(&model)),
        );
    }
    let mut resp = (StatusCode::OK, axum::Json(translated)).into_response();
    crate::bestof::stamp(&mut resp, bestof_hdr.as_deref());
    crate::mcp::stamp(&mut resp, mcp_hdr.as_deref());
    crate::adaptive::stamp(&mut resp, adaptive_hdr.as_deref());
    crate::adaptive::stamp_search(&mut resp, adaptive_search_hdr.as_deref());
    if let Some(member) = &pool_member
        && let Ok(v) = axum::http::HeaderValue::from_str(member)
    {
        resp.headers_mut()
            .insert(crate::pools::EFFECTIVE_MODEL_HEADER, v);
    }
    resp
}

/// POST `/v1/messages/count_tokens` - Anthropic counting over `/tokenize`.
pub async fn count_tokens(
    State(state): State<Arc<crate::state::AppState>>,
    axum::extract::Extension(trace): axum::extract::Extension<crate::TraceId>,
    headers: HeaderMap,
    key_ext: Option<axum::extract::Extension<crate::keys::KeyCtx>>,
    body: Bytes,
) -> Response {
    tracing::debug!(target: "blazar::anthropic", trace = %trace.0, "count_tokens");
    let _ = &headers;
    let parsed: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => {
            return anthropic_error(400, "invalid_request_error", &format!("invalid JSON: {e}"));
        }
    };
    let model = parsed
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    if model.is_empty() {
        return anthropic_error(400, "invalid_request_error", "missing `model` field");
    }
    // Model pools, same seam as /v1/messages: count what would serve.
    // Remote picks refuse (this lane tokenizes the local engine only).
    let model = match crate::pools::expand(&state, &model) {
        Some(effective) if crate::remotes::split_remote(&effective, &state.cfg()).is_none() => {
            effective
        }
        Some(effective) => {
            return anthropic_error(
                400,
                "invalid_request_error",
                &format!(
                    "model pool {model:?} picked remote member {effective:?} - count_tokens serves the local engine only; call the member directly"
                ),
            );
        }
        None => model,
    };
    if let Err(msg) = validate_cache_hints(&parsed) {
        return anthropic_error(400, "invalid_request_error", &msg);
    }
    // F48: tokenizing a model SP loads it - scoped keys must not spawn
    // outside their scope through this lane.
    if let Some(key) = key_ext.as_ref().map(|axum::extract::Extension(k)| k)
        && let Some(entry) = state.keys.entry(&key.name)
        && let Err(rej) = state.keys.admit(&entry, &model)
    {
        return rej.to_response();
    }
    let mut text = String::new();
    if let Some(sys) = parsed.get("system")
        && let Some(s) = system_to_text(sys)
    {
        text.push_str(&s);
        text.push_str("\n\n");
    }
    if let Some(msgs) = parsed.get("messages").and_then(Value::as_array) {
        for m in msgs {
            if let Some(content) = m.get("content") {
                text.push_str(&content_to_text(content));
                text.push('\n');
            }
        }
    }
    let (engine, _) = match ensure_with_admission(
        &state,
        &model,
        Priority::Normal,
        crate::queue::WorkClass::Interactive,
        None,
        false,
        false, // text surface: diffusion rows teach the images lane
        false,
        true, // count_tokens: chat-parity generation surface
    )
    .await
    {
        Ok(ok) => ok,
        Err(resp) => return *resp,
    };
    let url = format!("{}/tokenize", child_base(&engine.endpoint));
    // F44: pooled client - the old bare `Client::new()` had NO timeout,
    // so a dead child hung the count_tokens lane forever (socket-pinned
    // for unix children).
    let client = crate::state::child_client(&state, &engine.endpoint);
    let resp = match crate::proxy::child_auth(client.post(&url), &engine)
        .json(&json!({"content": text}))
        .send()
        .await
    {
        Ok(r) => r,
        Err(e) => return anthropic_error(502, "api_error", &format!("engine: {e}")),
    };
    let v: Value = match resp.json().await {
        Ok(v) => v,
        Err(e) => return anthropic_error(502, "api_error", &format!("engine: {e}")),
    };
    let n = v
        .get("tokens")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    (StatusCode::OK, axum::Json(json!({"input_tokens": n}))).into_response()
}

// ---------- request direction ----------

/// Anthropic Messages body -> `OpenAI` chat body. `stream` is forced onto
/// the translated body; callers add `stream_options` themselves.
pub fn translate_request(v: &Value, stream: bool) -> Result<Value, String> {
    let mut out = json!({"model": v.get("model").and_then(Value::as_str).unwrap_or_default()});
    let obj = v
        .as_object()
        .ok_or_else(|| "request body must be a JSON object".to_string())?;
    let mut messages: Vec<Value> = Vec::new();
    if let Some(sys) = obj.get("system")
        && let Some(text) = system_to_text(sys)
    {
        messages.push(json!({"role": "system", "content": text}));
    }
    let msgs = obj
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| "missing `messages` array".to_string())?;
    for m in msgs {
        let role = m.get("role").and_then(Value::as_str).unwrap_or("user");
        let content = m.get("content").unwrap_or(&Value::Null);
        translate_message(role, content, &mut messages)?;
    }
    out["messages"] = json!(messages);
    if let Some(mt) = obj.get("max_tokens").and_then(Value::as_u64) {
        out["max_tokens"] = json!(mt);
    }
    for key in ["temperature", "top_p"] {
        if let Some(x) = obj.get(key)
            && !x.is_null()
        {
            out[key] = x.clone();
        }
    }
    if let Some(stops) = obj.get("stop_sequences").and_then(Value::as_array) {
        let seqs: Vec<&str> = stops.iter().filter_map(Value::as_str).collect();
        if !seqs.is_empty() {
            out["stop"] = json!(seqs);
        }
    }
    if let Some(tools) = obj.get("tools").and_then(Value::as_array) {
        let mapped: Vec<Value> = tools
            .iter()
            .filter_map(|t| {
                let name = t.get("name")?.as_str()?;
                let desc = t.get("description").and_then(Value::as_str).unwrap_or("");
                let schema = t.get("input_schema").cloned().unwrap_or(json!({}));
                Some(json!({
                    "type": "function",
                    "function": {"name": name, "description": desc, "parameters": schema}
                }))
            })
            .collect();
        if !mapped.is_empty() {
            out["tools"] = json!(mapped);
            if let Some(choice) = obj.get("tool_choice") {
                out["tool_choice"] = translate_tool_choice(choice)?;
            }
        }
    }
    // Thinking budget (Anthropic `thinking` block -> engine template
    // kwargs): `max_tokens` is REQUIRED on this API and must exceed the
    // thinking budget - the spec's own constraint, enforced here so the
    // child never sees an impossible split. `enabled` without a budget is
    // tolerated (flags only): the template decides how much to think.
    if let Some(thinking) = obj.get("thinking") {
        let enabled = thinking.get("type").and_then(Value::as_str) == Some("enabled");
        let budget = thinking.get("budget_tokens").and_then(Value::as_u64);
        let mut kwargs = json!({"thinking": enabled, "enable_thinking": enabled});
        if enabled && budget.is_some_and(|b| b > 0) {
            let b = budget.unwrap_or_default();
            if let Some(mt) = out.get("max_tokens").and_then(Value::as_u64)
                && b >= mt
            {
                return Err(format!(
                    "max_tokens must be greater than thinking.budget_tokens (got max_tokens {mt}, budget_tokens {b})"
                ));
            }
            kwargs["thinking_budget"] = json!(b);
        }
        out["chat_template_kwargs"] = kwargs;
    }
    out["stream"] = json!(stream);
    if stream {
        out["stream_options"] = json!({"include_usage": true});
    }
    Ok(out)
}

/// Validate Anthropic prompt-cache hints (`cache_control` markers) at the
/// plane edge, before admission bills anything. Local engines prefix-cache
/// automatically, so a well-formed marker is an accepted no-op whose effect
/// surfaces in the response usage (`cache_read_input_tokens` maps the
/// child's `prompt_tokens_details.cached_tokens`); garbage, however, must
/// fail loudly with the offending JSON path - exactly like the upstream
/// API - instead of being silently dropped by block translation. Spec
/// shape: `{"type": "ephemeral"}` with an optional `"ttl"` of `"5m"` or
/// `"1h"`.
fn validate_cache_hints(v: &Value) -> Result<(), String> {
    let obj = v.as_object().ok_or("request body must be a JSON object")?;
    if let Some(sys) = obj.get("system").and_then(Value::as_array) {
        for (i, b) in sys.iter().enumerate() {
            check_block_cache_control(b, &format!("system[{i}]"))?;
        }
    }
    if let Some(msgs) = obj.get("messages").and_then(Value::as_array) {
        for (mi, m) in msgs.iter().enumerate() {
            let Some(blocks) = m.get("content").and_then(Value::as_array) else {
                continue;
            };
            for (bi, b) in blocks.iter().enumerate() {
                let path = format!("messages[{mi}].content[{bi}]");
                check_block_cache_control(b, &path)?;
                // tool_result blocks nest their own content blocks.
                if b.get("type").and_then(Value::as_str) == Some("tool_result")
                    && let Some(inner) = b.get("content").and_then(Value::as_array)
                {
                    for (ci, c) in inner.iter().enumerate() {
                        check_block_cache_control(c, &format!("{path}.content[{ci}]"))?;
                    }
                }
            }
        }
    }
    if let Some(tools) = obj.get("tools").and_then(Value::as_array) {
        for (i, t) in tools.iter().enumerate() {
            check_block_cache_control(t, &format!("tools[{i}]"))?;
        }
    }
    Ok(())
}

/// One block/tool entry: absent `cache_control` is fine; present must be
/// the ephemeral marker with a valid optional ttl.
fn check_block_cache_control(block: &Value, path: &str) -> Result<(), String> {
    let Some(cc) = block.get("cache_control") else {
        return Ok(());
    };
    if !cc.is_object() {
        return Err(format!("{path}.cache_control must be an object"));
    }
    if cc.get("type").and_then(Value::as_str) != Some("ephemeral") {
        return Err(format!(
            "{path}.cache_control.type must be \"ephemeral\" (local engines \
             prefix-cache automatically, so markers are accepted no-ops - \
             but their shape must match the API)"
        ));
    }
    if let Some(ttl) = cc.get("ttl")
        && !ttl.as_str().is_some_and(|t| t == "5m" || t == "1h")
    {
        return Err(format!("{path}.cache_control.ttl must be \"5m\" or \"1h\""));
    }
    Ok(())
}

fn translate_tool_choice(choice: &Value) -> Result<Value, String> {
    match choice.get("type").and_then(Value::as_str) {
        Some("any") => Ok(json!("required")),
        // Forced-tool is the Anthropic mechanism for schema-bound output
        // (the dialect has no response_format); the spec requires `name`
        // here, so a nameless forcing is rejected at the boundary instead
        // of forwarding a garbage empty function name to the child.
        Some("tool") => {
            let name = choice
                .get("name")
                .and_then(Value::as_str)
                .filter(|n| !n.is_empty())
                .ok_or_else(|| {
                    "tool_choice.type = \"tool\" requires a non-empty tool_choice.name naming \
                     one of the request's tools"
                        .to_string()
                })?;
            Ok(json!({"type": "function", "function": {"name": name}}))
        }
        _ => Ok(json!("auto")),
    }
}

fn system_to_text(sys: &Value) -> Option<String> {
    match sys {
        Value::String(s) => Some(s.clone()),
        Value::Array(blocks) => {
            let parts: Vec<String> = blocks
                .iter()
                .filter_map(|b| b.get("text").and_then(Value::as_str).map(str::to_string))
                .collect();
            if parts.is_empty() {
                None
            } else {
                Some(parts.join("\n\n"))
            }
        }
        _ => None,
    }
}

/// One Anthropic message (string or block array) -> one or more `OpenAI`
/// messages. `tool_result` blocks become standalone `OpenAI` `tool`
/// messages; assistant `tool_use` blocks fold into `tool_calls`.
fn translate_message(role: &str, content: &Value, out: &mut Vec<Value>) -> Result<(), String> {
    if content.is_string() || content.is_null() {
        out.push(json!({"role": role, "content": content}));
        return Ok(());
    }
    let blocks = content
        .as_array()
        .ok_or_else(|| "message.content must be a string or block array".to_string())?;
    let mut text_parts: Vec<String> = Vec::new();
    let mut image_parts: Vec<Value> = Vec::new();
    let mut tool_calls: Vec<Value> = Vec::new();
    let mut tool_results: Vec<Value> = Vec::new();
    let mut thinking: Vec<String> = Vec::new();
    for b in blocks {
        match b.get("type").and_then(Value::as_str).unwrap_or("text") {
            "text" => {
                if let Some(t) = b.get("text").and_then(Value::as_str) {
                    text_parts.push(t.to_string());
                }
            }
            "image" => {
                // Real multimodal ingress: base64 sources become data
                // URLs (mime sniffed from the bytes, whitespace-wrapped
                // base64 tolerated - same lane the ollama images field
                // uses); url sources pass through verbatim. Anything
                // else is a malformed source - reject the request
                // instead of silently degrading to a text marker.
                let src = b
                    .get("source")
                    .ok_or_else(|| "image block requires a source".to_string())?;
                image_parts.push(image_part(src)?);
            }
            "tool_use" => {
                let id = b.get("id").and_then(Value::as_str).unwrap_or_default();
                let name = b.get("name").and_then(Value::as_str).unwrap_or_default();
                let args = b.get("input").cloned().unwrap_or(json!({}));
                tool_calls.push(json!({
                    "id": id, "type": "function",
                    "function": {"name": name, "arguments": args.to_string()}
                }));
            }
            "tool_result" => {
                let id = b
                    .get("tool_use_id")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                // Tool results may carry image blocks: the child renders
                // them as image parts on the tool message (verified on
                // b11147: server-chat builds exactly that shape from its
                // own anthropic ingress). Text-only results keep the
                // joined-string form - byte-identical to prior traffic.
                let inner = match b.get("content") {
                    Some(c) => tool_result_content(c)?,
                    None => Value::String(String::new()),
                };
                tool_results.push(json!({"role": "tool", "tool_call_id": id, "content": inner}));
            }
            // F47: preserve prior-turn reasoning - `thinking` text rides
            // the assistant message as `reasoning_content` (engines that
            // model reasoning read it; others ignore unknown fields).
            // `redacted_thinking` is an opaque encrypted payload with no
            // OpenAI representation, so dropping it is lossless.
            "thinking" => {
                if let Some(t) = b.get("thinking").and_then(Value::as_str) {
                    thinking.push(t.to_string());
                }
            }
            "redacted_thinking" | "document" => {}
            other => return Err(format!("unsupported content block type: {other}")),
        }
    }
    let mut pushed_text = false;
    if !text_parts.is_empty()
        || !image_parts.is_empty()
        || (tool_calls.is_empty() && tool_results.is_empty())
    {
        // Images present: content must be a parts array (text part
        // first when present). Text-only keeps the plain string -
        // byte-identical to pre-multimodal traffic.
        let content = if image_parts.is_empty() {
            json!(text_parts.join(""))
        } else {
            let mut parts =
                Vec::with_capacity(usize::from(!text_parts.is_empty()) + image_parts.len());
            if !text_parts.is_empty() {
                parts.push(json!({"type": "text", "text": text_parts.join("")}));
            }
            parts.extend(image_parts.iter().cloned());
            json!(parts)
        };
        out.push(json!({"role": role, "content": content}));
        pushed_text = true;
    }
    if !tool_calls.is_empty() {
        if pushed_text {
            let last = out.last_mut().expect("text message pushed above");
            last["tool_calls"] = json!(tool_calls);
            if last["content"].as_str().is_some_and(str::is_empty) {
                last["content"] = Value::Null;
            }
        } else {
            // assistant message carrying only tool_use blocks: no text part,
            // but the tool calls must still ride an assistant message
            out.push(json!({"role": role, "content": Value::Null, "tool_calls": tool_calls}));
        }
    }
    out.extend(tool_results);
    if !thinking.is_empty() {
        // F47: attach preserved reasoning to the assistant message this
        // call produced (text-fold or tool-only push), never to a
        // trailing tool result.
        if let Some(slot) = out
            .iter()
            .rposition(|m| m.get("role").and_then(Value::as_str) == Some(role))
        {
            out[slot]["reasoning_content"] = json!(thinking.join(""));
        }
    }
    Ok(())
}

/// Flatten content to plain text (token-estimate lane): block text is
/// concatenated, non-text blocks contribute nothing.
fn content_to_text(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(blocks) => blocks
            .iter()
            .map(|b| b.get("text").and_then(Value::as_str).unwrap_or_default())
            .collect::<String>(),
        _ => String::new(),
    }
}

/// One Anthropic image `source` -> one `OpenAI` `image_url` content part.
/// Base64 rides the shared data-URL lane (mime sniffed from the bytes);
/// `url` sources pass through verbatim. Malformed sources are errors,
/// not silent text markers.
fn image_part(src: &Value) -> Result<Value, String> {
    match src.get("type").and_then(Value::as_str) {
        Some("base64") => {
            let data = src
                .get("data")
                .and_then(Value::as_str)
                .ok_or_else(|| "base64 image source requires data".to_string())?;
            Ok(json!({
                "type": "image_url",
                "image_url": {"url": image_data_url(data)?}
            }))
        }
        Some("url") => {
            let url = src
                .get("url")
                .and_then(Value::as_str)
                .ok_or_else(|| "url image source requires url".to_string())?;
            Ok(json!({"type": "image_url", "image_url": {"url": url}}))
        }
        other => Err(format!(
            "unsupported image source type: {}",
            other.unwrap_or("missing")
        )),
    }
}

/// Tool-result content: text-only keeps the plain joined string (the
/// child and every log diff stay byte-identical); anything with an
/// image becomes an `OpenAI` parts array on the `tool` message.
fn tool_result_content(content: &Value) -> Result<Value, String> {
    match content {
        Value::String(s) => Ok(Value::String(s.clone())),
        Value::Array(blocks) => {
            let mut text = String::new();
            let mut parts: Vec<Value> = Vec::new();
            for b in blocks {
                match b.get("type").and_then(Value::as_str).unwrap_or("text") {
                    "text" => {
                        text.push_str(b.get("text").and_then(Value::as_str).unwrap_or_default());
                    }
                    "image" => {
                        let src = b
                            .get("source")
                            .ok_or_else(|| "image block requires a source".to_string())?;
                        // Flush accumulated text as a part so parts keep
                        // their arrival order (text, then image).
                        if !text.is_empty() {
                            parts.push(json!({"type": "text", "text": text.clone()}));
                            text.clear();
                        }
                        parts.push(image_part(src)?);
                    }
                    // Non-text, non-image blocks in tool results have no
                    // OpenAI part form - omit them (same treatment the
                    // top-level message lane gives `document` blocks).
                    _ => {}
                }
            }
            if parts.is_empty() {
                Ok(Value::String(text))
            } else {
                if !text.is_empty() {
                    parts.push(json!({"type": "text", "text": text}));
                }
                Ok(Value::Array(parts))
            }
        }
        _ => Ok(Value::String(String::new())),
    }
}

// ---------- response direction ----------

/// `OpenAI` chat response -> Anthropic message shape.
pub fn translate_response(openai: &Value, model: &str) -> Value {
    let id = format!(
        "msg_{}",
        openai
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or("chatcmpl")
            .trim_start_matches("chatcmpl-")
    );
    let choice = openai.pointer("/choices/0").cloned().unwrap_or(Value::Null);
    let msg = choice.get("message").cloned().unwrap_or(Value::Null);
    let mut content: Vec<Value> = Vec::new();
    // F47: engines exposing reasoning (DeepSeek-style `reasoning_content`)
    // surface it as a leading Anthropic `thinking` block, ahead of text.
    if let Some(rc) = msg
        .get("reasoning_content")
        .or_else(|| msg.get("reasoning"))
        .and_then(Value::as_str)
        && !rc.is_empty()
    {
        content.push(json!({"type": "thinking", "thinking": rc}));
    }
    if let Some(text) = msg.get("content").and_then(Value::as_str)
        && !text.is_empty()
    {
        content.push(json!({"type": "text", "text": text}));
    }
    if let Some(calls) = msg.get("tool_calls").and_then(Value::as_array) {
        for c in calls {
            let input = c
                .pointer("/function/arguments")
                .and_then(Value::as_str)
                .and_then(|s| serde_json::from_str::<Value>(s).ok())
                .unwrap_or(json!({}));
            content.push(json!({
                "type": "tool_use",
                "id": c.get("id").and_then(Value::as_str).unwrap_or_default(),
                "name": c.pointer("/function/name").and_then(Value::as_str).unwrap_or_default(),
                "input": input
            }));
        }
    }
    if content.is_empty() {
        content.push(json!({"type": "text", "text": ""}));
    }
    let finish = choice
        .get("finish_reason")
        .and_then(Value::as_str)
        .unwrap_or("stop");
    let stop_reason = match finish {
        "length" => "max_tokens",
        "tool_calls" | "function_call" => "tool_use",
        "content_filter" => "refusal",
        _ => "end_turn",
    };
    json!({
        "id": id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": Value::Null,
        "usage": anthropic_usage(openai.pointer("/usage"))
    })
}

/// `OpenAI` usage object -> Anthropic usage shape. Anthropic clients
/// expect the prompt-caching accounting fields to be present (0 when
/// nothing was cached); `cache_read_input_tokens` maps 1:1 from the
/// child's `prompt_tokens_details.cached_tokens`. llama-server reports
/// reads only (it never bills a cache-write tier separately), so
/// creation is honestly 0.
#[must_use]
pub fn anthropic_usage(openai_usage: Option<&Value>) -> Value {
    let u = openai_usage.unwrap_or(&Value::Null);
    let read = crate::translate::cached_prompt_tokens(Some(u));
    json!({
        "input_tokens": u.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0),
        "output_tokens": u.get("completion_tokens").and_then(Value::as_u64).unwrap_or(0),
        "cache_read_input_tokens": read,
        "cache_creation_input_tokens": 0,
    })
}

/// One `OpenAI` `SSE` chunk -> zero or more Anthropic `SSE` events. The state
/// machine (which block indexes are open) lives in the stream wrapper.
// Chunk-to-SSE translation is one state machine over event kinds; splitting
// it scatters the per-state transitions. TODO(split-chunk-events): extract
// when the parallel gateway wave lands.
#[allow(clippy::too_many_lines)]
pub fn chunk_events(chunk: &Value, state: &mut StreamState) -> Vec<(String, Value)> {
    let mut events: Vec<(String, Value)> = Vec::new();
    if !state.started {
        state.started = true;
        let input = chunk
            .pointer("/usage/prompt_tokens")
            .and_then(Value::as_u64)
            .unwrap_or_default();
        events.push((
            "message_start".into(),
            json!({"type": "message_start", "message": {
                "id": state.id, "type": "message", "role": "assistant",
                "model": state.model, "content": [],
                "stop_reason": Value::Null, "stop_sequence": Value::Null,
                "usage": {"input_tokens": input, "output_tokens": 1,
                          "cache_read_input_tokens": 0,
                          "cache_creation_input_tokens": 0}
            }}),
        ));
    }
    let choice = chunk.pointer("/choices/0").cloned().unwrap_or(Value::Null);
    // F47: reasoning deltas ride a leading `thinking` block (Anthropic
    // orders thinking before text), same open-once semantics as text.
    if let Some(rc) = choice
        .pointer("/delta/reasoning_content")
        .or_else(|| choice.pointer("/delta/reasoning"))
        .and_then(Value::as_str)
        && !rc.is_empty()
    {
        match state.thinking_idx {
            None => {
                let i = state.output_blocks;
                state.output_blocks += 1;
                state.thinking_idx = Some(i);
                events.push((
                    "content_block_start".into(),
                    json!({"type": "content_block_start", "index": i,
                               "content_block": {"type": "thinking", "thinking": ""}}),
                ));
                events.push((
                    "content_block_delta".into(),
                    json!({"type": "content_block_delta", "index": i,
                               "delta": {"type": "thinking_delta", "thinking": rc}}),
                ));
            }
            Some(i) => events.push((
                "content_block_delta".into(),
                json!({"type": "content_block_delta", "index": i,
                           "delta": {"type": "thinking_delta", "thinking": rc}}),
            )),
        }
    }
    if let Some(text) = choice.pointer("/delta/content").and_then(Value::as_str)
        && !text.is_empty()
    {
        // F50: track the ACTUAL text block index - with tool-first
        // streams the text slot is not 0 and hardcoding it corrupted
        // the Anthropic indices.
        match state.text_idx {
            None => {
                let i = state.output_blocks;
                state.output_blocks += 1;
                state.text_idx = Some(i);
                events.push((
                    "content_block_start".into(),
                    json!({"type": "content_block_start", "index": i,
                               "content_block": {"type": "text", "text": ""}}),
                ));
                events.push(text_delta(i, text));
            }
            Some(i) => events.push(text_delta(i, text)),
        }
    }
    if let Some(calls) = choice
        .pointer("/delta/tool_calls")
        .and_then(Value::as_array)
    {
        for c in calls {
            let oai_idx = c.get("index").and_then(Value::as_u64).unwrap_or(0);
            let slot = state.tool_slot(oai_idx, c, &mut events);
            if let Some(frag) = c.pointer("/function/arguments").and_then(Value::as_str)
                && !frag.is_empty()
            {
                events.push((
                    "content_block_delta".into(),
                    json!({"type": "content_block_delta", "index": slot,
                               "delta": {"type": "input_json_delta", "partial_json": frag}}),
                ));
            }
        }
    }
    let finish = choice.get("finish_reason").and_then(Value::as_str);
    if finish.is_some()
        || chunk
            .get("usage")
            .is_some_and(|u| u.pointer("/completion_tokens").is_some())
    {
        if state.thinking_idx.is_some() || state.text_idx.is_some() || state.open_tools > 0 {
            for i in 0..state.output_blocks {
                events.push((
                    "content_block_stop".into(),
                    json!({"type": "content_block_stop", "index": i}),
                ));
            }
            state.thinking_idx = None;
            state.text_idx = None;
            state.open_tools = 0;
        }
        let stop_reason = match finish.unwrap_or("stop") {
            "length" => "max_tokens",
            "tool_calls" | "function_call" => "tool_use",
            "content_filter" => "refusal",
            _ => "end_turn",
        };
        let output = chunk
            .pointer("/usage/completion_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        // F49: engines report usage on the FINAL chunk only - the
        // message_start snapshot stays 0, so correct input_tokens here
        // where Anthropic clients merge cumulative usage.
        let input = chunk
            .pointer("/usage/prompt_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let mut usage = json!({"output_tokens": output});
        if input > 0 {
            usage["input_tokens"] = json!(input);
        }
        // Prompt-caching accounting (same semantics as the non-stream
        // direction): reads from the child's cached_tokens detail; the
        // child reports no separate write tier.
        let cached = chunk
            .pointer("/usage")
            .map_or(0, |u| crate::translate::cached_prompt_tokens(Some(u)));
        if cached > 0 {
            usage["cache_read_input_tokens"] = json!(cached);
            usage["cache_creation_input_tokens"] = json!(0);
        }
        events.push((
            "message_delta".into(),
            json!({"type": "message_delta",
                   "delta": {"stop_reason": stop_reason, "stop_sequence": Value::Null},
                   "usage": usage}),
        ));
        events.push(("message_stop".into(), json!({"type": "message_stop"})));
        state.done = true;
    }
    events
}

fn text_delta(index: u64, text: &str) -> (String, Value) {
    (
        "content_block_delta".into(),
        json!({"type": "content_block_delta", "index": index,
               "delta": {"type": "text_delta", "text": text}}),
    )
}

/// Per-response stream translation state.
#[derive(Default)]
pub struct StreamState {
    started: bool,
    done: bool,
    thinking_idx: Option<u64>,
    text_idx: Option<u64>,
    open_tools: u64,
    output_blocks: u64,
    tool_map: std::collections::HashMap<u64, u64>,
    id: String,
    model: String,
}

impl StreamState {
    #[must_use]
    pub fn new(id: &str, model: &str) -> Self {
        Self {
            id: id.to_string(),
            model: model.to_string(),
            ..Self::default()
        }
    }

    /// Map an `OpenAI` tool-call index to an Anthropic block index,
    /// opening a `tool_use` block on first sight.
    fn tool_slot(&mut self, oai_idx: u64, call: &Value, events: &mut Vec<(String, Value)>) -> u64 {
        if let Some(slot) = self.tool_map.get(&oai_idx) {
            return *slot;
        }
        let slot = self.output_blocks;
        self.output_blocks += 1;
        self.open_tools += 1;
        self.tool_map.insert(oai_idx, slot);
        events.push((
            "content_block_start".into(),
            json!({"type": "content_block_start", "index": slot,
                   "content_block": {"type": "tool_use",
                        "id": call.get("id").and_then(Value::as_str).unwrap_or_default(),
                        "name": call.pointer("/function/name").and_then(Value::as_str).unwrap_or_default(),
                        "input": {}}}),
        ));
        slot
    }
}

/// Child `OpenAI` `SSE` -> Anthropic event `SSE`. The in-flight guard rides in
/// the stream state so accounting holds until the last frame ships.
fn anthropic_sse_stream<S>(
    child: S,
    st: StreamState,
    guard: crate::proxy::InFlightGuard,
) -> impl futures::Stream<Item = Result<Bytes, std::io::Error>>
where
    S: futures::Stream<Item = Result<Bytes, reqwest::Error>> + Unpin,
{
    use std::collections::VecDeque;
    futures::stream::unfold(
        (
            child,
            st,
            String::new(),
            crate::translate::LineBuffer::new(),
            VecDeque::new(),
            Some(guard),
        ),
        |(mut child, mut st, mut buf, mut lines, mut queue, guard)| async move {
            loop {
                if let Some(frame) = queue.pop_front() {
                    return Some((Ok(frame), (child, st, buf, lines, queue, guard)));
                }
                match child.next().await {
                    Some(Ok(chunk)) => {
                        buf.push_str(&lines.feed(&chunk));
                        while let Some(pos) = buf.find('\n') {
                            let line: String = buf.drain(..=pos).collect();
                            let line = line.trim();
                            let Some(payload) = line.strip_prefix("data: ") else {
                                continue;
                            };
                            if payload == "[DONE]" {
                                continue;
                            }
                            let Ok(v) = serde_json::from_str::<Value>(payload) else {
                                continue;
                            };
                            for (kind, data) in chunk_events(&v, &mut st) {
                                queue.push_back(Bytes::from(format!(
                                    "event: {kind}\ndata: {data}\n\n"
                                )));
                            }
                        }
                    }
                    Some(Err(e)) => {
                        let frame = Bytes::from(format!(
                            "event: error\ndata: {}\n\n",
                            json!({"type": "error", "error": {"type": "api_error", "message": e.to_string()}})
                        ));
                        queue.push_back(frame);
                    }
                    None => {
                        // F51: child ended without a finish chunk - emit a
                        // terminal error event so clients see the truncation
                        // instead of a silent bare EOF.
                        if !st.done {
                            st.done = true;
                            queue.push_back(Bytes::from(format!(
                                "event: error\ndata: {}\n\n",
                                json!({"type": "error", "error": {"type": "api_error",
                                       "message": "upstream stream ended before completion"}})
                            )));
                            continue;
                        }
                        return None;
                    }
                }
            }
        },
    )
}

fn anthropic_error(status: u16, err_type: &str, message: &str) -> Response {
    let body = json!({"type": "error", "error": {"type": err_type, "message": message}});
    Response::builder()
        .status(StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR))
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap_or_else(|_| Response::new(Body::from("{}")))
}

fn unique_suffix() -> String {
    // cheap uniqueness: no uuid dep in gateway - timestamp + counter
    use std::sync::atomic::{AtomicU64, Ordering};
    static CTR: AtomicU64 = AtomicU64::new(0);
    let n = CTR.fetch_add(1, Ordering::Relaxed);
    format!(
        "{:x}-{:x}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos()),
        n
    )
}

#[cfg(test)]
#[allow(non_snake_case)]
mod tests {
    use super::*;

    #[test]
    fn unit__translate_message__image_base64_becomes_image_url_part() {
        // Pin (2026-09-25 multimodal ingress): image blocks previously
        // collapsed to a "[image: ...]" text marker - images never reached
        // the engine. They must now ride real image_url parts.
        let content = json!([
            {"type": "text", "text": "what is this"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo"}}
        ]);
        let mut out = Vec::new();
        translate_message("user", &content, &mut out).unwrap();
        assert_eq!(out.len(), 1);
        let parts = out[0]["content"].as_array().expect("parts array content");
        assert_eq!(parts[0]["type"], "text");
        assert_eq!(parts[0]["text"], "what is this");
        assert_eq!(parts[1]["type"], "image_url");
        let url = parts[1]["image_url"]["url"].as_str().unwrap();
        assert!(url.starts_with("data:image/png;base64,"), "{url}");
    }

    #[test]
    fn unit__translate_message__image_url_source_passes_through() {
        let content = json!([
            {"type": "image", "source": {"type": "url", "url": "https://example.test/frame.png"}}
        ]);
        let mut out = Vec::new();
        translate_message("user", &content, &mut out).unwrap();
        let parts = out[0]["content"].as_array().expect("parts array");
        assert_eq!(parts.len(), 1);
        assert_eq!(
            parts[0]["image_url"]["url"],
            "https://example.test/frame.png"
        );
    }

    #[test]
    fn unit__translate_message__malformed_image_source_rejected() {
        for src in [
            json!({"type": "file", "file_id": "f_1"}),
            serde_json::Value::Null,
        ] {
            let block = json!([{"type": "image", "source": src}]);
            let mut out = Vec::new();
            let err = translate_message("user", &block, &mut out).unwrap_err();
            assert!(
                err.contains("image"),
                "error should name the image source: {err}"
            );
        }
    }

    #[test]
    fn unit__translate_message__text_only_content_stays_string() {
        // Pin: the pre-multimodal wire form must stay byte-identical.
        let content = json!([
            {"type": "text", "text": "hello "},
            {"type": "text", "text": "world"}
        ]);
        let mut out = Vec::new();
        translate_message("user", &content, &mut out).unwrap();
        assert_eq!(out[0]["content"], json!("hello world"));
    }

    #[test]
    fn unit__translate_message__tool_result_text_only_stays_string() {
        let content = json!([
            {"type": "tool_use", "id": "t1", "name": "f", "input": {}},
        ]);
        let mut out = Vec::new();
        translate_message("assistant", &content, &mut out).unwrap();
        let tool_result = json!({
            "type": "tool_result", "tool_use_id": "t1",
            "content": [{"type": "text", "text": "42"}]
        });
        let mut out2 = Vec::new();
        translate_message("user", &json!([tool_result]), &mut out2).unwrap();
        let tool_msg = out2
            .iter()
            .find(|m| m["role"] == "tool")
            .expect("tool message emitted");
        assert_eq!(tool_msg["content"], json!("42"));
    }

    #[test]
    fn unit__translate_message__tool_result_image_becomes_parts_array() {
        // b11147 child-verified: role:tool content accepts image parts
        // (server-chat.cpp builds this exact shape from its own
        // anthropic ingress) - tool-returned images must survive.
        let content = json!([
            {"type": "tool_result", "tool_use_id": "t1",
             "content": [
                {"type": "text", "text": "frame captured"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo"}}
             ]}
        ]);
        let mut out = Vec::new();
        translate_message("user", &content, &mut out).unwrap();
        let tool_msg = out
            .iter()
            .find(|m| m["role"] == "tool")
            .expect("tool message emitted");
        let parts = tool_msg["content"].as_array().expect("parts array");
        assert_eq!(parts[0]["type"], "text");
        assert_eq!(parts[0]["text"], "frame captured");
        assert_eq!(parts[1]["type"], "image_url");
        assert!(
            parts[1]["image_url"]["url"]
                .as_str()
                .unwrap()
                .starts_with("data:image/png;base64,")
        );
    }

    fn anthropic_req() -> Value {
        serde_json::from_str(
            r#"{
              "model": "m1", "max_tokens": 64, "stream": false,
              "system": "be terse",
              "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": [
                    {"type": "text", "text": "sure"},
                    {"type": "tool_use", "id": "t1", "name": "get_weather",
                     "input": {"city": "sf"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1",
                     "content": [{"type": "text", "text": "72F"}]}
                ]}
              ],
              "tools": [{"name": "get_weather", "description": "w",
                         "input_schema": {"type": "object"}}],
              "tool_choice": {"type": "any"}
            }"#,
        )
        .expect("fixture")
    }

    #[test]
    fn unit__translate_request__system_messages_tools_tool_results() {
        let out = translate_request(&anthropic_req(), false).expect("ok");
        let msgs = out["messages"].as_array().expect("msgs");
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(msgs[0]["content"], "be terse");
        assert_eq!(msgs[1]["content"], "hi");
        let assistant = &msgs[2];
        assert_eq!(assistant["role"], "assistant");
        let calls = assistant["tool_calls"].as_array().expect("calls");
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        assert_eq!(calls[0]["function"]["arguments"], r#"{"city":"sf"}"#);
        assert_eq!(msgs[3]["role"], "tool");
        assert_eq!(msgs[3]["tool_call_id"], "t1");
        assert_eq!(msgs[3]["content"], "72F");
        let tools = out["tools"].as_array().expect("tools");
        assert_eq!(tools[0]["function"]["name"], "get_weather");
        assert_eq!(out["tool_choice"], "required");
        assert_eq!(out["max_tokens"], 64);
        assert_eq!(out["stream"], false);
    }

    #[test]
    fn unit__translate_request__stop_sequences_and_stream_options() {
        let mut v = anthropic_req();
        v["stop_sequences"] = json!(["END"]);
        let out = translate_request(&v, true).expect("ok");
        assert_eq!(out["stop"], json!(["END"]));
        assert_eq!(out["stream"], true);
        assert_eq!(out["stream_options"]["include_usage"], true);
    }

    #[test]
    fn unit__translate_tool_choice__forced_tool_binds_named_function() {
        // Forced-tool is the dialect's structured-output lane: the exact
        // OpenAI forced-function shape the child enforces a schema with.
        let out = translate_request(
            &json!({
                "model": "m1", "max_tokens": 64, "stream": false,
                "messages": [{"role": "user", "content": "go"}],
                "tools": [{"name": "extract", "input_schema": {"type": "object"}}],
                "tool_choice": {"type": "tool", "name": "extract"}
            }),
            false,
        )
        .expect("ok");
        assert_eq!(
            out["tool_choice"],
            json!({"type": "function", "function": {"name": "extract"}})
        );
    }

    #[test]
    fn unit__translate_tool_choice__forced_tool_without_name_fails_fast() {
        let err = translate_request(
            &json!({
                "model": "m1", "max_tokens": 64, "stream": false,
                "messages": [{"role": "user", "content": "go"}],
                "tools": [{"name": "extract", "input_schema": {"type": "object"}}],
                "tool_choice": {"type": "tool"}
            }),
            false,
        )
        .expect_err("nameless forcing must be rejected");
        assert!(
            err.contains("tool_choice.name"),
            "error should name the missing field: {err}"
        );
        let empty = translate_request(
            &json!({
                "model": "m1", "max_tokens": 64, "stream": false,
                "messages": [{"role": "user", "content": "go"}],
                "tools": [{"name": "extract", "input_schema": {"type": "object"}}],
                "tool_choice": {"type": "tool", "name": ""}
            }),
            false,
        )
        .expect_err("empty name must be rejected too");
        assert!(empty.contains("tool_choice.name"), "err: {empty}");
    }

    #[test]
    fn unit__translate_request__thinking_budget_maps_to_kwargs() {
        let mut v = anthropic_req();
        v["thinking"] = json!({"type": "enabled", "budget_tokens": 32});
        let out = translate_request(&v, false).expect("ok");
        let kwargs = &out["chat_template_kwargs"];
        assert_eq!(kwargs["thinking"], true);
        assert_eq!(kwargs["enable_thinking"], true);
        assert_eq!(kwargs["thinking_budget"], 32);
        // absent thinking must not conjure the key at all
        let plain = translate_request(&anthropic_req(), false).expect("ok");
        assert!(plain.get("chat_template_kwargs").is_none());
    }

    #[test]
    fn unit__translate_request__thinking_budget_exceeding_max_tokens_errors() {
        let mut v = anthropic_req(); // max_tokens 64
        v["thinking"] = json!({"type": "enabled", "budget_tokens": 64});
        let err = translate_request(&v, false).expect_err("budget >= max must err");
        assert_eq!(
            err,
            "max_tokens must be greater than thinking.budget_tokens (got max_tokens 64, budget_tokens 64)"
        );
        let mut over = anthropic_req();
        over["thinking"] = json!({"type": "enabled", "budget_tokens": 512});
        let err2 = translate_request(&over, false).expect_err("budget > max must err");
        assert!(err2.contains("budget_tokens 512"));
    }

    #[test]
    fn unit__translate_request__thinking_disabled_and_budgetless_flags_only() {
        let mut v = anthropic_req();
        v["thinking"] = json!({"type": "disabled"});
        let out = translate_request(&v, false).expect("ok");
        assert_eq!(out["chat_template_kwargs"]["thinking"], false);
        assert_eq!(out["chat_template_kwargs"]["enable_thinking"], false);
        assert!(out["chat_template_kwargs"].get("thinking_budget").is_none());

        // enabled without budget_tokens: flags-only pair (documented leniency -
        // the Anthropic spec requires budget_tokens but we tolerate its absence)
        let mut budgetless = anthropic_req();
        budgetless["thinking"] = json!({"type": "enabled"});
        let out2 = translate_request(&budgetless, false).expect("ok");
        assert_eq!(out2["chat_template_kwargs"]["thinking"], true);
        assert_eq!(out2["chat_template_kwargs"]["enable_thinking"], true);
        assert!(
            out2["chat_template_kwargs"]
                .get("thinking_budget")
                .is_none()
        );
    }

    #[test]
    fn unit__translate_response__text_and_usage() {
        let openai = serde_json::from_str(
            r#"{"id": "chatcmpl-abc", "choices": [{"index": 0,
                "message": {"role": "assistant", "content": "hello"},
                "finish_reason": "stop"}],
               "usage": {"prompt_tokens": 7, "completion_tokens": 3}}"#,
        )
        .expect("fixture");
        let out = translate_response(&openai, "m1");
        assert_eq!(out["type"], "message");
        assert_eq!(out["id"], "msg_abc");
        assert_eq!(out["content"][0]["text"], "hello");
        assert_eq!(out["stop_reason"], "end_turn");
        assert_eq!(out["usage"]["input_tokens"], 7);
        assert_eq!(out["usage"]["output_tokens"], 3);
    }

    #[test]
    fn unit__translate_response__tool_use_blocks() {
        let openai = serde_json::from_str(
            r#"{"id": "x", "choices": [{"index": 0,
                "message": {"role": "assistant", "content": null,
                  "tool_calls": [{"id": "call_1", "type": "function",
                    "function": {"name": "f", "arguments": "{\"a\":1}"}}]},
                "finish_reason": "tool_calls"}],
               "usage": {"prompt_tokens": 1, "completion_tokens": 2}}"#,
        )
        .expect("fixture");
        let out = translate_response(&openai, "m1");
        assert_eq!(out["content"][0]["type"], "tool_use");
        assert_eq!(out["content"][0]["input"]["a"], 1);
        assert_eq!(out["stop_reason"], "tool_use");
    }

    #[test]
    fn unit__anthropic_usage__cache_fields_from_cached_tokens() {
        let openai = json!({
            "prompt_tokens": 100,
            "completion_tokens": 5,
            "prompt_tokens_details": {"cached_tokens": 80}
        });
        let u = anthropic_usage(Some(&openai));
        assert_eq!(u["input_tokens"], 100);
        assert_eq!(u["output_tokens"], 5);
        assert_eq!(u["cache_read_input_tokens"], 80);
        assert_eq!(u["cache_creation_input_tokens"], 0);
        // Absent usage: zeroed, fields still present.
        let u = anthropic_usage(None);
        assert_eq!(u["input_tokens"], 0);
        assert_eq!(u["cache_read_input_tokens"], 0);
    }

    #[test]
    fn unit__validate_cache_hints__well_formed_markers_pass_everywhere() {
        // Markers on system blocks, message blocks, nested tool_result
        // blocks and tools entries: all legal placements, accepted.
        let v = json!({
            "model": "m1",
            "max_tokens": 64,
            "system": [{"type": "text", "text": "sys",
                        "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "hi",
                 "cache_control": {"type": "ephemeral", "ttl": "1h"}}
            ]}],
            "tools": [{"name": "t", "description": "d", "input_schema": {},
                       "cache_control": {"type": "ephemeral", "ttl": "5m"}}]
        });
        assert!(validate_cache_hints(&v).is_ok(), "{v:?}");
    }

    #[test]
    fn unit__validate_cache_hints__rejects_bad_type_ttl_and_shape_with_path() {
        let bad_type = json!({
            "system": [{"type": "text", "text": "s",
                        "cache_control": {"type": "persistent"}}]
        });
        let err = validate_cache_hints(&bad_type).unwrap_err();
        assert!(err.contains("system[0].cache_control.type"), "{err}");
        assert!(err.contains("ephemeral"), "{err}");

        let bad_ttl = json!({
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "x",
                 "cache_control": {"type": "ephemeral", "ttl": "9h"}}]}]
        });
        let err = validate_cache_hints(&bad_ttl).unwrap_err();
        assert!(
            err.contains("messages[0].content[0].cache_control.ttl"),
            "{err}"
        );

        let nested = json!({
            "messages": [{"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": [
                    {"type": "text", "text": "r",
                     "cache_control": {"type": "ephemeral", "ttl": "2m"}}]}]}]
        });
        let err = validate_cache_hints(&nested).unwrap_err();
        assert!(
            err.contains("messages[0].content[0].content[0].cache_control.ttl"),
            "{err}"
        );

        let not_object = json!({
            "tools": [{"name": "t", "cache_control": "ephemeral"}]
        });
        let err = validate_cache_hints(&not_object).unwrap_err();
        assert!(
            err.contains("tools[0].cache_control must be an object"),
            "{err}"
        );
    }

    #[test]
    fn unit__validate_cache_hints__absent_markers_and_plain_bodies_pass() {
        // No markers anywhere: plain string system, string content.
        let plain = json!({
            "model": "m1", "max_tokens": 8,
            "system": "sys",
            "messages": [{"role": "user", "content": "hi"}]
        });
        assert!(validate_cache_hints(&plain).is_ok());
    }

    #[test]
    fn unit__translate_response__counts_and_cache_accounting() {
        let openai = json!({
            "id": "chatcmpl-42",
            "choices": [{"message": {"role": "assistant", "content": "hi"},
                          "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2,
                      "prompt_tokens_details": {"cached_tokens": 6}},
        });
        let v = translate_response(&openai, "m1");
        assert_eq!(v["id"], "msg_42");
        assert_eq!(v["usage"]["input_tokens"], 10);
        assert_eq!(v["usage"]["output_tokens"], 2);
        assert_eq!(v["usage"]["cache_read_input_tokens"], 6);
        assert_eq!(v["usage"]["cache_creation_input_tokens"], 0);
    }

    #[test]
    fn unit__chunk_events__full_sse_sequence() {
        let mut st = StreamState::new("msg_t", "m1");
        let c1: Value = serde_json::from_str(
            r#"{"choices": [{"index": 0, "delta": {"content": "he"}, "finish_reason": null}]}"#,
        )
        .unwrap();
        let ev = chunk_events(&c1, &mut st);
        assert_eq!(ev[0].0, "message_start");
        assert_eq!(ev[1].0, "content_block_start");
        assert_eq!(ev[2].1["delta"]["text"], "he");
        let c2 = json!({
            "choices": [{
                "index": 0,
                "delta": {"tool_calls": [
                    {"index": 0, "id": "call_1", "function": {"name": "f", "arguments": "{\"a\""}}
                ]},
                "finish_reason": null
            }]
        });
        let ev = chunk_events(&c2, &mut st);
        assert_eq!(ev[0].0, "content_block_start");
        assert_eq!(ev[0].1["content_block"]["type"], "tool_use");
        assert_eq!(ev[1].1["delta"]["partial_json"], "{\"a\"");
        let c3: Value = serde_json::from_str(
            r#"{"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
               "usage": {"prompt_tokens": 5, "completion_tokens": 4}}"#,
        )
        .unwrap();
        let ev = chunk_events(&c3, &mut st);
        let kinds: Vec<&str> = ev.iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(
            kinds,
            [
                "content_block_stop",
                "content_block_stop",
                "message_delta",
                "message_stop"
            ]
        );
        assert_eq!(ev[2].1["delta"]["stop_reason"], "tool_use");
        assert_eq!(ev[2].1["usage"]["output_tokens"], 4);
        assert!(st.done);
    }

    #[test]
    fn unit__chunk_events__final_chunk_input_tokens_corrected() {
        // F49: usage arrives only on the final chunk - message_start saw
        // 0; the closing message_delta must carry the real prompt_tokens.
        let mut st = StreamState::new("msg_t", "m1");
        let c1: Value = serde_json::from_str(
            r#"{"choices": [{"index": 0, "delta": {"content": "x"}, "finish_reason": null}]}"#,
        )
        .unwrap();
        let _ = chunk_events(&c1, &mut st);
        assert!(st.started);
        let c2: Value = serde_json::from_str(
            r#"{"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
               "usage": {"prompt_tokens": 77, "completion_tokens": 3}}"#,
        )
        .unwrap();
        let ev = chunk_events(&c2, &mut st);
        let delta = ev
            .iter()
            .find(|(k, _)| k == "message_delta")
            .map(|(_, v)| v.clone())
            .unwrap();
        assert_eq!(delta["usage"]["input_tokens"], 77, "{delta}");
        assert_eq!(delta["usage"]["output_tokens"], 3, "{delta}");
    }

    #[test]
    fn unit__chunk_events__final_delta_carries_cache_read() {
        // Stream direction of the cache accounting: the final chunk's
        // cached_tokens detail becomes cache_read_input_tokens.
        let mut st = StreamState::new("msg_t", "m1");
        let c1: Value = serde_json::from_str(
            r#"{"choices": [{"index": 0, "delta": {"content": "x"}, "finish_reason": null}]}"#,
        )
        .unwrap();
        let _ = chunk_events(&c1, &mut st);
        let c2: Value = serde_json::from_str(
            r#"{"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
               "usage": {"prompt_tokens": 50, "completion_tokens": 3,
                         "prompt_tokens_details": {"cached_tokens": 40}}}"#,
        )
        .unwrap();
        let ev = chunk_events(&c2, &mut st);
        let delta = ev
            .iter()
            .find(|(k, _)| k == "message_delta")
            .map(|(_, v)| v.clone())
            .unwrap();
        assert_eq!(delta["usage"]["cache_read_input_tokens"], 40, "{delta}");
        assert_eq!(delta["usage"]["cache_creation_input_tokens"], 0);
    }

    #[test]
    fn unit__chunk_events__tool_first_text_uses_real_index() {
        // F50: with tool calls opening first, text arrives at block 1 -
        // deltas must reference index 1, not the old hardcoded 0.
        let mut st = StreamState::new("msg_t", "m1");
        let c1 = json!({
            "choices": [{
                "index": 0,
                "delta": {"tool_calls": [
                    {"index": 0, "id": "call_1", "function": {"name": "f", "arguments": ""}}
                ]},
                "finish_reason": null
            }]
        });
        let _ = chunk_events(&c1, &mut st);
        let c2: Value = serde_json::from_str(
            r#"{"choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": null}]}"#,
        )
        .unwrap();
        let ev = chunk_events(&c2, &mut st);
        let start = ev
            .iter()
            .find(|(k, _)| k == "content_block_start")
            .map(|(_, v)| v.clone())
            .unwrap();
        assert_eq!(start["index"], 1, "{start}");
        assert_eq!(start["content_block"]["type"], "text", "{start}");
        let text_delta = ev
            .iter()
            .find(|(k, v)| k == "content_block_delta" && v["delta"]["type"] == "text_delta")
            .map(|(_, v)| v.clone())
            .unwrap();
        assert_eq!(text_delta["index"], 1, "{text_delta}");
    }

    #[test]
    fn unit__chunk_events__reasoning_delta_opens_thinking_block() {
        // F47 stream direction: reasoning_content rides a leading
        // thinking block with thinking_delta frames.
        let mut st = StreamState::new("msg_t", "m1");
        let c1: Value = serde_json::from_str(
            r#"{"choices": [{"index": 0, "delta": {"reasoning_content": "hm"}, "finish_reason": null}]}"#,
        )
        .unwrap();
        let ev = chunk_events(&c1, &mut st);
        assert_eq!(ev[1].1["content_block"]["type"], "thinking", "{ev:?}");
        assert_eq!(ev[2].1["delta"]["thinking"], "hm", "{ev:?}");
        assert_eq!(ev[2].1["index"], 0);
        let c2: Value = serde_json::from_str(
            r#"{"choices": [{"index": 0, "delta": {"content": "answer"}, "finish_reason": null}]}"#,
        )
        .unwrap();
        let ev = chunk_events(&c2, &mut st);
        let text_start = ev
            .iter()
            .find(|(k, _)| k == "content_block_start")
            .map(|(_, v)| v.clone())
            .unwrap();
        assert_eq!(text_start["index"], 1, "text after thinking");
    }

    #[test]
    fn unit__translate_response__reasoning_becomes_leading_thinking_block() {
        // F47 non-stream direction.
        let openai = json!({
            "choices": [{"index": 0, "message": {
                "role": "assistant",
                "reasoning_content": "ponder",
                "content": "final",
                "tool_calls": null
            }, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 2}
        });
        let out = translate_response(&openai, "m1");
        let blocks = out["content"].as_array().unwrap();
        assert_eq!(blocks[0]["type"], "thinking");
        assert_eq!(blocks[0]["thinking"], "ponder");
        assert_eq!(blocks[1]["type"], "text");
        assert_eq!(blocks[1]["text"], "final");
    }

    #[test]
    fn unit__translate_message__thinking_preserved_as_reasoning_content() {
        // F47 request direction: assistant prefill thinking survives as
        // reasoning_content on the translated OpenAI message.
        let mut out: Vec<Value> = Vec::new();
        let content = json!([
            {"type": "thinking", "thinking": "prior thought"},
            {"type": "text", "text": "answer"},
        ]);
        translate_message("assistant", &content, &mut out).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0]["content"], "answer");
        assert_eq!(out[0]["reasoning_content"], "prior thought");
        // Tool-only assistant message still receives the field.
        let mut out: Vec<Value> = Vec::new();
        let content = json!([
            {"type": "thinking", "thinking": "t1"},
            {"type": "tool_use", "id": "c1", "name": "f", "input": {}},
        ]);
        translate_message("assistant", &content, &mut out).unwrap();
        assert_eq!(out[0]["reasoning_content"], "t1");
        assert_eq!(out[0]["tool_calls"].as_array().unwrap().len(), 1);
    }
}
