//! Tail recovery for a streamed first attempt (v3 §3).
//!
//! A streaming request whose pre-answer plan is Direct-only keeps the
//! lane's own streaming path: same chunks, same time-to-first-byte. But
//! a Direct-only plan is drawn before the first byte exists, and one
//! failure mode only shows up in the bytes: the thinking model burns
//! its whole token budget on reasoning and the stream ends with an
//! empty answer (`finish_reason=length`, no content). The buffered
//! controller repairs exactly that case; the streaming lane used to
//! deliver it raw.
//!
//! This wrapper closes the gap without touching the stream's timing:
//! chunks are forwarded byte-faithfully as they arrive, the frames from
//! the first one carrying a finish reason onward are held back, and
//! once the stream ends the assembled answer is put through the same
//! objective contract check the controller uses. A passing answer is
//! released unchanged. An objective non-answer earns one bounded
//! repair round through the same transport the controller uses; the
//! repaired answer then streams as additional content chunks with a
//! corrected finish reason. The receipt cannot ride a header after the
//! first byte has left, so it rides an SSE comment line after
//! `[DONE]`, which every OpenAI-compatible client ignores.

use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::{Body, Bytes};
use axum::http::header::CONTENT_TYPE;
use axum::http::{Method, StatusCode};
use axum::response::Response;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_stream::StreamExt as _;
use tokio_stream::wrappers::ReceiverStream;

use blazar_runtime::EngineRef;

use crate::keys::KeyCtx;
use crate::state::AppState;

use super::Mode;
use super::checks;
use super::controller::{self, AdaptiveReceipt};
use super::router::RoutePlan;
use super::router::reason;
use super::sse;
use super::stats::{RequestOutcome, StatsKey};
use super::transport::{self, ChatRound, LocalRounds, RemoteRounds};

/// How a tail recovery ended. The receipt and the statistics draw from
/// the same outcome, so they can never disagree.
#[derive(Clone, Copy)]
pub(crate) enum TailOutcome {
    /// The streamed answer passed the contract check: released as
    /// received, one call, first attempt kept.
    Passed,
    /// The first attempt was an objective non-answer and the repair
    /// round settled it: the repaired answer streams as the tail.
    Repaired,
    /// The first attempt was an objective non-answer and the repair
    /// round did not settle it either: the original bytes stand,
    /// exactly as the legacy lane would have delivered them.
    Unrepaired,
}

/// Which lane the held stream's repair round must travel.
pub(crate) enum Lane {
    /// The local engine behind the streamed response.
    Local(EngineRef),
    /// The remote provider behind the streamed response.
    Remote { method: Method, path_query: String },
}

/// Everything a tail recovery needs, captured before the lane hands
/// the response back to the caller. Built only when the request is
/// adaptive, streaming, free of caller tools, a single completion, and
/// its pre-answer plan is Direct-only - in every other case the
/// controller already owns the request.
pub(crate) struct RecoverArm {
    pub(crate) state: Arc<AppState>,
    pub(crate) lane: Lane,
    pub(crate) key: Option<KeyCtx>,
    pub(crate) headers: axum::http::HeaderMap,
    pub(crate) mode: Mode,
    pub(crate) model: String,
    /// The request as the caller wrote it, with `stream` turned off:
    /// the repair round is buffered, like every controller round.
    pub(crate) request: Value,
    pub(crate) include_usage: bool,
    /// The Direct-only pre-answer plan: its budget bounds the repair
    /// round, its reasons and source ride the receipt.
    pub(crate) plan: RoutePlan,
    /// The toggle variables the model's chat template reads to turn
    /// thinking off; the retry of a non-answer states them.
    pub(crate) toggles: &'static [&'static str],
}

/// Wrap a streaming response with tail recovery. Responses that are not
/// a 200 SSE stream pass through untouched - the wrapper never changes
/// what the lane would have delivered.
pub(crate) fn wrap(arm: RecoverArm, response: Response) -> Response {
    let is_sse = response
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.starts_with("text/event-stream"));
    if response.status() != StatusCode::OK || !is_sse {
        return response;
    }
    let (mut parts, body) = response.into_parts();
    // The tail may grow past the engine's stated length, and SSE is
    // chunked anyway; a stale length would only confuse clients.
    parts.headers.remove(axum::http::header::CONTENT_LENGTH);
    let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(16);
    let task = recover_task(arm, body.into_data_stream(), tx);
    tokio::spawn(task);
    let stream = ReceiverStream::new(rx);
    Response::from_parts(parts, Body::from_stream(stream))
}

/// The recovery state machine: forward, hold, judge, repair.
async fn recover_task<S>(
    arm: RecoverArm,
    mut stream: S,
    tx: mpsc::Sender<Result<Bytes, std::io::Error>>,
) where
    S: tokio_stream::Stream<Item = Result<Bytes, axum::Error>> + Unpin,
{
    let started = Instant::now();
    let mut forwarder = Forwarder {
        tx: &tx,
        buffer: Vec::new(),
        held: Vec::new(),
        holding: false,
        answer: StreamedAnswer::default(),
    };
    // Every error path releases what was held and ends the stream:
    // the caller never receives less than the legacy lane would have
    // delivered, and a WARN says where the recovery stood down.
    while let Some(chunk) = stream.next().await {
        let chunk = match chunk {
            Ok(chunk) => chunk,
            Err(error) => {
                tracing::warn!(
                    model = %arm.model,
                    "stream tail recovery stood down: the first attempt's stream failed: {error}"
                );
                break;
            }
        };
        if forwarder.absorb(chunk).await {
            break; // the held bytes outran the size guard
        }
    }
    forwarder.flush_remainder().await;
    let outcome = judge_and_repair(&arm, &mut forwarder, started).await;
    let reasoning_chars = matches!(outcome, TailOutcome::Passed)
        .then(|| characters_in(&forwarder.answer.reasoning_content));
    record_outcome(&arm, &arm.model, outcome, reasoning_chars);
    // A passing tail is the legacy stream, byte for byte: no comment,
    // no synthesized framing. The receipt rides only on a tail the
    // recovery actually touched — an SSE comment line after [DONE],
    // ignored by OpenAI-compatible clients, greppable by tools.
    if matches!(outcome, TailOutcome::Repaired | TailOutcome::Unrepaired) {
        let receipt = AdaptiveReceipt::stream_repair(
            arm.mode,
            receipt_reasons(&arm.plan, outcome).as_slice(),
            arm.plan.budget_source,
            outcome,
            u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        );
        let comment = receipt.render();
        let _ = tx
            .send(Ok(Bytes::from(format!(
                ": x-blazar-adaptive-result {comment}\n\n"
            ))))
            .await;
    }
}

/// The reasons for a tail-recovery receipt: the plan's own vocabulary
/// plus the repair marker when a repair round ran.
fn receipt_reasons(plan: &RoutePlan, outcome: TailOutcome) -> Vec<&'static str> {
    let mut reasons = plan.reasons.clone();
    if matches!(outcome, TailOutcome::Repaired | TailOutcome::Unrepaired) {
        reasons.push(reason::CONTRACT_FAILURE_REPAIR);
    }
    reasons
}

/// Byte-forwarding with hold-back, sized to the same bound the
/// controller places on any adaptive response.
struct Forwarder<'a> {
    tx: &'a mpsc::Sender<Result<Bytes, std::io::Error>>,
    /// Raw bytes not yet split into complete SSE frames.
    buffer: Vec<u8>,
    /// Frames from the terminal one onward, held for judgment.
    held: Vec<u8>,
    holding: bool,
    answer: StreamedAnswer,
}

impl Forwarder<'_> {
    /// Take one chunk from the stream; true when the recovery must
    /// stand down and pass the rest through raw.
    async fn absorb(&mut self, chunk: Bytes) -> bool {
        self.buffer.extend_from_slice(&chunk);
        while let Some(frame_end) = find_frame_end(&self.buffer) {
            let frame: Bytes = Bytes::from(self.buffer.drain(..frame_end).collect::<Vec<u8>>());
            if self.holding {
                if self.held.len() + frame.len() > transport::MAX_ADAPTIVE_RESPONSE_BYTES {
                    tracing::warn!(
                        "stream tail recovery stood down: the held tail passed the size bound"
                    );
                    return true;
                }
                self.held.extend_from_slice(&frame);
                continue;
            }
            let terminal = is_terminal(&frame);
            self.answer.absorb_frame(&frame);
            if terminal {
                self.holding = true;
                self.held.extend_from_slice(&frame);
                continue;
            }
            if self.tx.send(Ok(frame)).await.is_err() {
                // The caller walked away; nothing left to protect.
                return true;
            }
        }
        false
    }

    /// The stream ended: any final partial frame is still the
    /// caller's, held or not.
    async fn flush_remainder(&mut self) {
        let rest = Bytes::from(std::mem::take(&mut self.buffer));
        if self.holding {
            self.answer.absorb_frame(&rest);
            self.held.extend_from_slice(&rest);
        } else if !rest.is_empty() {
            let _ = self.tx.send(Ok(rest)).await;
        }
    }

    /// Release the held tail exactly as it was received.
    async fn release(&mut self) {
        let held = Bytes::from(std::mem::take(&mut self.held));
        if !held.is_empty() {
            let _ = self.tx.send(Ok(held)).await;
        }
    }

    /// Stream the repaired answer as SSE content chunks with a
    /// corrected finish reason.
    async fn stream_repair(&mut self, revised: &Value, include_usage: bool) {
        let tail = sse::render_tail(revised, include_usage);
        let _ = self.tx.send(Ok(tail)).await;
    }
}

/// A frame ends at the first blank line; the separator stays inside the
/// frame so forwarded bytes are byte-identical.
fn find_frame_end(buffer: &[u8]) -> Option<usize> {
    buffer
        .windows(2)
        .position(|window| window == b"\n\n")
        .map(|at| at + 2)
}

/// The terminal frame: the stream's `[DONE]`, or a chunk that carries a
/// finish reason (an empty `choices` array, like the usage frame, is
/// not terminal - it only ever follows one that is).
fn is_terminal(frame: &[u8]) -> bool {
    let text = String::from_utf8_lossy(frame);
    for line in text.lines() {
        let Some(data) = line.strip_prefix("data:") else {
            continue;
        };
        let data = data.strip_prefix(' ').unwrap_or(data).trim();
        if data == "[DONE]" {
            return true;
        }
        if let Ok(value) = serde_json::from_str::<Value>(data)
            && value
                .pointer("/choices/0/finish_reason")
                .and_then(Value::as_str)
                .is_some()
        {
            return true;
        }
    }
    false
}

/// The answer a stream assembled, reconstructed into the buffered
/// shape the check and repair machinery already speaks.
#[derive(Default)]
struct StreamedAnswer {
    id: Option<String>,
    model: Option<String>,
    created: Option<u64>,
    content: String,
    reasoning_content: String,
    tool_calls: Option<Value>,
    finish: Option<String>,
    usage: Option<Value>,
}

impl StreamedAnswer {
    /// Read one complete frame's contribution to the answer.
    fn absorb_frame(&mut self, frame: &[u8]) {
        let text = String::from_utf8_lossy(frame);
        for line in text.lines() {
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let data = data.strip_prefix(' ').unwrap_or(data).trim();
            if data == "[DONE]" || data.is_empty() {
                continue;
            }
            if let Ok(chunk) = serde_json::from_str::<Value>(data) {
                self.absorb_chunk(&chunk);
            }
        }
    }

    fn absorb_chunk(&mut self, chunk: &Value) {
        if let Some(id) = chunk.get("id").and_then(Value::as_str) {
            self.id.get_or_insert_with(|| id.to_string());
        }
        if let Some(model) = chunk.get("model").and_then(Value::as_str) {
            self.model.get_or_insert_with(|| model.to_string());
        }
        if let Some(created) = chunk.get("created").and_then(Value::as_u64) {
            self.created.get_or_insert(created);
        }
        if let Some(usage) = chunk.get("usage").filter(|usage| usage.is_object()) {
            self.usage = Some(usage.clone());
        }
        let Some(delta) = chunk.pointer("/choices/0/delta") else {
            return;
        };
        if let Some(content) = delta.get("content").and_then(Value::as_str) {
            self.content.push_str(content);
        }
        if let Some(reasoning) = delta.get("reasoning_content").and_then(Value::as_str) {
            self.reasoning_content.push_str(reasoning);
        }
        if let Some(tool_calls) = delta.get("tool_calls").and_then(Value::as_array) {
            let merged = self.tool_calls.get_or_insert_with(|| json!([]));
            if let Some(array) = merged.as_array_mut() {
                array.extend(tool_calls.iter().cloned());
            }
        }
        if let Some(finish) = chunk
            .pointer("/choices/0/finish_reason")
            .and_then(Value::as_str)
        {
            self.finish = Some(finish.to_string());
        }
    }

    /// The buffered-body shape the contract check and the repair
    /// prompt expect.
    fn as_body(&self, fallback_model: &str) -> Value {
        let mut message = json!({
            "role": "assistant",
            "content": self.content,
        });
        if !self.reasoning_content.is_empty() {
            message["reasoning_content"] = json!(self.reasoning_content);
        }
        if let Some(tool_calls) = &self.tool_calls {
            message["tool_calls"] = tool_calls.clone();
        }
        let mut body = json!({
            "id": self.id.clone().unwrap_or_else(|| "chatcmpl-stream".to_string()),
            "model": self.model.clone().unwrap_or_else(|| fallback_model.to_string()),
            "created": self.created.unwrap_or(0),
            "choices": [{
                "index": 0,
                "message": message,
                "finish_reason": self.finish.clone(),
            }],
        });
        if let Some(usage) = &self.usage {
            body["usage"] = usage.clone();
        }
        body
    }

    /// A tool-carrying stream hands control back to the caller: the
    /// contract check passes it and no repair may rewrite it.
    fn hands_off_tools(&self) -> bool {
        self.tool_calls.is_some()
            || matches!(self.finish.as_deref(), Some("tool_calls" | "function_call"))
    }
}

/// Run the objective contract check on the assembled answer and, when
/// it failed, one bounded repair round. The held bytes decide the
/// delivery: released untouched for anything but a repaired answer.
async fn judge_and_repair(
    arm: &RecoverArm,
    forwarder: &mut Forwarder<'_>,
    started: Instant,
) -> TailOutcome {
    let body = forwarder.answer.as_body(&arm.model);
    let request_bytes = serde_json::to_vec(&arm.request).unwrap_or_default();
    let (ctx, _warnings) = crate::sentinel::request_ctx(
        arm.state.as_ref(),
        "openai-chat",
        &arm.model,
        &request_bytes,
        None,
        true,
    );
    let body_bytes = serde_json::to_vec(&body).unwrap_or_default();
    let inspection = arm.state.sentinel.inspect(&ctx, &body_bytes, 200);
    let verdict = checks::contract(&inspection);
    if !verdict.failed() || forwarder.answer.hands_off_tools() {
        forwarder.release().await;
        return TailOutcome::Passed;
    }
    // Whatever already streamed is rendered on the caller's side. A
    // truncated answer that showed content cannot be repaired without
    // stitching two answers together, so it is delivered exactly as the
    // lane produced it. Only a stream that never showed an answer token
    // is recoverable.
    if !forwarder.answer.content.is_empty() {
        forwarder.release().await;
        return TailOutcome::Passed;
    }
    if !arm.state.cfg().adaptive.repair || arm.plan.budget.max_calls < 2 {
        forwarder.release().await;
        return TailOutcome::Unrepaired;
    }

    let mut repair_request = arm.request.clone();
    let assistant = body
        .pointer("/choices/0/message")
        .cloned()
        .unwrap_or_else(|| json!({"role": "assistant", "content": ""}));
    if let Err(error) =
        controller::append_revision_prompt(&mut repair_request, &assistant, Some(&verdict.detail))
    {
        tracing::warn!(
            model = %arm.model,
            "stream tail recovery released the held tail: {error}"
        );
        forwarder.release().await;
        return TailOutcome::Unrepaired;
    }
    // An objective non-answer gets the retry with the template's
    // thinking mode off: the ramble that caused it must not eat the
    // second budget too.
    if checks::is_non_answer(
        &forwarder.answer.content,
        forwarder.answer.finish.as_deref(),
    ) {
        controller::retry_without_thinking(&mut repair_request, arm.toggles);
    }

    match repair_round(arm, &repair_request, started).await {
        Ok(revised) => match serde_json::from_slice::<Value>(&revised.body) {
            Ok(value) => {
                let revised_verdict = {
                    let inspection =
                        arm.state
                            .sentinel
                            .inspect(&ctx, &revised.body, revised.status.as_u16());
                    checks::contract(&inspection)
                };
                if revised_verdict.failed() {
                    forwarder.release().await;
                    return TailOutcome::Unrepaired;
                }
                let mut merged_usage = forwarder.answer.usage.clone();
                controller::merge_usage(&mut merged_usage, &value);
                let mut tail_body = value;
                if let Some(usage) = merged_usage {
                    tail_body["usage"] = usage;
                }
                forwarder.stream_repair(&tail_body, arm.include_usage).await;
                TailOutcome::Repaired
            }
            Err(error) => {
                tracing::warn!(
                    model = %arm.model,
                    "stream tail recovery released the held tail: the repair round answered unparseable JSON: {error}"
                );
                forwarder.release().await;
                TailOutcome::Unrepaired
            }
        },
        Err(message) => {
            tracing::warn!(
                model = %arm.model,
                "stream tail recovery released the held tail: {message}"
            );
            forwarder.release().await;
            TailOutcome::Unrepaired
        }
    }
}

/// One buffered repair round over the arm's lane, bounded by the
/// deadline the plan already carries.
async fn repair_round(
    arm: &RecoverArm,
    request: &Value,
    started: Instant,
) -> Result<transport::BufferedResponse, String> {
    let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let remaining = arm
        .plan
        .budget
        .deadline_ms
        .saturating_sub(elapsed_ms)
        .max(1);
    let round = async {
        let round: Box<dyn ChatRound + '_> = match &arm.lane {
            Lane::Local(engine) => Box::new(LocalRounds::new(
                &arm.state,
                engine,
                &arm.headers,
                arm.key.as_ref(),
            )),
            Lane::Remote { method, path_query } => Box::new(RemoteRounds::new(
                &arm.state,
                &arm.model,
                method,
                path_query,
                &arm.headers,
            )),
        };
        round
            .round(request)
            .await
            .map_err(|response| format!("the lane answered with HTTP {}", response.status()))
    };
    let buffered = tokio::time::timeout(Duration::from_millis(remaining), round)
        .await
        .map_err(|_| "the repair round passed the request deadline".to_string())??;
    if !buffered.status.is_success() {
        return Err(format!(
            "the engine answered the repair round with HTTP {}",
            buffered.status.as_u16()
        ));
    }
    Ok(buffered)
}

/// Keep the learned-gate statistics the controller would have kept for
/// the same turn: one request on the pair, rescued only when the
/// repair round changed the delivered answer. A stream that passed on
/// its own reports how long it reasoned, in characters.
fn record_outcome(arm: &RecoverArm, model: &str, outcome: TailOutcome, reasoning_chars: Option<u32>) {
    let repair_ran = !matches!(outcome, TailOutcome::Passed);
    let rescued = matches!(outcome, TailOutcome::Repaired);
    arm.state.adaptive_runtime.record(
        StatsKey {
            model: model.to_string(),
            task_family: controller::family_for(arm.mode, controller::CheckFamily::None)
                .to_string(),
        },
        RequestOutcome {
            first_pass: !repair_ran,
            repairs: u32::from(repair_ran),
            repair_gained: rescued,
            samples: 0,
            agreement: None,
            rescued,
            think_used: false,
            decompose_used: false,
            extra_calls: u32::from(repair_ran),
            reasoning_chars,
        },
    );
}

/// Length of a piece of text in characters, saturating rather than
/// wrapping on a stream that outran the `u32` the statistics carry.
fn characters_in(text: &str) -> u32 {
    u32::try_from(text.chars().count()).unwrap_or(u32::MAX)
}
