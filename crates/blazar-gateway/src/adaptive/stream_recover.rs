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
//!
//! A ramble need not run to its end to be recognised: once the pair
//! has taught the lane how long a passing first attempt reasons, a
//! stream that is still reasoning far past that length - and has
//! shown no answer token - is cut while it runs. An engine that takes
//! realtime reasoning control is told to end the reasoning and answer
//! in the same stream; any other lane is dropped and repaired without
//! thinking.
//!
//! One state machine serves every lane that streams a first attempt:
//! [`wrap`] seats it on a whole response, [`recover`] on a bare stream
//! of engine bytes. A stream that fails in transport fails the caller's
//! body too, unless a repair round settled the request.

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
use super::cost::{RoundTally, RunCost, StageSpendLedger};
use super::reasoning_control::ReasoningEnd;
use super::router::RoutePlan;
use super::router::learned;
use super::router::reason;
use super::sse;
use super::stats::{RequestOutcome, StatsKey};
use super::transport::{self, ChatRound, LocalRounds, RemoteRounds};

/// The least share of a request deadline a dropped attempt must leave
/// its repair round: a cut that leaves no time to answer only removes
/// the reasoning the caller would have received.
const REPAIR_RESERVE_MS: u64 = 1500;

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

/// How a stream that reasoned past its budget was cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Cut {
    /// The engine ended the reasoning itself and answered in the same
    /// stream: no second call, nothing re-prefilled.
    Engine,
    /// The attempt was dropped and the answer came from a repair round
    /// without thinking.
    Abort,
}

/// The trusted checks an optimistic stream judges at stream end, in
/// the controller's own order. Carried by a lane that opted a
/// trusted-checked streaming request out of the buffered answer and
/// into its live stream; the schema half reads the request the arm
/// already holds. `None` of these means no trusted check exists and
/// the stream stays on the Direct-only watcher instead.
pub(crate) struct OptimisticChecks {
    /// The configured reasoning verifier, resolved once the way the
    /// controller resolves it.
    verifier: Option<super::verifier::HttpVerifier>,
    /// The armed code checker, when the section is present.
    code: Option<super::code::CodeRunner>,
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
    /// The task family this request's shape files under: the pair the
    /// tail recovery's record and gate reads key on, derived once from
    /// the request the same way the controller derives it.
    pub(crate) family: &'static str,
    /// The reasoning budget in characters this lane learned for the
    /// request's pair; `None` leaves the reasoning watch disarmed.
    pub(crate) reasoning: Option<u32>,
    /// The engine's live reasoning control, when the lane takes it.
    pub(crate) control: Option<ReasoningEnd>,
    /// The trusted checks an optimistic stream judges at stream end;
    /// `None` on the Direct-only watcher, whose judgment is the
    /// contract and step checks alone.
    pub(crate) optimistic: Option<OptimisticChecks>,
}

impl RecoverArm {
    /// The trusted checks an optimistic tail judges: the requested
    /// schema, the configured verifier, the armed code checker. Some
    /// trusted check must exist, or there is nothing to verify and the
    /// request keeps the buffered answer the controller gives it.
    pub(crate) fn optimistic_checks(
        state: &Arc<AppState>,
        request: &Value,
    ) -> Option<OptimisticChecks> {
        let schema = request.get("response_format").is_some();
        let verifier = state.cfg().reasoning_verifier.as_ref().and_then(|config| {
            super::verifier::HttpVerifier::from_config(config, state.adaptive_runtime.eval()).ok()
        });
        let code = state.adaptive_runtime.code_checker().cloned();
        (schema || verifier.is_some() || code.is_some())
            .then_some(OptimisticChecks { verifier, code })
    }

    /// The reasoning budget a streaming recovery watches, for a lane
    /// that can act on it: through a repair round, or by ending the
    /// reasoning in place. `None` when neither is possible - a cut
    /// would then only take the reasoning away from the caller - or
    /// while the pair is too cold for the learned gate to say how long
    /// a passing first attempt reasons.
    pub(crate) fn reasoning_budget(
        state: &AppState,
        model: &str,
        family: &str,
        can_repair: bool,
        can_end_in_place: bool,
    ) -> Option<u32> {
        if !can_repair && !can_end_in_place {
            return None;
        }
        learned::reasoning_budget(state.adaptive_runtime.gate(model, family))
    }

    /// The tail-recovery arm for a streaming Direct-only plan on a
    /// local lane, boxed because it rides inside a request future that
    /// is already large. Also returns whether the child request gained
    /// a field the caller never wrote: a lane whose engine takes
    /// realtime reasoning control arms the completion, so a ramble can
    /// be ended where it runs instead of after the token limit.
    #[allow(clippy::too_many_arguments)] // one request's routing inputs handed over unchanged; a struct would only relocate them
    pub(crate) fn local_stream(
        state: &Arc<AppState>,
        engine: &EngineRef,
        request: &mut Value,
        mode: Mode,
        model: &str,
        headers: &axum::http::HeaderMap,
        key: Option<&KeyCtx>,
        budget_ceilings: Option<super::budget::BudgetCeilings>,
    ) -> (Option<Box<Self>>, bool) {
        let mut recover_request = request.clone();
        recover_request["stream"] = Value::Bool(false);
        super::note_engine_identity(state, engine);
        let plan = controller::direct_only_plan(state, mode, model, request, budget_ceilings);
        let capabilities = super::capabilities::resolve(state, model);
        let control = super::reasoning_control::handle(state, engine, capabilities.can_think);
        if control.is_some() {
            request["reasoning_control"] = Value::Bool(true);
        }
        let can_repair = state.cfg().adaptive.repair && plan.budget.max_calls >= 2;
        let features = super::router::features::inspect(request);
        let family =
            controller::family_for(state, model, mode, controller::CheckFamily::None, &features);
        let arm = RecoverArm {
            state: Arc::clone(state),
            lane: Lane::Local(engine.clone()),
            key: key.cloned(),
            headers: headers.clone(),
            mode,
            model: model.to_string(),
            request: recover_request,
            include_usage: request
                .pointer("/stream_options/include_usage")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            plan,
            family,
            toggles: capabilities.thinking_toggles,
            reasoning: Self::reasoning_budget(state, model, family, can_repair, control.is_some()),
            control,
            optimistic: None,
        };
        let armed = arm.control.is_some();
        (Some(Box::new(arm)), armed)
    }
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
    let stream = recover(arm, body.into_data_stream());
    Response::from_parts(parts, Body::from_stream(stream))
}

/// Run the recovery over a stream of engine SSE bytes and hand back the
/// recovered stream: the one state machine for every lane that streams
/// a first attempt. The ollama lane seats it on the engine stream
/// ahead of its NDJSON translator, so a repaired tail reaches the
/// translator as ordinary content frames.
pub(crate) fn recover<S, E>(
    arm: RecoverArm,
    stream: S,
) -> ReceiverStream<Result<Bytes, std::io::Error>>
where
    S: tokio_stream::Stream<Item = Result<Bytes, E>> + Unpin + Send + 'static,
    E: std::fmt::Display + Send + 'static,
{
    let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(16);
    tokio::spawn(recover_task(arm, stream, tx));
    ReceiverStream::new(rx)
}

/// How the first attempt's stream ended for the recovery.
#[derive(Default)]
enum StreamEnd {
    /// The stream ran to its end, or the recovery stood down and
    /// released it: the tail is judged as received.
    #[default]
    Released,
    /// The transport failed before the stream ended; the string is the
    /// error the engine's stream yielded.
    Failed(String),
    /// The recovery dropped the stream for a repair round.
    Dropped,
}

/// The recovery state machine: forward, hold, judge, repair.
async fn recover_task<S, E>(
    arm: RecoverArm,
    stream: S,
    tx: mpsc::Sender<Result<Bytes, std::io::Error>>,
) where
    S: tokio_stream::Stream<Item = Result<Bytes, E>> + Unpin,
    E: std::fmt::Display,
{
    let started = Instant::now();
    let hold = if arm.optimistic.is_some() {
        HoldPoint::FirstContent
    } else {
        HoldPoint::Terminal
    };
    let mut forwarder = Forwarder {
        tx: &tx,
        buffer: Vec::new(),
        held: Vec::new(),
        holding: false,
        hold,
        answer: StreamedAnswer::default(),
        watch: ReasoningWatch::armed(arm.reasoning),
    };
    // Every error path releases what was held and ends the stream:
    // the caller never receives less than the legacy lane would have
    // delivered, and a WARN says where the recovery stood down.
    let end = forward(&arm, &mut forwarder, stream, started).await;
    let dropped = matches!(end, StreamEnd::Dropped);
    if dropped {
        // A dropped stream's half-read frame belongs to the attempt
        // that was cut away, not to the caller.
        forwarder.buffer.clear();
    } else {
        forwarder.flush_remainder().await;
    }
    let tally = RoundTally::default();
    let mut cost = RecoveryCost {
        tally: &tally,
        repair: None,
    };
    let outcome = judge_and_repair(&arm, &mut forwarder, started, dropped, &mut cost).await;
    // A streamed attempt reports its usage only when the caller asked for
    // usage frames; one that did not is still counted by its calls.
    if let Some(usage) = &forwarder.answer.usage {
        tally.add_usage(usage);
    }
    let cut = forwarder.watch.cut();
    // A length the lane forced is not the length the model chose: only
    // an uncut pass teaches the learned budget.
    let reasoning_chars = (matches!(outcome, TailOutcome::Passed) && cut.is_none())
        .then(|| characters_in(&forwarder.answer.reasoning_content));
    record_outcome(&arm, &arm.model, outcome, reasoning_chars, cut, &cost);
    // A passing tail is the legacy stream, byte for byte: no comment,
    // no synthesized framing. The receipt rides only on a tail the
    // recovery actually touched — an SSE comment line after [DONE],
    // ignored by OpenAI-compatible clients, greppable by tools.
    if cut.is_some() || !matches!(outcome, TailOutcome::Passed) {
        let receipt = AdaptiveReceipt::stream_repair(
            arm.mode,
            receipt_reasons(&arm.plan, outcome, cut).as_slice(),
            arm.plan.budget_source,
            tail_checks(
                arm.optimistic.as_ref(),
                arm.request.get("response_format").is_some(),
            ),
            outcome,
            u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
            cost.repair.as_ref(),
            cost.tally.engine_ms(),
        );
        let comment = receipt.render();
        // The same record in the log: a lane whose framing has no room
        // for the comment (ollama NDJSON) still leaves the trace.
        tracing::info!(
            model = %arm.model,
            "stream tail recovery: {comment}"
        );
        let _ = tx
            .send(Ok(Bytes::from(format!(
                ": x-blazar-adaptive-result {comment}\n\n"
            ))))
            .await;
    }
    // A transport failure is never masked: unless the repair settled
    // the request, the caller's body fails exactly as the lane's own
    // stream would have failed it.
    if let Some(error) = body_failure(&end, outcome) {
        let _ = tx.send(Err(error)).await;
    }
}

/// The error that must end the caller's body, if any.
fn body_failure(end: &StreamEnd, outcome: TailOutcome) -> Option<std::io::Error> {
    match end {
        StreamEnd::Failed(error) if !matches!(outcome, TailOutcome::Repaired) => {
            Some(std::io::Error::other(error.clone()))
        }
        StreamEnd::Failed(_) | StreamEnd::Released | StreamEnd::Dropped => None,
    }
}

/// Forward the stream until it ends, the caller leaves, the recovery
/// stands down, or the reasoning outruns its budget. The stream lives
/// inside this function so that a cut drops it before any repair round
/// is issued: an engine cancels a completion whose client went away,
/// and the repair must not queue behind a ramble still running.
async fn forward<S, E>(
    arm: &RecoverArm,
    forwarder: &mut Forwarder<'_>,
    mut stream: S,
    started: Instant,
) -> StreamEnd
where
    S: tokio_stream::Stream<Item = Result<Bytes, E>> + Unpin,
    E: std::fmt::Display,
{
    loop {
        let mut tripped = false;
        while let Some(chunk) = stream.next().await {
            let chunk = match chunk {
                Ok(chunk) => chunk,
                Err(error) => {
                    tracing::warn!(
                        model = %arm.model,
                        "stream tail recovery stood down: the first attempt's stream failed: {error}"
                    );
                    return StreamEnd::Failed(error.to_string());
                }
            };
            match forwarder.absorb(chunk).await {
                Step::Continue => {}
                // The held bytes outran the size guard.
                Step::StoodDown => return StreamEnd::Released,
                Step::Tripped => {
                    tripped = true;
                    break;
                }
            }
        }
        if !tripped {
            return StreamEnd::Released; // the stream ended on its own
        }
        if end_reasoning(arm, forwarder, started).await == Resolution::Dropped {
            return StreamEnd::Dropped;
        }
        // The engine answers in the same stream, or nothing could be
        // done and the stream runs on.
    }
}

/// How a tripped reasoning watch was settled.
#[derive(PartialEq, Eq)]
enum Resolution {
    /// The stream runs on: the engine ended the reasoning in place, or
    /// the watch stood down.
    InPlace,
    /// The attempt was dropped for a repair round.
    Dropped,
}

/// Act on a reasoning that outran its budget. An engine with live
/// reasoning control is asked first to end the reasoning and answer in
/// the same stream. Otherwise the attempt is dropped and the existing
/// repair path answers without thinking - but only where a repair can
/// follow and still make the deadline; otherwise the watch stands down
/// and the caller receives the stream the lane set out to deliver.
async fn end_reasoning(
    arm: &RecoverArm,
    forwarder: &mut Forwarder<'_>,
    started: Instant,
) -> Resolution {
    let chars = forwarder.answer.reasoning_chars;
    let budget = forwarder.watch.budget.unwrap_or_default();
    let completion = forwarder.answer.id.clone();
    if let (Some(control), Some(completion)) = (&arm.control, completion) {
        match control
            .end(&arm.state, &arm.state.adaptive_runtime, &completion)
            .await
        {
            Ok(true) => {
                tracing::info!(
                    model = %arm.model,
                    chars,
                    budget,
                    "stream reasoning outran its budget; the engine ended the reasoning in place"
                );
                forwarder.watch.resolve(Some(Cut::Engine));
                return Resolution::InPlace;
            }
            Ok(false) => tracing::info!(
                model = %arm.model,
                chars,
                budget,
                "stream reasoning outran its budget; the engine did not take the reasoning control"
            ),
            Err(error) => tracing::warn!(
                model = %arm.model,
                chars,
                budget,
                "stream reasoning outran its budget; the reasoning control failed: {error}"
            ),
        }
    }
    if !repair_is_possible(arm) || !repair_has_time(arm.plan.budget.deadline_ms, started) {
        tracing::info!(
            model = %arm.model,
            chars,
            budget,
            "stream reasoning outran its budget, but no repair could follow it; letting the stream finish"
        );
        forwarder.watch.resolve(None);
        return Resolution::InPlace;
    }
    tracing::info!(
        model = %arm.model,
        chars,
        budget,
        "stream reasoning outran its budget; dropping the attempt for a repair round without thinking"
    );
    forwarder.watch.resolve(Some(Cut::Abort));
    Resolution::Dropped
}

/// Whether the lane's configuration allows a repair round at all.
fn repair_is_possible(arm: &RecoverArm) -> bool {
    arm.state.cfg().adaptive.repair && arm.plan.budget.max_calls >= 2
}

/// Whether the deadline still leaves a repair round a real chance: more
/// than a quarter of the plan must remain, and a plan long enough to fund
/// the reserve must leave the reserve itself.
fn repair_has_time(deadline_ms: u64, started: Instant) -> bool {
    let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let reserve_ms = (deadline_ms / 4).max(REPAIR_RESERVE_MS.min(deadline_ms / 2));
    deadline_ms.saturating_sub(elapsed_ms) > reserve_ms
}

/// The checks a tail recovery judged, for its receipt: the contract
/// and step checks every tail runs, plus the trusted set an optimistic
/// arm carried, in the controller's own order.
fn tail_checks(optimistic: Option<&OptimisticChecks>, schema: bool) -> Vec<&'static str> {
    let mut checks = vec!["contract", "steps"];
    if let Some(optimistic) = optimistic {
        if schema {
            checks.insert(0, "schema");
        }
        if optimistic.code.is_some() {
            checks.push("code");
        }
        if optimistic.verifier.is_some() {
            checks.push("verifier");
        }
    }
    checks
}

/// The reasons for a tail-recovery receipt: the plan's own vocabulary
/// plus the repair marker when a repair round ran, and the cut marker
/// when the reasoning was cut.
fn receipt_reasons(plan: &RoutePlan, outcome: TailOutcome, cut: Option<Cut>) -> Vec<&'static str> {
    let mut reasons = plan.reasons.clone();
    if matches!(outcome, TailOutcome::Repaired | TailOutcome::Unrepaired) {
        reasons.push(reason::CONTRACT_FAILURE_REPAIR);
    }
    match cut {
        Some(Cut::Engine) => reasons.push(reason::REASONING_CUT_ENGINE),
        Some(Cut::Abort) => reasons.push(reason::REASONING_CUT_ABORT),
        None => {}
    }
    reasons
}

/// Watches a live stream's reasoning against the learned budget.
struct ReasoningWatch {
    budget: Option<u32>,
    state: WatchState,
}

#[derive(Default, PartialEq, Eq)]
enum WatchState {
    #[default]
    Armed,
    /// The reasoning outran the budget; the recovery is acting on it.
    Tripped,
    /// Nothing will be done: the answer started, or no cut could help.
    Disarmed,
    Cut(Cut),
}

impl ReasoningWatch {
    fn armed(budget: Option<u32>) -> Self {
        let state = if budget.is_some() {
            WatchState::Armed
        } else {
            WatchState::Disarmed
        };
        Self { budget, state }
    }

    /// Read one forwarded frame's answer. Returns true exactly once:
    /// when the reasoning outran the budget while no answer token had
    /// been shown. The first answer token disarms the watch - from then
    /// on the stream is the caller's.
    fn observe(&mut self, answer: &StreamedAnswer) -> bool {
        match self.state {
            WatchState::Armed => {}
            _ => return false,
        }
        if answer.started() {
            self.state = WatchState::Disarmed;
            return false;
        }
        if self
            .budget
            .is_some_and(|budget| answer.reasoning_chars > budget)
        {
            self.state = WatchState::Tripped;
            return true;
        }
        false
    }

    /// Record how the trip was settled; `None` stands the watch down.
    fn resolve(&mut self, cut: Option<Cut>) {
        self.state = match cut {
            Some(cut) => WatchState::Cut(cut),
            None => WatchState::Disarmed,
        };
    }

    fn cut(&self) -> Option<Cut> {
        match self.state {
            WatchState::Cut(cut) => Some(cut),
            _ => None,
        }
    }
}

/// What one absorbed chunk means for the recovery.
#[derive(PartialEq, Eq)]
enum Step {
    Continue,
    /// The recovery must stand down and pass the rest through raw.
    StoodDown,
    /// The reasoning outran its budget while no answer was shown.
    Tripped,
}

/// Where a forwarder starts holding the stream back for judgment.
#[derive(Clone, Copy, PartialEq, Eq)]
enum HoldPoint {
    /// Hold from the terminal frame onward: the Direct-only watcher,
    /// whose judgment can only replace a stream that never answered.
    Terminal,
    /// Hold from the first answer token onward: the optimistic
    /// trusted-check mode, whose judgment may replace the answer
    /// because the caller never received it. Reasoning frames keep
    /// flowing, so a thinking model's chain stays live.
    FirstContent,
}

/// Byte-forwarding with hold-back, sized to the same bound the
/// controller places on any adaptive response.
struct Forwarder<'a> {
    tx: &'a mpsc::Sender<Result<Bytes, std::io::Error>>,
    /// Raw bytes not yet split into complete SSE frames.
    buffer: Vec<u8>,
    /// Frames from the hold point onward, held for judgment.
    held: Vec<u8>,
    holding: bool,
    /// Where this stream's hold-back begins.
    hold: HoldPoint,
    answer: StreamedAnswer,
    watch: ReasoningWatch,
}

impl Forwarder<'_> {
    /// Take one chunk from the stream.
    async fn absorb(&mut self, chunk: Bytes) -> Step {
        self.buffer.extend_from_slice(&chunk);
        while let Some(frame_end) = find_frame_end(&self.buffer) {
            let frame: Bytes = Bytes::from(self.buffer.drain(..frame_end).collect::<Vec<u8>>());
            if self.holding {
                if self.held.len() + frame.len() > transport::MAX_ADAPTIVE_RESPONSE_BYTES {
                    tracing::warn!(
                        "stream tail recovery stood down: the held tail passed the size bound"
                    );
                    return Step::StoodDown;
                }
                self.answer.absorb_usage(&frame);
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
            // The optimistic hold-back starts at the stream's first
            // answer token: everything before it - the role frame and
            // the reasoning - is the caller's the moment it exists,
            // and everything from it on is judged before delivery.
            if self.hold == HoldPoint::FirstContent && carries_answer_content(&frame) {
                self.holding = true;
                self.held.extend_from_slice(&frame);
                continue;
            }
            if self.tx.send(Ok(frame)).await.is_err() {
                // The caller walked away; nothing left to protect.
                return Step::StoodDown;
            }
            // The frame that crosses the budget is still the caller's;
            // the watch reads the answer only once it was forwarded.
            if self.watch.observe(&self.answer) {
                return Step::Tripped;
            }
        }
        Step::Continue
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

    /// Release what the stream still owed the caller: the held tail as
    /// it was received, or - for a stream that was dropped before it
    /// finished - a closing frame under the stream's own identity.
    async fn release(&mut self, dropped: bool) {
        if dropped {
            let close = sse::render_close(self.answer.identity(), "length");
            let _ = self.tx.send(Ok(close)).await;
            return;
        }
        let held = Bytes::from(std::mem::take(&mut self.held));
        if !held.is_empty() {
            let _ = self.tx.send(Ok(held)).await;
        }
    }

    /// Stream the repaired answer as SSE content chunks with a
    /// corrected finish reason, continuing the first attempt's stream.
    async fn stream_repair(&mut self, revised: &Value, include_usage: bool) {
        let tail = sse::render_tail(revised, self.answer.identity(), include_usage);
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

/// Whether an SSE frame carries the stream's first answer token: any
/// delta whose `content` is a non-empty string. Reasoning deltas and
/// empty content deltas keep flowing to the caller.
fn carries_answer_content(frame: &[u8]) -> bool {
    data_frames(frame).iter().any(|value| {
        value
            .pointer("/choices/0/delta/content")
            .and_then(Value::as_str)
            .is_some_and(|content| !content.is_empty())
    })
}

/// The answer a stream assembled, reconstructed into the buffered
/// shape the check and repair machinery already speaks.
/// The JSON chunks one SSE frame carries, in order.
fn data_frames(frame: &[u8]) -> Vec<Value> {
    let text = String::from_utf8_lossy(frame).into_owned();
    text.lines()
        .filter_map(|line| line.strip_prefix("data:"))
        .map(|data| data.strip_prefix(' ').unwrap_or(data).trim())
        .filter(|data| *data != "[DONE]" && !data.is_empty())
        .filter_map(|data| serde_json::from_str::<Value>(data).ok())
        .collect()
}

#[derive(Default)]
struct StreamedAnswer {
    id: Option<String>,
    model: Option<String>,
    created: Option<u64>,
    content: String,
    reasoning_content: String,
    /// The reasoning length in characters; the budget compares
    /// characters, so the stream never rescan its growing text.
    reasoning_chars: u32,
    tool_calls: Option<Value>,
    finish: Option<String>,
    usage: Option<Value>,
}

impl StreamedAnswer {
    /// Read one complete frame's contribution to the answer.
    fn absorb_frame(&mut self, frame: &[u8]) {
        for chunk in data_frames(frame) {
            self.absorb_chunk(&chunk);
        }
    }

    /// Read only a frame's usage report. Frames held for judgment are
    /// not answer text, but the usage frame rides behind the finish
    /// reason and is the one place a streamed attempt states its cost.
    fn absorb_usage(&mut self, frame: &[u8]) {
        for chunk in data_frames(frame) {
            if let Some(usage) = chunk.get("usage").filter(|usage| usage.is_object()) {
                self.usage = Some(usage.clone());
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
        if let Some(reasoning) = delta
            .get("reasoning_content")
            .or_else(|| delta.get("reasoning"))
            .and_then(Value::as_str)
        {
            self.reasoning_content.push_str(reasoning);
            self.reasoning_chars = self
                .reasoning_chars
                .saturating_add(characters_in(reasoning));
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

    /// Whether the answer itself began: content or a tool call. From
    /// that point the stream is the caller's, whatever its length.
    fn started(&self) -> bool {
        !self.content.is_empty() || self.tool_calls.is_some()
    }

    /// The identity the client saw in the forwarded chunks.
    fn identity(&self) -> sse::StreamIdentity<'_> {
        sse::StreamIdentity {
            id: self.id.as_deref(),
            model: self.model.as_deref(),
            created: self.created,
        }
    }
}

/// What the contract check said about the streamed answer.
enum Judgment {
    Passed,
    Failed(String),
}

/// What the recovery spent, kept for its receipt and its record: the
/// tally every round feeds, and the repair round's own charge once it
/// answered - the one stage this recovery ledgers.
struct RecoveryCost<'a> {
    tally: &'a RoundTally,
    repair: Option<super::cost::StageCost>,
}

/// Run the objective contract check on the assembled answer and, when
/// it failed, one bounded repair round. The held bytes decide the
/// delivery: released untouched for anything but a repaired answer. A
/// dropped attempt is judged by that fact alone - there is no finished
/// answer to inspect - and its repair runs without thinking.
async fn judge_and_repair(
    arm: &RecoverArm,
    forwarder: &mut Forwarder<'_>,
    started: Instant,
    dropped: bool,
    cost: &mut RecoveryCost<'_>,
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
    // An optimistic stream judges the trusted set it carries in the
    // controller's own order; the Direct-only watcher judges the
    // contract and step checks alone.
    let detail = match &arm.optimistic {
        Some(checks) => match judge_optimistic(arm, checks, &body, &ctx, dropped).await {
            Judgment::Passed => {
                forwarder.release(dropped).await;
                return TailOutcome::Passed;
            }
            Judgment::Failed(detail) => detail,
        },
        None => match judge(arm, &body, &ctx, dropped) {
            Judgment::Passed => {
                forwarder.release(dropped).await;
                return TailOutcome::Passed;
            }
            Judgment::Failed(detail) => detail,
        },
    };
    // Whatever already streamed is rendered on the caller's side. A
    // truncated answer that showed content cannot be repaired without
    // stitching two answers together, so it is delivered exactly as the
    // lane produced it. Only a stream that never showed an answer token
    // is recoverable - which an optimistic stream is by construction:
    // its content was held from the first token and never delivered.
    if !dropped
        && (forwarder.answer.hands_off_tools()
            || (arm.optimistic.is_none() && !forwarder.answer.content.is_empty()))
    {
        forwarder.release(dropped).await;
        return TailOutcome::Passed;
    }
    if !repair_is_possible(arm) {
        forwarder.release(dropped).await;
        return TailOutcome::Unrepaired;
    }

    let mut repair_request = arm.request.clone();
    let assistant = body
        .pointer("/choices/0/message")
        .cloned()
        .unwrap_or_else(|| json!({"role": "assistant", "content": ""}));
    if let Err(error) =
        controller::append_revision_prompt(&mut repair_request, &assistant, Some(&detail))
    {
        tracing::warn!(
            model = %arm.model,
            "stream tail recovery released the held tail: {error}"
        );
        forwarder.release(dropped).await;
        return TailOutcome::Unrepaired;
    }
    // An objective non-answer gets the retry with the template's
    // thinking mode off: the ramble that caused it must not eat the
    // second budget too.
    if dropped
        || checks::is_non_answer(
            &forwarder.answer.content,
            forwarder.answer.finish.as_deref(),
        )
    {
        controller::retry_without_thinking(&mut repair_request, arm.toggles);
    }
    repair_and_stream(
        arm,
        forwarder,
        &repair_request,
        &ctx,
        started,
        dropped,
        cost,
    )
    .await
}

/// The full check set an optimistic stream judges at stream end, in
/// the controller's own order: the requested schema, the contract, the
/// step-wise reasoning chain, then the armed code and verifier checks.
/// A dropped attempt fails by construction. The first failure's detail
/// rides the repair prompt, exactly as a buffered round's would.
async fn judge_optimistic(
    arm: &RecoverArm,
    checks: &OptimisticChecks,
    body: &Value,
    ctx: &crate::sentinel::RequestCtx,
    dropped: bool,
) -> Judgment {
    if dropped {
        return Judgment::Failed("the reasoning outran its budget before any answer".to_string());
    }
    let body_bytes = serde_json::to_vec(body).unwrap_or_default();
    let inspection = arm.state.sentinel.inspect(ctx, &body_bytes, 200);
    if let Some(format) = arm.request.get("response_format")
        && let Some(schema) = checks::SchemaRequest::from_response_format(format)
    {
        let verdict = checks::schema(&arm.state.sentinel, schema, &inspection);
        if verdict.failed() {
            return Judgment::Failed(verdict.detail);
        }
    }
    let verdict = checks::contract(&inspection);
    if verdict.failed() {
        return Judgment::Failed(verdict.detail);
    }
    if let Some(reasoning) = body
        .pointer("/choices/0/message/reasoning_content")
        .or_else(|| body.pointer("/choices/0/message/reasoning"))
        .and_then(Value::as_str)
    {
        let verdict = checks::steps(reasoning);
        if verdict.failed() {
            return Judgment::Failed(verdict.detail);
        }
    }
    // A tool handoff is not an answer to run or verify.
    let answer = body
        .pointer("/choices/0/message/content")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if let Some(runner) = &checks.code {
        let verdict = runner.check(answer).await;
        if verdict.failed() {
            return Judgment::Failed(verdict.detail);
        }
    }
    if let Some(verifier) = &checks.verifier {
        let verdict = verifier
            .verify(&controller::task_context(&arm.request), answer)
            .await;
        if verdict.failed() {
            return Judgment::Failed(verdict.detail);
        }
    }
    Judgment::Passed
}

/// The contract and step checks on the streamed answer; a dropped
/// attempt fails by construction, since it never reached an answer.
/// The reasoning chain judges step-wise only after the answer under it
/// clears the contract, the same order the buffered ladder uses.
fn judge(
    arm: &RecoverArm,
    body: &Value,
    ctx: &crate::sentinel::RequestCtx,
    dropped: bool,
) -> Judgment {
    if dropped {
        return Judgment::Failed("the reasoning outran its budget before any answer".to_string());
    }
    let body_bytes = serde_json::to_vec(body).unwrap_or_default();
    let inspection = arm.state.sentinel.inspect(ctx, &body_bytes, 200);
    let verdict = checks::contract(&inspection);
    if verdict.failed() {
        return Judgment::Failed(verdict.detail);
    }
    match body
        .pointer("/choices/0/message/reasoning_content")
        .or_else(|| body.pointer("/choices/0/message/reasoning"))
        .and_then(Value::as_str)
    {
        None => Judgment::Passed,
        Some(reasoning) => {
            let verdict = checks::steps(reasoning);
            if verdict.failed() {
                Judgment::Failed(verdict.detail)
            } else {
                Judgment::Passed
            }
        }
    }
}

/// One repair round, checked again and streamed as the tail when it
/// answers; any other outcome releases what the stream still owed.
async fn repair_and_stream(
    arm: &RecoverArm,
    forwarder: &mut Forwarder<'_>,
    repair_request: &Value,
    ctx: &crate::sentinel::RequestCtx,
    started: Instant,
    dropped: bool,
    cost: &mut RecoveryCost<'_>,
) -> TailOutcome {
    let unrepaired = |message: String| {
        tracing::warn!(
            model = %arm.model,
            "stream tail recovery released the held tail: {message}"
        );
    };
    let round_started = Instant::now();
    let tokens_before = cost.tally.tokens();
    let engine_before = cost.tally.engine_ms();
    let revised = match repair_round(arm, repair_request, started).await {
        Ok(revised) => revised,
        Err(message) => {
            unrepaired(message);
            forwarder.release(dropped).await;
            return TailOutcome::Unrepaired;
        }
    };
    let value = match serde_json::from_slice::<Value>(&revised.body) {
        Ok(value) => value,
        Err(error) => {
            unrepaired(format!(
                "the repair round answered unparseable JSON: {error}"
            ));
            forwarder.release(dropped).await;
            return TailOutcome::Unrepaired;
        }
    };
    // The round answered, so it was spent whatever the check says next.
    cost.tally.add(&revised.body);
    cost.repair = Some(super::cost::StageCost {
        name: "repair",
        ms: u64::try_from(round_started.elapsed().as_millis()).unwrap_or(u64::MAX),
        tokens: cost
            .tally
            .tokens()
            .map(|after| after.since(tokens_before.unwrap_or_default())),
        engine_ms: cost
            .tally
            .engine_ms()
            .zip(engine_before)
            .map(|(after, before)| after.saturating_sub(before)),
    });
    let inspection = arm
        .state
        .sentinel
        .inspect(ctx, &revised.body, revised.status.as_u16());
    if checks::contract(&inspection).failed() {
        forwarder.release(dropped).await;
        return TailOutcome::Unrepaired;
    }
    // The repair round's reasoning judges the same way the streamed
    // attempt's did: a chain that loops on one step did not settle
    // the recovery, and the tail the caller saw still stands.
    if let Some(reasoning) = value
        .pointer("/choices/0/message/reasoning_content")
        .or_else(|| value.pointer("/choices/0/message/reasoning"))
        .and_then(Value::as_str)
        && checks::steps(reasoning).failed()
    {
        forwarder.release(dropped).await;
        return TailOutcome::Unrepaired;
    }
    // A dropped attempt never reported its usage: the merged usage is
    // then the repair round's own, and nothing is estimated for the
    // attempt that was cut away.
    let mut merged_usage = forwarder.answer.usage.clone();
    controller::merge_usage(&mut merged_usage, &value);
    let mut tail_body = value;
    if let Some(usage) = merged_usage {
        tail_body["usage"] = usage;
    }
    forwarder.stream_repair(&tail_body, arm.include_usage).await;
    TailOutcome::Repaired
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
                "openai-chat",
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
/// its own reports how long it reasoned, in characters; a cut is
/// counted, and counts as gained when the request still ended with an
/// answer. `tally` carries what the turn's rounds reported: the repair
/// round's body, and the streamed attempt's usage frame when the caller
/// asked for one.
fn record_outcome(
    arm: &RecoverArm,
    model: &str,
    outcome: TailOutcome,
    reasoning_chars: Option<u32>,
    cut: Option<Cut>,
    cost: &RecoveryCost,
) {
    let repair_ran = !matches!(outcome, TailOutcome::Passed);
    let rescued = matches!(outcome, TailOutcome::Repaired);
    let cut = cut.is_some();
    let run_cost = RunCost::of(
        cost.tally,
        matches!(outcome, TailOutcome::Passed | TailOutcome::Repaired),
    );
    arm.state.adaptive_runtime.record(
        StatsKey {
            model: model.to_string(),
            task_family: arm.family.to_string(),
        },
        RequestOutcome {
            first_pass: !repair_ran,
            repairs: u32::from(repair_ran),
            repair_gained: rescued,
            samples: 0,
            agreement: None,
            rescued,
            parallel_gained: false,
            think_used: false,
            escalate_used: false,
            escalate_gained: false,
            think_gained: false,
            decompose_used: false,
            decompose_agent: false,
            decompose_gained: false,
            extra_calls: u32::from(repair_ran),
            reasoning_chars,
            reasoning_cut: cut,
            reasoning_cut_gained: cut && !matches!(outcome, TailOutcome::Unrepaired),
            search_used: false,
            search_gained: false,
            accepted: run_cost.accepted,
            prompt_tokens: run_cost.tokens.prompt,
            completion_tokens: run_cost.tokens.completion,
            engine_ms: run_cost.engine_ms,
            stage_spend: cost.repair.as_ref().map_or_else(Default::default, |stage| {
                StageSpendLedger::from_stages(std::slice::from_ref(stage))
            }),
        },
    );
}

/// Length of a piece of text in characters, saturating rather than
/// wrapping on a stream that outran the `u32` the statistics carry.
fn characters_in(text: &str) -> u32 {
    u32::try_from(text.chars().count()).unwrap_or(u32::MAX)
}

#[cfg(test)]
mod tests {
    #![allow(non_snake_case)] // suite convention: unit__scenario__expected

    use super::*;

    fn answer(reasoning: &str, content: &str) -> StreamedAnswer {
        let mut answer = StreamedAnswer {
            content: content.to_string(),
            ..StreamedAnswer::default()
        };
        answer.absorb_chunk(&json!({"choices": [{"delta": {"reasoning_content": reasoning}}]}));
        answer
    }

    #[test]
    fn unit__carries_answer_content__only_answer_tokens_carry() {
        let frame = |delta: &str| {
            format!(
                "data: {{\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{{\"index\":0,\"delta\":{delta},\"finish_reason\":null}}]}}\n\n"
            )
        };
        assert!(carries_answer_content(
            frame("{\"content\":\"Paris\"}").as_bytes()
        ));
        assert!(!carries_answer_content(
            frame("{\"content\":\"\"}").as_bytes()
        ));
        assert!(!carries_answer_content(
            frame("{\"role\":\"assistant\"}").as_bytes()
        ));
        assert!(!carries_answer_content(
            frame("{\"reasoning_content\":\"thinking\"}").as_bytes()
        ));
        assert!(!carries_answer_content(b"data: [DONE]\n\n"));
    }

    #[tokio::test]
    async fn unit__forwarder__holds_from_the_first_answer_token_not_the_reasoning() {
        let (tx, mut rx) = mpsc::channel(16);
        let mut forwarder = Forwarder {
            tx: &tx,
            buffer: Vec::new(),
            held: Vec::new(),
            holding: false,
            hold: HoldPoint::FirstContent,
            answer: StreamedAnswer::default(),
            watch: ReasoningWatch::armed(None),
        };
        let frame = |delta: &str| {
            format!(
                "data: {{\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{{\"index\":0,\"delta\":{delta},\"finish_reason\":null}}]}}\n\n"
            )
        };
        // Role and reasoning frames are the caller's the moment they
        // exist; the first answer token starts the hold.
        for delta in [
            "{\"role\":\"assistant\"}",
            "{\"reasoning_content\":\"thinking it through\"}",
        ] {
            let step = forwarder.absorb(Bytes::from(frame(delta))).await;
            assert!(matches!(step, Step::Continue));
        }
        let step = forwarder
            .absorb(Bytes::from(frame("{\"content\":\"Paris\"}")))
            .await;
        assert!(matches!(step, Step::Continue));
        let step = forwarder.absorb(Bytes::from("data: [DONE]\n\n")).await;
        assert!(matches!(step, Step::Continue));
        // The live half: role and reasoning, nothing else.
        let mut live = Vec::new();
        while let Ok(frame) = rx.try_recv() {
            if let Ok(frame) = frame {
                live.push(String::from_utf8_lossy(&frame).to_string());
            }
        }
        assert_eq!(live.len(), 2, "role and reasoning forward live: {live:?}");
        assert!(live[0].contains("\"role\":\"assistant\""));
        assert!(live[1].contains("thinking it through"));
        // The held half: content and terminal, judged before delivery.
        assert!(
            String::from_utf8_lossy(&forwarder.held).contains("\"content\":\"Paris\""),
            "the answer is held back: {}",
            String::from_utf8_lossy(&forwarder.held)
        );
        assert!(forwarder.held.windows(6).any(|window| window == b"[DONE]"));
        assert_eq!(forwarder.answer.content, "Paris");
    }

    #[test]
    fn unit__tail_checks__name_what_the_tail_judges() {
        assert_eq!(tail_checks(None, true), ["contract", "steps"]);
        let bare = OptimisticChecks {
            verifier: None,
            code: None,
        };
        assert_eq!(tail_checks(Some(&bare), false), ["contract", "steps"]);
        assert_eq!(
            tail_checks(Some(&bare), true),
            ["schema", "contract", "steps"]
        );
        let checker = OptimisticChecks {
            verifier: None,
            code: Some(crate::adaptive::code::CodeRunner::from_config(
                &blazar_core::CodeCheckerConfig::default(),
            )),
        };
        assert_eq!(
            tail_checks(Some(&checker), false),
            ["contract", "steps", "code"]
        );
    }

    #[test]
    fn unit__streamed_answer__the_usage_frame_behind_the_finish_reason_is_read() {
        let mut answer = StreamedAnswer::default();
        answer.absorb_frame(
            b"data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"60 minutes\"},\"finish_reason\":null}]}\n\n",
        );
        answer.absorb_frame(
            b"data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
        );
        assert_eq!(answer.usage, None, "no usage report yet");

        // The usage frame arrives once the finish reason is held back.
        answer.absorb_usage(
            b"data: {\"id\":\"c1\",\"choices\":[],\"usage\":{\"prompt_tokens\":40,\"completion_tokens\":9,\"total_tokens\":49}}\n\n",
        );
        assert_eq!(
            answer.usage,
            Some(json!({"prompt_tokens": 40, "completion_tokens": 9, "total_tokens": 49}))
        );
        assert_eq!(answer.content, "60 minutes", "the usage frame adds no text");

        // A held frame that carries no usage leaves the report alone.
        answer.absorb_usage(b"data: [DONE]\n\n");
        assert_eq!(
            answer
                .usage
                .as_ref()
                .and_then(|usage| usage["prompt_tokens"].as_u64()),
            Some(40)
        );
    }

    #[test]
    fn unit__reasoning_watch__trips_once_when_the_reasoning_outruns_the_budget() {
        let mut watch = ReasoningWatch::armed(Some(10));
        assert!(!watch.observe(&answer("0123456789", "")), "at the budget");
        assert!(watch.observe(&answer("0123456789x", "")), "one past it");
        assert!(
            !watch.observe(&answer("0123456789xxxxxxxxxx", "")),
            "once only"
        );
        assert!(
            !watch.observe(&answer("0123456789xxxxxxxxxx", "now")),
            "once only, even past an answer"
        );
    }

    #[test]
    fn unit__reasoning_watch__the_first_answer_token_disarms_it() {
        let mut watch = ReasoningWatch::armed(Some(2));
        assert!(!watch.observe(&answer("0123456789", "answer")));
        assert!(
            !watch.observe(&answer("0123456789", "")),
            "disarmed for the rest of the stream"
        );
        let mut tools = ReasoningWatch::armed(Some(2));
        let mut call = StreamedAnswer::default();
        call.absorb_chunk(&json!({"choices": [{"delta": {"tool_calls": [{"id": "call_1"}]}}]}));
        assert!(!tools.observe(&call), "a tool call is an answer too");
        assert!(!tools.observe(&answer("0123456789", "")));
    }

    #[test]
    fn unit__reasoning_watch__no_budget_means_no_watch() {
        let mut watch = ReasoningWatch::armed(None);
        assert!(!watch.observe(&answer(&"x".repeat(100_000), "")));
        assert_eq!(watch.cut(), None);
    }

    #[test]
    fn unit__reasoning_watch__resolve_records_the_cut_or_stands_down() {
        let mut watch = ReasoningWatch::armed(Some(1));
        assert!(watch.observe(&answer("xx", "")));
        watch.resolve(Some(Cut::Abort));
        assert_eq!(watch.cut(), Some(Cut::Abort));
        let mut watch = ReasoningWatch::armed(Some(1));
        assert!(watch.observe(&answer("xx", "")));
        watch.resolve(None);
        assert_eq!(watch.cut(), None);
        assert!(!watch.observe(&answer("xxxx", "")), "stood down for good");
    }

    #[test]
    fn unit__repair_has_time__needs_the_reserve_after_the_cut() {
        let ago = |ms: u64| {
            Instant::now()
                .checked_sub(Duration::from_millis(ms))
                .expect("the clock reaches back")
        };
        assert!(repair_has_time(30_000, Instant::now()));
        assert!(
            repair_has_time(1_000, Instant::now()),
            "a short deadline still qualifies at once"
        );
        assert!(!repair_has_time(30_000, ago(22_500)));
        assert!(!repair_has_time(6_000, ago(4_500)));
        assert!(repair_has_time(6_000, ago(4_000)));
    }

    #[test]
    fn unit__receipt_reasons__name_the_cut_that_ran() {
        let plan = RoutePlan {
            ladder: vec![],
            budget: super::super::budget::Budget {
                max_calls: 1,
                max_parallel: 1,
                deadline_ms: 1000,
            },
            budget_source: "static",
            reasons: vec![],
        };
        assert_eq!(
            receipt_reasons(&plan, TailOutcome::Passed, None),
            Vec::<&str>::new()
        );
        assert_eq!(
            receipt_reasons(&plan, TailOutcome::Passed, Some(Cut::Engine)).as_slice(),
            [reason::REASONING_CUT_ENGINE]
        );
        assert_eq!(
            receipt_reasons(&plan, TailOutcome::Repaired, Some(Cut::Abort)).as_slice(),
            [reason::CONTRACT_FAILURE_REPAIR, reason::REASONING_CUT_ABORT]
        );
    }

    #[test]
    fn unit__body_failure__a_failed_stream_fails_the_body_unless_the_repair_settled_it() {
        let failed = StreamEnd::Failed("connection reset".to_string());
        let error =
            body_failure(&failed, TailOutcome::Unrepaired).expect("an unrepaired failure surfaces");
        assert_eq!(error.to_string(), "connection reset");
        assert!(
            body_failure(&failed, TailOutcome::Repaired).is_none(),
            "a repair that answered settles the request"
        );
        assert!(
            body_failure(&failed, TailOutcome::Passed).is_some(),
            "a partial answer already shown does not hide a truncated stream"
        );
        assert!(body_failure(&StreamEnd::Released, TailOutcome::Unrepaired).is_none());
        assert!(body_failure(&StreamEnd::Dropped, TailOutcome::Unrepaired).is_none());
    }
}
