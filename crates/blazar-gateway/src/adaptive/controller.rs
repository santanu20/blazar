//! The adaptive controller: evaluate, then escalate (v2 §6, v3 §3).
//!
//! The first attempt is the adapter's existing buffered round. After an
//! answer exists the controller owns every later call through one
//! [`ChatRound`] transport, walking the router's ladder in order:
//! Direct, Repair, Parallel (a resample under a trusted check, a
//! consensus vote without one), Search. Every model call counts against
//! the budget and every await sits under the request deadline.
//!
//! The decision core is pure ([`next_move`], [`burst_size`],
//! [`consensus_vote`]): the loop drives it with the run's counters, and
//! the unit tests drive the whole table without a transport.
//!
//! Receipts (v3 §4) are built once per request and rendered once; they
//! never contain request content.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::Value;

use blazar_core::AdaptiveMode;

use crate::state::AppState;
use blazar_runtime::EngineRef;
use futures::future::BoxFuture;

use super::budget::BudgetCeilings;
use super::checks::{self, Check, SchemaRequest, Verdict};
use super::cost::{RoundTally, RunCost, Tokens};
use super::router::features;
use super::router::headroom::{self, Admission, Headroom};
use super::router::learned::{LearnedGate, explores, measured_fruitless};
use super::router::{
    self, Decomposition, FirstAttempt, ModelCapabilities, RouteContext, RoutePlan, Stage,
};
use super::stats::{RequestOutcome, StatsKey};
use super::stream_recover::TailOutcome;
use super::transport::{BufferedResponse, ChatRound, CountedRounds};
use super::verifier::HttpVerifier;

use crate::adaptive::Mode;

/// The run's final answer plus the receipts that describe how it was
/// produced. The lane adapters rebuild their response shape around it.
pub(crate) struct RunOutcome {
    /// The winning round's response, usage summed over every call.
    pub(crate) response: BufferedResponse,
    /// `x-blazar-adaptive-result`, rendered exactly once.
    pub(crate) receipt: String,
    /// `x-blazar-adaptive-search`, only when the search stage ran.
    pub(crate) search_receipt: Option<String>,
}

/// Why the run ended. Every label is stable receipt vocabulary; tests
/// pin the spellings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Stop {
    /// Every applicable check passed on the first attempt.
    FirstPass,
    /// The one targeted repair settled the answer.
    Repaired,
    /// A resample candidate passed every applicable check.
    Resampled,
    /// The consensus vote settled (immediate agreement or plurality).
    Consensus,
    /// The thinking re-ask settled the answer.
    Think,
    /// The escalation to the warm sibling model settled the answer.
    Escalated,
    /// The vote split without a strict plurality.
    NoConsensus,
    /// The resample ran and nothing passed; the consensus fallback
    /// decided the final answer.
    NoCandidate,
    /// No trusted check existed to justify escalating a failing answer
    /// (`auto` without schema or verifier): the first response stands.
    NoTrustedCheck,
    /// Wall clock ran out; the best response so far is returned.
    Deadline,
    /// The call budget ran out before a settling stage could run.
    Budget,
    /// The model answered with a tool call.
    ToolHandoff,
    /// The engine answered a non-2xx status.
    UpstreamError,
    /// The response body was not JSON.
    InvalidResponse,
    /// A later round failed at the transport level.
    RoundError,
    /// The search aborted (the PRM never calibrated) back to the ladder.
    SearchAborted,
    /// The search stage's own reason, from the tree's `finish()`.
    Search(crate::reasoning_search::StopReason),
}

impl Stop {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::FirstPass => "first_pass",
            Self::Repaired => "repaired",
            Self::Resampled => "resampled",
            Self::Consensus => "consensus",
            Self::Think => "think",
            Self::Escalated => "escalated",
            Self::NoConsensus => "no_consensus",
            Self::NoCandidate => "no_candidate_passed",
            Self::NoTrustedCheck => "no_trusted_check",
            Self::Deadline => "deadline",
            Self::Budget => "budget",
            Self::ToolHandoff => "tool_handoff",
            Self::UpstreamError => "upstream_error",
            Self::InvalidResponse => "invalid_response",
            Self::RoundError => "round_error",
            Self::SearchAborted => "search_aborted",
            Self::Search(reason) => reason.as_str(),
        }
    }
}

/// What the final answer is, as the receipt names it (v3 §4:
/// `selection=first_attempt|repair|sample_i|consensus|think|decompose|search`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Selection {
    FirstAttempt,
    Repair,
    /// The i-th extra sample of the request, counted from 1.
    Sample(u32),
    Consensus,
    /// The answer that came back from the thinking re-ask.
    Think,
    /// The answer the warm sibling model produced.
    Escalated,
    /// The answer a decomposition stage produced (`map_reduce` or `agent`).
    Decompose(&'static str),
    Search,
}

/// How the request's decomposition ended, for the pair's statistics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DecomposeRun {
    /// The request ran no decomposition.
    Absent,
    /// The decomposition ran but its answer is not the caller's: it
    /// produced none, or a later stage replaced it.
    Overruled(Decomposition),
    /// The decomposition's answer is the caller's.
    Answered(Decomposition),
}

impl Selection {
    fn as_str(self) -> String {
        match self {
            Self::FirstAttempt => "first_attempt".into(),
            Self::Repair => "repair".into(),
            Self::Sample(index) => format!("sample_{index}"),
            Self::Consensus => "consensus".into(),
            Self::Think => "think".into(),
            Self::Escalated => "escalated".into(),
            Self::Decompose(mode) => (*mode).into(),
            Self::Search => "search".into(),
        }
    }
}

/// What the controller decided to do next. The pure core's output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Move {
    /// One targeted repair round.
    Repair,
    /// One thinking re-ask: the same request with thinking enabled.
    Think,
    /// One burst of at most `count` varied samples.
    Samples { count: u32 },
    /// The search stage.
    Search,
    /// One terminal escalation to the warm sibling model.
    Escalate,
    /// The run is settled or cannot continue.
    Finish(Stop),
}

/// The counters the decision core reads. Snapshotted after every
/// stage; unit tests construct them directly.
#[allow(clippy::struct_excessive_bools)] // the run's four flags ARE its state; a nested struct would only relocate them
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TurnState {
    /// A trusted check applies (requested schema or configured
    /// verifier): the parallel stage is a resample, run only while the
    /// answer keeps failing. Without one it is the `deep` consensus
    /// vote, which always runs.
    pub(crate) trusted_check: bool,
    /// The current best answer failed at least one applicable check.
    pub(crate) failing: bool,
    /// Model calls spent, the first attempt included.
    pub(crate) calls: u32,
    /// The one allowed repair round already ran.
    pub(crate) repaired: bool,
    /// The resample stage already ran (a consensus vote is terminal;
    /// the resample may still be followed by the search stage).
    pub(crate) resampled: bool,
    /// The one thinking re-ask already ran.
    pub(crate) think_used: bool,
    /// In `deep` mode a PASSING answer still owes the vote when the turn
    /// reads as reasoning-like and no trusted check can vouch for it: a
    /// wrong answer that merely looks complete is the failure a
    /// rescue-only vote never sees.
    pub(crate) referee: bool,
    /// The referee vote could not vouch for the passing answer:
    /// the reasoning re-ask runs before the search budget is
    /// spent on it.
    pub(crate) contested: bool,
    /// Admission refused an optional stage: the lane read red when the
    /// stage was about to spend. No optional stage runs after that;
    /// a repair round still may, it only rewrites what was asked.
    pub(crate) refused: bool,
    /// The terminal escalation was already decided - fired or skipped.
    pub(crate) escalated: bool,
    /// Wall clock left, in milliseconds. Zero means the deadline hit.
    pub(crate) remaining_ms: u64,
}

impl TurnState {
    /// The state after the first attempt, before any escalation.
    pub(crate) fn after_first(trusted_check: bool, failing: bool) -> Self {
        Self {
            trusted_check,
            failing,
            calls: 1,
            repaired: false,
            resampled: false,
            think_used: false,
            referee: false,
            contested: false,
            refused: false,
            escalated: false,
            remaining_ms: u64::MAX,
        }
    }
}

/// The thinking re-ask: the same request with thinking explicitly
/// enabled and the generation cap raised by the governed allowance,
/// so a lane that defaults thinking off (small GPUs) can still be
/// asked to reason once. Only caps that already exist are raised - an
/// absent cap stays absent (the engine default applies).
pub(crate) fn think_request(request: &Value, allowance: u32) -> Value {
    let mut out = request.clone();
    enable_thinking_and_raise(&mut out, allowance);
    out
}

/// The mutations every thinking re-ask applies to a request the caller
/// already holds: thinking explicitly on, the generation caps raised
/// by the allowance, and a cap landed where the caller set none. One
/// core so the Think stage's clone and a starved repair's re-ask can
/// never drift apart.
fn enable_thinking_and_raise(request: &mut Value, allowance: u32) {
    // Overwrite rather than merge: the lane may have injected
    // `enable_thinking: false` as this model's default lane.
    let mut kwargs = request
        .get("chat_template_kwargs")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    kwargs.insert("enable_thinking".into(), Value::Bool(true));
    request["chat_template_kwargs"] = Value::Object(kwargs);
    let raise = |request: &mut Value, key: &str| {
        if let Some(cap) = request.get(key).and_then(Value::as_u64) {
            request[key] = Value::from(cap.saturating_add(u64::from(allowance)));
        }
    };
    raise(request, "max_tokens");
    raise(request, "max_completion_tokens");
    cap_reask(request, allowance);
}

/// A re-ask the caller left uncapped runs to the lane's context ceiling
/// on a rambling model: measured 2026-11-29 on a 0.6B lane, uncapped
/// re-asks produced 108-second tails and a vote stage that burned 474k
/// completion tokens. Where the caller set a cap in either spelling the
/// re-ask inherits it untouched; where neither exists the thinking
/// allowance is the bound.
fn cap_reask(request: &mut Value, bound: u32) {
    if bound == 0 {
        return;
    }
    let already_capped = ["max_tokens", "max_completion_tokens"]
        .iter()
        .any(|key| request.get(*key).is_some_and(Value::is_u64));
    if !already_capped {
        request["max_tokens"] = Value::from(u64::from(bound));
    }
}

/// Whether a PASSING first answer still owes the consensus vote. Live
/// receipt 2026-11-28: a wrong arrival time (`03:47`) left the `deep`
/// ladder at the first attempt because it only looked complete. The
/// vote is owed when no schema or verifier can vouch for the answer,
/// the ladder drew the consensus stage, and the budget leaves room for
/// at least one more opinion. Two roads lead there: the turn itself
/// reads as reasoning-like (`deep` traffic, any cold pair), or the
/// pair's own measured votes disagree often enough that a plurality has
/// a real chance of beating the first answer - the learned flip rate
/// arming the vote for `auto` traffic that never read as
/// reasoning-like.
pub(crate) fn referee_due(
    trusted_check: bool,
    plan: &RoutePlan,
    learned: Option<super::router::learned::LearnedGate>,
) -> bool {
    if trusted_check || !plan.ladder.contains(&Stage::Parallel) || plan.budget.max_calls < 3 {
        return false;
    }
    plan.reasons
        .contains(&super::router::reason::REASONING_LIKE)
        || super::router::learned::referee_pays_off(learned)
}

/// The decision table: given the plan and where the run stands, what
/// runs next. `Direct` never appears - the first attempt has already
/// happened by the time the loop consults this.
pub(crate) fn next_move(plan: &RoutePlan, state: &TurnState) -> Move {
    if state.remaining_ms == 0 {
        return Move::Finish(Stop::Deadline);
    }
    let no_calls_left = state.calls >= plan.budget.max_calls;
    for stage in plan.ladder.iter().skip(1) {
        match stage {
            // Neither is actionable here: `Direct` already happened
            // before the loop consults the ladder, and `Decompose` is
            // a lead stage handled before the first attempt.
            Stage::Direct | Stage::Decompose(_) => {}
            Stage::Think => {
                // The thinking re-ask mirrors the repair round: it is
                // worth one round, only while the answer is failing
                // (the router draws it after a contract failure under
                // a trusted check, or for reasoning-like `deep` work
                // without one; a settled consensus is terminal).
                if state.refused || state.think_used || (!state.failing && !state.contested) {
                    continue;
                }
                if no_calls_left {
                    return Move::Finish(Stop::Budget);
                }
                return Move::Think;
            }
            Stage::Repair => {
                if !state.failing || state.repaired {
                    continue;
                }
                if no_calls_left {
                    return Move::Finish(Stop::Budget);
                }
                return Move::Repair;
            }
            Stage::Parallel => {
                // The vote is a rescue while the answer is failing, and a
                // referee for the passing answer nobody can vouch for
                // (`referee`): a plurality may replace a wrong first
                // answer that merely looked complete. A vote is terminal
                // unless a drawn search takes over a split one.
                if (!state.failing && !state.referee) || state.resampled || state.refused {
                    continue;
                }
                if no_calls_left {
                    return Move::Finish(Stop::Budget);
                }
                return Move::Samples {
                    count: burst_size(plan, state.calls),
                };
            }
            Stage::Search => {
                // A referee vote that split hands the still-passing
                // answer to the search: the request is the uncertain one.
                if state.refused || !(state.failing || (state.referee && state.resampled)) {
                    continue;
                }
                if no_calls_left {
                    return Move::Finish(Stop::Budget);
                }
                return Move::Search;
            }
        }
    }
    // The ladder ran out: a clean answer finished first_pass. An
    // unsettled one under a trusted check is the resample that found
    // nothing; without one the bounded repair already ran and could
    // not settle it either (a `deep` consensus vote settles its request
    // inside its own stage unless a drawn search takes over a vote that
    // settled nothing).
    // The ladder is exhausted and the ask is still failing: one
    // escalation to the warm sibling the operator named. Decided
    // here so `next_move` stays pure; the run loop fires it or
    // skips it with its reason, and both mark the decision made.
    if state.failing && !state.escalated && !state.refused {
        return Move::Escalate;
    }
    Move::Finish(if !state.failing {
        Stop::FirstPass
    } else if state.trusted_check {
        Stop::NoCandidate
    } else {
        Stop::NoTrustedCheck
    })
}

/// The calls held for a search drawn behind a burst or a vote: one
/// expansion to reach a terminal, doubled so the tree can look past its
/// first proposal.
pub(crate) const SEARCH_RESERVE: u32 = 2;

/// The calls a search in this plan keeps for itself out of the call
/// budget. A budget too small to fund the reserve without starving the
/// ladder funds none.
pub(crate) fn search_reserve(plan: &RoutePlan) -> u32 {
    if plan.ladder.contains(&Stage::Search) {
        SEARCH_RESERVE.min(plan.budget.max_calls / 3)
    } else {
        0
    }
}

/// How many samples one burst may issue: the parallel budget (zero
/// headroom leaves one call at a time) capped by the calls that remain
/// once a search behind this burst keeps its foothold.
pub(crate) fn burst_size(plan: &RoutePlan, calls_spent: u32) -> u32 {
    let left = plan
        .budget
        .max_calls
        .saturating_sub(calls_spent)
        .saturating_sub(search_reserve(plan));
    plan.budget.max_parallel.min(left.max(1))
}

/// Keep the more restrictive of two admission verdicts: the receipt names
/// the verdict that shaped the request most, so a later, kinder reading
/// never loosens what an earlier one already tightened.
fn tighten_admission(
    current: &mut Option<(Admission, Option<&'static str>)>,
    seen: (Admission, Option<&'static str>),
) {
    if current.is_none_or(|(band, _)| seen.0 > band) {
        *current = Some(seen);
    }
}

/// The reading an optional stage takes before it spends, folded into the
/// receipt; false when the lane read red and the stage steps aside. A
/// red reading also refuses every optional stage behind this one.
fn stage_admitted(
    live: Option<Headroom>,
    refused: &mut bool,
    receipt: &mut AdaptiveReceipt,
) -> bool {
    let Some(reading) = live else {
        return true;
    };
    tighten_admission(&mut receipt.admission, (reading.admission, reading.reason));
    if reading.admission == Admission::Red {
        *refused = true;
        return false;
    }
    true
}

/// The width a burst may run at right now, and the claim it holds until
/// it completes. A lane that reports no live headroom (a remote, with no
/// local slots to count) runs at the plan's width and claims nothing.
/// A green reading claims every extra seat the ceiling asks for; an
/// amber one claims none, so the burst runs one call at a time. The
/// claim is returned and must outlive the rounds it pays for.
fn admitted_width(
    state: &Arc<AppState>,
    model: &str,
    reading: Option<Headroom>,
    ceiling: u32,
) -> (u32, Option<blazar_runtime::BurstClaim>) {
    let Some(live) = reading else {
        return (ceiling, None);
    };
    let extra = if live.admission == Admission::Green {
        ceiling.saturating_sub(1)
    } else {
        0
    };
    let claim = state.sup.claim_burst_slots(model, extra);
    (ceiling.min(claim.slots().saturating_add(1)), Some(claim))
}

/// The outcome of one consensus vote over everything the request
/// produced. The first response is the baseline; a different sample
/// replaces it only with a strict plurality.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ConsensusOutcome {
    /// `votes` of `samples` agree; the winner is (or stays) the first
    /// response.
    FirstKept { votes: u32, samples: u32 },
    /// A strict plurality belongs to a later sample: it replaces the
    /// first response.
    Replaced { votes: u32, samples: u32 },
    /// No strict plurality: the first response stays (`no_consensus`).
    Split { votes: u32, samples: u32 },
}

impl ConsensusOutcome {
    /// The `a/b` pair the receipt reports.
    pub(crate) fn tally(&self) -> (u32, u32) {
        match self {
            Self::FirstKept { votes, samples }
            | Self::Replaced { votes, samples }
            | Self::Split { votes, samples } => (*votes, *samples),
        }
    }
}

/// The key the largest keyed share of a sample pool names, with its
/// votes. Ties go to the lower key so the pick is deterministic.
fn plurality_key(samples: &[Sample]) -> Option<(u64, u32)> {
    let mut counts: HashMap<u64, u32> = HashMap::new();
    for key in samples.iter().filter_map(|sample| sample.key) {
        *counts.entry(key).or_default() += 1;
    }
    counts
        .into_iter()
        .max_by(|left, right| left.1.cmp(&right.1).then(right.0.cmp(&left.0)))
}
/// Vote over the normalized answers, in issue order (index 0 is the
/// first attempt). `None` is a sample with no readable answer: it
/// counts toward the total but votes for nothing. The earliest sample
/// holding the winning key wins ties, the same direction as everywhere
/// else in the search tree.
pub(crate) fn consensus_vote(keys: &[Option<u64>]) -> ConsensusOutcome {
    let total = u32::try_from(keys.len()).unwrap_or(u32::MAX);
    let mut counts = std::collections::HashMap::<u64, u32>::new();
    for key in keys.iter().flatten() {
        *counts.entry(*key).or_default() += 1;
    }
    let Some((top_key, top)) = counts
        .iter()
        .max_by_key(|(key, count)| (**count, std::cmp::Reverse(**key)))
        .map(|(key, count)| (*key, *count))
    else {
        return ConsensusOutcome::Split {
            votes: 0,
            samples: total,
        };
    };
    // The runner-up is the second-highest count, ties included: two
    // answers with equal votes have no strict plurality.
    let mut sorted: Vec<u32> = counts.values().copied().collect();
    sorted.sort_unstable_by(|left, right| right.cmp(left));
    let runner_up = sorted.get(1).copied().unwrap_or(0);
    if top >= 2 && top > runner_up {
        // The earliest sample holding the winning key decides whose
        // answer the run returns.
        let first_holder = keys.iter().position(|key| *key == Some(top_key));
        return if first_holder.unwrap_or(0) == 0 {
            ConsensusOutcome::FirstKept {
                votes: top,
                samples: total,
            }
        } else {
            ConsensusOutcome::Replaced {
                votes: top,
                samples: total,
            }
        };
    }
    ConsensusOutcome::Split {
        votes: top,
        samples: total,
    }
}

/// The receipt, accumulated once per request and rendered once.
#[derive(Debug, Clone, PartialEq, Eq)]
/// The receipt the controller renders into the `x-blazar-adaptive-result`
/// header (buffered turns) or the trailing SSE comment (tail-recovered
/// streaming turns, which cannot grow a header after the first byte).
pub(crate) struct AdaptiveReceipt {
    mode: &'static str,
    route: Vec<&'static str>,
    route_reason: Vec<&'static str>,
    budget_source: &'static str,
    checks: Vec<&'static str>,
    calls: u32,
    parallel: u32,
    stage: &'static str,
    selection: String,
    /// Tool rounds the decomposition's agent loop ran, when the run
    /// decomposed: zero means the model was grounded by the gateway's
    /// own retrieval instead.
    tool_rounds: Option<u32>,
    agreement: Option<(u32, u32)>,
    /// `yes` when the learned gate scaled this request's burst, `no`
    /// when the pair was measured and kept its full size, `n/a` on a
    /// cold start (v3 §4).
    gain: &'static str,
    stop: &'static str,
    elapsed_ms: u64,
    /// What every finished stage charged itself, in running order.
    stages: Vec<super::cost::StageCost>,
    /// The stage now running: its name, when it opened, and the tokens
    /// and engine time spent by then, so it is charged only what it spent
    /// itself.
    open: Option<(&'static str, Instant, Option<Tokens>, Option<u64>)>,
    /// Engine time over every round whose engine reported timings; absent
    /// when none did.
    engine_ms: Option<u64>,
    /// Whether the run ended in an answer the lane stands behind.
    accepted: bool,
    /// The most restrictive admission verdict that shaped this request:
    /// the plan-time reading, tightened by every later reading an
    /// optional stage took before it spent. Absent where no reading
    /// was taken (a tail recovery).
    admission: Option<(Admission, Option<&'static str>)>,
}

impl AdaptiveReceipt {
    /// A tail recovery's receipt: the streamed first attempt, plus the
    /// repair round it took when the first attempt was an objective
    /// non-answer.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stream_repair(
        mode: Mode,
        reasons: &[&'static str],
        budget_source: &'static str,
        checks: Vec<&'static str>,
        outcome: TailOutcome,
        elapsed_ms: u64,
        repair: Option<&super::cost::StageCost>,
        engine_ms: Option<u64>,
    ) -> Self {
        // The streamed attempt was never a stage of this run: its tokens
        // reach the statistics through its usage frame. The ledger
        // carries the repair round, the one call the recovery made.
        let accepted = matches!(outcome, TailOutcome::Passed | TailOutcome::Repaired);
        let (route, calls, stage, selection, stop) = match outcome {
            TailOutcome::Passed => (
                vec!["direct"],
                1,
                "direct",
                "first_attempt",
                Stop::FirstPass.as_str(),
            ),
            TailOutcome::Repaired => (
                vec!["direct", "repair"],
                2,
                "repair",
                "repair",
                Stop::Repaired.as_str(),
            ),
            // The first attempt was an objective non-answer and the
            // repair round did not settle it either: the original bytes
            // stand, exactly as the legacy lane would have delivered.
            TailOutcome::Unrepaired => (
                vec!["direct", "repair"],
                2,
                "direct",
                "first_attempt",
                Stop::NoTrustedCheck.as_str(),
            ),
        };
        Self {
            mode: mode.as_str(),
            route,
            route_reason: reasons.to_vec(),
            budget_source,
            checks,
            calls,
            parallel: 0,
            stage,
            selection: selection.to_string(),
            tool_rounds: None,
            agreement: None,
            gain: "n/a",
            stop,
            elapsed_ms,
            stages: repair
                .into_iter()
                .map(|stage| super::cost::StageCost {
                    engine_ms,
                    ..stage.clone()
                })
                .collect(),
            open: None,
            engine_ms,
            accepted,
            admission: None,
        }
    }

    /// Charges the stage now open, if any, then opens the next: a stage
    /// is charged from here to the next opening or to the settle.
    pub(crate) fn open_stage(&mut self, name: &'static str, tally: &RoundTally) {
        self.close_stage(tally);
        self.open = Some((name, Instant::now(), tally.tokens(), tally.engine_ms()));
    }

    /// Charges the open stage its wall time and the tokens spent since it
    /// opened; with none open there is nothing to charge.
    pub(crate) fn close_stage(&mut self, tally: &RoundTally) {
        let Some((name, started, before, engine_before)) = self.open.take() else {
            return;
        };
        self.stages
            .push(stage_charge(name, started, before, engine_before, tally));
    }

    /// What every optional stage has cost so far. The stage still open is
    /// charged at its running total: the record is filed before the settle
    /// closes it.
    pub(crate) fn spend(&self, tally: &RoundTally) -> super::cost::StageSpendLedger {
        let mut ledger = super::cost::StageSpendLedger::from_stages(&self.stages);
        if let Some((name, started, before, engine_before)) = &self.open {
            ledger.charge(&stage_charge(
                name,
                *started,
                *before,
                *engine_before,
                tally,
            ));
        }
        ledger
    }

    pub(crate) fn render(&self) -> String {
        use std::fmt::Write as _;
        let mut out = String::with_capacity(256);
        let route = self.route.join(">");
        let reasons = self.route_reason.join(",");
        let checks = if self.checks.is_empty() {
            "none".to_string()
        } else {
            self.checks.join(",")
        };
        let admission = match self.admission {
            Some((band, reason)) => headroom::verdict_label(band, reason),
            None => "n/a".to_string(),
        };
        let _ = write!(
            out,
            "mode={} route={} route_reason={} budget_source={} admission={} checks={} calls={} parallel={} stage={} selection={}",
            self.mode,
            route,
            reasons,
            self.budget_source,
            admission,
            checks,
            self.calls,
            self.parallel,
            self.stage,
            self.selection
        );
        if !self.stages.is_empty() {
            let stages = self
                .stages
                .iter()
                .map(super::cost::StageCost::label)
                .collect::<Vec<_>>()
                .join(",");
            let _ = write!(out, " stages={stages}");
        }
        if let Some(engine_ms) = self.engine_ms {
            let _ = write!(out, " engine_ms={engine_ms}");
        }
        if let Some((votes, samples)) = self.agreement {
            let _ = write!(out, " agreement={votes}/{samples}");
        }
        if let Some(rounds) = self.tool_rounds {
            let _ = write!(out, " tool_rounds={rounds}");
        }
        let accepted = if self.accepted { "yes" } else { "no" };
        let _ = write!(
            out,
            " gain={} stop={} elapsed_ms={} accepted={accepted}",
            self.gain, self.stop, self.elapsed_ms
        );
        out
    }
}

/// One model round as the controller sees it: the buffered response,
/// its parsed body, its normalized answer key, and what the trusted
/// checks said about it.
struct Sample {
    response: BufferedResponse,
    body: Value,
    /// Normalized answer key, when the body carries readable content.
    key: Option<u64>,
    /// The contract check passed and the round is a plain text answer:
    /// eligible to be the final response.
    contract_ok: bool,
    /// Every applicable trusted check passed.
    checks_passed: bool,
    /// Every applicable check's verdict, in receipt order.
    verdicts: Vec<Verdict>,
    /// 1-based number among the extra samples (0 for the first attempt
    /// and the repair; the receipt's `sample_i`).
    number: u32,
}

impl Sample {
    /// The first failing check's detail, specific enough to quote in a
    /// repair turn.
    fn repair_detail(&self) -> Option<&str> {
        self.verdicts
            .iter()
            .find(|verdict| verdict.failed())
            .map(|verdict| verdict.detail.as_str())
    }
}

/// Which trusted check guards a request: the input the statistics
/// family is named from (v3 §5). Schema and verifier checks have
/// different rescue profiles - a schema repair is deterministic prompt
/// surgery against a published contract, a verifier verdict is an
/// external judgment - so their gains must not pollute each other's
/// pairs. Derived from the request's shape, never its outcome.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CheckFamily {
    Schema,
    Arithmetic,
    Verifier,
    Code,
    None,
}

impl CheckFamily {
    /// The mediated MCP loop's family input: the only trusted check
    /// that loop applies is the schema it verifies.
    pub(crate) const fn schema_when(schema_requested: bool) -> Self {
        if schema_requested {
            Self::Schema
        } else {
            Self::None
        }
    }
}

/// The task family a request runs under: the vocabulary the statistics
/// and the learned gate key on (v3 §5). Derived from the request's
/// shape - never from its outcome - so one pair's numbers stay/// comparable. A trusted check names its own family (`schema`,
/// `verifier`, `code`); a deep vote without one is `consensus`. The
/// rest split by the shape the ladder treats differently: a request
/// whose input does not fit the model's context (`context`, where the
/// decompose stage is the rescue), a request carrying tool definitions
/// (`tools`), a short reasoning-shaped question (`reasoning`), and
/// `chat` for everything else. The split keeps a pair's stage
/// economics from averaging across request classes that rescue
/// differently.
pub(crate) fn family_for(
    state: &Arc<AppState>,
    model: &str,
    mode: Mode,
    check: CheckFamily,
    features: &super::router::features::RequestFeatures,
) -> &'static str {
    // The same fit estimate the decompose rule runs on: a request the
    // estimate puts above FIT_PERCENT of usable context is the request
    // class decompose answers, so it learns on its own pair. A model
    // whose usable context is unknown never files under `context` -
    // the family never claims a fit judgement nobody can make.
    let usable = super::capabilities::resolve(state, model).usable_context_tokens;
    let overflows = usable.is_some_and(|usable| {
        u128::from(features.prompt_tokens) * 100 > u128::from(usable) * super::router::FIT_PERCENT
    });
    family_of(
        mode,
        check,
        features.reasoning_like,
        features.caller_tools,
        overflows,
    )
}

/// The pure shape classifier behind [`family_for`], testable without a
/// state: `overflows` is the caller's resolved context-fit reading.
fn family_of(
    mode: Mode,
    check: CheckFamily,
    reasoning_like: bool,
    caller_tools: bool,
    overflows: bool,
) -> &'static str {
    match check {
        CheckFamily::Schema => "schema",
        CheckFamily::Arithmetic => "arithmetic",
        CheckFamily::Verifier => "verifier",
        CheckFamily::Code => "code",
        CheckFamily::None if mode == Mode::Deep => "consensus",
        // An input that cannot fit runs the decompose stage whatever
        // else it is; its economics belong with the other overflows.
        CheckFamily::None if overflows => "context",
        CheckFamily::None if caller_tools => "tools",
        CheckFamily::None if reasoning_like => "reasoning",
        CheckFamily::None => "chat",
    }
}

/// The router context for the pre-answer plan (v3 §2,
/// `FirstAttempt::Pending`), resolved from the same inputs wherever
/// the plan question is asked. The lane's streaming-acceptance probe
/// and the controller's own draw must never disagree about what a
/// request may do; only the headroom reading differs between them, and
/// the ladder's stages never depend on it (only the burst size does).
/// `learned` is the pair's gate reading; `None` on a cold start.
#[allow(clippy::too_many_arguments)] // one router context; a struct would only relocate it
fn pending_context<'a>(
    config: &blazar_core::Config,
    mode: Mode,
    ceilings: Option<BudgetCeilings>,
    features: &'a features::RequestFeatures,
    capabilities: ModelCapabilities,
    verifier_configured: bool,
    code_checker_armed: bool,
    headroom: Headroom,
    learned: Option<LearnedGate>,
) -> RouteContext<'a> {
    RouteContext {
        mode: AdaptiveMode::from(mode),
        server: config.adaptive.clone(),
        header: ceilings,
        features,
        capabilities,
        headroom,
        learned,
        first_attempt: FirstAttempt::Pending,
        verifier_configured,
        code_checker_armed,
        prm_calibrated: config
            .reasoning_prm
            .as_ref()
            .is_some_and(|prm| prm.calibration_id.is_some()),
    }
}

/// The learned-gate reading for one request's pair: the (model, task
/// family) the outcome will be recorded under, so the plan and the
/// recording always agree on which pair is being measured.
fn gate_for(
    state: &Arc<AppState>,
    model: &str,
    mode: Mode,
    check: CheckFamily,
    features: &super::router::features::RequestFeatures,
) -> Option<LearnedGate> {
    state
        .adaptive_runtime
        .gate(model, family_for(state, model, mode, check, features))
}

/// Draw the pre-answer plan for one request exactly the way the
/// controller draws its own: the same feature inspection, verifier
/// posture, learned gate and headroom inputs. Lanes that need only the
/// budget (the mediated MCP tool loop) read their ceilings from here,
/// so their bounds and the controller's can never diverge.
///
/// `model` is the resolved pair identity the caller already holds - the
/// engine's name for a local lane, the remote key otherwise - never the
/// request's own spelling, so every lane of one model feeds one learned
/// pair however the caller spelled it.
#[allow(clippy::too_many_arguments)] // one routing fact per arm; a bag would hide the contract
pub(crate) fn pre_answer_plan(
    state: &Arc<AppState>,
    mode: Mode,
    model: &str,
    request: &Value,
    ceilings: Option<BudgetCeilings>,
    verifier_configured: bool,
    code_checker_armed: bool,
    headroom: Headroom,
) -> RoutePlan {
    let features = features::inspect(request);
    // The family input matches the controller's own derivation (v3
    // §5): the schema check outranks the deterministic arithmetic
    // check, which outranks the verifier, and a configured-but-unusable
    // verifier counts for neither - callers pass the usable reading,
    // exactly like the run does.
    let task = task_context(request);
    let expected = if features.schema_requested() {
        None
    } else {
        super::arithmetic::expected_answer(&task)
    };
    let check = if features.schema_requested() {
        CheckFamily::Schema
    } else if expected.is_some() {
        CheckFamily::Arithmetic
    } else if verifier_configured {
        CheckFamily::Verifier
    } else if code_checker_armed {
        CheckFamily::Code
    } else {
        CheckFamily::None
    };
    let learned = gate_for(state, model, mode, check, &features);
    let ctx = pending_context(
        &state.cfg(),
        mode,
        ceilings,
        &features,
        super::capabilities::resolve(state, model),
        verifier_configured,
        code_checker_armed,
        headroom,
        learned,
    );
    router::plan(&ctx)
}

/// Whether an opt-in streamed request runs the optimistic tail-check
/// lane instead of the buffered controller: the answer's first content
/// token is held back, everything before it (the role frame, the
/// reasoning) streams live, and the trusted checks judge the held
/// answer at the stream's end - one repair round in the tail on
/// failure, the held bytes released verbatim on pass. Only an `auto`
/// request whose plan enters on a trusted check alone qualifies: a
/// ladder that decomposes or thinks keeps the buffered
/// synthesized stream, because those stages replace more than the
/// first attempt's text and their samples need the controller's
/// accounting; a resample burst is the one rescue an opt-in stream
/// trades away for live tokens. `deep` is never optimistic, and the
/// knob is off by default.
pub(crate) fn optimistic_stream_applies(
    state: &Arc<AppState>,
    mode: Mode,
    model: &str,
    request: &Value,
    ceilings: Option<BudgetCeilings>,
) -> bool {
    if mode != Mode::Auto || !state.cfg().adaptive.optimistic_stream {
        return false;
    }
    let plan = direct_only_plan(state, mode, model, request, ceilings);
    !plan.is_direct_only()
        && plan.reasons.contains(&super::router::reason::TRUSTED_CHECK)
        && plan.ladder.iter().all(|stage| {
            // A resample burst is the one rescue the optimistic tail
            // forgoes: the vote would need the buffered controller's
            // accounting, and an opt-in stream trades it for live
            // tokens. Anything heavier - thinking, decomposition,
            // search - keeps the buffered synthesized stream.
            matches!(
                stage,
                super::router::Stage::Direct
                    | super::router::Stage::Repair
                    | super::router::Stage::Parallel
            )
        })
}

/// Whether a streaming chat request enters the controller (v3 §3): a
/// plan that may leave the first attempt does, and the finished answer
/// is then delivered as a synthesized `OpenAI` SSE stream; a
/// Direct-only plan keeps the lane's legacy streaming path untouched -
/// same chunks, same timing, no receipt. Drawn from the same
/// pre-answer plan the controller draws. `model` is the resolved pair
/// identity, as for [`pre_answer_plan`]. The neutral headroom reading
/// is enough here: the ladder's stages never depend on live capacity,
/// only the burst size does, and the controller re-reads the real
/// headroom when it runs.
pub(crate) fn streaming_enters_controller(
    state: &Arc<AppState>,
    mode: Mode,
    model: &str,
    request: &Value,
    ceilings: Option<BudgetCeilings>,
) -> bool {
    // A configured-but-unusable verifier abstains inside the run, so
    // it abstains here too: the ladder must not disagree with the
    // controller about whether a trusted check exists. The plan is the
    // same one the controller draws - the same learned gate included,
    // because a stripped vote can turn a plan Direct-only, and the
    // streaming probe must agree before routing the request into the
    // buffered controller. The neutral headroom reading is enough
    // here: the ladder's stages never depend on live capacity, only
    // the burst size does, and the controller re-reads the real
    // headroom when it runs.
    !direct_only_plan(state, mode, model, request, ceilings).is_direct_only()
}

/// The pre-answer plan for a request whose first attempt still runs on
/// the lane's own streaming path: Direct-only today, but carrying the
/// budget and reasons a tail recovery may spend if the streamed first
/// attempt turns out to be an objective non-answer (an empty ramble).
/// `model` is the resolved pair identity, as for [`pre_answer_plan`].
/// The neutral headroom reading is enough here for the same reason as
/// in [`streaming_enters_controller`]: the ladder's stages never depend
/// on live capacity, and the burst size never applies to a single
/// repair round.
pub(crate) fn direct_only_plan(
    state: &Arc<AppState>,
    mode: Mode,
    model: &str,
    request: &Value,
    ceilings: Option<BudgetCeilings>,
) -> RoutePlan {
    let verifier_configured = state
        .cfg()
        .reasoning_verifier
        .as_ref()
        .is_some_and(|v| HttpVerifier::from_config(v, state.adaptive_runtime.eval()).is_ok());
    pre_answer_plan(
        state,
        mode,
        model,
        request,
        ceilings,
        verifier_configured,
        state.adaptive_runtime.code_checker().is_some(),
        router::headroom::Headroom::unbounded(),
    )
}

/// The decompose search's semantic leg: one embeddings call on an
/// operator-named lane that is already live. The controller resolves
/// the lane once per request; the stage only sees the
/// [`super::decompose::EmbedBatch`] call. A lane that cannot serve a
/// batch - timeout, error status, malformed or short reply - answers
/// `None` and the stage ranks lexically, never a failed run.
struct LaneEmbedder {
    state: Arc<AppState>,
    engine: EngineRef,
}

/// A whole chunk batch must answer well inside a stage round; a lane
/// slower than this is treated as unavailable rather than waited on.
const EMBED_BATCH_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(20);

impl super::decompose::EmbedBatch for LaneEmbedder {
    fn embed(&self, texts: Vec<String>) -> BoxFuture<'static, Option<Vec<Vec<f64>>>> {
        let state = Arc::clone(&self.state);
        let engine = self.engine.clone();
        Box::pin(async move {
            let url = format!(
                "{}/v1/embeddings",
                crate::proxy::child_base(&engine.endpoint)
            );
            let request = crate::state::child_client(&state, &engine.endpoint)
                .post(&url)
                .timeout(EMBED_BATCH_TIMEOUT);
            let body = serde_json::json!({"model": engine.name, "input": texts});
            let response = crate::proxy::child_auth(request, &engine)
                .json(&body)
                .send()
                .await
                .ok()?;
            if !response.status().is_success() {
                return None;
            }
            let parsed: Value = response.json().await.ok()?;
            let data = parsed.get("data")?.as_array()?;
            let mut rows: Vec<Vec<f64>> = Vec::with_capacity(data.len());
            for entry in data {
                let row: Option<Vec<f64>> = entry
                    .get("embedding")
                    .and_then(Value::as_array)
                    .map(|values| values.iter().filter_map(Value::as_f64).collect());
                let row = row?;
                if row.is_empty() {
                    return None;
                }
                rows.push(row);
            }
            Some(rows)
        })
    }
}

/// Run one adaptive request to its final answer. The first attempt is
/// `transport`'s round of `request` as the caller wrote it; every later
/// call is the controller's. `headroom` is the lane's live reading
/// (local: real; remote: unbounded - the remote's own limits govern).
#[allow(clippy::too_many_lines)] // one cohesive evaluate-then-escalate state machine
#[allow(clippy::result_large_err)] // Axum Response is the gateway handler's error currency.
#[allow(clippy::too_many_arguments)] // the ladder's inputs are one request's whole context
pub(crate) async fn run(
    state: &Arc<AppState>,
    transport: &dyn ChatRound,
    mode: Mode,
    model: &str,
    request: &Value,
    ceilings: Option<BudgetCeilings>,
    headroom: Headroom,
    sentinel_route: &'static str,
) -> Result<RunOutcome, axum::response::Response> {
    let started = Instant::now();
    let config = state.cfg();
    let features = features::inspect(request);
    let schema_request = request
        .get("response_format")
        .and_then(SchemaRequest::from_response_format);
    // The tool schemas the request offered, parsed once: a
    // tool-bearing request carries its own trusted check, and every
    // buffered answer that answers with calls is judged against them
    // before the client could act on one.
    let tool_schemas = checks::ToolSchemas::from_tools(request.get("tools"));
    // A schema demand on a lane whose decoder ignores `response_format`
    // gets the prefill fallback: the schema's opening token rides a
    // trailing assistant turn (every round of this run re-seeds), and
    // the answer side rejoins it only when the join repairs the parse
    // - an engine that honors the request-side grammar, or ignores the
    // seed and answers whole, is never touched.
    let schema_prefill = schema_request
        .filter(|_| !super::capabilities::lane_constrains_decoding(state, model))
        .and_then(checks::schema_seed);
    let verifier = match config.reasoning_verifier.as_ref() {
        Some(verifier_config) => {
            match HttpVerifier::from_config(verifier_config, state.adaptive_runtime.eval()) {
                Ok(verifier) => Some(verifier),
                Err(error) => {
                    tracing::warn!(%error, "configured answer verifier unavailable; the check abstains");
                    None
                }
            }
        }
        None => None,
    };
    let code_armed = state.adaptive_runtime.code_checker().is_some();
    let task = task_context(request);
    // The deterministic expectation for computable tasks: a bare
    // arithmetic ask has one right answer the gateway computes itself.
    // Everything that does not arm conservatively (word problems,
    // percentages, multi-part asks) stays unjudged rather than wrong.
    // A structured-output request is the schema check's to judge.
    let expected = if features.schema_requested() {
        None
    } else {
        super::arithmetic::expected_answer(&task)
    };
    let trusted_check =
        schema_request.is_some() || verifier.is_some() || expected.is_some() || code_armed;
    // The statistics family (v3 §5): the schema check outranks the
    // deterministic arithmetic check, which outranks the verifier,
    // which outranks the code checker when several apply. Same
    // derivation `pre_answer_plan` uses, so the pair the gate reads is
    // the pair the outcome files under.
    let check_family = if schema_request.is_some() {
        CheckFamily::Schema
    } else if expected.is_some() {
        CheckFamily::Arithmetic
    } else if verifier.is_some() {
        CheckFamily::Verifier
    } else if code_armed {
        CheckFamily::Code
    } else {
        CheckFamily::None
    };
    let learned = gate_for(state, model, mode, check_family, &features);
    // The governed thinking allowance: the configured floor, scaled by
    // the pair's measured reasoning need. One reading feeds both
    // thinking consumers - the Think stage's re-ask and a starved
    // repair's raised cap - so one measurement moves both.
    let think_allowance =
        super::router::learned::think_allowance(config.adaptive.think_max_tokens, learned);
    let capabilities = super::capabilities::resolve(state, model);
    let ctx = pending_context(
        &config,
        mode,
        ceilings,
        &features,
        capabilities,
        verifier.is_some(),
        code_armed,
        headroom,
        learned,
    );
    let mut plan = router::plan(&ctx);
    let mut deadline = started + Duration::from_millis(plan.budget.deadline_ms);

    // The receipt's gain flag (v3 §4): `yes` only when the learned gate
    // bound the budget, `no` when the pair was measured and its full
    // burst stood, `n/a` on a cold start.
    let gain = if plan.budget_source == super::budget::source::LEARNED {
        "yes"
    } else if learned.is_some_and(|gate| gate.samples >= super::router::learned::MIN_SAMPLES) {
        "no"
    } else {
        "n/a"
    };
    let mut receipt = AdaptiveReceipt {
        mode: mode.as_str(),
        route: vec!["direct"],
        route_reason: plan.reasons.clone(),
        budget_source: plan.budget_source,
        checks: applicable_checks(
            schema_request.is_some(),
            tool_schemas.is_some(),
            expected.is_some(),
            verifier.is_some(),
            code_armed,
        ),
        calls: 1,
        parallel: 0,
        stage: "direct",
        selection: Selection::FirstAttempt.as_str(),
        tool_rounds: None,
        agreement: None,
        gain,
        stop: Stop::FirstPass.as_str(),
        elapsed_ms: 0,
        stages: Vec::new(),
        open: None,
        engine_ms: None,
        accepted: false,
        admission: headroom
            .measured
            .then_some((headroom.admission, headroom.reason)),
    };
    // Every round the run issues is counted at the lane, whichever stage
    // issues it: the stage ledger and the run's statistics read the tally.
    let tally = RoundTally::default();
    let transport: &dyn ChatRound = &CountedRounds {
        lane: transport,
        tally: &tally,
    };
    let lead = if matches!(plan.ladder.first(), Some(Stage::Decompose(_))) {
        "decompose"
    } else {
        "first"
    };
    receipt.open_stage(lead, &tally);

    // ---- first attempt: the adapter's existing buffered round, or the ----
    // ---- decomposition lead in its place ----
    // A prompt the router flagged for decomposition would waste a plain
    // first attempt (and, past the fit boundary, would never get one at
    // all), so the stage runs instead and its final answer becomes
    // sample 0. The ladder then escalates on it like any first attempt.
    // The response's usage object stays the returned answer's own; the
    // receipt's `calls`/`parallel` and its stage ledger carry the whole
    // cost, sub-calls included.
    let mut calls: u32 = 1;
    let mut think_used = false;
    let mut decompose = DecomposeRun::Absent;
    // Set when the decompose lead produced the answer; every settle path
    // must carry it instead of resetting the receipt to first_attempt.
    let mut decompose_selection: Option<&'static str> = None;
    // The decompose search's optional semantic leg: the operator may
    // name an embedder whose already-warm lane the search may borrow.
    // A cold lane is skipped exactly like a cold escalate target - the
    // run stays lexical rather than paying a cold start.
    let embedder_lane = config
        .adaptive
        .decompose_embedder
        .as_deref()
        .and_then(|name| {
            state
                .sup
                .live_http_endpoints()
                .into_iter()
                .find(|engine| engine.name == name)
        })
        .map(|engine| LaneEmbedder {
            state: Arc::clone(state),
            engine,
        });
    let embed: Option<&dyn super::decompose::EmbedBatch> = embedder_lane
        .as_ref()
        .map(|lane| lane as &dyn super::decompose::EmbedBatch);
    let first = if let Some(Stage::Decompose(decomposition)) = plan.ladder.first().copied() {
        // The recursing stage wraps the plain one: an answer that quotes
        // nothing recurses once into two half-material analyses whose agreement
        // settles it, inside the same budget and deadline.
        match super::recurse::until_grounded(
            transport,
            request,
            // Realistic context sizes are far below u32::MAX tokens; a
            // pathological value saturates instead of panicking.
            u32::try_from(capabilities.usable_context_tokens.unwrap_or_default())
                .unwrap_or(u32::MAX),
            decomposition,
            plan.budget.max_parallel,
            plan.budget.max_calls,
            deadline,
            embed,
        )
        .await
        {
            Ok(outcome) => {
                calls = outcome.calls;
                decompose = DecomposeRun::Overruled(decomposition);
                decompose_selection = Some(outcome.selection);
                receipt.route = vec!["decompose"];
                receipt.stage = "decompose";
                receipt.selection = outcome.selection.to_string();
                receipt.tool_rounds = Some(outcome.tool_rounds);
                receipt.calls = outcome.calls;
                receipt.parallel = outcome.parallel;
                // The receipt carries the budget truth; the stage shape
                // (rounds of tool use, chunk count) goes to the request log
                // so operators can see how the input was split.
                tracing::info!(
                    model,
                    selection = outcome.selection,
                    calls = outcome.calls,
                    parallel = outcome.parallel,
                    tool_rounds = outcome.tool_rounds,
                    chunk_count = outcome.chunk_count,
                    grounded = outcome.grounded,
                    "adaptive decomposition stage completed"
                );
                if let Some(response) = outcome.response {
                    response
                } else {
                    record_terminal(
                        state,
                        model,
                        mode,
                        check_family,
                        &features,
                        Stop::RoundError,
                        0,
                        false,
                        Selection::FirstAttempt,
                        false,
                        DecomposeRun::Overruled(decomposition),
                        calls,
                        0,
                        None,
                        false,
                        false,
                        RunCost::of(&tally, false),
                        receipt.spend(&tally),
                        false,
                    );
                    return Err(super::error(
                        axum::http::StatusCode::BAD_GATEWAY,
                        "the decomposition stage produced no answer",
                        "stage=decompose",
                    ));
                }
            }
            Err(super::decompose::DecomposeFailure::Lane(response)) => {
                record_terminal(
                    state,
                    model,
                    mode,
                    check_family,
                    &features,
                    Stop::RoundError,
                    0,
                    false,
                    Selection::FirstAttempt,
                    false,
                    DecomposeRun::Overruled(decomposition),
                    calls,
                    0,
                    None,
                    false,
                    false,
                    RunCost::of(&tally, false),
                    receipt.spend(&tally),
                    false,
                );
                return Err(*response);
            }
            Err(super::decompose::DecomposeFailure::Deadline) => {
                record_terminal(
                    state,
                    model,
                    mode,
                    check_family,
                    &features,
                    Stop::Deadline,
                    0,
                    false,
                    Selection::FirstAttempt,
                    false,
                    DecomposeRun::Overruled(decomposition),
                    calls,
                    0,
                    None,
                    false,
                    false,
                    RunCost::of(&tally, false),
                    receipt.spend(&tally),
                    false,
                );
                return Err(super::error(
                    axum::http::StatusCode::GATEWAY_TIMEOUT,
                    "adaptive inference hit its wall-clock deadline during decomposition",
                    &format!("stage=decompose deadline_ms={}", plan.budget.deadline_ms),
                ));
            }
        }
    } else {
        let response = match round_within(transport, request, deadline, schema_prefill.as_deref())
            .await
        {
            Round::Response(response) => response,
            Round::Lane(response) => {
                record_terminal(
                    state,
                    model,
                    mode,
                    check_family,
                    &features,
                    Stop::RoundError,
                    0,
                    false,
                    Selection::FirstAttempt,
                    false,
                    DecomposeRun::Absent,
                    1,
                    0,
                    None,
                    false,
                    false,
                    RunCost::of(&tally, false),
                    receipt.spend(&tally),
                    false,
                );
                return Err(response);
            }
            Round::Deadline => {
                record_terminal(
                    state,
                    model,
                    mode,
                    check_family,
                    &features,
                    Stop::Deadline,
                    0,
                    false,
                    Selection::FirstAttempt,
                    false,
                    DecomposeRun::Absent,
                    1,
                    0,
                    None,
                    false,
                    false,
                    RunCost::of(&tally, false),
                    receipt.spend(&tally),
                    false,
                );
                return Err(super::error(
                    axum::http::StatusCode::GATEWAY_TIMEOUT,
                    "adaptive inference hit its wall-clock deadline before the first answer arrived",
                    &format!(
                        "stage=first_attempt deadline_ms={}",
                        plan.budget.deadline_ms
                    ),
                ));
            }
        };
        // The budget's wall clock bounds what adaptive ADDS to the
        // request, not the caller's own baseline generation: the plain
        // first attempt is the round an off-mode request would have
        // served anyway. Once it lands, the ladder's rescue rounds
        // (repair, think, parallel, search) get the full budget again
        // instead of the leftovers of a long thinking burn - a
        // 4096-token starved round must not foreclose the repair that
        // would rescue it. The first attempt itself stays bounded from
        // request start, so a hanging upstream still times out at the
        // configured ceiling; a decomposition lead is adaptive work
        // already and keeps the original clock.
        deadline = Instant::now() + Duration::from_millis(plan.budget.deadline_ms);
        response
    };
    let mut usage_total = None;
    if serde_json::from_slice::<Value>(&first.body).is_err() {
        // Nothing to judge or patch: the raw bytes go back with the
        // receipt saying the body was unreadable.
        receipt.stop = Stop::InvalidResponse.as_str();
        receipt.close_stage(&tally);
        receipt.engine_ms = tally.engine_ms();
        receipt.elapsed_ms = elapsed_ms(started);
        record_terminal(
            state,
            model,
            mode,
            check_family,
            &features,
            Stop::InvalidResponse,
            0,
            false,
            Selection::FirstAttempt,
            think_used,
            decompose,
            calls,
            0,
            None,
            false,
            false,
            RunCost::of(&tally, false),
            receipt.spend(&tally),
            false,
        );
        return Ok(RunOutcome {
            response: first,
            receipt: receipt.render(),
            search_receipt: None,
        });
    }
    let (request_ctx, _warnings) =
        crate::sentinel::request_ctx(state, sentinel_route, model, &first.body, None, false);
    let mut samples: Vec<Sample> = Vec::new();
    push_sample(
        state,
        &request_ctx,
        schema_request,
        tool_schemas.as_ref(),
        verifier.as_ref(),
        expected.as_ref(),
        &task,
        first,
        &mut usage_total,
        &mut samples,
        0,
    )
    .await;

    // The decompose lead names its own selection; the settle paths below
    // must honor it instead of resetting the receipt to first_attempt.
    let initial_selection =
        decompose_selection.map_or(Selection::FirstAttempt, Selection::Decompose);

    if message_has_tool_calls(&samples[0].body)
        && !samples[0]
            .verdicts
            .iter()
            .any(|verdict| verdict.failed() && verdict.source == Check::ToolArgs)
    {
        // Caller-owned function calls remain handoffs; the controller
        // does not execute them or mistake them for an answer. A call
        // the request's own schemas refused is not a handoff yet: the
        // ladder repairs it before the client could act on it.
        return settle_and_record(
            state,
            model,
            mode,
            check_family,
            request,
            samples,
            0,
            usage_total,
            receipt,
            &tally,
            started,
            Stop::ToolHandoff,
            initial_selection,
            None,
            None,
            0,
            false,
            think_used,
            decompose,
            calls,
            0,
            false,
        );
    }
    if !samples[0].response.status.is_success() {
        // The engine answered an error: repairing a dead engine wastes
        // the budget, so the answer is terminal (the PR's behaviour).
        return settle_and_record(
            state,
            model,
            mode,
            check_family,
            request,
            samples,
            0,
            usage_total,
            receipt,
            &tally,
            started,
            Stop::UpstreamError,
            initial_selection,
            None,
            None,
            0,
            false,
            think_used,
            decompose,
            calls,
            0,
            false,
        );
    }

    // ---- evaluate, then escalate ----
    let failing = !samples[0].checks_passed;
    if failing {
        // The plan is drawn again now that the first answer exists: a
        // contract failure shapes the later ladder (v3 §2).
        let contract_failed = samples[0]
            .verdicts
            .iter()
            .any(|verdict| verdict.failed() && verdict.source == Check::Contract);
        if contract_failed {
            plan = router::plan(&RouteContext {
                first_attempt: FirstAttempt::ContractFailed,
                ..ctx
            });
            receipt.route_reason = plan.reasons.clone();
        }
    } else if trusted_check || !plan.ladder.contains(&Stage::Parallel) {
        // Every check passed and no consensus vote is due: the first
        // response is the answer.
        return settle_and_record(
            state,
            model,
            mode,
            check_family,
            request,
            samples,
            0,
            usage_total,
            receipt,
            &tally,
            started,
            Stop::FirstPass,
            initial_selection,
            None,
            None,
            0,
            false,
            think_used,
            decompose,
            calls,
            0,
            false,
        );
    }

    let mut winner = 0_usize;
    let mut repairs: u32 = 0;
    let mut repair_gained = false;
    let mut extra_samples: u32 = 0;
    let mut stop = Stop::FirstPass;
    let mut selection = initial_selection;
    let mut search_receipt: Option<String> = None;
    let mut agreement: Option<(u32, u32)> = None;
    let mut turn = TurnState::after_first(trusted_check, failing);
    let mut resampled = false;
    let mut contested = false;
    // Set once an optional stage found the lane red; every optional
    // stage behind it steps aside without another reading.
    let mut refused = false;
    // The terminal escalation is decided once: `escalated` marks the
    // decision made (fired or skipped), `escalate_used` that a round
    // was actually issued on the sibling lane.
    let mut escalated = false;
    let mut escalate_used = false;
    // Live receipt 2026-11-28: a reasoning prompt was answered `03:47`
    // (the right time is 03:45) at the first attempt and went out as
    // `stop=first_pass` - nothing could vouch for it, so nothing voted.
    // With no trusted check the drawn consensus stage therefore also
    // judges a passing answer whenever the turn reads as reasoning-like.
    let referee_due = referee_due(trusted_check, &plan, learned);
    loop {
        turn.failing = failing;
        turn.calls = calls;
        turn.repaired = repairs > 0;
        turn.resampled = resampled;
        turn.think_used = think_used;
        // A vote needs something to agree on. An answer with no consensus
        // key (code, a long write-up) can only split, so it settles at the
        // first attempt like an unkeyed one always did. Live receipt
        // 2026-11-28: a binary-search task that passed its test in the
        // plain lane lost it once its vote split 0/5 and the search took
        // over.
        turn.referee = referee_due && samples.first().is_some_and(|sample| sample.key.is_some());
        turn.contested = contested;
        turn.refused = refused;
        turn.escalated = escalated;
        turn.remaining_ms = remaining_ms(deadline);
        match next_move(&plan, &turn) {
            Move::Repair => {
                receipt.open_stage("repair", &tally);
                receipt.route.push("repair");
                receipt.stage = "repair";
                let detail = samples[winner]
                    .repair_detail()
                    .unwrap_or_default()
                    .chars()
                    .take(512)
                    .collect::<String>();
                let mut repair_request = request.clone();
                // Read the caller's own cap before `cap_reask` bounds an
                // uncapped re-ask: the cut-off word budget follows what cut
                // the first answer, not the allowance.
                let caller_cap = request
                    .get("max_tokens")
                    .or_else(|| request.get("max_completion_tokens"))
                    .and_then(Value::as_u64);
                cap_reask(&mut repair_request, think_allowance);
                let assistant = samples[winner]
                    .body
                    .pointer("/choices/0/message")
                    .cloned()
                    .unwrap_or_else(|| serde_json::json!({"role": "assistant", "content": ""}));
                // How the re-ask is steered comes from what the failed
                // attempt was. A starved think is not a bad draft: the
                // token limit stopped a reasoning run mid-thought, so
                // the retry keeps thinking with the cap raised by the
                // governed allowance and steers toward the conclusion.
                let failed_answer = samples[winner]
                    .body
                    .pointer("/choices/0/message/content")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let failed_finish = samples[winner]
                    .body
                    .pointer("/choices/0/finish_reason")
                    .and_then(Value::as_str);
                let failed_reasoning = samples[winner]
                    .body
                    .pointer("/choices/0/message/reasoning_content")
                    .or_else(|| samples[winner].body.pointer("/choices/0/message/reasoning"))
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let class = repair_class(
                    failed_answer,
                    failed_finish,
                    failed_reasoning,
                    capabilities.thinking_toggles.len(),
                    thinking_explicitly_off(request, capabilities.thinking_toggles),
                );
                let built = match class {
                    RepairClass::StarvedThink => {
                        append_starvation_prompt(&mut repair_request, &assistant, &detail)
                    }
                    RepairClass::CutOffDraft => {
                        append_truncation_prompt(&mut repair_request, &assistant, caller_cap)
                    }
                    RepairClass::NonAnswer | RepairClass::Draft => {
                        append_revision_prompt(&mut repair_request, &assistant, Some(&detail))
                    }
                };
                built.map_err(|error| {
                    super::error(
                        axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                        "the adaptive repair turn could not be built",
                        &format!("stage=repair: {error}"),
                    )
                })?;
                match class {
                    RepairClass::StarvedThink => {
                        enable_thinking_and_raise(&mut repair_request, think_allowance);
                    }
                    // A cut-off answer and an objective non-answer both get
                    // the retry with the template's thinking mode off: a
                    // think that ate the first budget would eat the second
                    // too, and the cut-off re-ask wants only the answer.
                    RepairClass::CutOffDraft | RepairClass::NonAnswer => {
                        retry_without_thinking(&mut repair_request, capabilities.thinking_toggles);
                    }
                    RepairClass::Draft => {}
                }
                let revised = match round_within(
                    transport,
                    &repair_request,
                    deadline,
                    schema_prefill.as_deref(),
                )
                .await
                {
                    Round::Response(response) => response,
                    Round::Lane(_) => {
                        tracing::warn!(
                            model,
                            "adaptive repair round failed at the transport level; retaining the first response"
                        );
                        stop = Stop::RoundError;
                        break;
                    }
                    Round::Deadline => {
                        stop = Stop::Deadline;
                        selection = Selection::FirstAttempt;
                        break;
                    }
                };
                calls = calls.saturating_add(1);
                receipt.calls = calls;
                repairs = 1;
                let index = samples.len();
                push_sample(
                    state,
                    &request_ctx,
                    schema_request,
                    tool_schemas.as_ref(),
                    verifier.as_ref(),
                    expected.as_ref(),
                    &task,
                    revised,
                    &mut usage_total,
                    &mut samples,
                    0,
                )
                .await;
                if message_has_tool_calls(&samples[index].body)
                    && !samples[index]
                        .verdicts
                        .iter()
                        .any(|verdict| verdict.failed() && verdict.source == Check::ToolArgs)
                {
                    winner = index;
                    stop = Stop::ToolHandoff;
                    break;
                }
                if samples[index].checks_passed {
                    let talks_about_cutoff = class == RepairClass::CutOffDraft
                        && checks::describes_the_cutoff(
                            samples[index]
                                .body
                                .pointer("/choices/0/message/content")
                                .and_then(Value::as_str)
                                .unwrap_or_default(),
                        );
                    if talks_about_cutoff {
                        // A re-ask that talks about the cutoff instead of
                        // answering is a complete sentence: the contract
                        // check alone would let it replace a correct
                        // cut-off answer.
                        tracing::warn!(
                            model,
                            "adaptive repair for a cut-off answer describes the cutoff instead of answering; retaining the first response"
                        );
                    } else {
                        winner = index;
                        repair_gained = true;
                        stop = Stop::Repaired;
                        selection = Selection::Repair;
                        break;
                    }
                }
                // Still failing: the first response stays the baseline
                // (v2 §6); the repair answer joins the vote pool.
            }
            Move::Think => {
                let live = transport.live_headroom();
                if !stage_admitted(live, &mut refused, &mut receipt) {
                    continue;
                }
                receipt.open_stage("think", &tally);
                receipt.route.push("think");
                receipt.stage = "think";
                let stage_request = think_request(request, think_allowance);
                let rethinked = match round_within(
                    transport,
                    &stage_request,
                    deadline,
                    schema_prefill.as_deref(),
                )
                .await
                {
                    Round::Response(response) => response,
                    Round::Lane(_) => {
                        tracing::warn!(
                            model,
                            "adaptive thinking re-ask failed at the transport level; retaining the first response"
                        );
                        stop = Stop::RoundError;
                        break;
                    }
                    Round::Deadline => {
                        stop = Stop::Deadline;
                        selection = Selection::FirstAttempt;
                        break;
                    }
                };
                calls = calls.saturating_add(1);
                receipt.calls = calls;
                think_used = true;
                let index = samples.len();
                push_sample(
                    state,
                    &request_ctx,
                    schema_request,
                    tool_schemas.as_ref(),
                    verifier.as_ref(),
                    expected.as_ref(),
                    &task,
                    rethinked,
                    &mut usage_total,
                    &mut samples,
                    0,
                )
                .await;
                if message_has_tool_calls(&samples[index].body)
                    && !samples[index]
                        .verdicts
                        .iter()
                        .any(|verdict| verdict.failed() && verdict.source == Check::ToolArgs)
                {
                    winner = index;
                    stop = Stop::ToolHandoff;
                    break;
                }
                if contested {
                    // The plain vote and this reasoning re-ask settle a contested
                    // answer only when they name the same one; otherwise the
                    // re-ask joins the pool and the ladder moves on.
                    let think_key = samples[index].key;
                    if let Some((_, votes)) =
                        plurality_key(&samples[..index]).filter(|(key, _)| Some(*key) == think_key)
                    {
                        winner = index;
                        stop = Stop::Consensus;
                        selection = Selection::Think;
                        agreement = Some((
                            votes.saturating_add(1),
                            u32::try_from(samples.len()).unwrap_or(u32::MAX),
                        ));
                        break;
                    }
                }
                if samples[index].checks_passed {
                    winner = index;
                    repair_gained = true;
                    stop = Stop::Think;
                    selection = Selection::Think;
                    break;
                }
                // Still failing: the re-asked answer joins the vote
                // pool; the first response stays the baseline (v2 §6).
            }
            Move::Samples { count } => {
                let live = transport.live_headroom();
                if !stage_admitted(live, &mut refused, &mut receipt) {
                    continue;
                }
                receipt.open_stage("parallel", &tally);
                receipt.route.push("parallel");
                receipt.stage = "parallel";
                if trusted_check {
                    // Resample: one burst; the first candidate to pass
                    // every applicable check wins (v2 §6). The burst
                    // claims the seats it uses beyond the request's own.
                    let (width, _claim) = admitted_width(state, model, live, count);
                    receipt.parallel = receipt.parallel.max(width);
                    let burst = match issue_burst(
                        transport,
                        request,
                        deadline,
                        extra_samples,
                        width,
                        think_allowance,
                        schema_prefill.as_deref(),
                    )
                    .await
                    {
                        Burst::Rounds(burst) => burst,
                        Burst::Deadline => {
                            stop = Stop::Deadline;
                            selection = Selection::FirstAttempt;
                            break;
                        }
                    };
                    let number_base = extra_samples;
                    extra_samples = extra_samples.saturating_add(burst.attempts);
                    calls = calls.saturating_add(burst.attempts);
                    receipt.calls = calls;
                    let mut passer: Option<usize> = None;
                    // Sample numbering is receipt vocabulary, so it
                    // stays u32 end to end; a burst is bounded well
                    // below the u32 range by the budget.
                    for (offset, (response, _body)) in
                        (0_u32..).zip(responses_bodies(burst.responses))
                    {
                        let index = samples.len();
                        push_sample(
                            state,
                            &request_ctx,
                            schema_request,
                            tool_schemas.as_ref(),
                            verifier.as_ref(),
                            expected.as_ref(),
                            &task,
                            response,
                            &mut usage_total,
                            &mut samples,
                            number_base.saturating_add(1 + offset),
                        )
                        .await;
                        if passer.is_none() && samples[index].checks_passed {
                            passer = Some(index);
                        }
                    }
                    if let Some(passer) = passer {
                        winner = passer;
                        stop = Stop::Resampled;
                        selection = Selection::Sample(samples[passer].number);
                        break;
                    }
                    // Nothing passed: the consensus rule over everything
                    // the request produced decides the fallback (v2 §6).
                    // The ladder continues afterwards - the search stage
                    // may still run, and the fallback's winner stands if
                    // it settles nothing.
                    let keys: Vec<Option<u64>> = samples.iter().map(|sample| sample.key).collect();
                    let outcome = consensus_vote(&keys);
                    agreement = Some(outcome.tally());
                    if let ConsensusOutcome::Replaced { .. } = outcome
                        && let Some(index) = plurality_replacement(&samples, &keys)
                    {
                        winner = index;
                        selection = Selection::Consensus;
                    }
                    resampled = true;
                    continue;
                }
                // Consensus: one extra first; agreement settles at 2/2.
                let first = match issue_burst(
                    transport,
                    request,
                    deadline,
                    extra_samples,
                    1,
                    think_allowance,
                    schema_prefill.as_deref(),
                )
                .await
                {
                    Burst::Rounds(burst) => burst,
                    Burst::Deadline => {
                        stop = Stop::Deadline;
                        break;
                    }
                };
                calls = calls.saturating_add(first.attempts);
                extra_samples = extra_samples.saturating_add(first.attempts);
                receipt.calls = calls;
                let first_pair = responses_bodies(first.responses);
                if let Some((response, _body)) = first_pair.into_iter().next() {
                    let index = samples.len();
                    push_sample(
                        state,
                        &request_ctx,
                        schema_request,
                        tool_schemas.as_ref(),
                        verifier.as_ref(),
                        expected.as_ref(),
                        &task,
                        response,
                        &mut usage_total,
                        &mut samples,
                        extra_samples,
                    )
                    .await;
                    if samples[0].key.is_some() && samples[0].key == samples[index].key {
                        agreement = Some((2, 2));
                        stop = Stop::Consensus;
                        break;
                    }
                }
                // Disagreement (or a lost round): take what the call
                // budget leaves after a search behind the vote keeps
                // its foothold, then vote.
                let vote_ceiling = plan.budget.max_calls.saturating_sub(search_reserve(&plan));
                while calls < vote_ceiling {
                    let size = burst_size(&plan, calls);
                    // Every round of the vote claims its seats afresh: the
                    // lane may have filled up since the last one.
                    let (width, _claim) = admitted_width(state, model, live, size);
                    let burst = match issue_burst(
                        transport,
                        request,
                        deadline,
                        extra_samples,
                        width,
                        think_allowance,
                        schema_prefill.as_deref(),
                    )
                    .await
                    {
                        Burst::Rounds(burst) => burst,
                        Burst::Deadline => {
                            stop = Stop::Deadline;
                            break;
                        }
                    };
                    receipt.parallel = receipt.parallel.max(width);
                    let number_base = extra_samples;
                    extra_samples = extra_samples.saturating_add(burst.attempts);
                    calls = calls.saturating_add(burst.attempts);
                    receipt.calls = calls;
                    for (offset, (response, _body)) in
                        (0_u32..).zip(responses_bodies(burst.responses))
                    {
                        push_sample(
                            state,
                            &request_ctx,
                            schema_request,
                            tool_schemas.as_ref(),
                            verifier.as_ref(),
                            expected.as_ref(),
                            &task,
                            response,
                            &mut usage_total,
                            &mut samples,
                            number_base.saturating_add(1 + offset),
                        )
                        .await;
                    }
                }
                if stop == Stop::Deadline {
                    break;
                }
                let keys: Vec<Option<u64>> = samples.iter().map(|sample| sample.key).collect();
                let outcome = consensus_vote(&keys);
                agreement = Some(outcome.tally());
                stop = match outcome {
                    ConsensusOutcome::Replaced { .. } => {
                        if let Some(index) = plurality_replacement(&samples, &keys) {
                            winner = index;
                            selection = Selection::Consensus;
                        }
                        Stop::Consensus
                    }
                    ConsensusOutcome::FirstKept { .. } => Stop::Consensus,
                    ConsensusOutcome::Split { .. } => Stop::NoConsensus,
                };
                let can_think = !think_used && plan.ladder.contains(&Stage::Think);
                if turn.referee && agreement.is_some_and(|(votes, total)| votes < total) {
                    contested = true;
                }
                if contested && can_think {
                    // The plain vote could not vouch for this passing answer:
                    // ask once with reasoning before the search spends on it.
                    resampled = true;
                    continue;
                }
                if (stop == Stop::NoConsensus || contested)
                    && search_reserve(&plan) > 0
                    && (!samples[0].checks_passed || turn.referee)
                {
                    // The vote settled nothing: exactly the request the
                    // search was drawn for. It keeps the vote's answer
                    // as its fallback if it settles nothing either.
                    resampled = true;
                    continue;
                }
                break;
            }
            Move::Search => {
                let live = transport.live_headroom();
                if !stage_admitted(live, &mut refused, &mut receipt) {
                    continue;
                }
                receipt.open_stage("search", &tally);
                // The search's per-round fan-out holds its width for the
                // whole stage, the way a burst holds its seats.
                let (width, _claim) = admitted_width(state, model, live, plan.budget.max_parallel);
                receipt.route.push("search");
                receipt.stage = "search";
                let outcome = super::search::search_stage(
                    state,
                    transport,
                    request,
                    schema_request,
                    verifier.as_ref(),
                    &task,
                    deadline,
                    plan.budget.max_calls,
                    width,
                    calls,
                    &mut usage_total,
                )
                .await?;
                calls = outcome.calls;
                receipt.calls = calls;
                search_receipt = Some(outcome.receipt);
                stop = outcome.stop;
                if outcome.answer.is_some() {
                    selection = Selection::Search;
                }
                if let Some((response, body)) = outcome.answer {
                    // The search answer replaces the ladder's answer;
                    // its envelope is the last expansion response with
                    // the tree's answer installed.
                    record_terminal(
                        state,
                        model,
                        mode,
                        check_family,
                        &features,
                        stop,
                        repairs,
                        repair_gained,
                        selection,
                        think_used,
                        decompose,
                        outcome.calls,
                        extra_samples,
                        None,
                        true,
                        true,
                        // The search hands back an answer it verified, or
                        // one two independent branches reached.
                        RunCost::of(&tally, true),
                        receipt.spend(&tally),
                        false,
                    );
                    return Ok(settle_with_answer(
                        state,
                        model,
                        request,
                        response,
                        body,
                        usage_total,
                        receipt,
                        &tally,
                        started,
                        stop,
                        selection,
                        agreement,
                        search_receipt,
                    ));
                }
                break;
            }
            Move::Escalate => {
                // The ladder is exhausted and the ask still fails. One
                // hand-off to the warm sibling the operator named; the
                // run loop owns the live checks (warm lane, saturation,
                // budget, deadline, the pair's own gate) so `next_move`
                // stays pure. Firing and skipping both mark the decision
                // made. A request pinned off never reaches this code.
                let Some(target_name) = config.adaptive.escalate_to.as_deref() else {
                    escalated = true;
                    continue;
                };
                let Some(target) = state
                    .sup
                    .live_http_endpoints()
                    .into_iter()
                    .find(|engine| engine.name == target_name)
                else {
                    escalated = true;
                    receipt
                        .route_reason
                        .push(router::reason::ESCALATE_TARGET_COLD);
                    continue;
                };
                if state.sup.slot_headroom(&target.name) == 0 {
                    escalated = true;
                    receipt
                        .route_reason
                        .push(router::reason::ESCALATE_TARGET_SATURATED);
                    continue;
                }
                if calls + 1 > plan.budget.max_calls || Instant::now() >= deadline {
                    escalated = true;
                    continue;
                }
                if let Some(gate) = learned
                    && !explores(gate.samples)
                    && measured_fruitless(gate.escalate)
                {
                    escalated = true;
                    receipt.route_reason.push(router::reason::ESCALATE_NO_GAIN);
                    continue;
                }
                // Fire: one call on the sibling lane, tallied into the
                // same ledger as every other round of this request.
                escalated = true;
                escalate_used = true;
                receipt.open_stage("escalate", &tally);
                receipt.route.push("escalate");
                receipt.stage = "escalate";
                // The call is spent when it is issued, like every burst.
                calls = calls.saturating_add(1);
                receipt.calls = calls;
                let mut escalate_request = request.clone();
                escalate_request["model"] = Value::String(target.name.clone());
                // A fresh JSON round on a different lane: the child needs
                // the content type, while the caller's own headers are
                // not this round's to replay. Child auth is stamped from
                // the target engine's own secret.
                let mut headers = axum::http::HeaderMap::new();
                headers.insert(
                    axum::http::header::CONTENT_TYPE,
                    axum::http::HeaderValue::from_static("application/json"),
                );
                let escalation_lane = super::transport::LocalRounds::new(
                    state,
                    &target,
                    &headers,
                    None,
                    sentinel_route,
                );
                let escalation = CountedRounds {
                    lane: &escalation_lane,
                    tally: &tally,
                };
                // The escalated lane is its own gate: a target with a
                // grammar decoder never sees a seed, an unconstrained
                // sibling gets the same prefill every round of this run
                // had.
                let escalation_seed = schema_request
                    .filter(|_| !super::capabilities::kind_constrains_decoding(target.kind))
                    .and_then(checks::schema_seed);
                if let Some(seed) = escalation_seed.as_deref() {
                    checks::apply_schema_prefill(&mut escalate_request, seed);
                }
                if let Ok(response) = escalation.round(&escalate_request).await {
                    let response = match escalation_seed.as_deref() {
                        Some(seed) => rejoin_round(response, seed),
                        None => response,
                    };
                    push_sample(
                        state,
                        &request_ctx,
                        schema_request,
                        tool_schemas.as_ref(),
                        verifier.as_ref(),
                        expected.as_ref(),
                        &task,
                        response,
                        &mut usage_total,
                        &mut samples,
                        0,
                    )
                    .await;
                    if let Some(index) = samples.len().checked_sub(1)
                        && samples[index].checks_passed
                    {
                        winner = index;
                        stop = Stop::Escalated;
                        selection = Selection::Escalated;
                        break;
                    }
                }
            }
            Move::Finish(reason) => {
                stop = reason;
                break;
            }
        }
    }

    settle_and_record(
        state,
        model,
        mode,
        check_family,
        request,
        samples,
        winner,
        usage_total,
        receipt,
        &tally,
        started,
        stop,
        selection,
        agreement,
        search_receipt,
        repairs,
        repair_gained,
        think_used,
        decompose,
        calls,
        extra_samples,
        escalate_used,
    )
}

/// The earliest contract-passing sample beyond the first that holds the
/// winning key, when a strict plurality belongs to a later answer.
fn plurality_replacement(samples: &[Sample], keys: &[Option<u64>]) -> Option<usize> {
    let top = top_key_of(keys)?;
    keys.iter()
        .enumerate()
        .zip(samples)
        .find(|((index, key), sample)| *index > 0 && **key == Some(top) && sample.contract_ok)
        .map(|((index, _), _)| index)
}

fn top_key_of(keys: &[Option<u64>]) -> Option<u64> {
    let mut counts = std::collections::HashMap::<u64, u32>::new();
    for key in keys.iter().flatten() {
        *counts.entry(*key).or_default() += 1;
    }
    counts
        .iter()
        .max_by_key(|(key, count)| (**count, std::cmp::Reverse(**key)))
        .map(|(key, _)| *key)
}

/// Record one finished request into the (model, task family) averages
/// (v3 §5). Every adaptive request files exactly one outcome, whatever
/// stop it ended on: the request count is what the pair's gate rests
/// on, and a request the controller could not save has to be among it.
/// Each stage's gain is folded over the requests that ran that stage
/// alone, so the outcome names the selection the run settled on next to
/// the rescue over all requests. The family is derived from the
/// request's shape, not its outcome, so one pair's numbers stay
/// comparable. `reasoning_chars` is the first attempt's reasoning length
/// when that attempt passed on its own, and `None` for every other stop.
/// `decompose` says whether a decomposition ran and whether its answer
/// is the caller's. `cost` is what the run's rounds reported - tokens and
/// engine time, every stage's rounds included - and whether the run ended
/// in an answer the lane stands behind.
#[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)] // one terminal recording; a struct would only relocate it, and the flags are the run's own outcome shape
fn record_terminal(
    state: &Arc<AppState>,
    model: &str,
    mode: Mode,
    check_family: CheckFamily,
    features: &super::router::features::RequestFeatures,
    stop: Stop,
    repairs: u32,
    repair_gained: bool,
    selection: Selection,
    think_used: bool,
    decompose: DecomposeRun,
    calls: u32,
    samples_issued: u32,
    reasoning_chars: Option<u32>,
    search_used: bool,
    search_gained: bool,
    cost: RunCost,
    spend: super::cost::StageSpendLedger,
    escalate_used: bool,
) {
    let first_pass = stop == Stop::FirstPass;
    let agreement = match stop {
        Stop::Consensus => Some(true),
        Stop::NoConsensus | Stop::NoCandidate => Some(false),
        _ => None,
    };
    let task_family = family_for(state, model, mode, check_family, features);
    state.adaptive_runtime.record(
        StatsKey {
            model: model.to_string(),
            task_family: task_family.to_string(),
        },
        RequestOutcome {
            accepted: cost.accepted,
            prompt_tokens: cost.tokens.prompt,
            completion_tokens: cost.tokens.completion,
            engine_ms: cost.engine_ms,
            stage_spend: spend,
            first_pass,
            repairs,
            repair_gained,
            samples: samples_issued,
            agreement,
            rescued: rescued_by(stop, repair_gained, selection),
            parallel_gained: samples_issued > 0 && parallel_gained_by(stop, selection),
            think_used,
            think_gained: think_gained_by(selection),
            escalate_used,
            escalate_gained: selection == Selection::Escalated,
            decompose_used: decompose != DecomposeRun::Absent,
            decompose_agent: matches!(
                decompose,
                DecomposeRun::Answered(Decomposition::Agent)
                    | DecomposeRun::Overruled(Decomposition::Agent)
            ),
            decompose_gained: matches!(decompose, DecomposeRun::Answered(_)),
            extra_calls: calls.saturating_sub(1),
            reasoning_chars,
            reasoning_cut: false,
            reasoning_cut_gained: false,
            search_used,
            search_gained,
        },
    );
}

/// The first attempt's reasoning length, for the learned reasoning
/// budget: measured only when that attempt passed on its own. A plain
/// answer measures zero - a model that did not think still showed its
/// length.
fn first_attempt_reasoning(samples: &[Sample], stop: Stop) -> Option<u32> {
    (stop == Stop::FirstPass).then(|| {
        samples.first().map_or(0, |sample| {
            sample
                .body
                .pointer("/choices/0/message/reasoning_content")
                .or_else(|| sample.body.pointer("/choices/0/message/reasoning"))
                .and_then(Value::as_str)
                .map_or(0, |reasoning| {
                    u32::try_from(reasoning.chars().count()).unwrap_or(u32::MAX)
                })
        })
    })
}

/// Gain derivation (v3 §5, documented on `FamilyStats::gain`): a stage
/// rescued the request when the repair was accepted, or when the
/// sampling stage's own candidate replaced the first answer.
fn rescued_by(stop: Stop, repair_gained: bool, selection: Selection) -> bool {
    repair_gained || parallel_gained_by(stop, selection) || selection == Selection::Escalated
}

/// Whether the sampling stage's own candidate is the caller's answer: a
/// passing resample, or a consensus plurality that replaced the first
/// answer. A vote that kept the first answer paid nothing, whoever else's
/// sample it counted.
fn parallel_gained_by(stop: Stop, selection: Selection) -> bool {
    matches!(stop, Stop::Resampled) || selection == Selection::Consensus
}

/// Whether the thinking re-ask's own answer settled the run: the one it
/// produced when it passed, or a contested answer it agreed with.
fn think_gained_by(selection: Selection) -> bool {
    selection == Selection::Think
}

/// Settle the run and file its one outcome. Every terminal path of
/// [`run`] goes through here (or through [`record_terminal`] when
/// there is no answer to settle), so a request counts exactly once.
/// A winner that carries neither text nor a tool call is an error,
/// never an answer: the outcome is still recorded first.
#[allow(clippy::too_many_arguments)] // settle plus its recording; a struct would only relocate it
#[allow(clippy::result_large_err)] // the lane error is the response the caller must return verbatim
fn settle_and_record(
    state: &Arc<AppState>,
    model: &str,
    mode: Mode,
    check_family: CheckFamily,
    request: &Value,
    samples: Vec<Sample>,
    winner: usize,
    usage_total: Option<Value>,
    mut receipt: AdaptiveReceipt,
    tally: &RoundTally,
    started: Instant,
    stop: Stop,
    selection: Selection,
    agreement: Option<(u32, u32)>,
    search_receipt: Option<String>,
    repairs: u32,
    repair_gained: bool,
    think_used: bool,
    mut decompose: DecomposeRun,
    calls: u32,
    extra_samples: u32,
    escalate_used: bool,
) -> Result<RunOutcome, axum::response::Response> {
    let features = features::inspect(request);
    // The decomposition's answer passed every check and settled the run,
    // on its own or by a 2/2 agreement: it is the caller's answer.
    if matches!(stop, Stop::FirstPass | Stop::Consensus)
        && matches!(selection, Selection::Decompose(_))
    {
        decompose = match decompose {
            DecomposeRun::Overruled(mode) => DecomposeRun::Answered(mode),
            run => run,
        };
    }
    // The lane stands behind an answer that passed every applicable
    // check, or a tool handoff it passes on untouched.
    let settled = &samples[winner];
    let accepted = settled.response.status.is_success()
        && (settled.checks_passed || stop == Stop::ToolHandoff);
    receipt.accepted = accepted;
    record_terminal(
        state,
        model,
        mode,
        check_family,
        &features,
        stop,
        repairs,
        repair_gained,
        selection,
        think_used,
        decompose,
        calls,
        extra_samples,
        // A decomposition that answers is the stage's work, not a direct
        // first attempt: its reasoning length would stretch the learned
        // budget every oversized request runs.
        if matches!(selection, Selection::Decompose(_)) {
            None
        } else {
            first_attempt_reasoning(&samples, stop)
        },
        search_receipt.is_some(),
        selection == Selection::Search,
        RunCost::of(tally, accepted),
        receipt.spend(tally),
        escalate_used,
    );
    if settled.response.status.is_success() && answer_is_blank(&settled.body) {
        return Err(blank_answer_error(settled, stop, selection));
    }
    Ok(settle(
        state,
        model,
        request,
        samples,
        winner,
        usage_total,
        receipt,
        tally,
        started,
        stop,
        selection,
        agreement,
        search_receipt,
    ))
}

/// A 2xx body that carries neither answer text nor a tool call: the
/// engine stopped (token limit, reasoning that never ended) without
/// answering.
fn answer_is_blank(body: &Value) -> bool {
    super::decompose::message_text(&body["choices"][0]["message"])
        .trim()
        .is_empty()
        && !message_has_tool_calls(body)
}

/// The lane's error for a settled winner that is blank: the contract
/// verdict already names the cause (a token budget a runaway reasoning
/// ate, an engine that stopped early).
fn blank_answer_error(
    settled: &Sample,
    stop: Stop,
    selection: Selection,
) -> axum::response::Response {
    let message = settled
        .verdicts
        .iter()
        .find(|verdict| verdict.failed() && verdict.source == super::checks::Check::Contract)
        .map_or_else(
            || "the model produced no answer".to_string(),
            |verdict| verdict.detail.clone(),
        );
    let message = if message.contains("answer") {
        message
    } else {
        format!("the model produced no answer: {message}")
    };
    super::error(
        axum::http::StatusCode::BAD_GATEWAY,
        &message,
        &format!("stop={} selection={}", stop.as_str(), selection.as_str()),
    )
}

/// The set reads as one flat bool per armed check; the receipt line is
/// the only consumer, and a struct here would outlive the call.
#[allow(clippy::fn_params_excessive_bools)]
fn applicable_checks(
    schema: bool,
    tools: bool,
    arithmetic: bool,
    verifier: bool,
    code_armed: bool,
) -> Vec<&'static str> {
    let mut checks = Vec::with_capacity(7);
    if schema {
        checks.push("schema");
    }
    checks.push("contract");
    if tools {
        checks.push("toolargs");
    }
    checks.push("steps");
    if arithmetic {
        checks.push("arithmetic");
    }
    if code_armed {
        checks.push("code");
    }
    if verifier {
        checks.push("verifier");
    }
    checks
}

/// One stage's charge from what the tally read when the stage opened to
/// what it reads now.
fn stage_charge(
    name: &'static str,
    started: Instant,
    tokens_before: Option<Tokens>,
    engine_before: Option<u64>,
    tally: &RoundTally,
) -> super::cost::StageCost {
    super::cost::StageCost {
        name,
        ms: elapsed_ms(started),
        tokens: tally
            .tokens()
            .map(|after| after.since(tokens_before.unwrap_or_default())),
        engine_ms: tally
            .engine_ms()
            .zip(engine_before)
            .map(|(after, before)| after.saturating_sub(before)),
    }
}

fn elapsed_ms(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

fn remaining_ms(deadline: Instant) -> u64 {
    let remaining = deadline.saturating_duration_since(Instant::now());
    u64::try_from(remaining.as_millis()).unwrap_or(u64::MAX)
}

/// Patch summed usage into the final body, persist the metadata card,
/// and render the receipt exactly once.
#[allow(clippy::too_many_arguments)] // one terminal assembly; a struct would only relocate it
fn settle(
    state: &Arc<AppState>,
    model: &str,
    request: &Value,
    mut samples: Vec<Sample>,
    winner: usize,
    usage_total: Option<Value>,
    receipt: AdaptiveReceipt,
    tally: &RoundTally,
    started: Instant,
    stop: Stop,
    selection: Selection,
    agreement: Option<(u32, u32)>,
    search_receipt: Option<String>,
) -> RunOutcome {
    let sample = samples.swap_remove(winner);
    settle_with_answer(
        state,
        model,
        request,
        sample.response,
        sample.body,
        usage_total,
        receipt,
        tally,
        started,
        stop,
        selection,
        agreement,
        search_receipt,
    )
}

#[allow(clippy::too_many_arguments)] // one terminal assembly; a struct would only relocate it
fn settle_with_answer(
    state: &Arc<AppState>,
    model: &str,
    request: &Value,
    mut response: BufferedResponse,
    mut body: Value,
    usage_total: Option<Value>,
    mut receipt: AdaptiveReceipt,
    tally: &RoundTally,
    started: Instant,
    stop: Stop,
    selection: Selection,
    agreement: Option<(u32, u32)>,
    search_receipt: Option<String>,
) -> RunOutcome {
    receipt.stop = stop.as_str();
    receipt.selection = selection.as_str();
    receipt.agreement = agreement;
    receipt.close_stage(tally);
    receipt.engine_ms = tally.engine_ms();
    receipt.elapsed_ms = elapsed_ms(started);
    patch_usage(&mut body, usage_total);
    response.body = axum::body::Bytes::from(
        serde_json::to_vec(&body).unwrap_or_else(|_| response.body.to_vec()),
    );
    crate::metadata_card::persist_from_response(state, model, Some(request), &response.body);
    RunOutcome {
        response,
        receipt: receipt.render(),
        search_receipt,
    }
}

/// One model round bounded by the remaining deadline.
enum Round {
    Response(BufferedResponse),
    Lane(axum::response::Response),
    Deadline,
}

async fn round_within(
    transport: &dyn ChatRound,
    request: &Value,
    deadline: Instant,
    seed: Option<&str>,
) -> Round {
    let remaining = deadline.saturating_duration_since(Instant::now());
    // The seed rides a copy, never the caller's request: every stage
    // builds its own re-ask from the untouched original.
    let seeded = seed.map(|seed| {
        let mut seeded = request.clone();
        checks::apply_schema_prefill(&mut seeded, seed);
        seeded
    });
    let sent = seeded.as_ref().unwrap_or(request);
    match tokio::time::timeout(remaining, transport.round(sent)).await {
        Ok(Ok(response)) => {
            let rejoined = match seed {
                Some(seed) => rejoin_round(response, seed),
                None => response,
            };
            Round::Response(rejoined)
        }
        Ok(Err(response)) => Round::Lane(response),
        Err(_) => Round::Deadline,
    }
}

/// Rejoin one buffered round's answer with the prefill seed: the
/// continuation an engine that honored the prefill returned parses
/// once the seed goes back on the front, and anything else ships
/// verbatim (the rejoin never invents an answer). Cost tallies and
/// metadata read the raw bytes the lane produced; only the JSON
/// choices' content is mended.
fn rejoin_round(mut response: BufferedResponse, seed: &str) -> BufferedResponse {
    if let Ok(mut body) = serde_json::from_slice::<Value>(&response.body)
        && checks::rejoin_schema_prefill(&mut body, seed)
        && let Ok(bytes) = serde_json::to_vec(&body)
    {
        response.body = axum::body::Bytes::from(bytes);
    }
    response
}

/// One concurrent burst of varied samples. Every round is individually
/// bounded by the deadline; lost rounds count as spent attempts but
/// contribute no response. `sample_base` is the number of extra samples
/// already issued: sample i of this burst is `sample_base + i`, which
/// also seeds its varied sampling.
struct BurstResult {
    attempts: u32,
    responses: Vec<BufferedResponse>,
}

enum Burst {
    Rounds(BurstResult),
    Deadline,
}

async fn issue_burst(
    transport: &dyn ChatRound,
    request: &Value,
    deadline: Instant,
    sample_base: u32,
    count: u32,
    reask_bound: u32,
    seed: Option<&str>,
) -> Burst {
    let remaining = deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        return Burst::Deadline;
    }
    // The same concurrent-issue seam the Best-of-N fan-out runs on:
    // every round is built from its issue index (sample numbering and
    // varied sampling included) and all of them run together.
    let sends = crate::burst::issue(count, |offset| {
        let mut sample = varied_request(request, sample_base + 1 + offset, reask_bound);
        if let Some(seed) = seed {
            checks::apply_schema_prefill(&mut sample, seed);
        }
        async move {
            match tokio::time::timeout(remaining, transport.round(&sample)).await {
                Ok(Ok(response)) => Some(match seed {
                    Some(seed) => rejoin_round(response, seed),
                    None => response,
                }),
                Ok(Err(_)) | Err(_) => None,
            }
        }
    });
    let responses: Vec<BufferedResponse> = sends.await.into_iter().flatten().collect();
    // The burst consumed `count` attempts even when some were lost at
    // the transport level: the budget is spent when the call is made.
    Burst::Rounds(BurstResult {
        attempts: count,
        responses,
    })
}

/// Extra samples need non-greedy sampling (v2 §6): a seeded request
/// samples at `seed + index`, and a request without a temperature (or
/// with zero) samples on a low/medium/high ladder - 0.3, 0.7, 1.0 - so
/// the samples of one burst do not agree merely because they sampled
/// alike (the 2026-11-29 0.6B campaign measured a 0.19 payoff for
/// bursts that all sampled at one flat 0.7). A temperature the caller
/// set is kept as the caller set it. A sample the caller left uncapped
/// lands on the re-ask bound. The first attempt is never modified.
fn varied_request(base: &Value, index: u32, reask_bound: u32) -> Value {
    let mut sample = base.clone();
    if let Some(seed) = base.get("seed").and_then(Value::as_i64) {
        sample["seed"] = serde_json::json!(seed + i64::from(index));
    }
    let temperature = base.get("temperature").and_then(Value::as_f64);
    if temperature.is_none() || temperature == Some(0.0) {
        const LADDER: [f64; 3] = [0.3, 0.7, 1.0];
        let rung = LADDER[usize::try_from(index % 3).unwrap_or(0)];
        sample["temperature"] = serde_json::json!(rung);
    }
    cap_reask(&mut sample, reask_bound);
    sample
}

fn responses_bodies(responses: Vec<BufferedResponse>) -> Vec<(BufferedResponse, Value)> {
    responses
        .into_iter()
        .map(|response| {
            let body = serde_json::from_slice::<Value>(&response.body).unwrap_or(Value::Null);
            (response, body)
        })
        .collect()
}

fn message_has_tool_calls(body: &Value) -> bool {
    body.pointer("/choices/0/message/tool_calls")
        .and_then(Value::as_array)
        .is_some_and(|calls| !calls.is_empty())
        || body.pointer("/choices/0/message/function_call").is_some()
        || body
            .pointer("/choices/0/finish_reason")
            .and_then(Value::as_str)
            .is_some_and(|reason| reason == "tool_calls" || reason == "function_call")
}

/// The latest user turn, at most 8,192 characters: the task text the
/// verifier and the search egress send to their endpoints.
pub(crate) fn task_context(request: &Value) -> String {
    let Some(messages) = request.get("messages").and_then(Value::as_array) else {
        return String::new();
    };
    let Some(latest_user) = messages
        .iter()
        .rev()
        .find(|message| message.get("role").and_then(Value::as_str) == Some("user"))
    else {
        return String::new();
    };
    match latest_user.get("content") {
        Some(Value::String(text)) => text.chars().take(8_192).collect(),
        Some(Value::Array(parts)) => {
            let mut output = String::new();
            for part in parts {
                if part.get("type").and_then(Value::as_str) != Some("text") {
                    continue;
                }
                let Some(text) = part.get("text").and_then(Value::as_str) else {
                    continue;
                };
                let remaining = 8_192usize.saturating_sub(output.len());
                if remaining == 0 {
                    break;
                }
                output.push_str(&text.chars().take(remaining).collect::<String>());
                if output.len() < 8_192 {
                    output.push('\n');
                }
            }
            output
        }
        _ => String::new(),
    }
}

fn inspect_body(
    state: &Arc<AppState>,
    ctx: &crate::sentinel::RequestCtx,
    response: &BufferedResponse,
) -> crate::sentinel::Inspection {
    state
        .sentinel
        .inspect(ctx, &response.body, response.status.as_u16())
}

/// Buffer one round, evaluate every applicable check, and file it as a
/// sample. Usage is summed as rounds arrive.
#[allow(clippy::too_many_arguments)] // one filing pipeline; a struct would only relocate it
async fn push_sample(
    state: &Arc<AppState>,
    ctx: &crate::sentinel::RequestCtx,
    schema: Option<SchemaRequest<'_>>,
    tools: Option<&checks::ToolSchemas>,
    verifier: Option<&HttpVerifier>,
    expected: Option<&super::arithmetic::Expected>,
    task: &str,
    response: BufferedResponse,
    usage_total: &mut Option<Value>,
    samples: &mut Vec<Sample>,
    number: u32,
) {
    let body = serde_json::from_slice::<Value>(&response.body).unwrap_or(Value::Null);
    merge_usage(usage_total, &body);
    let verdicts = evaluate(
        state, ctx, schema, tools, verifier, expected, task, &response, &body,
    )
    .await;
    let tool_handoff = message_has_tool_calls(&body);
    let contract_ok = !tool_handoff
        && !verdicts
            .iter()
            .any(|verdict| verdict.failed() && verdict.source == Check::Contract);
    let checks_passed = contract_ok && !verdicts.iter().any(Verdict::failed);
    let key = if tool_handoff {
        None
    } else {
        crate::reasoning::answer_hash(
            body.pointer("/choices/0/message/content")
                .and_then(Value::as_str)
                .unwrap_or_default(),
        )
    };
    let content = body
        .get("choices")
        .and_then(|choices| choices.get(0))
        .and_then(|choice| choice.get("message"))
        .and_then(|message| message.get("content"));
    let head: String = format!("{content:?}").chars().take(160).collect();
    tracing::debug!(
        target: "blazar::adaptive",
        number,
        key = ?key,
        checks = checks_passed,
        "adaptive sample: {head}"
    );
    samples.push(Sample {
        response,
        body,
        key,
        contract_ok,
        checks_passed,
        verdicts,
        number,
    });
}

/// Evaluate every applicable trusted check on one buffered answer, in
/// receipt order (schema, contract, toolargs, steps, arithmetic, code,
/// verifier).
/// Evaluate every applicable trusted check on one buffered answer. The
/// arithmetic check sits after the contract one so a non-answer repairs
/// as a non-answer first, and before the code and verifier ones so the
/// deterministic comparison never waits on a child or an external call.
/// The code check runs before the HTTP verifier - local execution
/// before any egress - and reads its runner off the adaptive runtime,
/// so every site that buffers a sample inherits it without carrying a
/// parameter. The steps check judges the reasoning chain wherever the
/// lane reported one: a chain that loops on a step fails even when the
/// answer below it looks complete.
#[allow(clippy::too_many_arguments)]
async fn evaluate(
    state: &Arc<AppState>,
    ctx: &crate::sentinel::RequestCtx,
    schema: Option<SchemaRequest<'_>>,
    tools: Option<&checks::ToolSchemas>,
    verifier: Option<&HttpVerifier>,
    expected: Option<&super::arithmetic::Expected>,
    task: &str,
    response: &BufferedResponse,
    body: &Value,
) -> Vec<Verdict> {
    let inspection = inspect_body(state, ctx, response);
    let mut verdicts = Vec::with_capacity(7);
    if let Some(schema) = schema {
        verdicts.push(checks::schema(&state.sentinel, schema, &inspection));
    }
    verdicts.push(checks::contract(&inspection));
    // A tool handoff is judged by the request's own schemas before the
    // client could act on a call: an unknown tool, arguments that do
    // not parse, or a parameter the schema refuses.
    if let Some(schemas) = tools {
        verdicts.push(checks::tool_args(schemas, body));
    }
    // The chain that produced the answer is judged wherever the lane
    // reported one: a reasoning answer that loops step-wise fails here
    // even when the answer below it looks complete.
    if let Some(reasoning) = body
        .pointer("/choices/0/message/reasoning_content")
        .or_else(|| body.pointer("/choices/0/message/reasoning"))
        .and_then(Value::as_str)
    {
        verdicts.push(checks::steps(reasoning));
    }
    if let Some(expected) = expected {
        let answer = body
            .pointer("/choices/0/message/content")
            .and_then(Value::as_str)
            .unwrap_or_default();
        verdicts.push(checks::arithmetic(expected, answer));
    }
    if let Some(runner) = state.adaptive_runtime.code_checker() {
        // A tool handoff is not code to run.
        let answer = body
            .pointer("/choices/0/message/content")
            .and_then(Value::as_str)
            .unwrap_or_default();
        verdicts.push(runner.check(answer).await);
    }
    if let Some(verifier) = verifier {
        // A tool handoff is not an answer to verify.
        let answer = body
            .pointer("/choices/0/message/content")
            .and_then(Value::as_str)
            .unwrap_or_default();
        verdicts.push(verifier.verify(task, answer).await);
    }
    verdicts
}

// ---- usage accounting ----

fn usage_from_body(body: &Value) -> Option<Value> {
    body.get("usage").filter(|usage| usage.is_object()).cloned()
}

fn merge_json_counters(total: &mut Value, next: &Value) {
    if let (Some(left), Some(right)) = (total.as_u64(), next.as_u64()) {
        *total = Value::from(left.saturating_add(right));
        return;
    }
    if let (Some(total_fields), Some(next_fields)) = (total.as_object_mut(), next.as_object()) {
        for (key, value) in next_fields {
            match total_fields.get_mut(key) {
                Some(existing) => merge_json_counters(existing, value),
                None => {
                    total_fields.insert(key.clone(), value.clone());
                }
            }
        }
    }
}

/// Sum usage across rounds so the client sees the true cost of every
/// call the request spent.
pub(crate) fn merge_usage(total: &mut Option<Value>, body: &Value) {
    let Some(next) = usage_from_body(body) else {
        return;
    };
    match total {
        Some(current) => merge_json_counters(current, &next),
        None => *total = Some(next),
    }
}

pub(crate) fn patch_usage(body: &mut Value, usage: Option<Value>) {
    if let Some(mut usage) = usage {
        let prompt = usage.get("prompt_tokens").and_then(Value::as_u64);
        let completion = usage.get("completion_tokens").and_then(Value::as_u64);
        if let (Some(prompt), Some(completion)) = (prompt, completion) {
            usage["total_tokens"] = Value::from(prompt.saturating_add(completion));
        }
        body["usage"] = usage;
    }
}

/// How a repair re-ask is steered, from what the failed attempt was.
/// Live battery 2026-11-28 (Qwen3.5-9B, 4096-token cap): two of six
/// requests spent the whole budget thinking and answered nothing, and
/// the bare "produce a complete answer" retry - thinking off - came
/// back shallow and wrong (225 where 270 was right). The classes keep
/// the two failures apart: a starved think needed more room, not less.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RepairClass {
    /// The token limit stopped a real reasoning run mid-thought. The
    /// retry keeps thinking, raises the cap by the governed allowance
    /// and steers toward the conclusion.
    StarvedThink,
    /// The token limit stopped a present answer mid-sentence. The retry
    /// re-asks the original question for the same answer, complete and
    /// more concise, within the caller's cap - it is not a draft to
    /// correct, so no defect is quoted into the re-ask.
    CutOffDraft,
    /// An objective non-answer (empty, or withheld by the engine). The
    /// retry re-asks with the template's thinking mode off, so the
    /// ramble that caused it cannot eat the second budget too.
    NonAnswer,
    /// A present draft that failed a check. The retry quotes the
    /// defect and asks for the corrected answer.
    Draft,
}

/// A finish-at-length clip that caught less reasoning than this never
/// got the think started: it is the template's opening stub cut by a
/// tiny completion cap (a warmup ping asks for a handful of tokens and
/// the reasoning dies before the first sentence), not a starved think.
/// Raising the cap and keeping thinking on would turn the ping into a
/// minute-long spiral - the live shape: a 20-char clip in 186 ms was
/// classified starved, the re-ask thought for 45.8 s and still never
/// answered - so a clip this short retries with thinking off instead
/// and answers immediately.
const STARVED_THINK_MIN_REASONING_CHARS: usize = 256;

/// Floor for the word budget a cut-off re-ask names: half the caller's
/// cap in tokens, never fewer than this, so a ping-sized cap still
/// leaves room for one short sentence.
const TRUNCATION_REPAIR_MIN_WORDS: u64 = 6;

/// Classify a failed attempt for the repair re-ask. A starved think is
/// the finish cut (`length`) on an attempt that really reasoned - enough
/// reasoning accumulated that the cut stopped a thought mid-run, on a
/// model whose template has a thinking switch the caller left at its
/// default: an explicitly stated `off` is a preference the gateway
/// keeps, so that attempt is an ordinary non-answer instead.
fn repair_class(
    content: &str,
    finish: Option<&str>,
    reasoning: &str,
    toggles: usize,
    thinking_explicitly_off: bool,
) -> RepairClass {
    if finish == Some("length")
        && reasoning.chars().count() >= STARVED_THINK_MIN_REASONING_CHARS
        && toggles > 0
        && !thinking_explicitly_off
    {
        return RepairClass::StarvedThink;
    }
    if finish == Some("length") && !content.trim().is_empty() {
        return RepairClass::CutOffDraft;
    }
    if checks::is_non_answer(content, finish) {
        return RepairClass::NonAnswer;
    }
    RepairClass::Draft
}

/// Whether the request states a thinking switch as explicitly off.
/// `retry_without_thinking` honors stated preferences; the starved
/// retry must too, or it would fight the caller's own setting.
fn thinking_explicitly_off(request: &Value, toggles: &[&str]) -> bool {
    let Some(kwargs) = request.get("chat_template_kwargs") else {
        return false;
    };
    toggles
        .iter()
        .any(|toggle| kwargs.get(*toggle) == Some(&Value::Bool(false)))
}

/// Append the assistant answer and one user turn that quotes the failed
/// check's detail and asks for a corrected answer. The turn itself
/// never contains an answer (v2 §6). One shared builder for every
/// controller consumer - the evaluate-then-escalate loop and the
/// mediated MCP tool loop - so the repair turn stays byte-identical
/// wherever the gateway re-asks.
pub(crate) fn append_revision_prompt(
    request: &mut Value,
    assistant_message: &Value,
    detail: Option<&str>,
) -> Result<(), String> {
    let messages = request
        .get_mut("messages")
        .and_then(Value::as_array_mut)
        .ok_or_else(|| "adaptive chat request lost its messages array".to_string())?;
    let mut assistant = assistant_message.clone();
    assistant["role"] = Value::String("assistant".into());
    messages.push(assistant);
    let prompt = if let Some(detail) = detail {
        // The derivation checklist rides every revision: data-analysis
        // failures are usually transcription slips, and restating the
        // quantities catches them before they reach the answer. A cut-off
        // re-ask is not a revision (see `append_truncation_prompt`).
        let checklist = super::recurse::DATA_CHECKLIST;
        format!(
            "The previous candidate failed an objective response-contract check. \
             Validation feedback: {detail} Address this specific defect while preserving \
             all already-correct information. {checklist} Return only the complete final answer."
        )
    } else {
        "The previous candidate was incomplete or empty according to the gateway's \
         response-completion checks. Produce a complete answer to the original request. \
         Preserve correct information and do not add unsupported claims. Return only \
         the final answer."
            .to_string()
    };
    messages.push(serde_json::json!({"role": "user", "content": prompt}));
    Ok(())
}

/// Append the failed attempt and one user turn for a starved think:
/// the token limit stopped a real reasoning run mid-thought, so the
/// re-ask keeps thinking with the cap already raised, and steers the
/// retry toward the conclusion instead of a fresh ramble. The turn
/// itself never contains an answer (v2 §6); the quoted check detail is
/// the same evidence the ordinary revision prompt carries.
fn append_starvation_prompt(
    request: &mut Value,
    assistant_message: &Value,
    detail: &str,
) -> Result<(), String> {
    let messages = request
        .get_mut("messages")
        .and_then(Value::as_array_mut)
        .ok_or_else(|| "adaptive chat request lost its messages array".to_string())?;
    let mut assistant = assistant_message.clone();
    assistant["role"] = Value::String("assistant".into());
    messages.push(assistant);
    let evidence = if detail.is_empty() {
        String::new()
    } else {
        format!(" The gateway's check reported: {detail}")
    };
    let prompt = format!(
        "The previous attempt spent its entire completion budget on reasoning \
         without reaching an answer.{evidence} Reason again more concisely: carry out \
         only the steps the question needs, verify each computation as you go, and \
         state the final answer well within the token budget. Return only the final \
         answer."
    );
    messages.push(serde_json::json!({"role": "user", "content": prompt}));
    Ok(())
}

/// Append the cut-off attempt and one user turn that asks for the whole
/// answer again: the caller's token limit stopped a present answer
/// mid-sentence, so the re-ask wants the same answer, complete, under
/// that same limit. It goes back to the original question on purpose.
/// The wording is empirical (2026-12-26, qwen2.5-1.5b-instruct at
/// `max_tokens` 24 and 40): quoting the check's detail into the turn
/// made the model answer ABOUT the check ("previous response cut off;
/// gateway reported ..."), and a data-analysis checklist made it answer
/// a definitional question with "no data was provided" - both complete
/// sentences, so the repair replaced a correct cut-off answer. Asking
/// for "more concise" changed nothing (the re-ask was cut again); an
/// explicit word budget did. Half the cap in words finished the answer
/// in 26 of 28 sampled re-asks at caps 24 and 40; two words per five
/// tokens managed 25 of 26, three per five only 22 of 26. A sampled run
/// that still talks about the cutoff is refused below. The turn itself
/// never contains an answer (v2 §6).
fn append_truncation_prompt(
    request: &mut Value,
    assistant_message: &Value,
    caller_cap: Option<u64>,
) -> Result<(), String> {
    let messages = request
        .get_mut("messages")
        .and_then(Value::as_array_mut)
        .ok_or_else(|| "adaptive chat request lost its messages array".to_string())?;
    let mut assistant = assistant_message.clone();
    assistant["role"] = Value::String("assistant".into());
    messages.push(assistant);
    let prompt = match caller_cap {
        Some(cap) => {
            let words = (cap / 2).max(TRUNCATION_REPAIR_MIN_WORDS);
            format!(
                "The previous candidate was cut off by the token limit before it was \
                 complete. Answer the original request again, in at most {words} words, so \
                 the complete answer fits the token limit. Preserve the correct information \
                 from the previous candidate and do not add unsupported claims. Return only \
                 the final answer."
            )
        }
        None => "The previous candidate was cut off by the token limit before it was \
                 complete. Answer the original request again, complete and more concise \
                 than the previous candidate, so it fits the token limit. Preserve the \
                 correct information and do not add unsupported claims. Return only the \
                 final answer."
            .to_string(),
    };
    messages.push(serde_json::json!({"role": "user", "content": prompt}));
    Ok(())
}

/// Qwen3-class thinking models can ramble through the whole completion
/// budget and never reach an answer. A retry of that failure re-asks
/// the question with the chat template's thinking mode off, so the
/// budget goes to the answer instead. The switch is a template variable
/// and its name is the template's own (`enable_thinking` for Qwen3,
/// `thinking` elsewhere): `toggles` lists the names the model's template
/// reads, so nothing is stated for a template with no switch, and an
/// explicit value the caller already stated for a toggle wins: the
/// gateway never overrides a stated preference.
pub(crate) fn retry_without_thinking(request: &mut Value, toggles: &'static [&'static str]) {
    let Some(body) = request.as_object_mut() else {
        return;
    };
    for toggle in toggles {
        let kwargs = body
            .entry("chat_template_kwargs")
            .or_insert_with(|| serde_json::json!({}));
        if kwargs.get(*toggle).is_some() {
            continue;
        }
        if let Some(object) = kwargs.as_object_mut() {
            object.insert((*toggle).into(), serde_json::json!(false));
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    #![allow(non_snake_case)] // suite convention: unit__scenario__expected

    use super::*;
    use blazar_core::{AdaptiveConfig, AdaptiveMode};
    use serde_json::json;

    /// One lane that records every request it served and answers the
    /// same canned content - enough to drive the round seam end to end.
    struct CannedRound {
        sent: std::sync::Mutex<Vec<Value>>,
        content: String,
    }

    #[async_trait::async_trait]
    impl ChatRound for CannedRound {
        async fn round(
            &self,
            request: &Value,
        ) -> Result<BufferedResponse, axum::response::Response> {
            self.sent
                .lock()
                .expect("sent log uncontended")
                .push(request.clone());
            let body = json!({
                "choices": [{
                    "message": {"role": "assistant", "content": self.content},
                    "finish_reason": "stop"
                }]
            });
            Ok(BufferedResponse {
                status: reqwest::StatusCode::OK,
                headers: reqwest::header::HeaderMap::new(),
                body: axum::body::Bytes::from(serde_json::to_vec(&body).expect("body serializes")),
            })
        }
    }

    #[tokio::test]
    async fn unit__round_within__seeds_the_prefill_and_rejoins_the_continuation() {
        let lane = CannedRound {
            sent: std::sync::Mutex::new(Vec::new()),
            // The engine honored the trailing assistant seed and
            // returned only the continuation of the object.
            content: "\"city\": \"Paris\"}".to_string(),
        };
        let request = json!({
            "messages": [{"role": "user", "content": "Name the city as JSON."}],
            "response_format": {"type": "json_object"}
        });
        let deadline = Instant::now() + Duration::from_secs(30);
        let round = round_within(&lane, &request, deadline, Some("{")).await;
        let Round::Response(response) = round else {
            panic!("the canned lane answers");
        };
        let sent = lane.sent.lock().expect("sent log").clone();
        assert_eq!(sent.len(), 1, "one round, one request");
        assert_eq!(
            sent[0]["messages"].as_array().expect("messages").last(),
            Some(&json!({"role": "assistant", "content": "{"})),
            "the seed rides the last turn of the sent copy"
        );
        assert_eq!(
            sent[0]["messages"].as_array().expect("messages").len(),
            request["messages"].as_array().expect("messages").len() + 1,
            "the caller's request is cloned, never mutated"
        );
        let body: Value = serde_json::from_slice(&response.body).expect("round body parses");
        assert_eq!(
            body["choices"][0]["message"]["content"],
            json!("{\"city\": \"Paris\"}"),
            "the continuation ships with the seed rejoined"
        );
    }

    #[tokio::test]
    async fn unit__round_within__without_a_seed_the_round_is_verbatim() {
        let lane = CannedRound {
            sent: std::sync::Mutex::new(Vec::new()),
            content: "{\"city\": \"Paris\"}".to_string(),
        };
        let request = json!({
            "messages": [{"role": "user", "content": "Name the city as JSON."}],
            "response_format": {"type": "json_object"}
        });
        let deadline = Instant::now() + Duration::from_secs(30);
        let round = round_within(&lane, &request, deadline, None).await;
        let Round::Response(response) = round else {
            panic!("the canned lane answers");
        };
        let sent = lane.sent.lock().expect("sent log").clone();
        assert_eq!(sent[0], request, "no seed: the request rides as-is");
        let body: Value = serde_json::from_slice(&response.body).expect("round body parses");
        assert_eq!(
            body["choices"][0]["message"]["content"],
            json!("{\"city\": \"Paris\"}"),
            "a whole answer never gets a prefix"
        );
    }

    /// A routable plan drawn the way the controller draws it for a
    /// schema request: [Direct, Repair, Parallel] (thinking and
    /// decomposition never enter a C1 ladder).
    fn schema_plan(max_calls: u32, max_parallel: u32) -> RoutePlan {
        RoutePlan {
            ladder: vec![Stage::Direct, Stage::Repair, Stage::Parallel],
            budget: super::super::budget::Budget {
                max_calls,
                max_parallel,
                deadline_ms: 120_000,
            },
            budget_source: super::super::budget::source::STATIC,
            reasons: vec![router::reason::TRUSTED_CHECK],
        }
    }

    /// A deep, no-trusted-check plan: [Direct, Parallel] - the
    /// consensus vote.
    fn consensus_plan(max_calls: u32, max_parallel: u32) -> RoutePlan {
        RoutePlan {
            ladder: vec![Stage::Direct, Stage::Parallel],
            budget: super::super::budget::Budget {
                max_calls,
                max_parallel,
                deadline_ms: 120_000,
            },
            budget_source: super::super::budget::source::STATIC,
            reasons: vec![
                router::reason::NO_TRUSTED_CHECK,
                router::reason::DEEP_CONSENSUS,
            ],
        }
    }

    fn search_plan(max_calls: u32) -> RoutePlan {
        RoutePlan {
            ladder: vec![Stage::Direct, Stage::Repair, Stage::Parallel, Stage::Search],
            budget: super::super::budget::Budget {
                max_calls,
                max_parallel: 4,
                deadline_ms: 120_000,
            },
            budget_source: super::super::budget::source::STATIC,
            reasons: vec![router::reason::TRUSTED_CHECK, router::reason::SEARCH],
        }
    }

    #[test]
    fn unit__next_move__a_passing_reasoning_answer_owes_the_vote_without_a_trusted_check() {
        let plan = consensus_plan(7, 4);
        let mut owed = turn(false, false, 1, false);
        owed.referee = true;
        assert_eq!(
            next_move(&plan, &owed),
            Move::Samples {
                count: burst_size(&plan, 1)
            }
        );
        assert_eq!(
            next_move(&plan, &turn(false, false, 1, false)),
            Move::Finish(Stop::FirstPass),
            "without the referee a passing answer settles at once"
        );
    }

    #[test]
    fn unit__next_move__a_contested_passing_answer_asks_for_reasoning_first() {
        let mut plan = search_plan(7);
        let search = plan
            .ladder
            .iter()
            .position(|stage| *stage == Stage::Search)
            .expect("the plan draws the search");
        plan.ladder.insert(search, Stage::Think);
        let mut state = turn_resampled(false, false, 5);
        state.referee = true;
        assert_eq!(next_move(&plan, &state), Move::Search);
        state.contested = true;
        assert_eq!(next_move(&plan, &state), Move::Think);
        state.think_used = true;
        assert_eq!(next_move(&plan, &state), Move::Search);
    }

    #[test]
    fn unit__next_move__a_split_referee_vote_hands_the_passing_answer_to_the_search() {
        let plan = search_plan(7);
        let mut owed = turn(false, false, 4, true);
        owed.referee = true;
        owed.resampled = true;
        assert_eq!(next_move(&plan, &owed), Move::Search);
        assert!(
            matches!(
                next_move(&plan, &turn(false, false, 4, true)),
                Move::Finish(_)
            ),
            "a passing answer the vote never judged is not searched"
        );
    }

    #[test]
    fn unit__referee_due__only_an_unvouched_reasoning_turn_owes_the_vote() {
        let mut plan = consensus_plan(7, 4);
        assert!(
            !referee_due(false, &plan, None),
            "a turn that does not read as reasoning owes nothing"
        );
        plan.reasons.push(router::reason::REASONING_LIKE);
        assert!(referee_due(false, &plan, None));
        assert!(
            !referee_due(true, &plan, None),
            "a passing schema or verifier verdict is the vouch"
        );
        let crowded = consensus_plan(2, 4);
        assert!(
            !referee_due(false, &crowded, None),
            "no room for a second opinion after the first answer"
        );
    }

    #[test]
    fn unit__referee_due__a_measured_flip_rate_arms_the_vote_without_the_reasoning_read() {
        let plan = consensus_plan(7, 4);
        // The same turn as above: no reasoning-like reason, no vouch - and
        // a pair whose votes split more than one time in ten.
        let flipping = super::router::learned::LearnedGate {
            votes: super::router::learned::VoteRead {
                samples: 10,
                agreement: 0.7,
            },
            ..Default::default()
        };
        assert!(
            referee_due(false, &plan, Some(flipping)),
            "a measured flip rate pays for the second opinion"
        );
        let agreeing = super::router::learned::LearnedGate {
            votes: super::router::learned::VoteRead {
                samples: 10,
                agreement: 0.95,
            },
            ..Default::default()
        };
        assert!(
            !referee_due(false, &plan, Some(agreeing)),
            "a stable pair's vote would only re-confirm the first answer"
        );
        let streaky = super::router::learned::LearnedGate {
            votes: super::router::learned::VoteRead {
                samples: 3,
                agreement: 0.0,
            },
            ..Default::default()
        };
        assert!(
            !referee_due(false, &plan, Some(streaky)),
            "three votes are a streak, not a measurement"
        );
    }

    fn turn(trusted_check: bool, failing: bool, calls: u32, repaired: bool) -> TurnState {
        TurnState {
            trusted_check,
            failing,
            calls,
            repaired,
            resampled: false,
            think_used: false,
            referee: false,
            contested: false,
            refused: false,
            escalated: false,
            remaining_ms: 60_000,
        }
    }

    /// The same turn with the resample stage already behind it.
    fn turn_resampled(trusted_check: bool, failing: bool, calls: u32) -> TurnState {
        TurnState {
            trusted_check,
            failing,
            calls,
            repaired: true,
            resampled: true,
            think_used: false,
            referee: false,
            contested: false,
            refused: false,
            escalated: false,
            remaining_ms: 60_000,
        }
    }

    /// A plan whose ladder carries the thinking re-ask.
    fn think_plan(max_calls: u32) -> RoutePlan {
        RoutePlan {
            ladder: vec![Stage::Direct, Stage::Think, Stage::Parallel],
            budget: super::super::budget::Budget {
                max_calls,
                max_parallel: 4,
                deadline_ms: 120_000,
            },
            budget_source: super::super::budget::source::STATIC,
            reasons: vec![router::reason::TRUSTED_CHECK],
        }
    }

    #[test]
    fn unit__next_move__think_runs_once_while_failing() {
        let plan = think_plan(4);
        let state = turn(true, true, 1, false);
        assert_eq!(next_move(&plan, &state), Move::Think);

        let mut spent = turn(true, true, 2, false);
        spent.think_used = true;
        // The re-ask already ran; the ladder falls through to Parallel
        // with the remaining call budget (4 - 2 = 2 samples at most).
        assert_eq!(next_move(&plan, &spent), Move::Samples { count: 2 });
    }

    #[test]
    fn unit__next_move__think_skips_when_the_answer_is_not_failing() {
        let plan = think_plan(4);
        let state = turn(true, false, 1, false);
        assert_eq!(next_move(&plan, &state), Move::Finish(Stop::FirstPass));
    }

    #[test]
    fn unit__next_move__think_respects_the_call_budget() {
        let plan = think_plan(2);
        let state = turn(true, true, 2, false);
        assert_eq!(next_move(&plan, &state), Move::Finish(Stop::Budget));
    }

    #[test]
    fn unit__think_request__enables_thinking_over_a_lane_default() {
        let request = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"enable_thinking": false, "other": "keep"},
            "max_tokens": 100
        });
        let out = think_request(&request, 2048);
        assert_eq!(out["chat_template_kwargs"]["enable_thinking"], true);
        assert_eq!(out["chat_template_kwargs"]["other"], "keep");
        assert_eq!(out["max_tokens"], 2148);
        // The input stays untouched.
        assert_eq!(request["chat_template_kwargs"]["enable_thinking"], false);
        assert_eq!(request["max_tokens"], 100);
    }

    #[test]
    fn unit__think_request__raises_the_completion_token_cap_too() {
        let request = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 64
        });
        let out = think_request(&request, 32);
        assert_eq!(out["max_completion_tokens"], 96);
        assert!(out.get("max_tokens").is_none());
    }

    #[test]
    fn unit__think_request__flips_thinking_and_lands_a_cap_where_the_caller_set_none() {
        let request = json!({"messages": [{"role": "user", "content": "hi"}]});
        let out = think_request(&request, 2048);
        assert_eq!(out["chat_template_kwargs"]["enable_thinking"], true);
        assert_eq!(out["max_tokens"], json!(2048));
        assert!(out.get("max_completion_tokens").is_none());
    }

    #[test]
    fn unit__next_move__a_clean_first_attempt_under_a_trusted_check_finishes() {
        let plan = schema_plan(7, 4);
        let state = turn(true, false, 1, false);
        assert_eq!(next_move(&plan, &state), Move::Finish(Stop::FirstPass));
    }

    #[test]
    fn unit__next_move__a_failing_first_attempt_runs_the_repair_stage() {
        let plan = schema_plan(7, 4);
        let state = turn(true, true, 1, false);
        assert_eq!(next_move(&plan, &state), Move::Repair);
    }

    #[test]
    fn unit__next_move__the_repair_runs_at_most_once() {
        let plan = schema_plan(7, 4);
        let state = turn(true, true, 2, true);
        assert_eq!(
            next_move(&plan, &state),
            Move::Samples {
                count: burst_size(&plan, 2)
            }
        );
    }

    #[test]
    fn unit__next_move__a_failing_repair_resamples_afterwards() {
        let plan = schema_plan(7, 4);
        // After direct + repair, two calls spent; the burst is capped
        // by the remaining budget.
        let state = turn(true, true, 2, true);
        assert_eq!(
            next_move(&plan, &state),
            Move::Samples {
                count: burst_size(&plan, 2)
            }
        );
    }

    #[test]
    fn unit__next_move__the_consensus_vote_only_rescues_a_failing_answer() {
        let plan = consensus_plan(7, 4);
        // A passing first answer is never replaced by a plurality.
        let clean = turn(false, false, 1, false);
        assert_eq!(
            next_move(&plan, &clean),
            Move::Finish(Stop::FirstPass),
            "the consensus stage never runs on a passing first answer"
        );
        // A non-answer is what the vote is for.
        let failing = turn(false, true, 1, false);
        assert_eq!(
            next_move(&plan, &failing),
            Move::Samples { count: 4 },
            "the vote rescues a failing first answer"
        );
        // Once the vote ran its burst, the ladder is spent - and the
        // ask escalates once rather than repeating the vote.
        let spent = turn_resampled(false, true, 6);
        assert_eq!(
            next_move(&plan, &spent),
            Move::Escalate,
            "the vote does not repeat - the ask escalates once"
        );
    }

    #[test]
    fn unit__next_move__search_runs_after_the_resample_while_failing() {
        let plan = search_plan(7);
        // Before the resample, the parallel stage owns the next move.
        assert_eq!(
            next_move(&plan, &turn(true, true, 6, true)),
            Move::Samples { count: 1 },
            "the resample comes before the search"
        );
        // After it found nothing, the search runs.
        assert_eq!(
            next_move(&plan, &turn_resampled(true, true, 6)),
            Move::Search,
            "the unsettled run reaches the search stage"
        );
        // A settled run never searches.
        assert_eq!(
            next_move(&plan, &turn_resampled(true, false, 6)),
            Move::Finish(Stop::FirstPass),
            "a settled run never searches"
        );
    }

    #[test]
    fn unit__next_move__zero_headroom_leaves_one_sample_at_a_time() {
        // Zero headroom resolves the parallel budget to one: the stage
        // still runs, one call at a time.
        let mut plan = schema_plan(7, 1);
        plan.budget.max_parallel = 1;
        let state = turn(true, true, 2, true);
        assert_eq!(next_move(&plan, &state), Move::Samples { count: 1 });
    }

    #[test]
    fn unit__next_move__budget_exhaustion_finishes_with_budget() {
        let plan = schema_plan(3, 4);
        // Repair wanted, no calls left.
        assert_eq!(
            next_move(&plan, &turn(true, true, 3, false)),
            Move::Finish(Stop::Budget)
        );
        // Resample wanted, no calls left.
        assert_eq!(
            next_move(&plan, &turn(true, true, 3, true)),
            Move::Finish(Stop::Budget)
        );
        // Search wanted, no calls left.
        assert_eq!(
            next_move(&search_plan(4), &turn(true, true, 4, true)),
            Move::Finish(Stop::Budget)
        );
    }

    #[test]
    fn unit__next_move__a_single_call_budget_never_escalates() {
        let plan = schema_plan(1, 4);
        let state = turn(true, true, 1, false);
        assert_eq!(next_move(&plan, &state), Move::Finish(Stop::Budget));
    }

    #[test]
    fn unit__next_move__deadline_hit_finishes_with_deadline() {
        let plan = schema_plan(7, 4);
        let mut state = turn(true, true, 1, false);
        state.remaining_ms = 0;
        assert_eq!(next_move(&plan, &state), Move::Finish(Stop::Deadline));
        // Even a clean answer cannot be returned past the deadline: the
        // loop reads the best response so far.
        state.failing = false;
        assert_eq!(next_move(&plan, &state), Move::Finish(Stop::Deadline));
    }

    #[test]
    fn unit__next_move__an_exhausted_ladder_names_its_terminal() {
        // `auto` without a trusted check: a failing answer has nothing
        // that could judge or fix it, so the first response stands.
        let auto_plain = RoutePlan {
            ladder: vec![Stage::Direct],
            budget: super::super::budget::Budget {
                max_calls: 7,
                max_parallel: 4,
                deadline_ms: 120_000,
            },
            budget_source: super::super::budget::source::STATIC,
            reasons: vec![router::reason::NO_TRUSTED_CHECK],
        };
        let mut decided = turn(false, true, 1, false);
        decided.escalated = true;
        assert_eq!(
            next_move(&auto_plain, &decided),
            Move::Finish(Stop::NoTrustedCheck)
        );
        // With a trusted check, the same exhaustion is the resample
        // that found nothing.
        let plan = RoutePlan {
            ladder: vec![Stage::Direct, Stage::Repair, Stage::Parallel],
            budget: super::super::budget::Budget {
                max_calls: 2,
                max_parallel: 4,
                deadline_ms: 120_000,
            },
            budget_source: super::super::budget::source::STATIC,
            reasons: vec![router::reason::TRUSTED_CHECK],
        };
        let mut decided = turn_resampled(true, true, 2);
        decided.escalated = true;
        assert_eq!(next_move(&plan, &decided), Move::Finish(Stop::NoCandidate));
        // The consensus vote is terminal inside its own stage: the
        // loop breaks out of it, so an exhausted deep plan never asks
        // `next_move` again (covered end-to-end in tests/adaptive.rs).
    }

    #[test]
    fn unit__next_move__think_is_actionable_and_decompose_never_blocks() {
        // A D2-shaped ladder: the decompose lead is never consulted
        // here (it runs before the first attempt), while Think is now
        // a real stage - one re-ask while failing, then the ladder
        // walks on to Repair.
        let plan = RoutePlan {
            ladder: vec![
                Stage::Decompose(Decomposition::MapReduce),
                Stage::Direct,
                Stage::Think,
                Stage::Repair,
            ],
            budget: super::super::budget::Budget {
                max_calls: 7,
                max_parallel: 4,
                deadline_ms: 120_000,
            },
            budget_source: super::super::budget::source::STATIC,
            reasons: Vec::new(),
        };
        assert_eq!(next_move(&plan, &turn(true, true, 1, false)), Move::Think);
        let mut spent = turn(true, true, 2, false);
        spent.think_used = true;
        assert_eq!(next_move(&plan, &spent), Move::Repair);
    }

    #[test]
    fn unit__burst_size__never_exceeds_the_calls_left_or_the_parallel_budget() {
        let plan = schema_plan(7, 4);
        assert_eq!(burst_size(&plan, 1), 4);
        assert_eq!(burst_size(&plan, 4), 3);
        assert_eq!(burst_size(&plan, 6), 1);
        // One call left: one sample.
        assert_eq!(burst_size(&schema_plan(2, 4), 1), 1);
    }

    #[test]
    fn unit__search_reserve__holds_two_calls_for_a_search_behind_the_vote() {
        assert_eq!(search_reserve(&search_plan(7)), 2);
        assert_eq!(search_reserve(&search_plan(4)), 1);
        // A budget that cannot fund the reserve leaves it all to the
        // ladder.
        assert_eq!(search_reserve(&search_plan(2)), 0);
        // No search drawn: every call stays with the ladder.
        assert_eq!(search_reserve(&schema_plan(7, 4)), 0);
        assert_eq!(search_reserve(&consensus_plan(7, 4)), 0);
        // A burst ahead of the search never spends its foothold.
        assert_eq!(burst_size(&search_plan(7), 3), 2);
        assert_eq!(burst_size(&search_plan(7), 5), 1);
        assert_eq!(burst_size(&schema_plan(7, 4), 3), 4);
    }

    #[test]
    fn unit__consensus_vote__two_of_two_agreement_keeps_the_first() {
        let key = crate::reasoning::answer_hash("60 minutes");
        let keys = vec![key, key];
        assert_eq!(
            consensus_vote(&keys),
            ConsensusOutcome::FirstKept {
                votes: 2,
                samples: 2
            }
        );
    }

    #[test]
    fn unit__consensus_vote__strict_plurality_replaces_the_first() {
        let a = crate::reasoning::answer_hash("3600");
        let b = crate::reasoning::answer_hash("60 minutes");
        let keys = vec![a, b, b];
        assert_eq!(
            consensus_vote(&keys),
            ConsensusOutcome::Replaced {
                votes: 2,
                samples: 3
            }
        );
    }

    #[test]
    fn unit__consensus_vote__a_plurality_on_the_first_answer_keeps_it() {
        let a = crate::reasoning::answer_hash("60 minutes");
        let b = crate::reasoning::answer_hash("3600");
        let keys = vec![a, b, a];
        assert_eq!(
            consensus_vote(&keys),
            ConsensusOutcome::FirstKept {
                votes: 2,
                samples: 3
            }
        );
    }

    #[test]
    fn unit__consensus_vote__a_split_vote_keeps_the_first() {
        let a = crate::reasoning::answer_hash("one");
        let b = crate::reasoning::answer_hash("two");
        let c = crate::reasoning::answer_hash("three");
        assert_eq!(
            consensus_vote(&[a, b, c]),
            ConsensusOutcome::Split {
                votes: 1,
                samples: 3
            }
        );
        // A two-way tie has no strict plurality either: the earliest
        // sample wins ties everywhere, which for the baseline means it
        // stays.
        assert_eq!(
            consensus_vote(&[a, b, b, a]),
            ConsensusOutcome::Split {
                votes: 2,
                samples: 4
            },
            "two answers with equal votes is not a strict plurality"
        );
    }

    #[test]
    fn unit__consensus_vote__unreadable_answers_vote_for_nothing() {
        let a = crate::reasoning::answer_hash("Paris");
        let keys = vec![None, a, None];
        assert_eq!(
            consensus_vote(&keys),
            ConsensusOutcome::Split {
                votes: 1,
                samples: 3
            },
            "one vote of three is not a strict plurality: the first response stays"
        );
    }

    #[test]
    fn unit__varied_request__seeds_and_temperatures_follow_v2() {
        let seeded = json!({
            "seed": 7,
            "temperature": 0.2,
            "messages": [{"role": "user", "content": "hi"}]
        });
        let sample = varied_request(&seeded, 1, 2048);
        assert_eq!(sample["seed"], json!(8));
        assert_eq!(
            sample["temperature"],
            json!(0.2),
            "a set temperature is kept"
        );
        let sample = varied_request(&seeded, 2, 2048);
        assert_eq!(sample["seed"], json!(9));

        let unseeded = json!({"messages": [{"role": "user", "content": "hi"}]});
        let sample = varied_request(&unseeded, 1, 2048);
        assert_eq!(
            sample["max_tokens"],
            json!(2048),
            "a sample the caller left uncapped lands on the re-ask bound"
        );
        let ladder: Vec<Value> = [0_u32, 1, 2, 3]
            .iter()
            .map(|index| varied_request(&unseeded, *index, 2048)["temperature"].clone())
            .collect();
        assert_eq!(
            ladder,
            vec![json!(0.3), json!(0.7), json!(1.0), json!(0.3)],
            "samples without a caller temperature spread over the ladder"
        );
        let caller_capped = json!({
            "max_tokens": 100,
            "messages": [{"role": "user", "content": "hi"}]
        });
        let sample = varied_request(&caller_capped, 1, 2048);
        assert_eq!(sample["max_tokens"], json!(100), "a caller's cap is kept");
        assert_eq!(sample["temperature"], json!(0.7));

        let frozen = json!({
            "temperature": 0,
            "messages": [{"role": "user", "content": "hi"}]
        });
        let sample = varied_request(&frozen, 1, 2048);
        assert_eq!(
            sample["temperature"],
            json!(0.7),
            "greedy sampling is varied"
        );

        // The first attempt is never modified.
        assert_eq!(unseeded.get("temperature"), None);
        assert_eq!(seeded["seed"], json!(7));
    }

    #[test]
    fn unit__retry_without_thinking__re_asks_a_non_answer_with_the_reasoning_mode_off() {
        // Only the toggle the template reads is stated, by the template's
        // own name for it.
        let mut request = json!({"messages": [{"role": "user", "content": "hi"}]});
        retry_without_thinking(&mut request, &["enable_thinking"]);
        assert_eq!(
            request.pointer("/chat_template_kwargs/enable_thinking"),
            Some(&json!(false))
        );
        assert_eq!(request.pointer("/chat_template_kwargs/thinking"), None);

        // Every toggle the template reads is switched off.
        let mut both = json!({"messages": []});
        retry_without_thinking(&mut both, &["enable_thinking", "thinking"]);
        assert_eq!(
            both.pointer("/chat_template_kwargs/enable_thinking"),
            Some(&json!(false))
        );
        assert_eq!(
            both.pointer("/chat_template_kwargs/thinking"),
            Some(&json!(false))
        );

        // A template with no switch states nothing: there is nothing to turn off.
        let mut plain = json!({"messages": []});
        retry_without_thinking(&mut plain, &[]);
        assert_eq!(plain.get("chat_template_kwargs"), None);

        // A caller-stated preference is never overridden, toggle by toggle.
        let mut explicit = json!({"chat_template_kwargs": {"thinking": true}});
        retry_without_thinking(&mut explicit, &["enable_thinking", "thinking"]);
        assert_eq!(
            explicit.pointer("/chat_template_kwargs/thinking"),
            Some(&json!(true))
        );
        assert_eq!(
            explicit.pointer("/chat_template_kwargs/enable_thinking"),
            Some(&json!(false))
        );

        // Sibling template arguments survive the insertion.
        let mut siblings = json!({"chat_template_kwargs": {"reasoning": "brief"}});
        retry_without_thinking(&mut siblings, &["thinking"]);
        assert_eq!(
            siblings.pointer("/chat_template_kwargs/reasoning"),
            Some(&json!("brief"))
        );
        assert_eq!(
            siblings.pointer("/chat_template_kwargs/thinking"),
            Some(&json!(false))
        );

        // A non-object kwargs block is left untouched rather than overwritten.
        let mut malformed = json!({"chat_template_kwargs": "enabled"});
        retry_without_thinking(&mut malformed, &["thinking"]);
        assert_eq!(malformed["chat_template_kwargs"], json!("enabled"));
    }

    #[test]
    fn unit__message_has_tool_calls__recognizes_calls_and_finish_reasons() {
        assert!(message_has_tool_calls(&json!({
            "choices": [{
                "message": {
                    "tool_calls": [{"id": "call_1", "type": "function"}]
                }
            }]
        })));
        assert!(message_has_tool_calls(&json!({
            "choices": [{
                "message": {"content": null},
                "finish_reason": "tool_calls"
            }]
        })));
        assert!(message_has_tool_calls(&json!({
            "choices": [{
                "message": {"function_call": {"name": "lookup"}},
                "finish_reason": "function_call"
            }]
        })));
        assert!(!message_has_tool_calls(&json!({
            "choices": [{
                "message": {"content": "finished"},
                "finish_reason": "stop"
            }]
        })));
    }

    #[test]
    fn unit__append_revision_prompt__quotes_the_detail_and_never_an_answer() {
        let mut working = json!({
            "messages": [{"role": "user", "content": "Return valid JSON."}]
        });
        let assistant = json!({"role": "assistant", "content": "not json"});
        append_revision_prompt(
            &mut working,
            &assistant,
            Some("response content is not valid JSON"),
        )
        .expect("working context should accept a repair turn");
        assert_eq!(working["messages"].as_array().unwrap().len(), 3);
        assert_eq!(working["messages"][1]["role"], "assistant");
        assert_eq!(working["messages"][2]["role"], "user");
        let repair = working["messages"][2]["content"].as_str().unwrap();
        assert!(repair.contains("Validation feedback"), "{repair}");
        assert!(
            repair.contains("response content is not valid JSON"),
            "the turn quotes the check's detail: {repair}"
        );
        // The repair turn itself never contains an answer: the only
        // answer text in the working copy is the assistant turn.
        assert!(!repair.contains("not json"), "{repair}");
    }

    #[test]
    fn unit__repair_class__a_budget_starved_think_is_its_own_class() {
        use super::RepairClass::*;
        // The live battery shape: the token limit stopped a real
        // reasoning run (thousands of chars of accumulated thought), on
        // a template with a thinking switch.
        let long_thought = "the derivation so far ".repeat(20);
        assert_eq!(
            repair_class("", Some("length"), &long_thought, 1, false),
            StarvedThink
        );
        // Truncated mid-answer with real reasoning behind it - still a
        // starved think: the thought was cut, not the draft judged.
        assert_eq!(
            repair_class("The capital of", Some("length"), &long_thought, 1, false),
            StarvedThink
        );
        // No thinking switch the retry could keep: an ordinary
        // non-answer.
        assert_eq!(
            repair_class("", Some("length"), &long_thought, 0, false),
            NonAnswer
        );
        // An explicitly stated off is the caller's preference: the
        // retry keeps honoring it.
        assert_eq!(
            repair_class("", Some("length"), &long_thought, 1, true),
            NonAnswer
        );
        // A clip that caught only the template's opening think stub -
        // the tiny-completion-cap ping shape - never got the think
        // started, so the starved retry must not fire: the retry
        // re-asks with thinking off and answers (lane-B warmup shape:
        // a 20-char clip misclassified starved turned the ping into a
        // 45.8 s spiral).
        assert_eq!(
            repair_class("", Some("length"), "clipped think stub", 1, false),
            NonAnswer
        );
        // Nothing reasoned - the empty class the retry has always
        // re-asked with thinking off.
        assert_eq!(repair_class("", Some("length"), "", 1, false), NonAnswer);
        assert_eq!(repair_class("   ", Some("stop"), "", 1, false), NonAnswer);
        // A present draft that failed a check is a correction target.
        assert_eq!(repair_class("not json", Some("stop"), "", 1, false), Draft);
        assert_eq!(
            repair_class("a draft", Some("stop"), &long_thought, 1, false),
            Draft
        );
    }

    #[test]
    fn unit__repair_class__a_cut_off_draft_is_its_own_class() {
        use super::RepairClass::*;
        // The live shape (2026-12-26, qwen2.5-1.5b-instruct at
        // max_tokens 40): a correct answer the caller's cap stopped
        // mid-sentence - with or without a thinking switch on the
        // template.
        let cut = "A binary search tree is a rooted tree that";
        assert_eq!(repair_class(cut, Some("length"), "", 0, false), CutOffDraft);
        assert_eq!(repair_class(cut, Some("length"), "", 1, false), CutOffDraft);
        // Nothing was said: the empty class keeps its plain re-ask.
        assert_eq!(repair_class("", Some("length"), "", 1, false), NonAnswer);
        assert_eq!(repair_class("   ", Some("length"), "", 1, false), NonAnswer);
        // Withheld by the engine, not stopped by the cap.
        assert_eq!(
            repair_class("partial", Some("content_filter"), "", 1, false),
            NonAnswer
        );
        // A real reasoning run the cap stopped stays a starved think.
        let long_thought = "the derivation so far ".repeat(20);
        assert_eq!(
            repair_class(cut, Some("length"), &long_thought, 1, false),
            StarvedThink
        );
    }

    #[test]
    fn unit__append_truncation_prompt__asks_for_the_whole_answer_within_the_same_limit() {
        let mut working = json!({
            "messages": [
                {"role": "user", "content": "In one sentence, what is a binary search tree?"}
            ],
            "max_tokens": 40
        });
        let assistant =
            json!({"role": "assistant", "content": "A binary search tree is a rooted tree that"});
        append_truncation_prompt(&mut working, &assistant, Some(40))
            .expect("working context should accept a repair turn");
        let messages = working["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[1]["role"], "assistant");
        assert_eq!(
            messages[1]["content"], "A binary search tree is a rooted tree that",
            "the cut draft rides along: what it got right is kept"
        );
        assert_eq!(messages[2]["role"], "user");
        let turn = messages[2]["content"].as_str().unwrap();
        assert!(turn.contains("cut off by the token limit"), "{turn}");
        assert!(
            turn.contains("in at most 20 words"),
            "the word budget is half the cap in tokens: {turn}"
        );
        assert!(
            !turn.contains("check reported"),
            "the check's detail makes a small model answer about the check: {turn}"
        );
        assert!(
            !turn.contains(super::super::recurse::DATA_CHECKLIST),
            "a data-analysis checklist reads as a new task: {turn}"
        );
        assert!(
            !turn.contains("response-contract"),
            "contract jargon is not a repair instruction: {turn}"
        );
        assert!(
            !turn.contains("A binary search tree"),
            "the turn itself never contains an answer: {turn}"
        );
        assert_eq!(
            working["max_tokens"], 40,
            "the caller's cap is the request's, not the prompt's"
        );
        // A ping-sized cap still leaves room for one short sentence.
        let mut tiny = json!({"messages": [{"role": "user", "content": "hi"}]});
        append_truncation_prompt(&mut tiny, &assistant, Some(4))
            .expect("working context should accept a repair turn");
        assert!(
            tiny["messages"][2]["content"]
                .as_str()
                .unwrap()
                .contains("in at most 6 words"),
            "{}",
            tiny["messages"][2]["content"]
        );
        // An uncapped request was cut by the lane, not by the caller: no
        // number to derive, so the re-ask asks for a shorter whole.
        let mut uncapped = json!({"messages": [{"role": "user", "content": "hi"}]});
        append_truncation_prompt(&mut uncapped, &assistant, None)
            .expect("working context should accept a repair turn");
        let uncapped_turn = uncapped["messages"][2]["content"].as_str().unwrap();
        assert!(
            uncapped_turn.contains("more concise than the previous candidate"),
            "{uncapped_turn}"
        );
        assert!(!uncapped_turn.contains("at most"), "{uncapped_turn}");
    }

    #[test]
    fn unit__thinking_explicitly_off__reads_only_stated_false_values() {
        assert!(thinking_explicitly_off(
            &json!({"chat_template_kwargs": {"enable_thinking": false}}),
            &["enable_thinking"]
        ));
        assert!(thinking_explicitly_off(
            &json!({"chat_template_kwargs": {"thinking": false}}),
            &["enable_thinking", "thinking"]
        ));
        // On, unset, and absent are all "not off" - only a stated
        // false is a preference.
        assert!(!thinking_explicitly_off(
            &json!({"chat_template_kwargs": {"enable_thinking": true}}),
            &["enable_thinking"]
        ));
        assert!(!thinking_explicitly_off(
            &json!({"chat_template_kwargs": {}}),
            &["enable_thinking"]
        ));
        assert!(!thinking_explicitly_off(
            &json!({"messages": []}),
            &["enable_thinking"]
        ));
    }

    #[test]
    fn unit__append_starvation_prompt__quotes_the_check_and_steers_to_conclude() {
        let mut working = json!({
            "messages": [{"role": "user", "content": "What is 250 * 1.2 * 0.9?"}],
            "max_tokens": 4096
        });
        let assistant = json!({"role": "assistant", "content": ""});
        append_starvation_prompt(
            &mut working,
            &assistant,
            "finish=length at 4096 completion tokens (reasoning consumed the budget)",
        )
        .expect("working context should accept a starved repair turn");
        let messages = working["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[1]["role"], "assistant");
        assert_eq!(messages[2]["role"], "user");
        let steer = messages[2]["content"].as_str().unwrap();
        assert!(
            steer.contains("spent its entire completion budget on reasoning"),
            "{steer}"
        );
        assert!(
            steer.contains("finish=length at 4096 completion tokens"),
            "the turn quotes the check's evidence: {steer}"
        );
        assert!(
            steer.contains("verify each computation"),
            "the turn steers toward a verified conclusion: {steer}"
        );
        // An absent check detail leaves the evidence sentence out.
        let mut terse = json!({"messages": [{"role": "user", "content": "hi"}]});
        append_starvation_prompt(&mut terse, &assistant, "")
            .expect("working context should accept a starved repair turn");
        let terse_steer = terse["messages"][2]["content"].as_str().unwrap();
        assert!(!terse_steer.contains("check reported"), "{terse_steer}");
    }

    #[test]
    fn unit__enable_thinking_and_raise__works_on_a_request_the_caller_holds() {
        // The starved repair applies the thinking re-ask's mutations
        // in place: same flip, same raise, so the two paths can never
        // drift apart.
        let mut request = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"enable_thinking": false},
            "max_tokens": 4096
        });
        enable_thinking_and_raise(&mut request, 2689);
        assert_eq!(
            request.pointer("/chat_template_kwargs/enable_thinking"),
            Some(&json!(true))
        );
        assert_eq!(request["max_tokens"], json!(6785));
        // An absent cap now lands on the allowance: a re-ask the caller
        // left uncapped runs to the context ceiling on a rambling model
        // (measured 2026-11-29: 108-second tails, a vote stage that
        // burned 474k completion tokens).
        let mut uncapped = json!({"messages": []});
        enable_thinking_and_raise(&mut uncapped, 2048);
        assert_eq!(uncapped["max_tokens"], json!(2048));
        // A cap in the other spelling is raised by the allowance, as it
        // always was, and no second cap is added beside it.
        let mut completion_capped = json!({"messages": [], "max_completion_tokens": 300});
        enable_thinking_and_raise(&mut completion_capped, 2048);
        assert!(completion_capped.get("max_tokens").is_none());
        assert_eq!(completion_capped["max_completion_tokens"], json!(2348));
    }

    #[test]
    fn unit__cap_reask__bounds_only_a_request_the_caller_left_uncapped() {
        let mut uncapped = json!({"messages": []});
        cap_reask(&mut uncapped, 2048);
        assert_eq!(uncapped["max_tokens"], json!(2048));

        // A null cap reads as absent: the bound replaces it.
        let mut null_capped = json!({"messages": [], "max_tokens": null});
        cap_reask(&mut null_capped, 2048);
        assert_eq!(null_capped["max_tokens"], json!(2048));

        let mut capped = json!({"messages": [], "max_tokens": 100});
        cap_reask(&mut capped, 2048);
        assert_eq!(capped["max_tokens"], json!(100), "a caller's cap is kept");

        // A zero bound is no bound at all: nothing is written.
        let mut unbounded = json!({"messages": []});
        cap_reask(&mut unbounded, 0);
        assert!(unbounded.get("max_tokens").is_none());
    }

    #[test]
    fn unit__receipt__renders_the_v3_field_set_and_no_request_content() {
        let receipt = AdaptiveReceipt {
            mode: "auto",
            route: vec!["direct", "repair", "parallel"],
            route_reason: vec!["trusted_check"],
            budget_source: "header",
            checks: vec!["schema", "contract"],
            calls: 3,
            parallel: 2,
            stage: "parallel",
            selection: "sample_1".into(),
            tool_rounds: Some(2),
            agreement: Some((2, 3)),
            gain: "yes",
            stop: "resampled",
            elapsed_ms: 42,
            stages: Vec::new(),
            open: None,
            engine_ms: None,
            accepted: true,
            admission: Some((Admission::Amber, Some("ttft"))),
        };
        let rendered = receipt.render();
        for expected in [
            "mode=auto",
            "budget_source=header admission=amber:ttft checks=schema,contract",
            "route=direct>repair>parallel",
            "route_reason=trusted_check",
            "budget_source=header",
            "checks=schema,contract",
            "calls=3",
            "parallel=2",
            "stage=parallel",
            "selection=sample_1",
            "tool_rounds=2",
            "agreement=2/3",
            "gain=yes",
            "stop=resampled",
            "elapsed_ms=42",
            "accepted=yes",
        ] {
            assert!(
                rendered.contains(expected),
                "{rendered} must contain {expected}"
            );
        }
        // No prompt content ever rides in the receipt.
        assert!(!rendered.contains("private prompt"));
        // Agreement is omitted when no vote happened.
        let without = AdaptiveReceipt {
            agreement: None,
            ..receipt
        };
        assert!(!without.render().contains("agreement="));
        // Tool rounds are omitted when the run never decomposed.
        let plain = AdaptiveReceipt {
            tool_rounds: None,
            ..without
        };
        assert!(!plain.render().contains("tool_rounds=")); // The ledger and the engine time are omitted when nothing was
        // measured; the acceptance is always stated.
        assert!(!rendered.contains("stages="));
        assert!(!rendered.contains("engine_ms="));
        // A run that took no reading (a tail recovery) says so.
        let un_read = AdaptiveReceipt {
            admission: None,
            ..plain
        };
        assert!(un_read.render().contains("admission=n/a"));
    }

    /// A receipt as `run` holds it after the first attempt passed: no
    /// stage ledger yet, the acceptance already decided.
    fn ledger_receipt(accepted: bool) -> AdaptiveReceipt {
        AdaptiveReceipt {
            mode: "auto",
            route: vec!["direct"],
            route_reason: vec!["trusted_check"],
            budget_source: "header",
            checks: vec!["schema"],
            calls: 1,
            parallel: 0,
            stage: "direct",
            selection: "first_attempt".into(),
            tool_rounds: None,
            agreement: None,
            gain: "n/a",
            stop: "first_pass",
            elapsed_ms: 0,
            stages: Vec::new(),
            open: None,
            engine_ms: None,
            accepted,
            admission: None,
        }
    }

    fn round_body(prompt_tokens: u64, completion_tokens: u64, timings: Option<&str>) -> String {
        let timings = timings.unwrap_or("");
        format!(
            "{{\"usage\":{{\"prompt_tokens\":{prompt_tokens},\"completion_tokens\":{completion_tokens}}}{timings}}}"
        )
    }

    #[test]
    fn unit__receipt__charges_each_stage_its_own_wall_time_and_tokens() {
        let mut receipt = ledger_receipt(true);
        let tally = RoundTally::default();
        receipt.open_stage("first", &tally);
        tally.add(
            round_body(
                5,
                20,
                Some(r#","timings":{"prompt_ms":10.0,"predicted_ms":5.0}"#),
            )
            .as_bytes(),
        );
        // Opening the next stage is what closes the one before it.
        receipt.open_stage("repair", &tally);
        tally.add(round_body(80, 30, None).as_bytes());
        receipt.close_stage(&tally);
        receipt.engine_ms = tally.engine_ms();

        let labels: Vec<String> = receipt
            .stages
            .iter()
            .map(super::super::cost::StageCost::label)
            .collect();
        assert_eq!(labels.len(), 2, "{labels:?}");
        assert!(
            labels[0].starts_with("first:") && labels[0].ends_with("/5/20"),
            "{}",
            labels[0]
        );
        assert!(
            labels[1].starts_with("repair:") && labels[1].ends_with("/80/30"),
            "{}",
            labels[1]
        );
        let rendered = receipt.render();
        assert!(
            rendered.contains("selection=first_attempt stages=first:"),
            "{rendered}"
        );
        assert!(rendered.contains(",repair:"), "{rendered}");
        assert!(rendered.contains(" engine_ms=15 "), "{rendered}");
        assert!(rendered.contains(" accepted=yes"), "{rendered}");
    }

    #[test]
    fn unit__receipt__spend_counts_the_open_stage_at_its_running_total() {
        use super::super::cost::{StageSpend, StageSpendLedger};
        let mut receipt = ledger_receipt(true);
        let tally = RoundTally::default();
        receipt.open_stage("first", &tally);
        tally.add(
            round_body(
                5,
                20,
                Some(r#","timings":{"prompt_ms":10.0,"predicted_ms":5.0}"#),
            )
            .as_bytes(),
        );
        receipt.open_stage("repair", &tally);
        tally.add(
            round_body(
                80,
                30,
                Some(r#","timings":{"prompt_ms":8.0,"predicted_ms":6.0}"#),
            )
            .as_bytes(),
        );

        // The repair is still open when the record is filed: it is read at
        // its running total, and the first attempt is not an optional stage.
        let spend = receipt.spend(&tally);
        assert_eq!(
            spend.repair,
            StageSpend {
                runs: 1,
                prompt_tokens: 80,
                completion_tokens: 30,
                engine_ms: 14,
                wall_ms: spend.repair.wall_ms,
            }
        );
        assert_eq!(spend.think, StageSpend::default());
        assert_eq!(spend.parallel.runs, 0);

        // Closing the stage files the same tokens and engine time; its wall
        // time can only have grown since.
        receipt.close_stage(&tally);
        let closed = StageSpendLedger::from_stages(&receipt.stages).repair;
        assert_eq!(closed.runs, spend.repair.runs);
        assert_eq!(closed.prompt_tokens, spend.repair.prompt_tokens);
        assert_eq!(closed.completion_tokens, spend.repair.completion_tokens);
        assert_eq!(closed.engine_ms, spend.repair.engine_ms);
        assert!(closed.wall_ms >= spend.repair.wall_ms);
    }

    #[test]
    fn unit__receipt__a_stage_that_reported_nothing_is_charged_time_alone() {
        let mut receipt = ledger_receipt(false);
        let tally = RoundTally::default();
        receipt.open_stage("first", &tally);
        assert!(receipt.open.is_some());
        receipt.close_stage(&tally);
        assert!(receipt.open.is_none(), "closing clears the open stage");
        // Closing again charges nothing twice.
        receipt.close_stage(&tally);
        assert_eq!(receipt.stages.len(), 1);

        let first = &receipt.stages[0];
        assert_eq!(first.name, "first");
        assert_eq!(first.tokens, None);
        assert!(first.ms < 1_000, "an instant stage costs no visible time");
        let rendered = receipt.render();
        assert!(rendered.contains(" stages=first:"), "{rendered}");
        assert!(!rendered.contains(" engine_ms="), "{rendered}");
        assert!(rendered.contains(" accepted=no"), "{rendered}");
        // A stage opened before any usage was reported charges the usage
        // that arrives during it in full.
        receipt.open_stage("repair", &tally);
        tally.add(round_body(12, 3, None).as_bytes());
        receipt.close_stage(&tally);
        assert_eq!(
            receipt.stages[1].tokens,
            Some(Tokens {
                prompt: 12,
                completion: 3
            })
        );
    }

    #[test]
    fn unit__rescued_by__counts_repairs_and_replacements_only() {
        // A rescue: the repair was accepted, or the sampling stage
        // replaced the first answer.
        assert!(rescued_by(Stop::Repaired, true, Selection::Repair));
        assert!(rescued_by(Stop::Resampled, false, Selection::Sample(2)));
        assert!(rescued_by(Stop::Consensus, false, Selection::Consensus));
        assert!(
            rescued_by(Stop::Escalated, false, Selection::Escalated),
            "a settled escalation rescued the request"
        );
        // The escalation's win is its own: it never credits the sampling
        // or thinking shares.
        assert!(!parallel_gained_by(Stop::Escalated, Selection::Escalated));
        assert!(!think_gained_by(Selection::Escalated));
        // A first answer that stands, a split vote, a search answer, or
        // an outright failure is never a rescue.
        assert!(!rescued_by(Stop::FirstPass, false, Selection::FirstAttempt));
        assert!(!rescued_by(
            Stop::NoConsensus,
            false,
            Selection::FirstAttempt
        ));
        assert!(!rescued_by(
            Stop::NoCandidate,
            false,
            Selection::FirstAttempt
        ));
        assert!(!rescued_by(Stop::Consensus, false, Selection::FirstAttempt));
        assert!(!rescued_by(
            Stop::Search(crate::reasoning_search::StopReason::VerifiedAnswer),
            false,
            Selection::Search
        ));
        assert!(!rescued_by(Stop::Repaired, false, Selection::Repair));
    }

    #[test]
    fn unit__parallel_gained_by__credits_a_passing_resample_or_a_replacing_plurality_only() {
        // The sampling stage's own payoff: a resample that passed the
        // checks, or a plurality that replaced the first answer.
        assert!(parallel_gained_by(Stop::Resampled, Selection::Sample(2)));
        assert!(parallel_gained_by(Stop::Consensus, Selection::Consensus));
        // A vote that agrees with the first answer, a split vote, or a run
        // the thinking re-ask settled is none of the sampling stage's doing.
        assert!(!parallel_gained_by(
            Stop::Consensus,
            Selection::FirstAttempt
        ));
        assert!(!parallel_gained_by(
            Stop::NoConsensus,
            Selection::FirstAttempt
        ));
        assert!(!parallel_gained_by(Stop::Consensus, Selection::Think));
        assert!(!parallel_gained_by(Stop::Think, Selection::Think));
    }

    #[test]
    fn unit__think_gained_by__credits_only_the_reask_that_settled_the_run() {
        assert!(think_gained_by(Selection::Think));
        for other in [
            Selection::FirstAttempt,
            Selection::Repair,
            Selection::Sample(1),
            Selection::Consensus,
            Selection::Search,
        ] {
            assert!(
                !think_gained_by(other),
                "{other:?} is another stage's answer"
            );
        }
    }

    #[test]
    fn unit__next_move__a_decided_escalation_finishes_the_ladder() {
        let plan = consensus_plan(7, 4);
        let mut spent = turn_resampled(true, true, 6);
        spent.escalated = true;
        // The decision is made - fired or skipped - so the ladder ends
        // where it ended, instead of proposing the escalation again.
        assert!(matches!(
            next_move(&plan, &spent),
            Move::Finish(Stop::NoCandidate)
        ));
        assert!(
            matches!(
                next_move(&plan, &turn_resampled(true, true, 6)),
                Move::Escalate
            ),
            "the undecided spent turn proposes the escalation once"
        );
    }

    #[test]
    fn unit__next_move__a_refused_turn_runs_no_optional_stage_but_still_repairs() {
        let plan = search_plan(7);
        let mut failing = turn(true, true, 1, false);
        failing.refused = true;
        // The repair round only rewrites what was asked: it still runs.
        assert_eq!(next_move(&plan, &failing), Move::Repair);
        // Behind it every optional stage steps aside.
        let mut repaired = turn(true, true, 2, true);
        repaired.refused = true;
        assert_eq!(next_move(&plan, &repaired), Move::Finish(Stop::NoCandidate));
        // The thinking re-ask steps aside like the rest.
        assert_eq!(
            next_move(&think_plan(7), &repaired),
            Move::Finish(Stop::NoCandidate)
        );
        // A passing answer owed the vote; the refusal settles it as it is.
        let mut owed = turn(false, false, 1, false);
        owed.referee = true;
        owed.refused = true;
        assert_eq!(next_move(&plan, &owed), Move::Finish(Stop::FirstPass));
    }

    #[test]
    fn unit__tighten_admission__keeps_the_verdict_that_restrained_the_request_most() {
        let mut verdict = None;
        tighten_admission(&mut verdict, (Admission::Green, None));
        assert_eq!(verdict, Some((Admission::Green, None)));
        tighten_admission(&mut verdict, (Admission::Amber, Some("ttft")));
        assert_eq!(verdict, Some((Admission::Amber, Some("ttft"))));
        // A later, kinder reading loosens nothing.
        tighten_admission(&mut verdict, (Admission::Green, None));
        assert_eq!(verdict, Some((Admission::Amber, Some("ttft"))));
        tighten_admission(&mut verdict, (Admission::Red, Some("queue")));
        assert_eq!(verdict, Some((Admission::Red, Some("queue"))));
        // The first red reading names the refusal.
        tighten_admission(&mut verdict, (Admission::Red, Some("host_pressure")));
        assert_eq!(verdict, Some((Admission::Red, Some("queue"))));
    }

    #[test]
    fn unit__stage_admitted__a_red_lane_refuses_the_stage_and_every_one_behind_it() {
        let mut refused = false;
        let mut receipt = ledger_receipt(true);
        // A lane that reports nothing (a remote) is never refused.
        assert!(stage_admitted(None, &mut refused, &mut receipt));
        assert_eq!(receipt.admission, None);
        // An amber lane is noted and the stage runs, one call at a time.
        let amber = headroom::derive(0, 4, 1, None, "degraded");
        assert!(stage_admitted(Some(amber), &mut refused, &mut receipt));
        assert!(!refused);
        assert_eq!(
            receipt.admission,
            Some((Admission::Amber, Some("host_degraded")))
        );
        // A red lane refuses the stage, and the refusal stays.
        let red = headroom::derive(2, 4, 1, None, "normal");
        assert!(!stage_admitted(Some(red), &mut refused, &mut receipt));
        assert!(refused);
        assert_eq!(receipt.admission, Some((Admission::Red, Some("queue"))));
        assert!(stage_admitted(None, &mut refused, &mut receipt));
        assert!(refused);
        assert_eq!(receipt.admission, Some((Admission::Red, Some("queue"))));
    }

    #[test]
    fn unit__family_of__names_the_statistic_pairs() {
        use super::CheckFamily;
        assert_eq!(
            family_of(Mode::Auto, CheckFamily::Schema, true, true, true),
            "schema"
        );
        assert_eq!(
            family_of(Mode::Deep, CheckFamily::Verifier, false, false, false),
            "verifier"
        );
        assert_eq!(
            family_of(Mode::Auto, CheckFamily::Code, false, false, false),
            "code"
        );
        // A schema check outranks the verifier when both apply.
        assert_eq!(
            family_of(
                Mode::Deep,
                CheckFamily::schema_when(true),
                false,
                false,
                false
            ),
            "schema"
        );
        // A deep vote without a trusted check stays one family: its
        // economics are the vote's, whatever the request shape.
        assert_eq!(
            family_of(Mode::Deep, CheckFamily::None, true, true, true),
            "consensus"
        );
        // The plain split, by the ladder's own boundaries.
        assert_eq!(
            family_of(Mode::Auto, CheckFamily::None, false, false, false),
            "chat"
        );
        assert_eq!(
            family_of(Mode::Auto, CheckFamily::None, true, false, false),
            "reasoning"
        );
        assert_eq!(
            family_of(Mode::Auto, CheckFamily::None, false, true, false),
            "tools"
        );
        // An input that cannot fit outranks the tool and reasoning
        // shapes: decompose is the rescue it runs.
        assert_eq!(
            family_of(Mode::Auto, CheckFamily::None, true, true, true),
            "context"
        );
        assert_eq!(
            family_of(Mode::Auto, CheckFamily::None, true, false, true),
            "context"
        );
    }

    #[test]
    fn unit__stop__labels_are_the_stable_vocabulary() {
        assert_eq!(Stop::FirstPass.as_str(), "first_pass");
        assert_eq!(Stop::Repaired.as_str(), "repaired");
        assert_eq!(Stop::Resampled.as_str(), "resampled");
        assert_eq!(Stop::Consensus.as_str(), "consensus");
        assert_eq!(Stop::NoConsensus.as_str(), "no_consensus");
        assert_eq!(Stop::NoCandidate.as_str(), "no_candidate_passed");
        assert_eq!(Stop::NoTrustedCheck.as_str(), "no_trusted_check");
        assert_eq!(Stop::Deadline.as_str(), "deadline");
        assert_eq!(Stop::Budget.as_str(), "budget");
        assert_eq!(
            Stop::Search(crate::reasoning_search::StopReason::VerifiedAnswer).as_str(),
            "verified_answer"
        );
        assert_eq!(Stop::SearchAborted.as_str(), "search_aborted");
    }

    #[test]
    fn unit__task_context__takes_the_latest_user_turn_capped() {
        let request = json!({
            "messages": [
                {"role": "user", "content": "old turn"},
                {"role": "assistant", "content": "answer"},
                {"role": "user", "content": "What is 2 + 2?"}
            ]
        });
        assert_eq!(task_context(&request), "What is 2 + 2?");
        let long = "x".repeat(9_000);
        let request = json!({"messages": [{"role": "user", "content": long}]});
        assert_eq!(task_context(&request).chars().count(), 8_192);
        assert_eq!(task_context(&json!({})), "");
        // Text parts are read; other parts are skipped.
        let parts = json!({"messages": [{"role": "user", "content": [
            {"type": "text", "text": "hello "},
            {"type": "image_url", "image_url": {"url": "x"}},
            {"type": "text", "text": "world"}
        ]}]});
        // One newline joins every part, the moved helper's old shape.
        assert_eq!(task_context(&parts), "hello \nworld\n");
    }

    #[test]
    fn unit__turn_state__after_first_starts_uncalmed() {
        let state = TurnState::after_first(true, true);
        assert_eq!(state.calls, 1);
        assert!(!state.repaired);
        assert_eq!(state.remaining_ms, u64::MAX);
        assert!(state.failing);
        assert!(state.trusted_check);
    }

    /// The lane the controller accepts: an auto schema request with the
    /// C1 capabilities draws [Direct, Repair, Parallel] and nothing else.
    #[test]
    fn unit__route_context__c1_capabilities_draw_no_think_or_decompose() {
        let features = features::inspect(&json!({
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": "Return an object."}]
        }));
        let ctx = RouteContext {
            mode: AdaptiveMode::Auto,
            server: AdaptiveConfig::default(),
            header: None,
            features: &features,
            capabilities: ModelCapabilities {
                can_think: false,
                can_call_tools: false,
                usable_context_tokens: None,
                thinking_toggles: &[],
            },
            headroom: super::router::headroom::Headroom {
                slot_headroom: 4,
                request_load: 0,
                queue_depth: 0,
                ttft: None,
                host_pressure: "normal",
                admission: Admission::Green,
                parallel: 4,
                reason: None,
                measured: true,
            },
            learned: None,
            first_attempt: FirstAttempt::Pending,
            verifier_configured: false,
            code_checker_armed: false,
            prm_calibrated: false,
        };
        let plan = router::plan(&ctx);
        assert_eq!(
            plan.ladder,
            vec![Stage::Direct, Stage::Repair, Stage::Parallel]
        );
    }
}
