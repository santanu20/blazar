//! Adaptive router: one pure decision, drawn before the first model
//! call, that says which stages a request may run and what it may
//! spend. The controller walks the ladder in order and stops at the
//! first stage that settles the answer. The plan never inspects an
//! answer itself.
//!
//! The plan is drawn again once an answer exists, because two rules key
//! on how the first attempt ended: an engine context overflow puts
//! decomposition first, and a contract failure makes the model think
//! before it samples.
//!
//! ```text
//! header, else config ──► mode ── off ──────────────────────► legacy
//!                                 │ auto / deep
//!   tools, or n > 1 ──────────────┼──────────► legacy   [Direct]      1
//!                                 ▼
//!   one call of budget ────────────────────►         [Direct]        -
//!                                 │
//!   input does not fit ────────────────────► [Decompose, ...]         2
//!                                 │
//!   schema or verifier ──► [Direct, Repair, (Think), Parallel]        3
//!   else, auto ──────────► [Direct]                                   4
//!   else, deep ──────────► [Direct, Parallel, (Think)]                4
//!                                 │
//!   deep + policy ────────────────────────► ... + Search            5
//! ```

pub mod features;
pub mod headroom;
pub mod learned;

use blazar_core::{AdaptiveConfig, AdaptiveMode, DecomposeMode, SearchPolicy};

use super::budget::{self, Budget, BudgetCeilings};
use features::RequestFeatures;
use headroom::Headroom;
use learned::LearnedGate;

/// The route reasons: the fixed vocabulary [`RoutePlan::reasons`] is
/// drawn from, echoed verbatim in the receipt's `route_reason=`.
pub mod reason {
    /// Every reason, for receipts and for tests that check membership.
    pub const ALL: [&str; 29] = [
        MODE_OFF,
        CALLER_TOOLS,
        TOOL_BEARING_LIMITED,
        MULTI_COMPLETION,
        NO_EXTRA_CALLS,
        INPUT_DOES_NOT_FIT,
        CONTEXT_OVERFLOW,
        DECOMPOSE_DISABLED,
        AGENT_NEEDS_TOOL_CALLING,
        MAP_REDUCE_EXCEEDS_BUDGET,
        DECOMPOSE_AUTO,
        TRUSTED_CHECK,
        NO_TRUSTED_CHECK,
        REPAIR_DISABLED,
        PARALLEL_DISABLED,
        CONTRACT_FAILURE_THINK,
        CONTRACT_FAILURE_REPAIR,
        REASONING_LIKE,
        THINK_DISABLED,
        MODEL_CANNOT_THINK,
        DEEP_CONSENSUS,
        SEARCH,
        LEARNED_NO_GAIN,
        LEARNED_THINK_NO_GAIN,
        ESCALATE_TARGET_COLD,
        ESCALATE_TARGET_SATURATED,
        ESCALATE_NO_GAIN,
        REASONING_CUT_ENGINE,
        REASONING_CUT_ABORT,
    ];

    /// The server switch is `off`: the request never enters the router.
    pub const MODE_OFF: &str = "mode_off";
    /// The request carries tools: the tool loop stays on its legacy path.
    pub const CALLER_TOOLS: &str = "caller_tools";
    /// The request carries tools, so the request's own tool schemas are
    /// the trusted check - but a live tool loop cannot be re-run, so
    /// the ladder repairs a malformed call once and stops there.
    pub const TOOL_BEARING_LIMITED: &str = "tool_bearing_limited";
    /// The caller asked for more than one completion.
    pub const MULTI_COMPLETION: &str = "multi_completion";
    /// The budget allows the first call only, so no stage can run.
    pub const NO_EXTRA_CALLS: &str = "no_extra_calls";
    /// The prompt estimate is above 85% of the usable context.
    pub const INPUT_DOES_NOT_FIT: &str = "input_does_not_fit";
    /// The engine refused the prompt as longer than its context.
    pub const CONTEXT_OVERFLOW: &str = "context_overflow";
    /// The input does not fit but the decompose stage is switched off.
    pub const DECOMPOSE_DISABLED: &str = "decompose_disabled";
    /// The agent loop was the decomposition to run, but the model cannot
    /// call tools; map-reduce runs instead.
    pub const AGENT_NEEDS_TOOL_CALLING: &str = "agent_needs_tool_calling";
    /// The call budget cannot extract every chunk, so map-reduce answers
    /// from the first ones; the agent's search tools can still reach the rest.
    pub const MAP_REDUCE_EXCEEDS_BUDGET: &str = "map_reduce_exceeds_budget";
    /// The router chose the decomposition: by fit, by the pair's measured
    /// gain, or to measure the mode it would not have picked.
    pub const DECOMPOSE_AUTO: &str = "decompose_auto";
    /// A requested schema or a configured verifier can judge the answer.
    pub const TRUSTED_CHECK: &str = "trusted_check";
    /// Nothing can judge the answer, so no stage may replace an answer
    /// that passes the contract check.
    pub const NO_TRUSTED_CHECK: &str = "no_trusted_check";
    /// The repair stage is switched off.
    pub const REPAIR_DISABLED: &str = "repair_disabled";
    /// The sampling stage is switched off.
    pub const PARALLEL_DISABLED: &str = "parallel_disabled";
    /// The first attempt failed the contract check, so thinking may answer it.
    pub const CONTRACT_FAILURE_THINK: &str = "think_after_contract_failure";
    /// The first attempt failed the contract check, so one repair round
    /// runs even without a trusted check.
    pub const CONTRACT_FAILURE_REPAIR: &str = "repair_after_contract_failure";
    /// The turn reads as reasoning-like, so `deep` may think about it.
    pub const REASONING_LIKE: &str = "reasoning_like";
    /// The thinking re-ask is switched off.
    pub const THINK_DISABLED: &str = "think_disabled";
    /// The model cannot take a thinking-enabled re-ask.
    pub const MODEL_CANNOT_THINK: &str = "model_cannot_think";
    /// `deep` without a trusted check takes a consensus vote.
    pub const DEEP_CONSENSUS: &str = "deep_consensus";
    /// Search is allowed, scored where a candidate can be scored, and
    /// joins the ladder as its last resort.
    pub const SEARCH: &str = "search";
    /// The pair's sampling runs measured no gain, so the sampling stage
    /// is skipped and the burst collapses to one call.
    pub const LEARNED_NO_GAIN: &str = "learned_no_gain";
    /// The pair's thinking re-asks measured no gain, so the thinking
    /// stage is skipped.
    pub const LEARNED_THINK_NO_GAIN: &str = "learned_think_no_gain";
    /// The escalation target's lane is not warm, so the ask stays on
    /// this model's own ladder.
    pub const ESCALATE_TARGET_COLD: &str = "escalate_target_cold";
    /// The escalation target's lane is busy with its own work.
    pub const ESCALATE_TARGET_SATURATED: &str = "escalate_target_saturated";
    /// The pair's escalation runs measured no gain, so the ask stays on
    /// this model's own ladder.
    pub const ESCALATE_NO_GAIN: &str = "escalate_no_gain";
    /// A streamed first attempt's reasoning outran the pair's learned
    /// budget; the engine ended it and answered in the same stream.
    pub const REASONING_CUT_ENGINE: &str = "reasoning_cut_engine";
    /// A streamed first attempt's reasoning outran the pair's learned
    /// budget; the stream was dropped for a thinking-off re-ask.
    pub const REASONING_CUT_ABORT: &str = "reasoning_cut_abort";
}

/// One step of the ladder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// The request as the caller wrote it: the first attempt.
    Direct,
    /// One re-ask that quotes the failed check's detail and asks for a corrected answer.
    Repair,
    /// Several samples of the same ask in one burst: a resample under a
    /// trusted check, a consensus vote without one.
    Parallel,
    /// One re-ask with thinking enabled.
    Think,
    /// Split an input that does not fit. The variant says how.
    Decompose(Decomposition),
    /// Tree search under the same budget.
    Search,
}

/// The decomposition that runs for an input that does not fit. The
/// config's `decompose_mode` names one of these or `auto`; the router
/// always resolves it before the ladder is drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decomposition {
    /// One sub-call per chunk of the offloaded text, then one reduce call.
    MapReduce,
    /// An orchestrator loop over gateway-built tools.
    Agent,
}

impl Decomposition {
    /// The name the receipt's `selection=` carries.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MapReduce => "map_reduce",
            Self::Agent => "agent",
        }
    }

    /// The other decomposition.
    #[must_use]
    pub const fn other(self) -> Self {
        match self {
            Self::MapReduce => Self::Agent,
            Self::Agent => Self::MapReduce,
        }
    }
}

/// The router's decision for one request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoutePlan {
    /// Stages in execution order; the controller stops at the first one
    /// that settles the answer.
    pub ladder: Vec<Stage>,
    /// What the request may spend.
    pub budget: Budget,
    /// Which limit bound the budget last (see [`budget::source`]).
    pub budget_source: &'static str,
    /// Why the ladder has this shape, in rule order. Always drawn from [`reason`].
    pub reasons: Vec<&'static str>,
}

impl RoutePlan {
    /// True when the request never leaves its first attempt, so a
    /// streaming request keeps the legacy streaming path untouched.
    #[must_use]
    pub fn is_direct_only(&self) -> bool {
        matches!(self.ladder.as_slice(), [Stage::Direct])
    }
}

/// What the request has already produced when the plan is drawn.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum FirstAttempt {
    /// No model call has answered yet.
    #[default]
    Pending,
    /// The engine refused the prompt as longer than its context.
    ContextOverflow,
    /// The answer failed the contract check: empty, cut off by the
    /// token limit, or reasoning with no answer.
    ContractFailed,
}

/// What the serving model can do, as the caller resolved it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ModelCapabilities {
    /// The lane takes a thinking-enabled re-ask.
    pub can_think: bool,
    /// The model's chat template can call tools.
    pub can_call_tools: bool,
    /// Tokens one prompt may occupy, when known.
    pub usable_context_tokens: Option<u64>,
    /// The toggle variables the model's own chat template reads to turn
    /// thinking off, in the vocabulary the template defines.
    pub thinking_toggles: &'static [&'static str],
}

/// Everything the router needs for one request.
#[derive(Debug, Clone)]
pub struct RouteContext<'a> {
    /// The request's mode: its header's, else the server switch.
    pub mode: AdaptiveMode,
    /// The server's `[adaptive]` section.
    pub server: AdaptiveConfig,
    /// Ceilings the request's budget header states; `None` when it sent none.
    pub header: Option<BudgetCeilings>,
    /// What the request asks for.
    pub features: &'a RequestFeatures,
    /// What the serving model can do.
    pub capabilities: ModelCapabilities,
    /// Live headroom.
    pub headroom: Headroom,
    /// What the statistics of this (model, task family) pair measured;
    /// `None` on a cold start.
    pub learned: Option<LearnedGate>,
    /// How the first attempt ended, once it has.
    pub first_attempt: FirstAttempt,
    /// A verifier endpoint is configured, so its verdict is a trusted check.
    pub verifier_configured: bool,
    /// The code-execution checker is armed, so a fenced-block failure
    /// is a trusted check.
    pub code_checker_armed: bool,
    /// A process-reward model with a calibration pin is configured, so
    /// search has a value signal.
    pub prm_calibrated: bool,
}

/// The mode one request runs under: its `X-Blazar-Adaptive` header when
/// present, else the server switch.
#[must_use]
pub fn effective_mode(header: Option<AdaptiveMode>, configured: AdaptiveMode) -> AdaptiveMode {
    header.unwrap_or(configured)
}

/// An input above this share of the usable context does not fit.
pub(crate) const FIT_PERCENT: u128 = 85;

/// Draw the plan for one request from what is known right now.
#[must_use]
pub fn plan(ctx: &RouteContext) -> RoutePlan {
    let (budget, budget_source) = budget::resolve(
        BudgetCeilings::from_config(&ctx.server),
        ctx.header,
        ctx.headroom.parallel,
        learned::parallel_scale(ctx.learned),
    );
    let mut reasons = Vec::new();
    let legacy = legacy_reasons(ctx);
    let ladder = if !legacy.is_empty() {
        reasons.extend(legacy);
        vec![Stage::Direct]
    } else if budget.max_calls > 1 {
        draw_ladder(ctx, &mut reasons, budget.max_calls)
    } else {
        reasons.push(reason::NO_EXTRA_CALLS);
        vec![Stage::Direct]
    };
    learned::adjust(
        RoutePlan {
            ladder,
            budget,
            budget_source,
            reasons,
        },
        ctx.learned,
    )
}

/// Rule 1. Empty when the request belongs to the router.
fn legacy_reasons(ctx: &RouteContext) -> Vec<&'static str> {
    let mut legacy = Vec::new();
    if ctx.mode == AdaptiveMode::Off {
        legacy.push(reason::MODE_OFF);
    }
    if ctx.features.n != 1 {
        legacy.push(reason::MULTI_COMPLETION);
    }
    legacy
}

fn draw_ladder(ctx: &RouteContext, reasons: &mut Vec<&'static str>, max_calls: u32) -> Vec<Stage> {
    let mut ladder = Vec::with_capacity(5);
    if let Some(decompose) = decompose_lead(ctx, reasons, max_calls) {
        ladder.push(decompose);
    }
    ladder.extend(escalation(ctx, reasons));
    ladder
}

/// Rule 2. An input the estimate puts above [`FIT_PERCENT`] of the
/// usable context, or one the engine already refused, is decomposed
/// before anything else.
fn decompose_lead(
    ctx: &RouteContext,
    reasons: &mut Vec<&'static str>,
    max_calls: u32,
) -> Option<Stage> {
    let overflows_estimate = ctx
        .capabilities
        .usable_context_tokens
        .is_some_and(|usable| {
            u128::from(ctx.features.prompt_tokens) * 100 > u128::from(usable) * FIT_PERCENT
        });
    let trigger = match ctx.first_attempt {
        FirstAttempt::ContextOverflow => reason::CONTEXT_OVERFLOW,
        _ if overflows_estimate => reason::INPUT_DOES_NOT_FIT,
        _ => return None,
    };
    if !ctx.server.decompose {
        reasons.push(reason::DECOMPOSE_DISABLED);
        return None;
    }
    reasons.push(trigger);
    Some(Stage::Decompose(decomposition(ctx, reasons, max_calls)))
}

/// The decomposition rule 2 runs. A pinned mode keeps its word, with the
/// one exception it cannot keep; `auto` fits the input to the call budget
/// and lets the pair's record speak.
fn decomposition(
    ctx: &RouteContext,
    reasons: &mut Vec<&'static str>,
    max_calls: u32,
) -> Decomposition {
    let can_call_tools = ctx.capabilities.can_call_tools;
    match ctx.server.decompose_mode {
        // The agent loop drives tools; a model without them gets map-reduce.
        DecomposeMode::Agent if can_call_tools => Decomposition::Agent,
        pinned @ (DecomposeMode::MapReduce | DecomposeMode::Agent) => {
            if pinned == DecomposeMode::Agent {
                reasons.push(reason::AGENT_NEEDS_TOOL_CALLING);
            }
            Decomposition::MapReduce
        }
        DecomposeMode::Auto => {
            reasons.push(reason::DECOMPOSE_AUTO);
            // One call per chunk and the reduce: map-reduce covers the
            // input when both fit into the budget.
            let covers = super::decompose::estimated_chunks(
                ctx.features.prompt_tokens,
                ctx.capabilities.usable_context_tokens,
            ) < u64::from(max_calls);
            if !covers {
                reasons.push(reason::MAP_REDUCE_EXCEEDS_BUDGET);
                if !can_call_tools {
                    reasons.push(reason::AGENT_NEEDS_TOOL_CALLING);
                }
            }
            learned::decompose(ctx.learned, can_call_tools, covers)
        }
    }
}

/// Rules 3 to 5, after the optional decomposition.
fn escalation(ctx: &RouteContext, reasons: &mut Vec<&'static str>) -> Vec<Stage> {
    let mut ladder = vec![Stage::Direct];
    if ctx.features.schema_requested()
        || ctx.features.computable_answer
        || ctx.verifier_configured
        || ctx.code_checker_armed
        || ctx.features.caller_tools
    {
        reasons.push(reason::TRUSTED_CHECK);
        if ctx.features.caller_tools {
            // The request's own tool schemas are the trusted check:
            // validate every emitted call's arguments against them.
            // A tool loop cannot be safely re-run - the client may act
            // on a call the moment it lands - so the ladder stops at
            // one bounded repair. Sampling, consensus, and search all
            // reshape or multiply calls and stay off.
            reasons.push(reason::TOOL_BEARING_LIMITED);
            if ctx.server.repair {
                ladder.push(Stage::Repair);
            } else {
                reasons.push(reason::REPAIR_DISABLED);
            }
            return ladder;
        }
        if ctx.server.repair {
            ladder.push(Stage::Repair);
        } else {
            reasons.push(reason::REPAIR_DISABLED);
        }
        if ctx.first_attempt == FirstAttempt::ContractFailed {
            reasons.push(reason::CONTRACT_FAILURE_THINK);
            if thinks(ctx, reasons) {
                ladder.push(Stage::Think);
            }
        }
        if ctx.server.parallel {
            ladder.push(Stage::Parallel);
        } else {
            reasons.push(reason::PARALLEL_DISABLED);
        }
        append_search(ctx, reasons, &mut ladder);
        return ladder;
    }
    reasons.push(reason::NO_TRUSTED_CHECK);
    // An objective non-answer is not the same as an answer nothing can
    // verify: the contract check failed, so the first attempt delivered
    // nothing at all (empty, cut off by the token limit, or reasoning
    // that never reached an answer). One bounded repair round can only
    // help: the worst case is another empty answer - equal to what this
    // branch delivers today - and the best case is the request getting
    // its answer back.
    if ctx.first_attempt == FirstAttempt::ContractFailed {
        reasons.push(reason::CONTRACT_FAILURE_REPAIR);
        if ctx.server.repair {
            ladder.push(Stage::Repair);
        } else {
            reasons.push(reason::REPAIR_DISABLED);
        }
    }
    if ctx.mode != AdaptiveMode::Deep {
        return ladder;
    }
    reasons.push(reason::DEEP_CONSENSUS);
    if ctx.server.parallel {
        ladder.push(Stage::Parallel);
    } else {
        reasons.push(reason::PARALLEL_DISABLED);
    }
    // Reached only when the vote cannot run or did not settle it.
    if ctx.features.reasoning_like {
        reasons.push(reason::REASONING_LIKE);
        if thinks(ctx, reasons) {
            ladder.push(Stage::Think);
        }
    }
    // A calibrated process reward model can rank candidates where no
    // check can settle one: the search is then the ladder's tie-breaker.
    append_search(ctx, reasons, &mut ladder);
    ladder
}

/// Whether a thinking re-ask can run, and why not when it cannot.
fn thinks(ctx: &RouteContext, reasons: &mut Vec<&'static str>) -> bool {
    if !ctx.server.think {
        reasons.push(reason::THINK_DISABLED);
        return false;
    }
    if !ctx.capabilities.can_think {
        reasons.push(reason::MODEL_CANNOT_THINK);
        return false;
    }
    true
}

/// Rule 5. The tree search is the ladder's last resort under `deep`,
/// and only runs while the ladder keeps failing (`next_move`). Whether
/// it joins the ladder at all is the `reasoning_search` policy: `off`
/// never; `on` always; `auto` only while something can score a
/// candidate - a verifier, a calibrated process reward model or a
/// requested schema - and the pair's own record shows the search pays
/// off. The schema counts because every proposed final answer is
/// checked against it before the tree trusts it.
fn append_search(ctx: &RouteContext, reasons: &mut Vec<&'static str>, ladder: &mut Vec<Stage>) {
    if ctx.mode != AdaptiveMode::Deep {
        return;
    }
    let joins = match ctx.server.reasoning_search {
        SearchPolicy::Off => false,
        SearchPolicy::On => true,
        SearchPolicy::Auto => {
            // Something external can score a candidate (verifier,
            // calibrated PRM, requested schema): the usual record rule
            // applies. Without one, the tree's own agreement values only
            // steer a search once this pair measured it paying off.
            let external =
                ctx.verifier_configured || ctx.prm_calibrated || ctx.features.schema_requested();
            (external && learned::search_pays_off(ctx.learned))
                || learned::search_measured_gain(ctx.learned)
        }
    };
    if joins {
        reasons.push(reason::SEARCH);
        ladder.push(Stage::Search);
    }
}

#[cfg(test)]
mod tests {
    #![allow(non_snake_case)] // suite convention: unit__scenario__expected

    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn paid_of(runs: u64, gain: f64) -> u64 {
        (f64::from(u32::try_from(runs).unwrap_or(u32::MAX)) * gain).round() as u64
    }

    use super::*;
    use features::inspect;
    use serde_json::json;

    fn read(body: &serde_json::Value) -> RequestFeatures {
        inspect(body)
    }

    /// A turn that reads as reasoning-like.
    fn ask(content: &str) -> RequestFeatures {
        read(&json!({"messages": [{"role": "user", "content": content}]}))
    }

    /// The same turn with a requested schema: a trusted check exists.
    fn schema_ask(content: &str) -> RequestFeatures {
        read(&json!({
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": content}]
        }))
    }

    fn idle_headroom() -> Headroom {
        Headroom {
            slot_headroom: 4,
            request_load: 0,
            queue_depth: 0,
            ttft: None,
            host_pressure: "normal",
            admission: super::headroom::Admission::Green,
            parallel: 4,
            reason: None,
            measured: true,
        }
    }

    fn context(features: &RequestFeatures) -> RouteContext<'_> {
        RouteContext {
            mode: AdaptiveMode::Auto,
            server: AdaptiveConfig::default(),
            header: None,
            features,
            capabilities: ModelCapabilities {
                can_think: true,
                can_call_tools: true,
                usable_context_tokens: Some(1_000),
                thinking_toggles: &[],
            },
            headroom: idle_headroom(),
            learned: None,
            first_attempt: FirstAttempt::Pending,
            verifier_configured: false,
            code_checker_armed: false,
            prm_calibrated: false,
        }
    }

    fn reasons_of(ctx: &RouteContext) -> Vec<&'static str> {
        plan(ctx).reasons
    }

    #[test]
    fn unit__plan__rule1_keeps_mode_off_on_the_legacy_path() {
        let f = ask("Write a haiku.");
        let ctx = RouteContext {
            mode: AdaptiveMode::Off,
            ..context(&f)
        };
        assert_eq!(
            plan(&ctx),
            RoutePlan {
                ladder: vec![Stage::Direct],
                budget: Budget {
                    max_calls: 7,
                    max_parallel: 4,
                    deadline_ms: 120_000
                },
                budget_source: budget::source::STATIC,
                reasons: vec![reason::MODE_OFF]
            }
        );
    }

    #[test]
    fn unit__plan__tool_requests_arm_the_validation_only_ladder() {
        let f = read(&json!({
            "tools": [json!({"type": "function", "function": {"name": "f"}})],
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": "What is the capital of France?"}]
        }));
        let drawn = plan(&context(&f));
        assert_eq!(drawn.ladder, [Stage::Direct, Stage::Repair]);
        assert_eq!(
            drawn.reasons,
            [reason::TRUSTED_CHECK, reason::TOOL_BEARING_LIMITED]
        );
        // Neither deep mode nor a verifier widens a tool request's
        // ladder: a live tool loop cannot be re-run, so sampling,
        // consensus, and search stay off.
        let ctx = RouteContext {
            mode: AdaptiveMode::Deep,
            verifier_configured: true,
            code_checker_armed: false,
            ..context(&f)
        };
        assert_eq!(
            plan(&ctx).ladder,
            [Stage::Direct, Stage::Repair],
            "deep with a verifier stays validation-only"
        );
        // The server's repair switch off means validation still runs
        // but nothing repairs a malformed call.
        let no_repair = RouteContext {
            server: AdaptiveConfig {
                repair: false,
                ..AdaptiveConfig::default()
            },
            ..context(&f)
        };
        assert_eq!(
            plan(&no_repair).ladder,
            [Stage::Direct],
            "repair disabled leaves the check observing only"
        );
        assert!(plan(&no_repair).reasons.contains(&reason::REPAIR_DISABLED));
    }

    #[test]
    fn unit__plan__rule1_keeps_multi_completion_requests_on_the_legacy_path() {
        for n in [json!(2), json!("2")] {
            let f = read(
                &json!({"n": n, "messages": [{"role": "user", "content": "What is the capital of France?"}]}),
            );
            let ctx = RouteContext {
                mode: AdaptiveMode::Deep,
                ..context(&f)
            };
            assert_eq!(plan(&ctx).ladder, [Stage::Direct], "n {n}");
            assert_eq!(plan(&ctx).reasons, [reason::MULTI_COMPLETION], "n {n}");
        }
        // `n = 1` is the default shape and stays routable.
        let f = read(
            &json!({"n": 1, "messages": [{"role": "user", "content": "What is the capital of France?"}]}),
        );
        let ctx = RouteContext {
            mode: AdaptiveMode::Deep,
            ..context(&f)
        };
        assert_eq!(
            plan(&ctx).ladder,
            [Stage::Direct, Stage::Parallel, Stage::Think]
        );
    }

    #[test]
    fn unit__plan__rule1_lists_every_legacy_reason_in_rule_order() {
        let f = read(
            &json!({"n": 3, "tools": [json!({"type": "function", "function": {"name": "f"}})]}),
        );
        let ctx = RouteContext {
            mode: AdaptiveMode::Off,
            ..context(&f)
        };
        assert_eq!(
            reasons_of(&ctx),
            [reason::MODE_OFF, reason::MULTI_COMPLETION]
        );
    }

    #[test]
    fn unit__plan__a_single_call_budget_leaves_only_the_direct_stage() {
        let f = schema_ask("Return an object.");
        let from_server = RouteContext {
            server: AdaptiveConfig {
                max_extra_calls: 0,
                ..AdaptiveConfig::default()
            },
            ..context(&f)
        };
        assert_eq!(plan(&from_server).ladder, [Stage::Direct]);
        assert_eq!(reasons_of(&from_server), [reason::NO_EXTRA_CALLS]);
        assert_eq!(plan(&from_server).budget.max_parallel, 1);

        let one_call = BudgetCeilings {
            max_calls: 1,
            max_parallel: 4,
            deadline_ms: 60_000,
        };
        let from_header = RouteContext {
            header: Some(one_call),
            ..context(&f)
        };
        assert_eq!(reasons_of(&from_header), [reason::NO_EXTRA_CALLS]);
        assert_eq!(plan(&from_header).budget_source, budget::source::HEADER);

        // Two calls are enough to route again.
        let two_calls = RouteContext {
            header: Some(BudgetCeilings {
                max_calls: 2,
                ..one_call
            }),
            ..context(&f)
        };
        assert_eq!(
            plan(&two_calls).ladder,
            [Stage::Direct, Stage::Repair, Stage::Parallel]
        );
    }

    #[test]
    fn unit__plan__rule2_decomposes_first_strictly_above_the_fit_ratio() {
        let mut f = ask("What is the capital of France?");
        let pinned = AdaptiveConfig {
            decompose_mode: DecomposeMode::MapReduce,
            ..AdaptiveConfig::default()
        };
        // 850 of 1000 is exactly 85%: it fits.
        f.prompt_tokens = 850;
        assert_eq!(
            plan(&context(&f)).ladder,
            [Stage::Direct],
            "exactly at the ratio is not above it"
        );
        // One token more does not fit.
        f.prompt_tokens = 851;
        let ctx = RouteContext {
            server: pinned,
            ..context(&f)
        };
        assert_eq!(
            plan(&ctx).ladder,
            [Stage::Decompose(Decomposition::MapReduce), Stage::Direct]
        );
        assert_eq!(
            reasons_of(&ctx),
            [reason::INPUT_DOES_NOT_FIT, reason::NO_TRUSTED_CHECK]
        );
        // Without a known context the estimate alone decides nothing.
        let unknown = RouteContext {
            capabilities: ModelCapabilities {
                usable_context_tokens: None,
                ..ctx.capabilities
            },
            ..ctx.clone()
        };
        assert_eq!(plan(&unknown).ladder, [Stage::Direct]);
    }

    #[test]
    fn unit__plan__rule2_decomposes_first_after_an_engine_context_overflow() {
        let f = ask("Write a haiku.");
        let ctx = RouteContext {
            capabilities: ModelCapabilities {
                usable_context_tokens: None,
                ..context(&f).capabilities
            },
            first_attempt: FirstAttempt::ContextOverflow,
            mode: AdaptiveMode::Deep,
            server: AdaptiveConfig {
                decompose_mode: DecomposeMode::MapReduce,
                ..AdaptiveConfig::default()
            },
            ..context(&f)
        };
        assert_eq!(
            plan(&ctx).ladder,
            [
                Stage::Decompose(Decomposition::MapReduce),
                Stage::Direct,
                Stage::Parallel
            ]
        );
        assert_eq!(
            reasons_of(&ctx),
            [
                reason::CONTEXT_OVERFLOW,
                reason::NO_TRUSTED_CHECK,
                reason::DEEP_CONSENSUS
            ]
        );
    }

    #[test]
    fn unit__plan__rule2_needs_the_decompose_switch() {
        let mut f = schema_ask("Return an object.");
        f.prompt_tokens = 9_900;
        let ctx = RouteContext {
            server: AdaptiveConfig {
                decompose: false,
                ..AdaptiveConfig::default()
            },
            ..context(&f)
        };
        assert_eq!(
            plan(&ctx).ladder,
            [Stage::Direct, Stage::Repair, Stage::Parallel]
        );
        assert_eq!(
            reasons_of(&ctx),
            [reason::DECOMPOSE_DISABLED, reason::TRUSTED_CHECK]
        );
    }

    #[test]
    fn unit__plan__rule2_agent_decomposition_needs_a_tool_calling_model() {
        let mut f = ask("Write a haiku.");
        f.prompt_tokens = 9_900;
        let agent_model = RouteContext {
            server: AdaptiveConfig {
                decompose_mode: DecomposeMode::Agent,
                ..AdaptiveConfig::default()
            },
            ..context(&f)
        };
        assert_eq!(
            plan(&agent_model).ladder,
            [Stage::Decompose(Decomposition::Agent), Stage::Direct]
        );
        assert_eq!(
            reasons_of(&agent_model),
            [reason::INPUT_DOES_NOT_FIT, reason::NO_TRUSTED_CHECK]
        );

        let plain_model = RouteContext {
            capabilities: ModelCapabilities {
                can_call_tools: false,
                ..agent_model.capabilities
            },
            ..agent_model
        };
        assert_eq!(
            plan(&plain_model).ladder,
            [Stage::Decompose(Decomposition::MapReduce), Stage::Direct]
        );
        assert_eq!(
            reasons_of(&plain_model),
            [
                reason::INPUT_DOES_NOT_FIT,
                reason::AGENT_NEEDS_TOOL_CALLING,
                reason::NO_TRUSTED_CHECK
            ]
        );
    }

    #[test]
    fn unit__plan__rule2_auto_fits_the_input_to_the_call_budget() {
        // A 1000-token context cuts 256-token chunks: the 851-token ask
        // is four chunks, which the seven-call budget extracts whole.
        let mut covered = ask("What is the capital of France?");
        covered.prompt_tokens = 851;
        let ctx = context(&covered);
        assert_eq!(
            plan(&ctx).ladder,
            [Stage::Decompose(Decomposition::MapReduce), Stage::Direct]
        );
        assert_eq!(
            reasons_of(&ctx),
            [
                reason::INPUT_DOES_NOT_FIT,
                reason::DECOMPOSE_AUTO,
                reason::NO_TRUSTED_CHECK
            ]
        );
        // A budget header that cannot extract every chunk hands the input
        // to the agent loop, whose search tools reach the rest.
        let tight = RouteContext {
            header: Some(BudgetCeilings {
                max_calls: 4,
                max_parallel: 2,
                deadline_ms: 60_000,
            }),
            ..ctx.clone()
        };
        assert_eq!(
            plan(&tight).ladder,
            [Stage::Decompose(Decomposition::Agent), Stage::Direct]
        );
        assert_eq!(
            reasons_of(&tight),
            [
                reason::INPUT_DOES_NOT_FIT,
                reason::DECOMPOSE_AUTO,
                reason::MAP_REDUCE_EXCEEDS_BUDGET,
                reason::NO_TRUSTED_CHECK
            ]
        );
        // Thirty-nine chunks never fit; a model without tools still gets
        // map-reduce over what the budget covers.
        let mut huge = ask("What is the capital of France?");
        huge.prompt_tokens = 9_900;
        let with_tools = context(&huge);
        assert_eq!(
            plan(&with_tools).ladder,
            [Stage::Decompose(Decomposition::Agent), Stage::Direct]
        );
        assert_eq!(
            reasons_of(&with_tools),
            [
                reason::INPUT_DOES_NOT_FIT,
                reason::DECOMPOSE_AUTO,
                reason::MAP_REDUCE_EXCEEDS_BUDGET,
                reason::NO_TRUSTED_CHECK
            ]
        );
        let without_tools = RouteContext {
            capabilities: ModelCapabilities {
                can_call_tools: false,
                ..with_tools.capabilities
            },
            ..with_tools
        };
        assert_eq!(
            plan(&without_tools).ladder,
            [Stage::Decompose(Decomposition::MapReduce), Stage::Direct]
        );
        assert_eq!(
            reasons_of(&without_tools),
            [
                reason::INPUT_DOES_NOT_FIT,
                reason::DECOMPOSE_AUTO,
                reason::MAP_REDUCE_EXCEEDS_BUDGET,
                reason::AGENT_NEEDS_TOOL_CALLING,
                reason::NO_TRUSTED_CHECK
            ]
        );
        // A model without tools loses nothing when the budget covers.
        let covered_plain = RouteContext {
            capabilities: without_tools.capabilities,
            ..ctx.clone()
        };
        assert_eq!(
            reasons_of(&covered_plain),
            [
                reason::INPUT_DOES_NOT_FIT,
                reason::DECOMPOSE_AUTO,
                reason::NO_TRUSTED_CHECK
            ]
        );
    }

    #[test]
    fn unit__plan__rule2_auto_lets_the_pair_s_record_speak() {
        // A 1000-token context cuts 256-token chunks: the 851-token ask
        // is four chunks, which the seven-call budget extracts whole.
        let mut covered = ask("What is the capital of France?");
        covered.prompt_tokens = 851;
        let read = |agent: (u64, f64), map: (u64, f64)| LearnedGate {
            decompose: learned::DecomposeRead {
                agent: learned::Share {
                    samples: agent.0,
                    gain: agent.1,
                    paid: paid_of(agent.0, agent.1),
                },
                map: learned::Share {
                    samples: map.0,
                    gain: map.1,
                    paid: paid_of(map.0, map.1),
                },
            },
            ..LearnedGate::default()
        };
        let runs = learned::DECOMPOSE_MIN_SAMPLES;
        // Both modes measured: the one whose answers stood more often wins,
        // fit or no fit.
        let agent_wins = RouteContext {
            learned: Some(read((runs, 0.9), (runs, 0.2))),
            ..context(&covered)
        };
        assert_eq!(
            plan(&agent_wins).ladder,
            [Stage::Decompose(Decomposition::Agent), Stage::Direct]
        );
        let mut huge = covered;
        huge.prompt_tokens = 9_900;
        let map_wins = RouteContext {
            learned: Some(read((runs, 0.2), (runs, 0.9))),
            ..context(&huge)
        };
        assert_eq!(
            plan(&map_wins).ladder,
            [Stage::Decompose(Decomposition::MapReduce), Stage::Direct]
        );
        assert_eq!(
            reasons_of(&map_wins),
            [
                reason::INPUT_DOES_NOT_FIT,
                reason::DECOMPOSE_AUTO,
                reason::MAP_REDUCE_EXCEEDS_BUDGET,
                reason::NO_TRUSTED_CHECK
            ]
        );
        // Nothing measured yet: every fourth request of the pair runs the
        // mode the fit would not have picked, so it gets measured.
        let cold = LearnedGate::default();
        let fitted = RouteContext {
            learned: Some(cold),
            ..context(&covered)
        };
        assert_eq!(
            plan(&fitted).ladder,
            [Stage::Decompose(Decomposition::MapReduce), Stage::Direct]
        );
        let exploring = RouteContext {
            learned: Some(LearnedGate {
                samples: learned::EXPLORE_EVERY - 1,
                ..cold
            }),
            ..fitted
        };
        assert_eq!(
            plan(&exploring).ladder,
            [Stage::Decompose(Decomposition::Agent), Stage::Direct]
        );
    }

    #[test]
    fn unit__plan__rule3_runs_direct_repair_parallel_under_a_trusted_check() {
        let schema = schema_ask("Return an object.");
        for features in [&schema, &ask("What is the capital of France?")] {
            let ctx = RouteContext {
                mode: AdaptiveMode::Auto,
                verifier_configured: true,
                code_checker_armed: false,
                ..context(features)
            };
            assert_eq!(
                plan(&ctx).ladder,
                [Stage::Direct, Stage::Repair, Stage::Parallel],
                "verifier with schema {}",
                features.schema_requested()
            );
            assert_eq!(reasons_of(&ctx), [reason::TRUSTED_CHECK]);
        }
        // The armed code checker is a trusted check too: an answer
        // whose fenced code crashes owes a repair round like a schema
        // violation does.
        let plain = ask("What is 2 + 2?");
        let code_checker_only = RouteContext {
            mode: AdaptiveMode::Auto,
            verifier_configured: false,
            code_checker_armed: true,
            ..context(&plain)
        };
        assert_eq!(
            plan(&code_checker_only).ladder,
            [Stage::Direct, Stage::Repair, Stage::Parallel]
        );
        assert_eq!(reasons_of(&code_checker_only), [reason::TRUSTED_CHECK]);
        // The schema alone is a trusted check too.
        let schema_only = RouteContext {
            mode: AdaptiveMode::Auto,
            verifier_configured: false,
            code_checker_armed: false,
            ..context(&schema)
        };
        assert_eq!(
            plan(&schema_only).ladder,
            [Stage::Direct, Stage::Repair, Stage::Parallel]
        );
        assert_eq!(reasons_of(&schema_only), [reason::TRUSTED_CHECK]);
        // In `deep` that same trusted check is the value signal that
        // lets the search join behind the resample.
        let deep = RouteContext {
            mode: AdaptiveMode::Deep,
            verifier_configured: false,
            code_checker_armed: false,
            ..context(&schema)
        };
        assert_eq!(
            plan(&deep).ladder,
            [Stage::Direct, Stage::Repair, Stage::Parallel, Stage::Search]
        );
        assert_eq!(reasons_of(&deep), [reason::TRUSTED_CHECK, reason::SEARCH]);
    }

    #[test]
    fn unit__plan__rule3_thinks_before_parallel_after_a_contract_failure() {
        let f = schema_ask("Return an object.");
        let failed = RouteContext {
            first_attempt: FirstAttempt::ContractFailed,
            ..context(&f)
        };
        assert_eq!(
            plan(&failed).ladder,
            [Stage::Direct, Stage::Repair, Stage::Think, Stage::Parallel]
        );
        assert_eq!(
            reasons_of(&failed),
            [reason::TRUSTED_CHECK, reason::CONTRACT_FAILURE_THINK]
        );
        // The same failure with no thinking available keeps the ladder without it.
        let cannot_think = RouteContext {
            capabilities: ModelCapabilities {
                can_think: false,
                ..failed.capabilities
            },
            ..failed.clone()
        };
        assert_eq!(
            plan(&cannot_think).ladder,
            [Stage::Direct, Stage::Repair, Stage::Parallel]
        );
        assert_eq!(
            reasons_of(&cannot_think),
            [
                reason::TRUSTED_CHECK,
                reason::CONTRACT_FAILURE_THINK,
                reason::MODEL_CANNOT_THINK
            ]
        );
        let think_off = RouteContext {
            server: AdaptiveConfig {
                think: false,
                ..AdaptiveConfig::default()
            },
            ..failed.clone()
        };
        assert_eq!(
            reasons_of(&think_off),
            [
                reason::TRUSTED_CHECK,
                reason::CONTRACT_FAILURE_THINK,
                reason::THINK_DISABLED
            ]
        );
    }

    #[test]
    fn unit__plan__rule3_honours_the_repair_and_parallel_switches() {
        let f = schema_ask("Return an object.");
        let no_repair = RouteContext {
            server: AdaptiveConfig {
                repair: false,
                ..AdaptiveConfig::default()
            },
            ..context(&f)
        };
        assert_eq!(plan(&no_repair).ladder, [Stage::Direct, Stage::Parallel]);
        assert_eq!(
            reasons_of(&no_repair),
            [reason::TRUSTED_CHECK, reason::REPAIR_DISABLED]
        );
        let no_parallel = RouteContext {
            server: AdaptiveConfig {
                parallel: false,
                ..AdaptiveConfig::default()
            },
            ..context(&f)
        };
        assert_eq!(plan(&no_parallel).ladder, [Stage::Direct, Stage::Repair]);
        assert_eq!(
            reasons_of(&no_parallel),
            [reason::TRUSTED_CHECK, reason::PARALLEL_DISABLED]
        );
    }

    #[test]
    fn unit__plan__rule4_auto_without_a_trusted_check_only_runs_direct() {
        let f = ask("What is the capital of France?");
        let ctx = context(&f);
        let plan = plan(&ctx);
        assert!(plan.is_direct_only());
        assert_eq!(plan.ladder, [Stage::Direct]);
        assert_eq!(plan.reasons, [reason::NO_TRUSTED_CHECK]);
    }

    #[test]
    fn unit__plan__rule4_repairs_an_objective_non_answer_without_a_trusted_check() {
        // The contract check failed: the first attempt produced no answer
        // at all, so one bounded repair round runs even though nothing
        // can judge a *replacement* answer. A clean first attempt keeps
        // the direct-only ladder above.
        let f = ask("What is the capital of France?");
        let failed = RouteContext {
            first_attempt: FirstAttempt::ContractFailed,
            ..context(&f)
        };
        assert_eq!(plan(&failed).ladder, [Stage::Direct, Stage::Repair]);
        assert_eq!(
            reasons_of(&failed),
            [reason::NO_TRUSTED_CHECK, reason::CONTRACT_FAILURE_REPAIR]
        );
        // The repair switch off is said, and the answer is delivered as
        // it came.
        let repair_off = RouteContext {
            server: AdaptiveConfig {
                repair: false,
                ..AdaptiveConfig::default()
            },
            ..failed.clone()
        };
        assert_eq!(plan(&repair_off).ladder, [Stage::Direct]);
        assert_eq!(
            reasons_of(&repair_off),
            [
                reason::NO_TRUSTED_CHECK,
                reason::CONTRACT_FAILURE_REPAIR,
                reason::REPAIR_DISABLED
            ]
        );
        // `deep` gets the repair round ahead of its consensus vote.
        let deep = RouteContext {
            mode: AdaptiveMode::Deep,
            ..failed.clone()
        };
        assert_eq!(
            plan(&deep).ladder,
            [Stage::Direct, Stage::Repair, Stage::Parallel, Stage::Think]
        );
        // The learned gate strips a vote and a thinking re-ask that both
        // measured fruitless, but never the repair of an objective
        // non-answer.
        let gated = RouteContext {
            learned: Some(LearnedGate {
                parallel: learned::Share {
                    samples: learned::WILSON_CUT_RUNS,
                    gain: 0.0,
                    paid: 0,
                },
                think: learned::Share {
                    samples: learned::WILSON_CUT_RUNS,
                    gain: 0.0,
                    paid: 0,
                },
                ..LearnedGate::default()
            }),
            ..deep
        };
        assert_eq!(plan(&gated).ladder, [Stage::Direct, Stage::Repair]);
    }

    #[test]
    fn unit__plan__rule4_deep_without_a_trusted_check_votes_then_thinks() {
        let f = ask("What is the capital of France?");
        let ctx = RouteContext {
            mode: AdaptiveMode::Deep,
            ..context(&f)
        };
        assert_eq!(
            plan(&ctx).ladder,
            [Stage::Direct, Stage::Parallel, Stage::Think]
        );
        assert_eq!(
            reasons_of(&ctx),
            [
                reason::NO_TRUSTED_CHECK,
                reason::DEEP_CONSENSUS,
                reason::REASONING_LIKE
            ]
        );
        assert!(!plan(&ctx).is_direct_only());

        // A plain turn gets the vote and no thinking.
        let plain = ask("Write a haiku.");
        let plain_ctx = RouteContext {
            mode: AdaptiveMode::Deep,
            ..context(&plain)
        };
        assert_eq!(plan(&plain_ctx).ladder, [Stage::Direct, Stage::Parallel]);
        assert_eq!(
            reasons_of(&plain_ctx),
            [reason::NO_TRUSTED_CHECK, reason::DEEP_CONSENSUS]
        );

        let cannot_think = RouteContext {
            capabilities: ModelCapabilities {
                can_think: false,
                ..ctx.capabilities
            },
            ..ctx.clone()
        };
        assert_eq!(plan(&cannot_think).ladder, [Stage::Direct, Stage::Parallel]);
        assert_eq!(
            reasons_of(&cannot_think),
            [
                reason::NO_TRUSTED_CHECK,
                reason::DEEP_CONSENSUS,
                reason::REASONING_LIKE,
                reason::MODEL_CANNOT_THINK
            ]
        );

        let think_off = RouteContext {
            server: AdaptiveConfig {
                think: false,
                ..AdaptiveConfig::default()
            },
            ..ctx.clone()
        };
        assert_eq!(
            reasons_of(&think_off),
            [
                reason::NO_TRUSTED_CHECK,
                reason::DEEP_CONSENSUS,
                reason::REASONING_LIKE,
                reason::THINK_DISABLED
            ]
        );

        let no_parallel = RouteContext {
            server: AdaptiveConfig {
                parallel: false,
                ..AdaptiveConfig::default()
            },
            ..ctx.clone()
        };
        assert_eq!(plan(&no_parallel).ladder, [Stage::Direct, Stage::Think]);
    }

    #[test]
    fn unit__plan__rule5_offers_the_search_by_policy_in_deep_only() {
        let f = schema_ask("Return an object.");
        let searched = |mode, policy, prm, verifier, learned| {
            let ctx = RouteContext {
                mode,
                server: AdaptiveConfig {
                    reasoning_search: policy,
                    ..AdaptiveConfig::default()
                },
                prm_calibrated: prm,
                verifier_configured: verifier,
                code_checker_armed: false,
                learned,
                ..context(&f)
            };
            let plan = plan(&ctx);
            let last = plan.ladder.last().copied();
            (last == Some(Stage::Search), plan.reasons)
        };
        // The schema alone scores a candidate, so `auto` joins unasked,
        // with or without a process reward model or a verifier.
        for (prm, verifier) in [(false, false), (true, false), (false, true), (true, true)] {
            let (has_search, reasons) =
                searched(AdaptiveMode::Deep, SearchPolicy::Auto, prm, verifier, None);
            assert!(has_search, "prm {prm}, verifier {verifier}");
            assert_eq!(reasons, [reason::TRUSTED_CHECK, reason::SEARCH]);
        }
        // `on` needs nothing scored; `off` never joins and says nothing.
        assert!(searched(AdaptiveMode::Deep, SearchPolicy::On, false, false, None).0);
        let (off, reasons) = searched(AdaptiveMode::Deep, SearchPolicy::Off, true, true, None);
        assert!(!off);
        assert_eq!(reasons, [reason::TRUSTED_CHECK]);
        // Never outside `deep`.
        assert!(!searched(AdaptiveMode::Auto, SearchPolicy::On, true, true, None).0);
        // `auto` stands down once the pair's search runs measured
        // fruitless; one run short of the floor is still unjudged.
        let fruitless = LearnedGate {
            search: learned::Share {
                samples: learned::MIN_SAMPLES,
                gain: 0.0,
                paid: paid_of(learned::MIN_SAMPLES, 0.0),
            },
            ..LearnedGate::default()
        };
        let (gated, reasons) = searched(
            AdaptiveMode::Deep,
            SearchPolicy::Auto,
            false,
            false,
            Some(fruitless),
        );
        assert!(!gated);
        assert_eq!(reasons, [reason::TRUSTED_CHECK]);
        let mut unjudged = fruitless;
        unjudged.search.samples -= 1;
        assert!(
            searched(
                AdaptiveMode::Deep,
                SearchPolicy::Auto,
                false,
                false,
                Some(unjudged)
            )
            .0
        );
        // `on` is the operator's choice: the record does not overrule it.
        assert!(
            searched(
                AdaptiveMode::Deep,
                SearchPolicy::On,
                false,
                false,
                Some(fruitless)
            )
            .0
        );

        // Without a trusted check the request takes rule 4: the search
        // joins only what a calibrated process reward model can rank.
        let plain = ask("What is the capital of France?");
        let plain_ctx = |policy, prm| RouteContext {
            mode: AdaptiveMode::Deep,
            server: AdaptiveConfig {
                reasoning_search: policy,
                ..AdaptiveConfig::default()
            },
            prm_calibrated: prm,
            ..context(&plain)
        };
        assert_eq!(
            plan(&plain_ctx(SearchPolicy::Auto, true)).ladder,
            [Stage::Direct, Stage::Parallel, Stage::Think, Stage::Search]
        );
        assert_eq!(
            plan(&plain_ctx(SearchPolicy::Auto, false)).ladder,
            [Stage::Direct, Stage::Parallel, Stage::Think]
        );
        assert_eq!(
            plan(&plain_ctx(SearchPolicy::Off, true)).ladder,
            [Stage::Direct, Stage::Parallel, Stage::Think]
        );
    }

    #[test]
    fn unit__plan__auto_search_without_a_scorer_waits_for_a_measured_gain() {
        // Nothing external scores a candidate, so the tree's own
        // agreement values may steer the search only once this pair
        // measured it paying off; a fruitless or untrained record keeps
        // the search out of the ladder.
        let plain = ask("What is the capital of France?");
        let ladder_for = |learned| {
            let ctx = RouteContext {
                mode: AdaptiveMode::Deep,
                server: AdaptiveConfig {
                    reasoning_search: SearchPolicy::Auto,
                    ..AdaptiveConfig::default()
                },
                prm_calibrated: false,
                learned,
                ..context(&plain)
            };
            plan(&ctx).ladder
        };
        let with_search = [Stage::Direct, Stage::Parallel, Stage::Think, Stage::Search];
        let without = [Stage::Direct, Stage::Parallel, Stage::Think];
        let measured = LearnedGate {
            search: learned::Share {
                samples: learned::MIN_SAMPLES,
                gain: learned::SEARCH_MIN_GAIN,
                paid: paid_of(learned::MIN_SAMPLES, learned::SEARCH_MIN_GAIN),
            },
            ..LearnedGate::default()
        };
        assert_eq!(ladder_for(Some(measured)), with_search);
        let fruitless = LearnedGate {
            search: learned::Share {
                samples: learned::MIN_SAMPLES,
                gain: 0.0,
                paid: paid_of(learned::MIN_SAMPLES, 0.0),
            },
            ..LearnedGate::default()
        };
        assert_eq!(ladder_for(Some(fruitless)), without);
        assert_eq!(ladder_for(None), without);
    }

    #[test]
    fn unit__plan__zero_headroom_leaves_the_parallel_budget_at_one() {
        let f = schema_ask("Return an object.");
        let ctx = RouteContext {
            headroom: Headroom {
                slot_headroom: 0,
                admission: super::headroom::Admission::Amber,
                parallel: 0,
                reason: Some("headroom"),
                ..idle_headroom()
            },
            ..context(&f)
        };
        let plan = plan(&ctx);
        assert_eq!(plan.budget.max_parallel, 1);
        assert_eq!(plan.budget_source, budget::source::HEADROOM);
        // The stage stays: one sample at a time still resamples.
        assert_eq!(plan.ladder, [Stage::Direct, Stage::Repair, Stage::Parallel]);
    }

    #[test]
    fn unit__plan__learned_gate_strips_parallel_and_think_but_never_repair() {
        let f = schema_ask("Return an object.");
        let failed = RouteContext {
            first_attempt: FirstAttempt::ContractFailed,
            ..context(&f)
        };
        assert_eq!(
            plan(&failed).ladder,
            [Stage::Direct, Stage::Repair, Stage::Think, Stage::Parallel]
        );
        let fruitless = learned::Share {
            samples: learned::WILSON_CUT_RUNS,
            gain: 0.0,
            paid: 0,
        };
        let no_gain = RouteContext {
            learned: Some(LearnedGate {
                parallel: fruitless,
                think: fruitless,
                ..LearnedGate::default()
            }),
            ..failed.clone()
        };
        let gated = plan(&no_gain);
        assert_eq!(gated.ladder, [Stage::Direct, Stage::Repair]);
        assert_eq!(gated.budget.max_parallel, 1);
        assert_eq!(gated.budget_source, budget::source::LEARNED);
        assert_eq!(
            gated.reasons,
            [
                reason::TRUSTED_CHECK,
                reason::CONTRACT_FAILURE_THINK,
                reason::LEARNED_NO_GAIN,
                reason::LEARNED_THINK_NO_GAIN
            ]
        );
        // The stages are judged apart: a fruitless thinking record alone
        // leaves the vote and the burst as drawn.
        let ungated = plan(&failed);
        let think_only = RouteContext {
            learned: Some(LearnedGate {
                think: fruitless,
                ..LearnedGate::default()
            }),
            ..failed.clone()
        };
        let think_cut = plan(&think_only);
        assert_eq!(
            think_cut.ladder,
            [Stage::Direct, Stage::Repair, Stage::Parallel]
        );
        assert_eq!(think_cut.budget.max_parallel, ungated.budget.max_parallel);
        assert_eq!(think_cut.budget_source, ungated.budget_source);
        assert_eq!(
            think_cut.reasons,
            [
                reason::TRUSTED_CHECK,
                reason::CONTRACT_FAILURE_THINK,
                reason::LEARNED_THINK_NO_GAIN
            ]
        );
    }

    /// 96 of 100 requests of a strong pair passed on the first attempt,
    /// and the four that sampled paid off half the time. The share of
    /// rescued requests over the whole hundred is 0.02, which must not
    /// cost the pair its escalations.
    #[test]
    fn unit__plan__a_strong_pair_keeps_its_stages_however_many_requests_passed() {
        let f = schema_ask("Return an object.");
        let failed = RouteContext {
            first_attempt: FirstAttempt::ContractFailed,
            ..context(&f)
        };
        let strong = RouteContext {
            learned: Some(LearnedGate {
                samples: 100,
                parallel: learned::Share {
                    samples: 4,
                    gain: 0.5,
                    paid: 2,
                },
                ..LearnedGate::default()
            }),
            ..failed.clone()
        };
        let kept = plan(&strong);
        assert_eq!(
            kept.ladder,
            [Stage::Direct, Stage::Repair, Stage::Think, Stage::Parallel]
        );
        assert_eq!(
            kept.budget.max_parallel,
            plan(&failed).budget.max_parallel,
            "an unjudged stage bursts as drawn"
        );
        assert_eq!(kept.reasons, plan(&failed).reasons);
    }

    #[test]
    fn unit__plan__a_paying_sampling_record_only_shrinks_the_burst_and_an_unjudged_one_leaves_it() {
        let f = schema_ask("Return an object.");
        let failed = RouteContext {
            first_attempt: FirstAttempt::ContractFailed,
            ..context(&f)
        };
        // A real gain keeps every stage and only shrinks the burst: twice
        // 0.375 is 0.75, and three quarters of four is three.
        let some_gain = RouteContext {
            learned: Some(LearnedGate {
                parallel: learned::Share {
                    samples: learned::MIN_SAMPLES,
                    gain: 0.375,
                    paid: paid_of(learned::MIN_SAMPLES, 0.375),
                },
                ..LearnedGate::default()
            }),
            ..failed.clone()
        };
        let scaled = plan(&some_gain);
        assert_eq!(
            scaled.ladder,
            [Stage::Direct, Stage::Repair, Stage::Think, Stage::Parallel]
        );
        assert_eq!(scaled.budget.max_parallel, 3);
        assert_eq!(scaled.budget_source, budget::source::LEARNED);
        // One sampling run short of the floor is still a cold start, and
        // so is a pair that answered enough requests but never sampled.
        for cold_read in [
            learned::Share {
                samples: learned::MIN_SAMPLES - 1,
                gain: 0.0,
                paid: paid_of(learned::MIN_SAMPLES - 1, 0.0),
            },
            learned::Share {
                samples: 0,
                gain: 0.0,
                paid: 0,
            },
        ] {
            let cold = RouteContext {
                learned: Some(LearnedGate {
                    samples: learned::MIN_SAMPLES,
                    parallel: cold_read,
                    ..LearnedGate::default()
                }),
                ..failed.clone()
            };
            let cold_plan = plan(&cold);
            assert_eq!(cold_plan.budget_source, budget::source::STATIC);
            assert_eq!(
                cold_plan.ladder,
                [Stage::Direct, Stage::Repair, Stage::Think, Stage::Parallel]
            );
        }
    }

    #[test]
    fn unit__plan__reasons_and_sources_are_drawn_from_the_exported_vocabulary() {
        let f = read(&json!({
            "n": 3,
            "tools": [json!({"type": "function", "function": {"name": "f"}})],
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": "What is the capital of France?"}]
        }));
        let mut f_routable = f;
        f_routable.n = 1;
        f_routable.caller_tools = false;
        let everything_off = AdaptiveConfig {
            repair: false,
            parallel: false,
            think: false,
            decompose: false,
            reasoning_search: SearchPolicy::On,
            ..AdaptiveConfig::default()
        };
        let mut checked = 0;
        for server in [AdaptiveConfig::default(), everything_off] {
            for features in [&f, &f_routable] {
                for mode in [AdaptiveMode::Off, AdaptiveMode::Auto, AdaptiveMode::Deep] {
                    for first_attempt in [
                        FirstAttempt::Pending,
                        FirstAttempt::ContextOverflow,
                        FirstAttempt::ContractFailed,
                    ] {
                        for (verifier, prm) in [(false, false), (true, false), (false, true)] {
                            let ctx = RouteContext {
                                mode,
                                server: server.clone(),
                                first_attempt,
                                verifier_configured: verifier,
                                code_checker_armed: false,
                                prm_calibrated: prm,
                                ..context(features)
                            };
                            let plan = plan(&ctx);
                            for why in &plan.reasons {
                                assert!(
                                    reason::ALL.contains(why),
                                    "{why} is not in the exported vocabulary"
                                );
                            }
                            assert!(
                                [
                                    budget::source::STATIC,
                                    budget::source::HEADER,
                                    budget::source::HEADROOM,
                                    budget::source::LEARNED
                                ]
                                .contains(&plan.budget_source)
                            );
                            checked += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(checked, 2 * 2 * 3 * 3 * 3);
        let distinct: std::collections::BTreeSet<&str> = reason::ALL.into_iter().collect();
        assert_eq!(
            distinct.len(),
            reason::ALL.len(),
            "no reason is listed twice"
        );
    }

    #[test]
    fn unit__effective_mode__the_header_wins_over_the_server_switch() {
        for (header, configured, expected) in [
            (
                Some(AdaptiveMode::Deep),
                AdaptiveMode::Off,
                AdaptiveMode::Deep,
            ),
            (
                Some(AdaptiveMode::Off),
                AdaptiveMode::Deep,
                AdaptiveMode::Off,
            ),
            (None, AdaptiveMode::Deep, AdaptiveMode::Deep),
            (None, AdaptiveMode::Auto, AdaptiveMode::Auto),
            (None, AdaptiveMode::Off, AdaptiveMode::Off),
        ] {
            assert_eq!(
                effective_mode(header, configured),
                expected,
                "header {header:?}, configured {configured:?}"
            );
        }
    }
}
