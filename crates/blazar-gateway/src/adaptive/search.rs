//! The search stage: budgeted PUCT over partial reasoning states, moved
//! here from the duplicated per-lane loops so local and remote run one
//! implementation through the same [`ChatRound`] transport.
//!
//! The tree is model-agnostic (see `reasoning_search`): the transport
//! proposes next states, the process-reward adapter estimates their
//! value, and the trusted checks (requested schema, configured
//! verifier) accept or reject terminal answers. Model-provided value
//! hints are explicitly uncalibrated; only the PRM adapter's
//! calibration pin can mark a value calibrated, and a PRM that never
//! calibrates aborts the search back to the ladder (v2 §6).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use serde_json::Value;

use crate::state::AppState;

use super::checks::SchemaRequest;
use super::controller::{Stop, merge_usage};
use super::transport::{BufferedResponse, ChatRound};
use super::verifier::HttpVerifier;

use crate::reasoning_search::{
    ProcessRewardModel, SearchConfig, SearchProposal, SearchTree, UncalibratedValueModel,
    Verification,
};

/// What the search stage produced.
pub(crate) struct SearchStageOutcome {
    /// Total model calls after the search (prior stages included).
    pub(crate) calls: u32,
    /// The search's answer as (response envelope with the answer
    /// installed, parsed body), when the tree produced a terminal;
    /// `None` means the ladder's answer stands.
    pub(crate) answer: Option<(BufferedResponse, Value)>,
    /// Why the search ended.
    pub(crate) stop: Stop,
    /// `x-blazar-adaptive-search`, rendered once.
    pub(crate) receipt: String,
}

/// Run the search stage under the request's remaining budget and
/// deadline. `calls_before` is what the earlier stages spent; every
/// expansion counts against `max_calls` like any other model call.
/// `max_parallel` is how many expansions one round may issue at once -
/// the live headroom the budget resolved - so the same search is
/// sequential on a one-slot lane and overlapping on a grown one.
#[allow(clippy::too_many_arguments)] // one cohesive search loop; the parameters are its inputs
#[allow(clippy::too_many_lines)] // one cohesive search loop; splitting would scatter its stop conditions
#[allow(clippy::result_large_err)] // Axum Response is the gateway handler's error currency.
pub(crate) async fn search_stage(
    state: &Arc<AppState>,
    transport: &dyn ChatRound,
    request: &Value,
    schema_request: Option<SchemaRequest<'_>>,
    verifier: Option<&HttpVerifier>,
    task: &str,
    deadline: Instant,
    max_calls: u32,
    max_parallel: u32,
    calls_before: u32,
    usage_total: &mut Option<Value>,
) -> Result<SearchStageOutcome, axum::response::Response> {
    let remaining_calls = max_calls.saturating_sub(calls_before);
    let expansions = usize::try_from(remaining_calls.max(1)).unwrap_or(1);
    let prm_calls = Arc::new(AtomicU64::new(0));
    let value_model = CountingValueModel::wrap(configured_value_model(state), &prm_calls);
    let pin_configured = state
        .cfg()
        .reasoning_prm
        .as_ref()
        .is_some_and(|prm| prm.calibration_id.is_some());
    let mut tree = SearchTree::new("root", budget_scaled_search_config(expansions));
    let mut calls = calls_before;
    let mut current: Option<BufferedResponse> = None;
    let mut stop: Option<Stop> = None;
    let mut expansions_run = 0_u32;
    let mut agreement_values = 0usize;
    let mut widest_round = 0_usize;
    // One round claims as many distinct leaves as the budget may issue at
    // once and never more calls than remain: on a one-slot lane that is
    // the sequential search, on a grown lane the rounds overlap.
    let parallel = usize::try_from(max_parallel.max(1)).unwrap_or(1);

    while calls < max_calls {
        if deadline.saturating_duration_since(Instant::now()).is_zero() {
            stop = Some(Stop::Deadline);
            break;
        }
        let room = usize::try_from(max_calls - calls).unwrap_or(1);
        let leaves = tree.select_leaves(parallel.min(room));
        if leaves.is_empty() {
            tree.clear_pending();
            stop = Some(Stop::Search(tree.finish()));
            break;
        }
        widest_round = widest_round.max(leaves.len());
        let mut round_requests = Vec::with_capacity(leaves.len());
        for &leaf in &leaves {
            let parent_state = tree.nodes()[leaf].state.clone();
            let branch_limit = tree.current_branch_limit();
            let mut expansion_request = request.clone();
            let built =
                append_search_expansion_prompt(&mut expansion_request, &parent_state, branch_limit);
            if let Err(error) = built {
                tree.clear_pending();
                return Err(super::error(
                    axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                    "the reasoning search expansion prompt could not be built",
                    &format!("stage=search: {error}"),
                ));
            }
            round_requests.push((leaf, branch_limit, expansion_request));
        }
        let outcomes =
            futures::future::join_all(round_requests.iter().map(|(_, _, expansion_request)| {
                round_within(transport, expansion_request, deadline)
            }))
            .await;
        tree.clear_pending();
        expansions_run = expansions_run.saturating_add(1);
        let mut answered = false;
        let mut added = 0_usize;
        for ((leaf, branch_limit, _), outcome) in round_requests.into_iter().zip(outcomes) {
            let response = match outcome {
                Round::Response(response) => response,
                // A lost expansion is a dead branch, not a failed
                // search: the tree keeps what it learned, the budget
                // counts the attempt, and the loop continues.
                Round::Lane | Round::Deadline => {
                    let _ = tree.expand(leaf, Vec::new());
                    calls = calls.saturating_add(1);
                    continue;
                }
            };
            calls = calls.saturating_add(1);
            if !response.status.is_success() {
                let _ = tree.expand(leaf, Vec::new());
                continue;
            }
            let Ok(expansion_body) = serde_json::from_slice::<Value>(&response.body) else {
                let _ = tree.expand(leaf, Vec::new());
                continue;
            };
            if !has_chat_response_envelope(&expansion_body) {
                let _ = tree.expand(leaf, Vec::new());
                continue;
            }
            answered = true;
            merge_usage(usage_total, &expansion_body);
            let parent_state = tree.nodes()[leaf].state.clone();
            let proposals = parse_search_expansion(
                state,
                schema_request,
                verifier,
                value_model.as_value_model(),
                task,
                &parent_state,
                &expansion_body,
                branch_limit,
                deadline,
            )
            .await;
            added = added.saturating_add(
                tree.expand(leaf, proposals)
                    .map_or(0, |created| created.len()),
            );
            current = Some(response);
        }
        // A PRM with a pin that never calibrates aborts the search
        // after the first expansion and the run falls back to the
        // ladder without the search stage (v2 §6). Judged once the first
        // round produced an expansion the tree could read.
        if expansions_run == 1
            && answered
            && pin_configured
            && tree.stats().prm_calibrated_nodes == 0
        {
            stop = Some(Stop::SearchAborted);
            break;
        }
        tree.apply_corroboration();
        agreement_values = tree.refresh_values();
        // A verified answer, or one a second independent branch reached,
        // is the point where more search only spends budget.
        let frontier_closed = added == 0 && !tree.has_open_frontier();
        if tree.stats().verified_terminals > 0 || tree.best_is_corroborated() {
            stop = Some(Stop::Search(tree.finish()));
            break;
        }
        if frontier_closed {
            stop = Some(Stop::Search(tree.finish()));
            break;
        }
    }
    let stop = stop.unwrap_or_else(|| Stop::Search(tree.finish()));

    let best = tree
        .best_answer()
        .map(|(_id, answer, verification)| (answer.to_string(), verification));
    let answer = match best {
        Some((answer, _verification)) => {
            let Some(response) = current else {
                return Err(super::error(
                    axum::http::StatusCode::BAD_GATEWAY,
                    "reasoning search produced an answer without a response envelope",
                    "stage=search_answer",
                ));
            };
            let Ok(mut body) = serde_json::from_slice::<Value>(&response.body) else {
                return Err(super::error(
                    axum::http::StatusCode::BAD_GATEWAY,
                    "reasoning search response body could not be re-read",
                    "stage=search_answer",
                ));
            };
            install_search_answer(&mut body, &answer);
            Some((response, body))
        }
        None => None,
    };

    // Named for their source, not their role: `stats` and `verified`
    // read as one edit away from the `state`/`verifier` parameters
    // above.
    let tree_stats = tree.stats();
    let verified_answer = answer
        .as_ref()
        .is_some_and(|_| tree_stats.verified_terminals > 0);
    let receipt = format!(
        "algorithm=prefix_puct value_source={} prior_source=generator_proposal_heuristic \
         verified={verified_answer} nodes={} expansions={} depth={} estimated_state_tokens={} \
         duplicate_states={} prm_evaluated_nodes={} prm_calibrated_nodes={} prm_calls={} \
         parallel={} corroborated={} agreement_values={} best_value={:.3} uncertainty={:.3} stop={}",
        value_model.source(),
        tree_stats.nodes,
        tree_stats.expansions,
        tree_stats.max_depth_reached,
        tree_stats.estimated_state_tokens,
        tree_stats.duplicate_states,
        tree_stats.prm_evaluated_nodes,
        tree_stats.prm_calibrated_nodes,
        prm_calls.load(Ordering::Relaxed),
        widest_round,
        tree_stats.corroborated_terminals,
        agreement_values,
        tree_stats.best_value,
        tree_stats.best_uncertainty,
        stop.as_str(),
    );
    Ok(SearchStageOutcome {
        calls,
        answer,
        stop,
        receipt,
    })
}

/// One model round bounded by the remaining deadline (the controller's
/// own helper, duplicated here so the search loop reads linearly).
enum Round {
    Response(BufferedResponse),
    Lane,
    Deadline,
}

async fn round_within(transport: &dyn ChatRound, request: &Value, deadline: Instant) -> Round {
    let remaining = deadline.saturating_duration_since(Instant::now());
    match tokio::time::timeout(remaining, transport.round(request)).await {
        Ok(Ok(response)) => Round::Response(response),
        Ok(Err(_)) => Round::Lane,
        Err(_) => Round::Deadline,
    }
}

/// The PRM adapter, or the uncalibrated fallback when none is
/// configured. Both share the gateway's single evaluator HTTP base.
fn configured_value_model(state: &Arc<AppState>) -> Box<dyn ProcessRewardModel> {
    let config = state.cfg();
    let Some(prm) = config.reasoning_prm.as_ref() else {
        return Box::new(UncalibratedValueModel);
    };
    match crate::reasoning_search::HttpProcessRewardModel::new(prm, state.adaptive_runtime.eval()) {
        Ok(model) => Box::new(model),
        Err(error) => {
            tracing::warn!(%error, "configured process-reward model unavailable; using uncalibrated fallback");
            Box::new(UncalibratedValueModel)
        }
    }
}

/// A value model that counts its estimates for the search receipt. The
/// tree's node statistics count what the search *scored*; this counts
/// what scoring *cost* - one increment per estimate call, failed
/// transports included, so a dead or slow judge shows up as calls with
/// no calibrated nodes instead of invisible latency.
struct CountingValueModel {
    inner: Box<dyn ProcessRewardModel>,
    calls: Arc<AtomicU64>,
}

impl CountingValueModel {
    fn wrap(inner: Box<dyn ProcessRewardModel>, calls: &Arc<AtomicU64>) -> Self {
        Self {
            inner,
            calls: Arc::clone(calls),
        }
    }

    /// The `&dyn` the proposal parser scores with.
    fn as_value_model(&self) -> &dyn ProcessRewardModel {
        self
    }
}

#[async_trait::async_trait]
impl ProcessRewardModel for CountingValueModel {
    async fn evaluate(
        &self,
        task: &str,
        partial_state: &str,
    ) -> crate::reasoning_search::ValueEstimate {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.inner.evaluate(task, partial_state).await
    }

    fn source(&self) -> &'static str {
        self.inner.source()
    }
}

/// The search's shape comes from the live budget, not a static
/// request-shape table: every expansion is one model call, so the node
/// and token ceilings follow from the expansions the budget allows. A
/// fat deep-mode budget (`max_extra_calls` past the default) buys a
/// proportionally larger tree, capped where a single request's search
/// stops being a bounded rescue; the depth ceiling leaves room for a
/// multi-step derivation to reach a terminal before the depth limit
/// closes the frontier.
fn budget_scaled_search_config(expansions: usize) -> SearchConfig {
    SearchConfig {
        max_nodes: (1 + expansions.saturating_mul(3)).clamp(4, 128),
        max_depth: 8,
        max_expansions: expansions,
        max_tokens: expansions.saturating_mul(768).max(1),
        branch_factor: 3,
        exploration: 1.6,
        uncertainty_bonus: 0.45,
    }
}

/// Extend the request with the expansion prompt for one partial state.
fn append_search_expansion_prompt(
    request: &mut Value,
    partial_state: &str,
    branch_limit: usize,
) -> Result<(), String> {
    let messages = request
        .get_mut("messages")
        .and_then(Value::as_array_mut)
        .ok_or_else(|| "reasoning search request lost its messages array".to_string())?;
    let state = if partial_state.trim().is_empty() {
        "No partial solution has been generated yet.".to_string()
    } else {
        partial_state.chars().take(8_000).collect()
    };
    messages.push(serde_json::json!({
        "role": "user",
        "content": format!(
            "Continue solving the original task by expanding this partial solution state:\n\n{state}\n\n             Return a JSON object with a branches array containing at most {branch_limit} distinct next states.              Each branch must have: step (a concise, checkable progress summary, not private chain-of-thought),              prior (0..1 estimate of how promising this branch is), and final_answer (a complete final answer string              only when this branch is ready, otherwise null). Explore meaningfully different approaches when possible.              Do not repeat an existing state. If no valid continuation exists, return an empty branches array. JSON only."
        )
    }));
    request["response_format"] = serde_json::json!({"type": "json_object"});
    // Limit each internal expansion response. The aggregate model-call
    // and request deadline budgets remain the authoritative compute
    // ceilings.
    request["max_tokens"] = Value::from(512_u64);
    if let Some(object) = request.as_object_mut() {
        for field in [
            "max_completion_tokens",
            "max_output_tokens",
            "n",
            "logprobs",
        ] {
            object.remove(field);
        }
    }
    Ok(())
}

fn has_chat_response_envelope(body: &Value) -> bool {
    body.pointer("/choices/0/message")
        .is_some_and(Value::is_object)
}

/// Install the search's answer into a chat response envelope; search
/// never returns an internal JSON trace to the caller.
fn install_search_answer(body: &mut Value, answer: &str) -> bool {
    let Some(message) = body.pointer_mut("/choices/0/message") else {
        return false;
    };
    message["role"] = Value::String("assistant".to_string());
    message["content"] = Value::String(answer.to_string());
    if let Some(object) = message.as_object_mut() {
        object.remove("tool_calls");
        object.remove("function_call");
        object.remove("reasoning_content");
    }
    if let Some(choice) = body.pointer_mut("/choices/0") {
        choice["finish_reason"] = Value::String("stop".to_string());
    }
    true
}

/// Verify one terminal answer with every trusted check that applies:
/// the requested schema first (local, deterministic), then the
/// configured verifier on top of it. Neither configured means no
/// independent verification exists (v2 §5).
async fn verify_terminal(
    state: &Arc<AppState>,
    schema_request: Option<SchemaRequest<'_>>,
    verifier: Option<&HttpVerifier>,
    task: &str,
    answer: &str,
    deadline: Instant,
) -> Verification {
    let schema_ok = schema_request.is_some_and(|request| match request {
        SchemaRequest::JsonSchema(schema) => match serde_json::from_str::<Value>(answer) {
            Ok(instance) => state.sentinel.schema_check(schema, &instance).is_none(),
            Err(_) => false,
        },
        SchemaRequest::JsonObject => {
            serde_json::from_str::<Value>(answer).is_ok_and(|instance| instance.is_object())
        }
    });
    if schema_request.is_some() && !schema_ok {
        return Verification::Failed;
    }
    let Some(verifier) = verifier else {
        return if schema_request.is_some() {
            Verification::Passed
        } else {
            Verification::Unknown
        };
    };
    // The verifier call also sits under the request deadline.
    let remaining = deadline.saturating_duration_since(Instant::now());
    let Ok(verdict) = tokio::time::timeout(remaining, verifier.verify(task, answer)).await else {
        return if schema_request.is_some() {
            Verification::Passed
        } else {
            Verification::Unknown
        };
    };
    match verdict.passed {
        Some(true) => Verification::Passed,
        Some(false) => Verification::Failed,
        // The verifier abstained: the schema's verdict stands alone.
        None => {
            if schema_request.is_some() {
                Verification::Passed
            } else {
                Verification::Unknown
            }
        }
    }
}

/// Parse one expansion response into tree proposals. Process-reward
/// calls for one expansion are concurrent but bounded by the branch
/// limit; terminal answers are verified by the trusted checks.
#[allow(clippy::too_many_arguments)] // one parse pipeline; the parameters are its inputs
async fn parse_search_expansion(
    state: &Arc<AppState>,
    schema_request: Option<SchemaRequest<'_>>,
    verifier: Option<&HttpVerifier>,
    value_model: &dyn ProcessRewardModel,
    task_context: &str,
    parent_state: &str,
    response: &Value,
    branch_limit: usize,
    deadline: Instant,
) -> Vec<SearchProposal> {
    // One proposal per branch, built before the token-budget filter
    // below drops the ones that do not fit.
    struct Prepared {
        state_text: String,
        answer: Option<String>,
        prior: f64,
        estimated_state_tokens: usize,
    }
    let Some(content) = response
        .pointer("/choices/0/message/content")
        .and_then(Value::as_str)
    else {
        return Vec::new();
    };
    let content = content
        .trim()
        .strip_prefix("```json")
        .or_else(|| content.trim().strip_prefix("```"))
        .unwrap_or(content.trim())
        .trim_end_matches('`')
        .trim();
    let Ok(parsed) = serde_json::from_str::<Value>(content) else {
        return Vec::new();
    };
    let Some(branches) = parsed.get("branches").and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut prepared = Vec::new();
    for branch in branches.iter().take(branch_limit) {
        let Some(step) = branch.get("step").and_then(Value::as_str).map(str::trim) else {
            continue;
        };
        if step.is_empty() || step.len() > 4_096 {
            continue;
        }
        let answer = branch
            .get("final_answer")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|answer| !answer.is_empty() && answer.len() <= 16_384)
            .map(str::to_string);
        let mut state_text = String::with_capacity(parent_state.len() + step.len() + 8);
        if !parent_state.is_empty() {
            state_text.push_str(parent_state);
            state_text.push('\n');
        }
        state_text.push_str(step);
        if state_text.len() > 16_384 {
            continue;
        }
        let prior = branch.get("prior").and_then(Value::as_f64).unwrap_or(0.5);
        let estimated_state_tokens = step
            .len()
            .saturating_add(answer.as_ref().map_or(0, String::len))
            .div_ceil(4)
            .max(1);
        prepared.push(Prepared {
            state_text,
            answer,
            prior,
            estimated_state_tokens,
        });
    }

    // A failed evaluator returns an uncalibrated neutral estimate and
    // cannot block exact terminal verifiers.
    let estimates = futures::future::join_all(
        prepared
            .iter()
            .map(|item| value_model.evaluate(task_context, &item.state_text)),
    )
    .await;
    let verifications = futures::future::join_all(prepared.iter().map(|item| async {
        match item.answer.as_deref() {
            Some(answer) => {
                verify_terminal(
                    state,
                    schema_request,
                    verifier,
                    task_context,
                    answer,
                    deadline,
                )
                .await
            }
            None => Verification::Unknown,
        }
    }))
    .await;

    prepared
        .into_iter()
        .zip(estimates)
        .zip(verifications)
        .map(|((item, value), verification)| SearchProposal {
            state: item.state_text,
            answer: item.answer,
            prior: item.prior,
            value,
            verification,
            estimated_state_tokens: item.estimated_state_tokens,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    #![allow(non_snake_case)] // suite convention: unit__scenario__expected

    use super::budget_scaled_search_config;

    /// The default budget (seven calls) still buys the small tree the
    /// default-mode latency contract depends on.
    #[test]
    fn unit__budget_scaled_search_config__the_default_budget_keeps_a_small_tree() {
        let config = budget_scaled_search_config(7);
        assert_eq!(config.max_nodes, 22);
        assert_eq!(config.max_expansions, 7);
        assert_eq!(config.max_tokens, 7 * 768);
    }

    /// A fat deep-mode budget buys the larger tree, never past the
    /// single-request ceiling: three nodes per expansion, capped at 128.
    #[test]
    fn unit__budget_scaled_search_config__a_fat_budget_scales_to_the_ceiling() {
        assert_eq!(budget_scaled_search_config(20).max_nodes, 61);
        assert_eq!(budget_scaled_search_config(50).max_nodes, 128);
        assert_eq!(
            budget_scaled_search_config(1_000).max_nodes,
            128,
            "the ceiling holds no matter how large the budget grows"
        );
    }

    /// Depth leaves room for a multi-step derivation: eight levels of
    /// partial states before the frontier closes.
    #[test]
    fn unit__budget_scaled_search_config__depth_leaves_room_for_long_derivations() {
        assert_eq!(budget_scaled_search_config(7).max_depth, 8);
    }
}
