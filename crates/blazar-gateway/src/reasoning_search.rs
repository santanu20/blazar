//! Budgeted search over partial reasoning states.
//!
//! The tree is model-agnostic. A generation adapter proposes next states;
//! a process-reward adapter estimates their value and uncertainty; hard
//! verifiers may accept or reject terminal answers. This separation avoids
//! treating a language model's self-confidence as an independent verifier.
//!
//! The default value estimate is deliberately uncalibrated. Deployments must
//! inject a trained/calibrated PRM before interpreting values as probabilities.

use std::collections::HashMap;
use std::time::Duration;

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ValueEstimate {
    /// Estimated value in [0, 1]. This is not a probability unless calibrated.
    pub mean: f64,
    /// Epistemic uncertainty in [0, 1].
    pub uncertainty: f64,
    /// True when a process-reward service returned a valid value.
    pub available: bool,
    /// True only when the PRM adapter matched the score's calibration
    /// identity against the configured pin. Private, so no other code can
    /// claim calibration.
    calibrated: bool,
}

impl ValueEstimate {
    #[must_use]
    pub fn uncalibrated() -> Self {
        Self {
            mean: 0.5,
            uncertainty: 1.0,
            available: false,
            calibrated: false,
        }
    }

    /// A score a process-reward service returned. It is never calibrated
    /// here: only the adapter's calibration-id pin check can say so.
    #[must_use]
    pub fn new(mean: f64, uncertainty: f64) -> Self {
        Self {
            mean: finite_unit(mean, 0.5),
            uncertainty: finite_unit(uncertainty, 1.0),
            available: true,
            calibrated: false,
        }
    }

    /// Private to this module so that only the PRM adapter's pin check can
    /// produce a calibrated estimate.
    fn calibrated(mean: f64, uncertainty: f64) -> Self {
        Self {
            mean: finite_unit(mean, 0.5),
            uncertainty: finite_unit(uncertainty, 1.0),
            available: true,
            calibrated: true,
        }
    }
}

impl Default for ValueEstimate {
    fn default() -> Self {
        Self::uncalibrated()
    }
}

/// A process-level evaluator. Implementations should score a partial state,
/// not merely judge a completed answer. A remote PRM adapter can implement
/// this trait without coupling the search policy to a specific provider.
#[async_trait::async_trait]
pub trait ProcessRewardModel: Send + Sync {
    /// Score one partial state against the original task. Implementations
    /// must be independently trained/evaluated; do not call the generator
    /// itself and label the result as a PRM.
    async fn evaluate(&self, task: &str, partial_state: &str) -> ValueEstimate;

    /// Low-cardinality source label exposed in the search receipt.
    fn source(&self) -> &'static str;
}

/// Safe fallback when no independently trained PRM is configured.
#[derive(Clone, Copy, Debug, Default)]
pub struct UncalibratedValueModel;

#[async_trait::async_trait]
impl ProcessRewardModel for UncalibratedValueModel {
    async fn evaluate(&self, _task: &str, _partial_state: &str) -> ValueEstimate {
        ValueEstimate::uncalibrated()
    }

    fn source(&self) -> &'static str {
        "uncalibrated_fallback"
    }
}

/// HTTP process-reward adapter. Data egress, documented per the design
/// contract: the task text (at most 8,192 characters) and the partial
/// state text are sent to the configured endpoint. Nothing else leaves
/// the gateway. All requests share one pooled client and one
/// circuit breaker per endpoint (see `crate::adaptive::eval`), so a
/// dead PRM degrades search to uncalibrated values in one round trip
/// instead of one timeout per proposal.
#[derive(Clone)]
pub struct HttpProcessRewardModel {
    eval: std::sync::Arc<crate::adaptive::eval::EvalHttp>,
    endpoint: String,
    bearer_token: Option<String>,
    expected_calibration_id: Option<String>,
    timeout: Duration,
}

/// Task text sent to the PRM endpoint, capped.
const MAX_TASK_CHARS: usize = 8_192;
/// Partial-state text sent to the PRM endpoint, capped so one runaway
/// generation cannot turn a score request into a payload of its own.
const MAX_STATE_CHARS: usize = 16_384;

#[derive(Serialize)]
struct ProcessRewardRequest<'a> {
    protocol: &'static str,
    task: &'a str,
    partial_state: &'a str,
}

#[derive(Deserialize)]
struct ProcessRewardResponse {
    score: f64,
    uncertainty: f64,
    calibration_id: Option<String>,
}

impl HttpProcessRewardModel {
    pub fn new(
        config: &blazar_core::ReasoningPrmConfig,
        eval: std::sync::Arc<crate::adaptive::eval::EvalHttp>,
    ) -> Result<Self, String> {
        if config.url.trim().is_empty() {
            return Err("reasoning_prm.url is empty".into());
        }
        let bearer_token = config
            .api_key_env
            .as_deref()
            .map(std::env::var)
            .transpose()
            .map_err(|_| {
                format!(
                    "reasoning PRM API key environment variable {:?} is not set",
                    config.api_key_env
                )
            })?;
        Ok(Self {
            eval,
            endpoint: config.url.clone(),
            bearer_token,
            expected_calibration_id: config.calibration_id.clone(),
            timeout: Duration::from_millis(config.timeout_ms),
        })
    }
}

#[async_trait::async_trait]
impl ProcessRewardModel for HttpProcessRewardModel {
    async fn evaluate(&self, task: &str, partial_state: &str) -> ValueEstimate {
        let task: String = task.chars().take(MAX_TASK_CHARS).collect();
        let state: String = partial_state.chars().take(MAX_STATE_CHARS).collect();
        let payload = ProcessRewardRequest {
            protocol: "blazar-process-reward-v1",
            task: &task,
            partial_state: &state,
        };
        // Every transport-level failure - refused connection, timeout,
        // non-200, oversized body, open breaker - is one uncalibrated
        // estimate: the PRM abstains, it never fabricates a score.
        let body = match self
            .eval
            .post_json(
                &self.endpoint,
                self.bearer_token.as_deref(),
                self.timeout,
                &payload,
            )
            .await
        {
            Ok(body) => body,
            Err(failure) => {
                tracing::debug!(
                    endpoint = %self.endpoint,
                    reason = failure.as_str(),
                    "reasoning PRM unavailable; using uncalibrated fallback"
                );
                return ValueEstimate::uncalibrated();
            }
        };
        let Ok(result) = serde_json::from_str::<ProcessRewardResponse>(&body) else {
            return ValueEstimate::uncalibrated();
        };
        if !result.score.is_finite()
            || !result.uncertainty.is_finite()
            || !(0.0..=1.0).contains(&result.score)
            || !(0.0..=1.0).contains(&result.uncertainty)
        {
            return ValueEstimate::uncalibrated();
        }
        pin_checked_estimate(
            result.score,
            result.uncertainty,
            result.calibration_id.as_deref(),
            self.expected_calibration_id.as_deref(),
        )
    }

    fn source(&self) -> &'static str {
        "configured_http_prm"
    }
}

/// The estimate for one PRM response. A score counts as calibrated only
/// when the service echoed the configured calibration id; without a
/// configured pin every score stays uncalibrated.
fn pin_checked_estimate(
    score: f64,
    uncertainty: f64,
    returned_calibration_id: Option<&str>,
    expected_calibration_id: Option<&str>,
) -> ValueEstimate {
    if expected_calibration_id.is_some_and(|expected| returned_calibration_id == Some(expected)) {
        ValueEstimate::calibrated(score, uncertainty)
    } else {
        ValueEstimate::new(score, uncertainty)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Verification {
    /// No independent verifier was applicable.
    Unknown,
    /// A deterministic or independently trusted verifier passed.
    Passed,
    /// A hard verifier rejected this state.
    Failed,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NodeStatus {
    Open,
    Expanded,
    Terminal,
    Rejected,
}

#[derive(Clone, Debug)]
pub struct SearchProposal {
    /// The complete partial-state summary after taking this step.
    pub state: String,
    /// An optional final answer. Present only for a terminal proposal.
    pub answer: Option<String>,
    /// Relative proposal prior in [0, 1].
    pub prior: f64,
    /// Process value and uncertainty estimate.
    pub value: ValueEstimate,
    /// Hard-verifier result for terminal proposals, otherwise Unknown.
    pub verification: Verification,
    /// Estimated state tokens charged to the search budget (not provider usage).
    pub estimated_state_tokens: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct SearchConfig {
    pub max_nodes: usize,
    pub max_depth: usize,
    pub max_expansions: usize,
    pub max_tokens: usize,
    pub branch_factor: usize,
    pub exploration: f64,
    pub uncertainty_bonus: f64,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            max_nodes: 64,
            max_depth: 12,
            max_expansions: 48,
            max_tokens: 16_384,
            branch_factor: 4,
            exploration: 1.4,
            uncertainty_bonus: 0.35,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StopReason {
    VerifiedAnswer,
    CorroboratedAnswer,
    ExpansionBudget,
    NodeBudget,
    TokenBudget,
    NoExpandableState,
    DepthLimit,
}

impl StopReason {
    /// Stable receipt label for each way a search can end.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::VerifiedAnswer => "verified_answer",
            Self::CorroboratedAnswer => "corroborated_answer",
            Self::ExpansionBudget => "expansion_budget",
            Self::NodeBudget => "node_budget",
            Self::TokenBudget => "token_budget",
            Self::NoExpandableState => "no_expandable_state",
            Self::DepthLimit => "depth_limit",
        }
    }
}

#[derive(Clone, Debug)]
pub struct SearchNode {
    pub id: usize,
    pub parent: Option<usize>,
    pub depth: usize,
    pub step: String,
    pub state: String,
    pub answer: Option<String>,
    pub prior: f64,
    pub visits: u32,
    pub value: ValueEstimate,
    pub status: NodeStatus,
    pub verification: Verification,
    pub children: Vec<usize>,
    pub estimated_state_tokens: usize,
    value_sum: f64,
}

impl SearchNode {
    fn mean_value(&self) -> f64 {
        if self.visits == 0 {
            self.value.mean
        } else {
            finite_unit(self.value_sum / f64::from(self.visits), self.value.mean)
        }
    }
}

/// Search diagnostics emitted alongside the selected answer.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SearchStats {
    pub nodes: usize,
    pub expansions: usize,
    pub estimated_state_tokens: usize,
    pub max_depth_reached: usize,
    pub verified_terminals: usize,
    /// Terminal answers a second, independent branch also reached.
    pub corroborated_terminals: usize,
    pub rejected_nodes: usize,
    pub duplicate_states: usize,
    pub prm_evaluated_nodes: usize,
    pub prm_calibrated_nodes: usize,
    pub best_value: f64,
    pub best_uncertainty: f64,
}

/// Search tree with PUCT selection, uncertainty bonuses, exact-state
/// duplicate suppression, backpropagation and a token-aware exploration schedule.
#[derive(Clone, Debug)]
pub struct SearchTree {
    config: SearchConfig,
    nodes: Vec<SearchNode>,
    state_index: HashMap<String, usize>,
    expansions: usize,
    tokens: usize,
    max_depth_reached: usize,
    duplicate_state_hits: usize,
    stop_reason: Option<StopReason>,
    /// Virtual-loss bookings for the round in flight, one per node.
    pending_visits: Vec<u32>,
    /// Open leaves already claimed by the round in flight.
    batch: Vec<usize>,
    /// Terminal nodes whose answer an independent branch reproduced.
    corroborated: Vec<bool>,
}

impl SearchTree {
    #[must_use]
    pub fn new(root_state: impl Into<String>, config: SearchConfig) -> Self {
        let root_state = root_state.into();
        let mut state_index = HashMap::new();
        state_index.insert(normalize_state(&root_state), 0);
        Self {
            config: SearchConfig {
                max_nodes: config.max_nodes.max(1),
                max_depth: config.max_depth.max(1),
                max_expansions: config.max_expansions.max(1),
                max_tokens: config.max_tokens.max(1),
                branch_factor: config.branch_factor.clamp(1, 16),
                exploration: config.exploration.max(0.0),
                uncertainty_bonus: config.uncertainty_bonus.max(0.0),
            },
            nodes: vec![SearchNode {
                id: 0,
                parent: None,
                depth: 0,
                step: String::new(),
                state: root_state,
                answer: None,
                prior: 1.0,
                visits: 0,
                value: ValueEstimate::uncalibrated(),
                status: NodeStatus::Open,
                verification: Verification::Unknown,
                children: Vec::new(),
                estimated_state_tokens: 0,
                value_sum: 0.0,
            }],
            state_index,
            expansions: 0,
            tokens: 0,
            max_depth_reached: 0,
            duplicate_state_hits: 0,
            stop_reason: None,
            pending_visits: vec![0],
            batch: Vec::new(),
            corroborated: vec![false],
        }
    }

    #[must_use]
    pub fn nodes(&self) -> &[SearchNode] {
        &self.nodes
    }

    #[must_use]
    pub const fn stop_reason(&self) -> Option<StopReason> {
        self.stop_reason
    }

    #[must_use]
    pub fn remaining_tokens(&self) -> usize {
        self.config.max_tokens.saturating_sub(self.tokens)
    }

    #[must_use]
    pub fn remaining_expansions(&self) -> usize {
        self.config.max_expansions.saturating_sub(self.expansions)
    }

    /// Early search is broad; as the token budget shrinks it narrows branching
    /// and reduces the exploration coefficient, following budget-guided MCTS.
    #[must_use]
    pub fn current_branch_limit(&self) -> usize {
        // Widen before multiplying: (branch_factor - 1) * remaining
        // saturates usize as soon as the token budget is large, which
        // silently collapsed the limit to 2.
        let remaining = u128::try_from(self.remaining_tokens()).unwrap_or(u128::MAX);
        let total = u128::try_from(self.config.max_tokens)
            .unwrap_or(u128::MAX)
            .max(1);
        let extra = u128::try_from(self.config.branch_factor.saturating_sub(1))
            .unwrap_or(u128::MAX)
            .saturating_mul(remaining)
            .div_ceil(total);
        1_usize
            .saturating_add(usize::try_from(extra).unwrap_or(usize::MAX))
            .clamp(1, self.config.branch_factor)
    }

    #[must_use]
    pub fn current_exploration(&self) -> f64 {
        self.config.exploration * (0.25 + 0.75 * self.remaining_fraction())
    }

    fn remaining_fraction(&self) -> f64 {
        // Keep all conversions in an explicit, bounded fixed-point domain:
        // no lossy usize->f64 cast and no dependence on host word size.
        const SCALE: u128 = 1_000_000;
        let remaining = u128::try_from(self.remaining_tokens()).unwrap_or(u128::MAX);
        let total = u128::try_from(self.config.max_tokens)
            .unwrap_or(u128::MAX)
            .max(1);
        let scaled = remaining.saturating_mul(SCALE).div_ceil(total).min(SCALE);
        f64::from(u32::try_from(scaled).unwrap_or(1_000_000)) / 1_000_000.0
    }

    /// Read-only frontier check: true while a node can still be selected.
    #[must_use]
    pub fn has_open_frontier(&self) -> bool {
        self.has_selectable_leaf(0)
    }

    /// True when an open node below the depth limit can still be reached
    /// from `node_id`. An expanded node is only as selectable as its
    /// children, so a subtree whose leaves are all closed, rejected or too
    /// deep counts as closed without anyone having to mark it.
    fn has_selectable_leaf(&self, node_id: usize) -> bool {
        let Some(node) = self.nodes.get(node_id) else {
            return false;
        };
        match node.status {
            NodeStatus::Open => {
                node.depth < self.config.max_depth && !self.batch.contains(&node_id)
            }
            NodeStatus::Expanded => node
                .children
                .iter()
                .any(|child| self.has_selectable_leaf(*child)),
            NodeStatus::Terminal | NodeStatus::Rejected => false,
        }
    }

    /// Select an expandable leaf with PUCT and an uncertainty bonus.
    /// None means the hard search budget is exhausted or all paths are closed.
    /// Read-only: visits change only in `backpropagate`.
    #[must_use]
    pub fn select_leaf(&self) -> Option<usize> {
        if self.budget_stop_reason().is_some() {
            return None;
        }
        self.choose_leaf()
    }

    /// Claim up to `k` distinct open leaves for one parallel round. Each
    /// claim books a virtual visit along its path, so the next claim is
    /// steered to another part of the tree exactly as a completed visit
    /// would have steered it; the first claim is what `select_leaf`
    /// returns. `clear_pending` releases the bookings once the round is
    /// in and the real visits are backed up.
    pub fn select_leaves(&mut self, k: usize) -> Vec<usize> {
        let mut leaves = Vec::new();
        if self.budget_stop_reason().is_some() {
            return leaves;
        }
        while leaves.len() < k {
            let Some(leaf) = self.choose_leaf() else {
                break;
            };
            let mut cursor = Some(leaf);
            while let Some(id) = cursor {
                self.pending_visits[id] = self.pending_visits[id].saturating_add(1);
                cursor = self.nodes[id].parent;
            }
            self.batch.push(leaf);
            leaves.push(leaf);
        }
        leaves
    }

    /// Release the virtual-loss bookings of the round in flight.
    pub fn clear_pending(&mut self) {
        self.pending_visits
            .iter_mut()
            .for_each(|pending| *pending = 0);
        self.batch.clear();
    }

    fn pending_of(&self, node_id: usize) -> u32 {
        self.pending_visits.get(node_id).copied().unwrap_or(0)
    }

    /// The PUCT walk behind `select_leaf` and `select_leaves`: a claimed
    /// leaf counts as visited while its round is in flight.
    fn choose_leaf(&self) -> Option<usize> {
        let mut current = 0usize;
        loop {
            let node = self.nodes.get(current)?;
            let closed = match node.status {
                // A leaf already claimed by the round in flight is a dead
                // end for the next claim, exactly like a closed one.
                NodeStatus::Open
                    if node.depth < self.config.max_depth && !self.batch.contains(&current) =>
                {
                    return Some(current);
                }
                // Open beyond the depth limit, closed and rejected nodes are
                // all dead ends for selection.
                NodeStatus::Open | NodeStatus::Terminal | NodeStatus::Rejected => true,
                NodeStatus::Expanded => {
                    let parent_visits =
                        f64::from(node.visits.saturating_add(self.pending_of(node.id)).max(1))
                            .sqrt();
                    let exploration = self.current_exploration();
                    let selected = node
                        .children
                        .iter()
                        .copied()
                        .filter(|child| self.has_selectable_leaf(*child))
                        .max_by(|left, right| {
                            let left_score = self.puct_score(*left, parent_visits, exploration);
                            let right_score = self.puct_score(*right, parent_visits, exploration);
                            // Ties keep the earliest child, the same direction
                            // `best_answer` resolves ties.
                            left_score
                                .total_cmp(&right_score)
                                .then_with(|| right.cmp(left))
                        });
                    match selected {
                        Some(child) => {
                            current = child;
                            continue;
                        }
                        None => true,
                    }
                }
            };
            if closed {
                // A closed or depth-capped path hands selection back to its
                // parent, the only place a viable sibling can be found.
                current = node.parent?;
            }
        }
    }
    /// Expand one open node. Byte-identical states are suppressed; this is
    /// duplicate detection, not a shared-node transposition DAG.
    ///
    /// Proposals are ranked by priority and capped to the current branch
    /// limit before insertion, so the returned ids follow priority order,
    /// not the caller's order. A proposal that no longer fits the token
    /// budget is skipped: a smaller one further down the list may still fit.
    pub fn expand(
        &mut self,
        parent_id: usize,
        mut proposals: Vec<SearchProposal>,
    ) -> Result<Vec<usize>, &'static str> {
        if let Some(reason) = self.budget_stop_reason() {
            self.stop_reason = Some(reason);
            return Err("search budget exhausted");
        }
        let parent = self.nodes.get(parent_id).ok_or("parent node not found")?;
        if parent.status != NodeStatus::Open {
            return Err("only open nodes can be expanded");
        }
        if parent.depth >= self.config.max_depth {
            self.nodes[parent_id].status = NodeStatus::Terminal;
            self.stop_reason = Some(StopReason::DepthLimit);
            return Err("maximum search depth reached");
        }

        proposals.retain(|proposal| !proposal.state.trim().is_empty());
        proposals
            .sort_by(|left, right| proposal_priority(right).total_cmp(&proposal_priority(left)));
        proposals.truncate(self.current_branch_limit());

        let parent_depth = parent.depth;
        let mut created = Vec::new();
        let mut skipped_for_tokens = false;
        for proposal in proposals {
            if self.nodes.len() >= self.config.max_nodes {
                self.stop_reason = Some(StopReason::NodeBudget);
                break;
            }
            if proposal.estimated_state_tokens > self.remaining_tokens() {
                skipped_for_tokens = true;
                continue;
            }
            let normalized_state = normalize_state(&proposal.state);
            if self.state_index.contains_key(&normalized_state) {
                self.duplicate_state_hits = self.duplicate_state_hits.saturating_add(1);
                continue;
            }
            let id = self.nodes.len();
            let depth = parent_depth.saturating_add(1);
            let value = sanitize_estimate(proposal.value);
            let status = if proposal.verification == Verification::Failed {
                NodeStatus::Rejected
            } else if proposal.answer.is_some() || proposal.verification == Verification::Passed {
                NodeStatus::Terminal
            } else {
                NodeStatus::Open
            };
            self.tokens = self.tokens.saturating_add(proposal.estimated_state_tokens);
            // The node starts unvisited. The backup below is the only thing
            // that adds a visit and a value, so a node's mean is exactly the
            // value backed up for it, never that value counted twice.
            self.nodes.push(SearchNode {
                id,
                parent: Some(parent_id),
                depth,
                step: proposal.state.clone(),
                state: proposal.state.clone(),
                answer: proposal.answer,
                prior: finite_unit(proposal.prior, 0.0),
                visits: 0,
                value,
                status,
                verification: proposal.verification,
                children: Vec::new(),
                estimated_state_tokens: proposal.estimated_state_tokens,
                value_sum: 0.0,
            });
            self.state_index.insert(normalized_state, id);
            self.pending_visits.push(0);
            self.corroborated.push(false);
            self.nodes[parent_id].children.push(id);
            self.max_depth_reached = self.max_depth_reached.max(depth);
            if status == NodeStatus::Terminal && proposal.verification == Verification::Passed {
                self.backpropagate(id, 1.0);
            } else {
                self.backpropagate(id, value.mean);
            }
            created.push(id);
        }
        self.nodes[parent_id].status = NodeStatus::Expanded;
        self.expansions = self.expansions.saturating_add(1);
        if created.is_empty() && skipped_for_tokens {
            self.stop_reason = Some(StopReason::TokenBudget);
        }
        if created.is_empty() && self.nodes[parent_id].children.is_empty() {
            self.nodes[parent_id].status = NodeStatus::Rejected;
            self.stop_reason
                .get_or_insert(StopReason::NoExpandableState);
        }
        Ok(created)
    }

    /// Return the best verified terminal answer, or the strongest unverified
    /// terminal if no hard verifier applies. Unverified answers remain explicit.
    #[must_use]
    pub fn best_answer(&self) -> Option<(usize, &str, Verification)> {
        self.nodes
            .iter()
            .filter(|node| node.answer.is_some() && node.status != NodeStatus::Rejected)
            .max_by(|left, right| {
                answer_priority(left)
                    .total_cmp(&answer_priority(right))
                    // Stable ties retain the earliest generated candidate.
                    .then_with(|| right.id.cmp(&left.id))
            })
            .and_then(|node| {
                node.answer
                    .as_deref()
                    .map(|answer| (node.id, answer, node.verification))
            })
    }

    #[must_use]
    pub fn stats(&self) -> SearchStats {
        let verified_terminals = self
            .nodes
            .iter()
            .filter(|node| {
                node.status == NodeStatus::Terminal && node.verification == Verification::Passed
            })
            .count();
        let rejected_nodes = self
            .nodes
            .iter()
            .filter(|node| node.status == NodeStatus::Rejected)
            .count();
        let prm_evaluated_nodes = self
            .nodes
            .iter()
            .filter(|node| node.value.available)
            .count();
        let prm_calibrated_nodes = self
            .nodes
            .iter()
            .filter(|node| node.value.calibrated)
            .count();
        let corroborated_terminals = self.corroborated.iter().filter(|flag| **flag).count();
        let best = self.best_answer().and_then(|(id, _, _)| self.nodes.get(id));
        SearchStats {
            nodes: self.nodes.len(),
            expansions: self.expansions,
            estimated_state_tokens: self.tokens,
            max_depth_reached: self.max_depth_reached,
            verified_terminals,
            corroborated_terminals,
            rejected_nodes,
            duplicate_states: self.duplicate_state_hits,
            prm_evaluated_nodes,
            prm_calibrated_nodes,
            best_value: best.map_or(0.0, SearchNode::mean_value),
            best_uncertainty: best.map_or(1.0, |node| node.value.uncertainty),
        }
    }

    /// The reason the search ended, resolved from the tree's end state and
    /// recorded as its stop reason.
    pub fn finish(&mut self) -> StopReason {
        let reason = if self.nodes.iter().any(|node| {
            node.status == NodeStatus::Terminal && node.verification == Verification::Passed
        }) {
            StopReason::VerifiedAnswer
        } else if self.best_is_corroborated() {
            StopReason::CorroboratedAnswer
        } else if let Some(budget) = self.budget_stop_reason() {
            budget
        } else if self.is_depth_limited() {
            StopReason::DepthLimit
        } else {
            // A recorded reason explains a closed frontier better than the
            // generic fallback: an expansion where nothing fit the token
            // budget leaves no other trace in the tree.
            self.stop_reason.unwrap_or(StopReason::NoExpandableState)
        };
        self.stop_reason = Some(reason);
        reason
    }

    /// True when open nodes remain but every one of them sits at the depth
    /// limit, i.e. the depth cap is what closed the frontier.
    fn is_depth_limited(&self) -> bool {
        !self.has_open_frontier()
            && self
                .nodes
                .iter()
                .any(|node| node.status == NodeStatus::Open)
    }

    fn puct_score(&self, node_id: usize, parent_visits: f64, exploration: f64) -> f64 {
        let Some(node) = self.nodes.get(node_id) else {
            return f64::NEG_INFINITY;
        };
        if node.status == NodeStatus::Rejected {
            return f64::NEG_INFINITY;
        }
        // A claim from the round in flight counts as a visit that scored
        // nothing yet: the pessimism is what keeps parallel claims apart.
        let visits = node.visits.saturating_add(self.pending_of(node_id));
        let q = if visits == 0 {
            node.value.mean
        } else {
            finite_unit(node.value_sum / f64::from(visits), node.value.mean)
        };
        let u = exploration * node.prior * parent_visits / (1.0 + f64::from(visits));
        let uncertainty = self.config.uncertainty_bonus * node.value.uncertainty
            / (1.0 + f64::from(visits)).sqrt();
        q + u + uncertainty
    }

    fn backpropagate(&mut self, node_id: usize, value: f64) {
        let value = finite_unit(value, 0.5);
        let mut cursor = Some(node_id);
        while let Some(id) = cursor {
            let Some(node) = self.nodes.get_mut(id) else {
                break;
            };
            node.visits = node.visits.saturating_add(1);
            node.value_sum += value;
            cursor = node.parent;
        }
    }

    /// Give every terminal whose answer a second, independent branch also
    /// reached the reward a passing verifier gives. Two different parents
    /// converging on one answer is self-consistency evidence: weaker than
    /// a verifier verdict, which still outranks it in `best_answer`, and
    /// the signal that lets a search without a verifier stop early
    /// instead of spending its whole budget. Once per node.
    /// Returns how many terminal nodes stand corroborated.
    pub fn apply_corroboration(&mut self) -> usize {
        let mut groups: HashMap<String, Vec<usize>> = HashMap::new();
        for node in &self.nodes {
            if node.status == NodeStatus::Terminal
                && let Some(answer) = node.answer.as_deref()
            {
                groups
                    .entry(normalize_answer(answer))
                    .or_default()
                    .push(node.id);
            }
        }
        let mut to_back = Vec::new();
        for ids in groups.into_values() {
            let independent = ids.iter().any(|left| {
                ids.iter().any(|right| {
                    right != left && self.nodes[*right].parent != self.nodes[*left].parent
                })
            });
            if independent {
                to_back.extend(ids.into_iter().filter(|id| !self.corroborated[*id]));
            }
        }
        for id in to_back {
            self.corroborated[id] = true;
            self.backpropagate(id, 1.0);
        }
        self.corroborated.iter().filter(|flag| **flag).count()
    }

    /// True when the answer `best_answer` would return was reached from
    /// more than one parent: further search would spend budget without
    /// adding independent evidence for or against it.
    #[must_use]
    pub fn best_is_corroborated(&self) -> bool {
        self.best_answer()
            .is_some_and(|(id, _, _)| self.corroborated.get(id).copied().unwrap_or(false))
    }

    /// Revalue the tree on agreement evidence: the share of independent
    /// terminal answers that agree, as a Beta(1, 1) posterior mean.
    /// Agreement across parents is an outcome - branches that never
    /// shared a prefix reached the same answer - so it may rank where a
    /// single generation's confidence may not. Nothing changes until two
    /// independent terminal answers exist. Returns how many terminal
    /// nodes were valued.
    pub fn refresh_values(&mut self) -> usize {
        let distinct_parents = |ids: &[usize]| -> usize {
            let mut parents: Vec<usize> =
                ids.iter().filter_map(|id| self.nodes[*id].parent).collect();
            parents.sort_unstable();
            parents.dedup();
            parents.len()
        };
        // (members, agreeing parents) per answer group, plus the number
        // of independent terminal answers overall; gathered before any
        // node is written.
        let estimates: Vec<(Vec<usize>, usize)> = {
            let mut groups: HashMap<String, Vec<usize>> = HashMap::new();
            for node in &self.nodes {
                if node.status == NodeStatus::Terminal
                    && let Some(answer) = node.answer.as_deref()
                {
                    groups
                        .entry(normalize_answer(answer))
                        .or_default()
                        .push(node.id);
                }
            }
            groups
                .into_values()
                .map(|ids| {
                    let agree = distinct_parents(&ids);
                    (ids, agree)
                })
                .collect()
        };
        let independent: usize = estimates.iter().map(|(_, agree)| agree).sum();
        if independent < 2 {
            return 0;
        }
        // Parent counts are node counts, far below u32::MAX; the saturating
        // conversion keeps the Laplace arithmetic exact where a cast would
        // not be.
        let count = |value: usize| f64::from(u32::try_from(value).unwrap_or(u32::MAX));
        let mut valued = 0usize;
        for (ids, agree) in &estimates {
            let n = count(independent);
            let mean = (count(*agree) + 1.0) / (n + 2.0);
            let uncertainty = (2.0 * (mean * (1.0 - mean) / (n + 2.0)).sqrt()).min(1.0);
            for id in ids {
                let node = &mut self.nodes[*id];
                node.value = ValueEstimate::calibrated(mean, uncertainty);
                node.value_sum = mean * f64::from(node.visits);
                valued += 1;
            }
        }
        // Internal nodes take their children's visit-weighted agreement;
        // children always carry higher ids, so one descending pass is a
        // full bottom-up sweep.
        for id in (0..self.nodes.len()).rev() {
            let children = self.nodes[id].children.clone();
            if children.is_empty() {
                continue;
            }
            let (weight, total, spread) = children.iter().fold(
                (0.0f64, 0.0f64, 0.0f64),
                |(weight, total, spread), child| {
                    let node = &self.nodes[*child];
                    let visits = f64::from(node.visits.max(1));
                    (
                        weight + visits,
                        total + visits * node.mean_value(),
                        spread.max(node.value.uncertainty),
                    )
                },
            );
            let mean = finite_unit(total / weight, 0.5);
            let node = &mut self.nodes[id];
            node.value = ValueEstimate::calibrated(mean, spread);
            node.value_sum = mean * f64::from(node.visits);
        }
        valued
    }

    fn budget_stop_reason(&self) -> Option<StopReason> {
        if self.expansions >= self.config.max_expansions {
            Some(StopReason::ExpansionBudget)
        } else if self.nodes.len() >= self.config.max_nodes {
            Some(StopReason::NodeBudget)
        } else if self.tokens >= self.config.max_tokens {
            Some(StopReason::TokenBudget)
        } else {
            None
        }
    }
}

/// Proposal priority used to cap branch width before insertion.
#[must_use]
pub fn proposal_priority(proposal: &SearchProposal) -> f64 {
    let estimate = sanitize_estimate(proposal.value);
    let verifier_bonus = match proposal.verification {
        Verification::Passed => 2.0,
        Verification::Failed => -2.0,
        Verification::Unknown => 0.0,
    };
    finite_unit(proposal.prior, 0.0) * 0.15 + estimate.mean + verifier_bonus
        - estimate.uncertainty * 0.1
}

fn answer_priority(node: &SearchNode) -> f64 {
    let hard = match node.verification {
        Verification::Passed => 2.0,
        Verification::Unknown => 0.0,
        Verification::Failed => -2.0,
    };
    hard + node.mean_value() + finite_unit(node.prior, 0.0) * 0.15 - node.value.uncertainty * 0.1
}

fn sanitize_estimate(estimate: ValueEstimate) -> ValueEstimate {
    let calibrated = estimate.calibrated && estimate.available;
    ValueEstimate {
        // An uncalibrated score is not a usable reward. Keep the observation
        // available for diagnostics, but make it neutral and maximally uncertain
        // so it cannot influence pruning, PUCT value backups or final ranking.
        mean: if calibrated {
            finite_unit(estimate.mean, 0.5)
        } else {
            0.5
        },
        uncertainty: if calibrated {
            finite_unit(estimate.uncertainty, 1.0)
        } else {
            1.0
        },
        available: estimate.available,
        calibrated,
    }
}

fn finite_unit(value: f64, fallback: f64) -> f64 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        fallback
    }
}

/// Answer identity for corroboration: whitespace, letter case, wrapping
/// quotes and a code fence (with its language tag) never distinguish two
/// answers.
fn normalize_answer(answer: &str) -> String {
    let trimmed = answer.trim();
    let unfenced = trimmed
        .strip_prefix("```")
        .and_then(|rest| rest.strip_suffix("```"))
        .map_or(trimmed, |body| {
            let body = body.trim();
            let ungated = body
                .split_once('\n')
                .filter(|(tag, _)| {
                    !tag.trim().is_empty() && tag.trim().chars().all(char::is_alphanumeric)
                })
                .map_or(body, |(_, rest)| rest);
            ungated.trim()
        });
    let unquoted = unfenced
        .strip_prefix('"')
        .and_then(|rest| rest.strip_suffix('"'))
        .unwrap_or(unfenced)
        .trim();
    let mut folded = String::with_capacity(unquoted.len());
    let mut space = false;
    for ch in unquoted.chars() {
        if ch.is_whitespace() {
            space = true;
            continue;
        }
        if space && !folded.is_empty() {
            folded.push(' ');
        }
        space = false;
        folded.extend(ch.to_lowercase());
    }
    folded
}

fn normalize_state(state: &str) -> String {
    // Text normalization can change code, identifiers, string literals or
    // indentation-sensitive languages. Use exact state identity until a
    // task-specific canonicalizer can prove semantic equivalence.
    state.to_string()
}

#[cfg(test)]
mod tests {
    #![allow(non_snake_case)]
    use super::*;

    fn proposal(state: &str, value: f64, uncertainty: f64, prior: f64) -> SearchProposal {
        SearchProposal {
            state: state.to_string(),
            answer: None,
            prior,
            value: ValueEstimate::calibrated(value, uncertainty),
            verification: Verification::Unknown,
            estimated_state_tokens: 4,
        }
    }

    /// Locate a node by its state text. Expansion inserts proposals in
    /// priority order, so a node's id never follows the input order.
    fn node_by_state<'a>(tree: &'a SearchTree, state: &str) -> &'a SearchNode {
        tree.nodes()
            .iter()
            .find(|node| node.state == state)
            .unwrap_or_else(|| panic!("the search must contain a node for {state:?}"))
    }

    #[test]
    fn unit__puct__expands_distinct_high_value_branches() {
        let mut tree = SearchTree::new(
            "root",
            SearchConfig {
                max_nodes: 8,
                max_depth: 4,
                max_expansions: 6,
                max_tokens: 100,
                branch_factor: 3,
                ..SearchConfig::default()
            },
        );
        let ids = tree
            .expand(
                0,
                vec![
                    proposal("branch-a", 0.9, 0.1, 0.8),
                    proposal("branch-b", 0.7, 0.2, 0.5),
                    proposal("branch-c", 0.4, 0.8, 0.2),
                ],
            )
            .unwrap();
        assert_eq!(ids.len(), 3);
        assert!(tree.select_leaf().is_some());
        assert_eq!(tree.stats().nodes, 4);
    }

    /// A finished proposal: it carries the answer a branch ended on.
    fn terminal(state: &str, answer: &str, prior: f64) -> SearchProposal {
        SearchProposal {
            state: state.to_string(),
            answer: Some(answer.to_string()),
            prior,
            value: ValueEstimate::calibrated(0.5, 0.5),
            verification: Verification::Unknown,
            estimated_state_tokens: 4,
        }
    }

    #[test]
    fn unit__parallel_selection__books_distinct_leaves_and_clears_to_the_first_pick() {
        let mut tree = SearchTree::new(
            "root",
            SearchConfig {
                max_nodes: 16,
                max_depth: 4,
                max_expansions: 8,
                max_tokens: 400,
                branch_factor: 4,
                ..SearchConfig::default()
            },
        );
        tree.expand(
            0,
            vec![
                proposal("a", 0.9, 0.1, 0.9),
                proposal("b", 0.8, 0.1, 0.6),
                proposal("c", 0.7, 0.1, 0.3),
            ],
        )
        .unwrap();
        let first = tree.select_leaf().expect("an open leaf");
        let batch = tree.select_leaves(3);
        assert_eq!(batch.len(), 3, "three open leaves, three claims");
        let mut unique = batch.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), 3, "a round never claims one leaf twice");
        assert_eq!(
            batch[0], first,
            "the first claim of a round is the sequential pick"
        );
        assert!(
            tree.select_leaves(3).is_empty(),
            "every leaf is claimed by the round in flight"
        );
        tree.clear_pending();
        assert_eq!(
            tree.select_leaf(),
            Some(first),
            "clearing the round restores the sequential pick"
        );
    }

    #[test]
    fn unit__parallel_selection__a_lone_root_is_claimed_once_however_wide_the_round() {
        let mut tree = SearchTree::new("root", SearchConfig::default());
        let claimed = tree.select_leaves(4);
        assert_eq!(
            claimed,
            vec![0],
            "one open leaf feeds one expansion; a round never claims it twice"
        );
        tree.clear_pending();
        assert_eq!(
            tree.select_leaf(),
            Some(0),
            "the released booking hands the root back"
        );
    }

    /// Cross-branch agreement is outcome evidence the tree owns: two
    /// branches reaching one answer outrank a lone dissenter, and the
    /// parent's Q follows its children.
    #[test]
    fn unit__refresh_values__agreement_ranks_terminal_answers() {
        let mut tree = SearchTree::new("root", SearchConfig::default());
        tree.expand(
            0,
            vec![
                proposal("a", 0.5, 1.0, 0.5),
                proposal("b", 0.5, 1.0, 0.5),
                proposal("c", 0.5, 1.0, 0.5),
            ],
        )
        .unwrap();
        let a = node_by_state(&tree, "a").id;
        let b = node_by_state(&tree, "b").id;
        let c = node_by_state(&tree, "c").id;
        tree.expand(a, vec![terminal("a1", "42", 0.9)]).unwrap();
        tree.expand(b, vec![terminal("b1", "  42 ", 0.9)]).unwrap();
        tree.expand(c, vec![terminal("c1", "7", 0.9)]).unwrap();

        let valued = tree.refresh_values();
        assert_eq!(valued, 3, "every terminal answer gets an estimate");
        let agreed = node_by_state(&tree, "a1").value;
        let dissenter = node_by_state(&tree, "c1").value;
        assert!(agreed.calibrated, "agreement is measured, not assumed");
        assert!(
            agreed.mean > 0.5 && agreed.mean > dissenter.mean,
            "agreed {agreed:?} must outrank the dissenter {dissenter:?}",
        );
        assert!(
            tree.nodes()[0].mean_value() > 0.5,
            "the parent's value follows its branches"
        );

        let mut lone = SearchTree::new("root", SearchConfig::default());
        lone.expand(0, vec![terminal("only", "42", 0.9)]).unwrap();
        assert_eq!(
            lone.refresh_values(),
            0,
            "one answer has nothing to agree with"
        );
        assert_eq!(node_by_state(&lone, "only").value.mean, 0.5);
    }

    #[test]
    fn unit__parallel_selection__a_leaf_in_flight_does_not_draw_a_second_round() {
        let mut tree = SearchTree::new("root", SearchConfig::default());
        tree.expand(
            0,
            vec![proposal("a", 0.9, 0.1, 0.9), proposal("b", 0.8, 0.1, 0.5)],
        )
        .unwrap();
        assert_eq!(tree.select_leaves(1), vec![node_by_state(&tree, "a").id]);
        assert_eq!(
            tree.select_leaves(1),
            vec![node_by_state(&tree, "b").id],
            "the claimed leaf must not be claimed again while its round is in flight"
        );
    }

    #[test]
    fn unit__corroboration__independent_branches_back_a_reward_once() {
        let mut tree = SearchTree::new("root", SearchConfig::default());
        tree.expand(
            0,
            vec![
                proposal("path-a", 0.8, 0.2, 0.6),
                proposal("path-b", 0.7, 0.2, 0.4),
            ],
        )
        .unwrap();
        let a = node_by_state(&tree, "path-a").id;
        let b = node_by_state(&tree, "path-b").id;
        tree.expand(
            a,
            vec![
                terminal("a-answer", "  Paris ", 0.9),
                terminal("a-duplicate", "paris", 0.5),
            ],
        )
        .unwrap();
        assert_eq!(
            tree.apply_corroboration(),
            0,
            "two terminals of one parent are one witness, not two"
        );
        tree.expand(b, vec![terminal("b-answer", "\"PARIS\"", 0.9)])
            .unwrap();
        assert_eq!(
            tree.apply_corroboration(),
            3,
            "every terminal of the agreeing group stands corroborated"
        );
        let visits = (
            tree.nodes()[a].visits,
            tree.nodes()[b].visits,
            tree.nodes()[0].visits,
        );
        assert_eq!(
            tree.apply_corroboration(),
            3,
            "a second pass still counts the group"
        );
        assert_eq!(
            (
                tree.nodes()[a].visits,
                tree.nodes()[b].visits,
                tree.nodes()[0].visits,
            ),
            visits,
            "but never backs the reward up twice"
        );
        assert_eq!(tree.stats().corroborated_terminals, 3);
        assert!(tree.best_is_corroborated());
        assert_eq!(tree.finish(), StopReason::CorroboratedAnswer);
    }

    #[test]
    fn unit__corroboration__normalization_folds_fences_quotes_case_and_whitespace() {
        assert_eq!(normalize_answer("```json\n{\"a\": 1}\n```"), "{\"a\": 1}");
        assert_eq!(
            normalize_answer("  The   answer\n is 42. "),
            "the answer is 42."
        );
        assert_eq!(normalize_answer("\"42\""), "42");
        assert_ne!(normalize_answer("42"), normalize_answer("43"));
    }

    #[test]
    fn unit__state_deduplication__suppresses_only_identical_states() {
        let mut tree = SearchTree::new("root", SearchConfig::default());
        let ids = tree
            .expand(
                0,
                vec![
                    proposal("same partial state", 0.6, 0.2, 0.5),
                    proposal("same partial state", 0.7, 0.1, 0.7),
                ],
            )
            .unwrap();
        assert_eq!(ids.len(), 1);
        assert_eq!(tree.stats().duplicate_states, 1);
    }

    #[test]
    fn unit__state_deduplication__preserves_case_and_whitespace() {
        let mut tree = SearchTree::new("root", SearchConfig::default());
        let ids = tree
            .expand(
                0,
                vec![
                    proposal("let value = \\\"A\\\";", 0.6, 0.2, 0.5),
                    proposal("let value = \\\"a\\\";", 0.6, 0.2, 0.5),
                    proposal("    let value = \\\"A\\\";", 0.6, 0.2, 0.5),
                ],
            )
            .unwrap();
        assert_eq!(ids.len(), 3);
        assert_eq!(tree.stats().duplicate_states, 0);
    }

    #[test]
    fn unit__uncalibrated_reward__cannot_change_candidate_selection() {
        let mut tree = SearchTree::new("root", SearchConfig::default());
        tree.expand(
            0,
            vec![
                SearchProposal {
                    state: "high uncalibrated score".into(),
                    answer: Some("untrusted-high".into()),
                    prior: 0.2,
                    value: ValueEstimate::new(0.99, 0.0),
                    verification: Verification::Unknown,
                    estimated_state_tokens: 4,
                },
                SearchProposal {
                    state: "low uncalibrated score".into(),
                    answer: Some("prior-preferred".into()),
                    prior: 0.8,
                    value: ValueEstimate::new(0.01, 0.0),
                    verification: Verification::Unknown,
                    estimated_state_tokens: 4,
                },
            ],
        )
        .unwrap();
        assert_eq!(tree.best_answer().unwrap().1, "prior-preferred");
        assert!((tree.nodes()[1].value.mean - 0.5).abs() < 1e-9);
        assert!((tree.nodes()[2].value.mean - 0.5).abs() < 1e-9);
        assert!((tree.nodes()[1].value.uncertainty - 1.0).abs() < 1e-9);
    }

    #[test]
    fn unit__frontier_check__does_not_mutate_visits() {
        let mut tree = SearchTree::new("root", SearchConfig::default());
        tree.expand(0, vec![proposal("open", 0.7, 0.2, 0.7)])
            .unwrap();
        let before = tree.nodes()[1].visits;
        assert!(tree.has_open_frontier());
        assert_eq!(tree.nodes()[1].visits, before);
    }

    #[test]
    fn unit__puct__backtracks_from_exhausted_subtree_to_open_sibling() {
        let mut tree = SearchTree::new("root", SearchConfig::default());
        let branches = tree
            .expand(
                0,
                vec![
                    proposal("promising branch", 0.95, 0.1, 0.95),
                    proposal("alternative branch", 0.45, 0.2, 0.45),
                ],
            )
            .unwrap();
        let promising = branches[0];
        let alternative = branches[1];
        tree.expand(
            promising,
            vec![SearchProposal {
                state: "closed final answer".into(),
                answer: Some("done".into()),
                prior: 1.0,
                value: ValueEstimate::new(0.5, 1.0),
                verification: Verification::Unknown,
                estimated_state_tokens: 4,
            }],
        )
        .unwrap();

        // The higher-priority subtree is terminal; selection must backtrack
        // to the still-open sibling instead of terminating the whole search.
        assert_eq!(tree.select_leaf(), Some(alternative));
    }

    #[test]
    fn unit__candidate_ties__retain_first_candidate_deterministically() {
        let mut tree = SearchTree::new("root", SearchConfig::default());
        tree.expand(
            0,
            vec![
                SearchProposal {
                    state: "first candidate".into(),
                    answer: Some("first".into()),
                    prior: 0.5,
                    value: ValueEstimate::uncalibrated(),
                    verification: Verification::Unknown,
                    estimated_state_tokens: 4,
                },
                SearchProposal {
                    state: "second candidate".into(),
                    answer: Some("second".into()),
                    prior: 0.5,
                    value: ValueEstimate::uncalibrated(),
                    verification: Verification::Unknown,
                    estimated_state_tokens: 4,
                },
            ],
        )
        .unwrap();
        assert_eq!(tree.best_answer().unwrap().1, "first");
    }

    #[test]
    fn unit__hard_verifier__passed_terminal_outranks_higher_unverified_value() {
        let mut tree = SearchTree::new("root", SearchConfig::default());
        tree.expand(
            0,
            vec![
                SearchProposal {
                    state: "unverified branch".into(),
                    answer: Some("plausible".into()),
                    prior: 1.0,
                    value: ValueEstimate::calibrated(0.99, 0.05),
                    verification: Verification::Unknown,
                    estimated_state_tokens: 4,
                },
                SearchProposal {
                    state: "verified branch".into(),
                    answer: Some("correct".into()),
                    prior: 0.5,
                    value: ValueEstimate::calibrated(0.5, 0.2),
                    verification: Verification::Passed,
                    estimated_state_tokens: 4,
                },
            ],
        )
        .unwrap();
        assert_eq!(tree.best_answer().unwrap().1, "correct");
        assert_eq!(tree.finish(), StopReason::VerifiedAnswer);
    }

    #[test]
    fn unit__branch_limit__uses_integer_budget_ratio_without_overflow() {
        let tree = SearchTree::new(
            "root",
            SearchConfig {
                max_tokens: usize::MAX,
                branch_factor: 4,
                ..SearchConfig::default()
            },
        );
        assert_eq!(tree.current_branch_limit(), 4);
        assert!(tree.current_exploration().is_finite());
    }

    #[test]
    fn unit__budget_schedule__narrows_exploration_as_tokens_deplete() {
        let mut tree = SearchTree::new(
            "root",
            SearchConfig {
                max_tokens: 100,
                branch_factor: 4,
                ..SearchConfig::default()
            },
        );
        let initial_branch = tree.current_branch_limit();
        let initial_exploration = tree.current_exploration();
        tree.expand(
            0,
            vec![
                proposal("a", 0.9, 0.1, 0.8),
                proposal("b", 0.8, 0.1, 0.6),
                proposal("c", 0.7, 0.1, 0.4),
                proposal("d", 0.6, 0.1, 0.2),
            ],
        )
        .unwrap();
        let leaf = tree.select_leaf().unwrap();
        tree.expand(
            leaf,
            vec![proposal("a1", 0.7, 0.1, 0.5), proposal("a2", 0.6, 0.1, 0.3)],
        )
        .unwrap();
        assert!(tree.remaining_tokens() < 100);
        assert!(tree.current_exploration() < initial_exploration);
        assert!(tree.current_branch_limit() <= initial_branch);
    }

    #[test]
    fn unit__process_value__sanitizes_nan_and_unbounded_scores() {
        let estimate = ValueEstimate::new(f64::NAN, 2.0);
        assert!((estimate.mean - 0.5).abs() < 1e-9);
        assert!((estimate.uncertainty - 1.0).abs() < 1e-9);
        assert!(!estimate.calibrated);
    }

    #[test]
    fn unit__failed_branches__are_never_selected() {
        let mut tree = SearchTree::new("root", SearchConfig::default());
        let ids = tree
            .expand(
                0,
                vec![
                    SearchProposal {
                        verification: Verification::Failed,
                        ..proposal("bad", 1.0, 0.0, 1.0)
                    },
                    proposal("good", 0.5, 0.2, 0.5),
                ],
            )
            .unwrap();
        // The failed branch's verifier penalty ranks it last, so it is
        // inserted after the good one and the ids do not follow the input
        // order.
        assert_eq!(ids.len(), 2);
        assert_eq!(node_by_state(&tree, "good").id, ids[0]);
        assert_eq!(node_by_state(&tree, "bad").id, ids[1]);
        assert_eq!(node_by_state(&tree, "bad").status, NodeStatus::Rejected);
        assert_eq!(node_by_state(&tree, "good").status, NodeStatus::Open);
        assert_eq!(tree.select_leaf(), Some(node_by_state(&tree, "good").id));
    }

    #[test]
    fn unit__branch_limit__follows_the_remaining_token_ratio() {
        let mut tree = SearchTree::new(
            "root",
            SearchConfig {
                max_tokens: 100,
                branch_factor: 4,
                ..SearchConfig::default()
            },
        );
        // Full budget: 1 + ceil(3 * 100 / 100).
        assert_eq!(tree.current_branch_limit(), 4);
        tree.expand(
            0,
            vec![SearchProposal {
                estimated_state_tokens: 76,
                ..proposal("wide state", 0.6, 0.2, 0.5)
            }],
        )
        .unwrap();
        // 24 of 100 tokens remain: 1 + ceil(3 * 24 / 100).
        assert_eq!(tree.current_branch_limit(), 2);
        tree.expand(
            1,
            vec![SearchProposal {
                estimated_state_tokens: 24,
                ..proposal("last affordable state", 0.6, 0.2, 0.5)
            }],
        )
        .unwrap();
        assert_eq!(tree.current_branch_limit(), 1);
    }

    #[test]
    fn unit__visit_accounting__node_mean_is_its_backed_up_value_counted_once() {
        let mut tree = SearchTree::new("root", SearchConfig::default());
        tree.expand(0, vec![proposal("single branch", 0.3, 0.2, 0.5)])
            .unwrap();
        let node = &tree.nodes()[1];
        assert_eq!(node.visits, 1);
        assert!((node.mean_value() - 0.3).abs() < 1e-9);
    }

    #[test]
    fn unit__visit_accounting__root_mean_averages_its_backed_up_children() {
        let mut tree = SearchTree::new("root", SearchConfig::default());
        tree.expand(
            0,
            vec![
                proposal("low", 0.2, 0.1, 0.5),
                proposal("middle", 0.5, 0.1, 0.5),
                proposal("high", 0.9, 0.1, 0.5),
            ],
        )
        .unwrap();
        let root = &tree.nodes()[0];
        assert_eq!(root.visits, 3);
        assert!((root.mean_value() - (0.2 + 0.5 + 0.9) / 3.0).abs() < 1e-9);
        for (state, backed_up) in [("low", 0.2), ("middle", 0.5), ("high", 0.9)] {
            let node = node_by_state(&tree, state);
            assert_eq!(node.visits, 1, "{state}");
            assert!(
                (node.mean_value() - backed_up).abs() < 1e-9,
                "{state} mean {} vs backed-up {backed_up}",
                node.mean_value()
            );
        }
    }

    #[test]
    fn unit__visit_accounting__unvisited_node_reports_its_prior_value() {
        let tree = SearchTree::new("root", SearchConfig::default());
        let root = &tree.nodes()[0];
        assert_eq!(root.visits, 0);
        assert!((root.mean_value() - 0.5).abs() < 1e-9);
        assert!((root.mean_value() - root.value.mean).abs() < 1e-9);
    }

    #[test]
    fn unit__selection__leaves_visit_counts_untouched() {
        let mut tree = SearchTree::new("root", SearchConfig::default());
        tree.expand(0, vec![proposal("open", 0.7, 0.2, 0.7)])
            .unwrap();
        let before: Vec<u32> = tree.nodes().iter().map(|node| node.visits).collect();
        assert_eq!(tree.select_leaf(), Some(1));
        assert_eq!(tree.select_leaf(), Some(1));
        let after: Vec<u32> = tree.nodes().iter().map(|node| node.visits).collect();
        assert_eq!(after, before);
    }

    #[test]
    fn unit__selection_ties__prefer_the_earliest_child() {
        let mut tree = SearchTree::new("root", SearchConfig::default());
        tree.expand(
            0,
            vec![
                proposal("tied A", 0.6, 0.2, 0.5),
                proposal("not tied", 0.6, 0.1, 0.5),
                proposal("tied B", 0.6, 0.2, 0.5),
            ],
        )
        .unwrap();
        // Priority ranks the two uncertain branches after the less
        // uncertain one, while their PUCT scores both beat it: the tie is
        // between nodes 2 and 3 and must resolve to the earlier one.
        assert_eq!(tree.select_leaf(), Some(2));
    }

    #[test]
    fn unit__token_budget__oversized_proposal_is_skipped_not_fatal() {
        let mut tree = SearchTree::new(
            "root",
            SearchConfig {
                max_tokens: 8,
                ..SearchConfig::default()
            },
        );
        let ids = tree
            .expand(
                0,
                vec![
                    SearchProposal {
                        estimated_state_tokens: 16,
                        ..proposal("larger than the whole budget", 0.9, 0.1, 0.9)
                    },
                    proposal("fits", 0.5, 0.2, 0.5),
                    proposal("also fits", 0.4, 0.2, 0.4),
                ],
            )
            .unwrap();
        assert_eq!(ids.len(), 2);
        assert_eq!(tree.stats().estimated_state_tokens, 8);
        assert_eq!(tree.stop_reason(), None);
    }

    #[test]
    fn unit__token_budget__nothing_left_that_fits_reports_token_budget() {
        let mut tree = SearchTree::new(
            "root",
            SearchConfig {
                max_tokens: 10,
                ..SearchConfig::default()
            },
        );
        let ids = tree
            .expand(
                0,
                vec![
                    SearchProposal {
                        estimated_state_tokens: 6,
                        ..proposal("almost all of the budget", 0.7, 0.2, 0.7)
                    },
                    SearchProposal {
                        estimated_state_tokens: 3,
                        ..proposal("small sibling", 0.5, 0.2, 0.5)
                    },
                ],
            )
            .unwrap();
        let created = tree
            .expand(
                ids[0],
                vec![proposal("a", 0.6, 0.2, 0.5), proposal("b", 0.6, 0.2, 0.5)],
            )
            .unwrap();
        assert_eq!(
            created.len(),
            0,
            "no child is created when both proposals are rejected"
        );
        assert_eq!(tree.remaining_tokens(), 1);
        assert_eq!(tree.nodes()[ids[0]].status, NodeStatus::Rejected);
        assert_eq!(tree.stop_reason(), Some(StopReason::TokenBudget));
        assert_eq!(tree.finish(), StopReason::TokenBudget);
    }

    #[test]
    fn unit__finish__reports_expansion_budget() {
        let mut tree = SearchTree::new(
            "root",
            SearchConfig {
                max_expansions: 2,
                ..SearchConfig::default()
            },
        );
        tree.expand(0, vec![proposal("only path", 0.6, 0.2, 0.5)])
            .unwrap();
        let leaf = tree.select_leaf().unwrap();
        tree.expand(leaf, vec![proposal("deeper", 0.6, 0.2, 0.5)])
            .unwrap();
        assert_eq!(tree.select_leaf(), None);
        assert_eq!(tree.finish(), StopReason::ExpansionBudget);
    }

    #[test]
    fn unit__finish__reports_node_budget() {
        let mut tree = SearchTree::new(
            "root",
            SearchConfig {
                max_nodes: 2,
                ..SearchConfig::default()
            },
        );
        let ids = tree
            .expand(
                0,
                vec![
                    proposal("a", 0.6, 0.2, 0.5),
                    proposal("b", 0.6, 0.2, 0.5),
                    proposal("c", 0.6, 0.2, 0.5),
                ],
            )
            .unwrap();
        assert_eq!(ids.len(), 1);
        assert_eq!(tree.select_leaf(), None);
        assert_eq!(tree.finish(), StopReason::NodeBudget);
    }

    #[test]
    fn unit__finish__reports_depth_limit() {
        let mut tree = SearchTree::new(
            "root",
            SearchConfig {
                max_depth: 1,
                ..SearchConfig::default()
            },
        );
        tree.expand(0, vec![proposal("open at the depth limit", 0.6, 0.2, 0.5)])
            .unwrap();
        assert_eq!(tree.nodes()[1].status, NodeStatus::Open);
        assert_eq!(tree.select_leaf(), None);
        assert_eq!(tree.finish(), StopReason::DepthLimit);
    }

    #[test]
    fn unit__stop_reason__labels_are_stable_receipt_vocabulary() {
        let labels = [
            (StopReason::VerifiedAnswer, "verified_answer"),
            (StopReason::ExpansionBudget, "expansion_budget"),
            (StopReason::NodeBudget, "node_budget"),
            (StopReason::TokenBudget, "token_budget"),
            (StopReason::NoExpandableState, "no_expandable_state"),
            (StopReason::DepthLimit, "depth_limit"),
        ];
        for (reason, label) in labels {
            assert_eq!(reason.as_str(), label);
        }
    }

    #[test]
    fn unit__calibration_pin__only_a_matching_pin_marks_a_score_calibrated() {
        let matched =
            pin_checked_estimate(0.7, 0.2, Some("math-prm-2026-11"), Some("math-prm-2026-11"));
        assert!(matched.available && matched.calibrated);
        assert!((matched.mean - 0.7).abs() < 1e-9);
        assert!((matched.uncertainty - 0.2).abs() < 1e-9);

        let uncalibrated = [
            (Some("other-prm"), Some("math-prm-2026-11")),
            (None, Some("math-prm-2026-11")),
            (Some("math-prm-2026-11"), None),
            (None, None),
        ];
        for (returned_calibration_id, expected_calibration_id) in uncalibrated {
            let estimate =
                pin_checked_estimate(0.7, 0.2, returned_calibration_id, expected_calibration_id);
            assert!(
                estimate.available && !estimate.calibrated,
                "returned {returned_calibration_id:?} against pin {expected_calibration_id:?} must stay uncalibrated"
            );
        }
    }
}
