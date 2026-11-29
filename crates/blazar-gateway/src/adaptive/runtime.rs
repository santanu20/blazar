//! The adaptive runtime: the piece of [`crate::state::AppState`] that
//! outlives one request. It holds the per-(model, task family)
//! statistics the router will learn from (v2 §9: no globals, no
//! background task) and the shared evaluator HTTP base with its
//! per-endpoint circuit breakers.

use std::sync::{Arc, Mutex};

use dashmap::DashMap;

use super::eval::EvalHttp;
use super::reasoning_control::ReasoningControl;
use super::router::learned::LearnedGate;
use super::stats::{AdaptiveStats, FamilySnapshot, RequestOutcome, StatsKey};

/// Request-scoped statistics plus the shared evaluator transport, all
/// behind one `Arc` in `AppState` so response paths can record outcomes
/// without cloning the gateway state.
#[derive(Debug)]
pub struct AdaptiveRuntime {
    stats: Mutex<AdaptiveStats>,
    /// One pooled client and one breaker per evaluator endpoint, shared
    /// by every request in the process.
    eval: Arc<EvalHttp>,
    /// Per lane (by instance key): whether its engine takes realtime
    /// reasoning control. Probed once, never assumed.
    reasoning_control: DashMap<String, ReasoningControl>,
}

impl AdaptiveRuntime {
    #[must_use]
    pub fn new() -> Self {
        Self {
            stats: Mutex::new(AdaptiveStats::default()),
            eval: Arc::new(EvalHttp::new()),
            reasoning_control: DashMap::new(),
        }
    }

    /// The shared evaluator base, for adapters that need the pooled
    /// client and the per-endpoint breakers.
    #[must_use]
    pub fn eval(&self) -> Arc<EvalHttp> {
        Arc::clone(&self.eval)
    }

    /// Fold one finished adaptive request into its pair's averages.
    /// Poisoning (a panic while holding the lock) must not take the
    /// lane down: the outcome is dropped and the next request records
    /// over the recovered map.
    pub fn record(&self, key: StatsKey, outcome: RequestOutcome) {
        let mut stats = self
            .stats
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        stats.record(key, outcome);
    }

    /// Every pair in (model, task family) order. `None` while a reader
    /// holds a poisoned lock; callers treat that as "no statistics
    /// available", the same cold start as a fresh process.
    #[must_use]
    pub fn snapshot(&self) -> Option<Vec<FamilySnapshot>> {
        self.stats.lock().ok().map(|stats| stats.snapshot())
    }

    /// The learned-gate reading the router sizes one request's burst
    /// from (v3 §2). `None` while the pair is a cold start or a reader
    /// holds a poisoned lock - the same recovery posture as
    /// [`Self::snapshot`]: statistics can only shrink a plan, so
    /// reading none is the safe default.
    #[must_use]
    pub fn gate(&self, model: &str, task_family: &str) -> Option<LearnedGate> {
        self.stats
            .lock()
            .ok()
            .and_then(|stats| stats.gate(model, task_family))
    }

    /// Whether one lane's engine takes realtime reasoning control; a
    /// lane never asked about reads as [`ReasoningControl::Unknown`].
    #[must_use]
    pub fn reasoning_control(&self, lane: &str) -> ReasoningControl {
        self.reasoning_control
            .get(lane)
            .map_or(ReasoningControl::Unknown, |held| *held)
    }

    /// Claim the probe of one lane for the caller: `true` when the lane
    /// was untested and is now marked as being tested, `false` when
    /// another request already owns the probe or the answer is known.
    pub fn begin_reasoning_control_probe(&self, lane: &str) -> bool {
        match self.reasoning_control.entry(lane.to_string()) {
            dashmap::mapref::entry::Entry::Vacant(vacant) => {
                vacant.insert(ReasoningControl::Probing);
                true
            }
            dashmap::mapref::entry::Entry::Occupied(mut occupied) => {
                if occupied.get() == &ReasoningControl::Unknown {
                    occupied.insert(ReasoningControl::Probing);
                    true
                } else {
                    false
                }
            }
        }
    }

    /// Record what a probe or a live control call learned about a lane.
    pub fn set_reasoning_control(&self, lane: &str, verdict: ReasoningControl) {
        self.reasoning_control.insert(lane.to_string(), verdict);
    }
}

impl Default for AdaptiveRuntime {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    #![allow(non_snake_case)] // suite convention: unit__scenario__expected

    use super::super::stats::RequestOutcome;
    use super::*;

    fn pair(model: &str, family: &str) -> StatsKey {
        StatsKey {
            model: model.into(),
            task_family: family.into(),
        }
    }

    #[test]
    fn unit__runtime__records_and_snapshots_one_outcome() {
        let runtime = AdaptiveRuntime::new();
        assert_eq!(runtime.snapshot().expect("readable"), Vec::new());
        runtime.record(
            pair("m", "schema"),
            RequestOutcome {
                first_pass: true,
                ..RequestOutcome::default()
            },
        );
        let snapshot = runtime.snapshot().expect("readable");
        assert_eq!(snapshot.len(), 1);
        assert_eq!(snapshot[0].stats.requests, 1);
        assert!(snapshot[0].stats.first_pass > 0.99);
    }

    #[test]
    fn unit__runtime__exposes_the_shared_evaluator_base() {
        // The runtime owns one base for the whole process; a fresh one
        // has no breaker state because no evaluator was contacted yet.
        let runtime = AdaptiveRuntime::new();
        assert_eq!(runtime.eval().breaker("https://eval.example/score"), None);
    }

    #[test]
    fn unit__runtime__hands_the_router_the_gate_for_one_pair() {
        let runtime = AdaptiveRuntime::new();
        assert_eq!(runtime.gate("m", "schema"), None, "cold start");
        runtime.record(
            pair("m", "schema"),
            RequestOutcome {
                samples: 2,
                rescued: true,
                parallel_gained: true,
                ..RequestOutcome::default()
            },
        );
        let gate = runtime.gate("m", "schema").expect("the pair is held");
        assert_eq!(gate.samples, 1);
        assert_eq!(
            (gate.parallel.samples, gate.parallel.gain),
            (1, 1.0),
            "the router reads the sampling stage's own run"
        );
        assert_eq!(runtime.gate("m", "consensus"), None);
    }
}
