//! The adaptive runtime: the piece of [`crate::state::AppState`] that
//! outlives one request. It holds the per-(model, task family)
//! statistics the router will learn from (v2 §9: no globals, no
//! background task) and the shared evaluator HTTP base with its
//! per-endpoint circuit breakers.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use dashmap::DashMap;

use super::eval::EvalHttp;
use super::reasoning_control::ReasoningControl;
use super::router::learned::LearnedGate;
use super::stats::{AdaptiveStats, FamilySnapshot, RequestOutcome, StatsKey};

/// Lifetime totals for the `/metrics` scrape: one exact counter per
/// question an operator watching the adaptive lanes asks (did repairs
/// pay, what did they cost, which stages ran). The learned statistics
/// behind `AdaptiveStats` answer the same questions per pair as
/// decaying averages for the router; these answer them for the fleet
/// as plain totals for the dashboard. Counted at the top of
/// [`AdaptiveRuntime::record`], before the lock, so a panic inside the
/// fold still leaves the scrape counting the request: a widening gap
/// between the counters and the averages is itself the signal that
/// outcomes were dropped.
#[derive(Debug, Default)]
pub struct AdaptiveCounters {
    /// Terminal adaptive requests recorded.
    pub requests: AtomicU64,
    /// Requests whose first attempt passed every applicable check.
    pub first_pass: AtomicU64,
    /// Repair rounds run (`RequestOutcome::repairs`, summed).
    pub repairs: AtomicU64,
    /// Requests where a repair produced a passing answer.
    pub repair_gained: AtomicU64,
    /// Requests a stage rescued (repair accepted or resample won).
    pub rescued: AtomicU64,
    /// Extra samples issued.
    pub samples: AtomicU64,
    /// Model calls beyond the first attempt.
    pub extra_calls: AtomicU64,
    /// Requests that ran a thinking re-ask.
    pub think_reasks: AtomicU64,
    /// Requests that decomposed their input.
    pub decompose_runs: AtomicU64,
    /// Requests that ran the tree search.
    pub search_runs: AtomicU64,
    /// First attempts whose reasoning was cut.
    pub reasoning_cuts: AtomicU64,
}

/// One consistent read of [`AdaptiveCounters`] for rendering. Each
/// field is fetched independently, so a scrape taken while traffic
/// runs can interleave counts; the totals stay monotonic, which is
/// all a counter consumer needs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AdaptiveTotals {
    pub requests: u64,
    pub first_pass: u64,
    pub repairs: u64,
    pub repair_gained: u64,
    pub rescued: u64,
    pub samples: u64,
    pub extra_calls: u64,
    pub think_reasks: u64,
    pub decompose_runs: u64,
    pub search_runs: u64,
    pub reasoning_cuts: u64,
}

impl AdaptiveCounters {
    /// Fold one outcome into every total it touches. Relaxed ordering:
    /// the counters are independent, and a scrape reads monotonic
    /// values without needing a happens-before edge between them.
    fn observe(&self, outcome: &RequestOutcome) {
        let bump = |slot: &AtomicU64, by: u64| {
            slot.fetch_add(by, Ordering::Relaxed);
        };
        bump(&self.requests, 1);
        bump(&self.first_pass, u64::from(outcome.first_pass));
        bump(&self.repairs, u64::from(outcome.repairs));
        bump(&self.repair_gained, u64::from(outcome.repair_gained));
        bump(&self.rescued, u64::from(outcome.rescued));
        bump(&self.samples, u64::from(outcome.samples));
        bump(&self.extra_calls, u64::from(outcome.extra_calls));
        bump(&self.think_reasks, u64::from(outcome.think_used));
        bump(&self.decompose_runs, u64::from(outcome.decompose_used));
        bump(&self.search_runs, u64::from(outcome.search_used));
        bump(&self.reasoning_cuts, u64::from(outcome.reasoning_cut));
    }

    /// A consistent-enough read of every total for one scrape.
    #[must_use]
    pub fn totals(&self) -> AdaptiveTotals {
        let read = |slot: &AtomicU64| slot.load(Ordering::Relaxed);
        AdaptiveTotals {
            requests: read(&self.requests),
            first_pass: read(&self.first_pass),
            repairs: read(&self.repairs),
            repair_gained: read(&self.repair_gained),
            rescued: read(&self.rescued),
            samples: read(&self.samples),
            extra_calls: read(&self.extra_calls),
            think_reasks: read(&self.think_reasks),
            decompose_runs: read(&self.decompose_runs),
            search_runs: read(&self.search_runs),
            reasoning_cuts: read(&self.reasoning_cuts),
        }
    }
}

/// Request-scoped statistics plus the shared evaluator transport, all
/// behind one `Arc` in `AppState` so response paths can record outcomes
/// without cloning the gateway state.
#[derive(Debug)]
pub struct AdaptiveRuntime {
    stats: Mutex<AdaptiveStats>,
    /// Lifetime fleet totals for the `/metrics` scrape; plain atomics
    /// so recording never waits on a lock.
    counters: AdaptiveCounters,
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
            counters: AdaptiveCounters::default(),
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
    /// over the recovered map. The fleet counters count it first, so
    /// the scrape can show that outcomes were dropped.
    pub fn record(&self, key: StatsKey, outcome: RequestOutcome) {
        self.counters.observe(&outcome);
        let mut stats = self
            .stats
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        stats.record(key, outcome);
    }

    /// Lifetime fleet totals for the `/metrics` scrape. Exact counts
    /// of everything that flowed through [`Self::record`].
    #[must_use]
    pub fn totals(&self) -> AdaptiveTotals {
        self.counters.totals()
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
                rescued: true,
                ..RequestOutcome::default()
            },
        );
        let gate = runtime.gate("m", "schema").expect("the pair is held");
        assert!((gate.gain - 1.0).abs() < 1e-12);
        assert_eq!(gate.samples, 1);
        assert_eq!(runtime.gate("m", "consensus"), None);
    }

    #[test]
    fn unit__runtime__counters_fold_one_outcome_into_every_total() {
        let runtime = AdaptiveRuntime::new();
        assert_eq!(runtime.totals(), AdaptiveTotals::default());
        runtime.record(
            pair("m", "schema"),
            RequestOutcome {
                first_pass: false,
                repairs: 1,
                repair_gained: true,
                samples: 4,
                rescued: true,
                think_used: true,
                decompose_used: true,
                extra_calls: 7,
                reasoning_cut: true,
                ..RequestOutcome::default()
            },
        );
        let totals = runtime.totals();
        assert_eq!(totals.requests, 1);
        assert_eq!(totals.first_pass, 0);
        assert_eq!(totals.repairs, 1);
        assert_eq!(totals.repair_gained, 1);
        assert_eq!(totals.samples, 4);
        assert_eq!(totals.rescued, 1);
        assert_eq!(totals.extra_calls, 7);
        assert_eq!(totals.think_reasks, 1);
        assert_eq!(totals.decompose_runs, 1);
        assert_eq!(totals.search_runs, 0);
        assert_eq!(totals.reasoning_cuts, 1);
    }

    #[test]
    fn unit__runtime__counters_accumulate_across_requests() {
        let runtime = AdaptiveRuntime::new();
        for first_pass in [true, false, true] {
            runtime.record(
                pair("m", "plain"),
                RequestOutcome {
                    first_pass,
                    extra_calls: 2,
                    ..RequestOutcome::default()
                },
            );
        }
        let totals = runtime.totals();
        assert_eq!(totals.requests, 3);
        assert_eq!(totals.first_pass, 2);
        assert_eq!(totals.extra_calls, 6);
    }
}
