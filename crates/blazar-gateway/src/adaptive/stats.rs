//! Per-(model, task family) statistics for the adaptive router. Every
//! number except the request and run counts is a moving average, so the
//! learned gate reads what a pair does lately, not what it did when it
//! was first seen. A stage's gain share is a plain average over its
//! first [`RUN_WINDOW`] runs before it becomes one, so the share a stage
//! is first judged on is exact. Bounded by construction: past the cap,
//! the pair that went longest without an update makes room.

use std::collections::BTreeMap;

use serde::Serialize;

use super::router::learned::{DecomposeRead, LearnedGate, ReasoningRead, Share, VoteRead};

/// Pairs kept before the oldest one leaves.
pub const MAX_ENTRIES: usize = 256;

/// Share of the previous average kept per update. 0.98 gives a half-life
/// of about 34 requests (0.98 to the 34th is 0.50): long enough that the
/// learned gate's 30-request floor reads a settled rate, short enough
/// that a new model's behaviour shows within a session.
pub const DECAY: f64 = 0.98;

/// Runs of one stage whose gain share is a plain average before it
/// becomes a moving average. A stage is first judged once it ran
/// [`MIN_SAMPLES`](super::router::learned::MIN_SAMPLES) times, and a
/// share seeded from its first run would still give that one run more
/// than half its weight by then (0.98 to the 29th is 0.56).
pub const RUN_WINDOW: u64 = super::router::learned::MIN_SAMPLES;

/// Which pair a set of averages belongs to.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub struct StatsKey {
    /// Serving model name.
    pub model: String,
    /// Task family the request was routed under, as the controller names it.
    pub task_family: String,
}

/// What one finished request used. Counts and yes/no observations; the
/// averages are taken over requests.
#[derive(Debug, Clone, Copy, Default)]
// Independent yes/no observations per request; a bitfield would hide them.
#[allow(clippy::struct_excessive_bools)]
pub struct RequestOutcome {
    /// The first attempt passed every applicable check.
    pub first_pass: bool,
    /// Repair rounds the request ran (at most one).
    pub repairs: u32,
    /// A repair turned a failing answer into a passing one.
    pub repair_gained: bool,
    /// Extra samples the request issued; above zero exactly when the
    /// sampling stage ran.
    pub samples: u32,
    /// `Some(true)` when a vote agreed, `Some(false)` when it split,
    /// `None` when none was taken.
    pub agreement: Option<bool>,
    /// A stage rescued the request: the repair was accepted, or a
    /// resample (a passing sample, or a consensus plurality) replaced
    /// the first answer. This is the numerator of `gain`.
    pub rescued: bool,
    /// The sampling stage's own candidate replaced the first answer: a
    /// passing resample, or a consensus plurality.
    pub parallel_gained: bool,
    /// The request ran a thinking re-ask.
    pub think_used: bool,
    /// The thinking re-ask's own answer settled the run.
    pub think_gained: bool,
    /// The request escalated to a warm sibling model.
    pub escalate_used: bool,
    /// The escalation's own answer settled the run.
    pub escalate_gained: bool,
    /// The request decomposed its input.
    pub decompose_used: bool,
    /// The decomposition was the agent loop, not map-reduce.
    pub decompose_agent: bool,
    /// A decomposition's own answer is what the caller received: it
    /// passed its checks, or won the vote.
    pub decompose_gained: bool,
    /// Model calls beyond the first attempt.
    pub extra_calls: u32,
    /// Reasoning characters the first attempt showed when it passed on
    /// its own; `None` for every other outcome. The learned reasoning
    /// length must read what a healthy attempt thinks, never a ramble
    /// or a cut stream.
    pub reasoning_chars: Option<u32>,
    /// The first attempt's reasoning outran its learned budget and was
    /// cut: ended by the engine in place, or dropped for a thinking-off
    /// re-ask.
    pub reasoning_cut: bool,
    /// A cut request ended with a passing answer.
    pub reasoning_cut_gained: bool,
    /// The request ran the tree search.
    pub search_used: bool,
    /// A search run ended with the search's own answer.
    pub search_gained: bool,
    /// The run ended in an answer the lane stands behind: every
    /// applicable check passed on it, a tool handoff, or a search answer.
    pub accepted: bool,
    /// Prompt tokens the run's rounds reported, every stage's rounds
    /// included; 0 when no round reported usage.
    pub prompt_tokens: u64,
    /// Completion tokens, counted the same way.
    pub completion_tokens: u64,
    /// Engine time over the run's rounds that reported timings, in
    /// milliseconds; rounds that reported none are not part of it.
    pub engine_ms: u64,
    /// What each optional stage spent on this request.
    pub stage_spend: super::cost::StageSpendLedger,
}

/// Averages of one pair.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
pub struct FamilyStats {
    /// Requests recorded for the pair. A plain total: it is the sample
    /// count the learned gate's floor reads.
    pub requests: u64,
    /// Share of requests whose first attempt passed.
    pub first_pass: f64,
    /// Repair rounds per request.
    pub repairs: f64,
    /// Share of requests where a repair produced a passing answer.
    pub repair_gained: f64,
    /// Extra samples per request.
    pub samples: f64,
    /// Share of votes that agreed; `None` until the pair takes one.
    pub agreement: Option<f64>,
    /// Votes the agreement share rests on. A plain total: it is the
    /// sample count the referee gate's floor reads.
    pub vote_samples: u64,
    /// Repair rounds the pair ran, as a plain total: the sample count
    /// of the per-run repair share.
    pub repair_runs: u64,
    /// Share of the repair runs that produced a passing answer; 0 until
    /// one runs. Telemetry only: the repair stage is never skipped.
    pub repair_gain: f64,
    /// Share of all the pair's requests that a stage rescued - the
    /// repair was accepted, or a resample replaced the baseline (a
    /// passing sample, or a consensus plurality). Telemetry only: an
    /// escalation stage runs on the requests that fail their first
    /// attempt, so what it is worth is read from its own share.
    pub gain: f64,
    /// Requests that issued extra samples. A plain total: it is the
    /// sample count the sampling stage's floor reads.
    pub parallel_runs: u64,
    /// Share of the sampling runs whose own candidate replaced the first
    /// answer; 0 until one runs.
    pub parallel_gain: f64,
    /// Runs that paid off - the raw count behind the cut's confidence bar.
    pub parallel_paid: u64,

    /// Share of requests that ran a thinking re-ask.
    pub think_used: f64,
    /// Requests that ran a thinking re-ask. A plain total: it is the
    /// sample count the thinking stage's floor reads.
    pub think_runs: u64,
    /// Share of the thinking runs whose own answer settled the request;
    /// 0 until one runs.
    pub think_gain: f64,
    /// Runs that paid off - the raw count behind the cut's confidence bar.
    pub think_paid: u64,

    /// Requests that escalated to a warm sibling model. A plain total:
    /// it is the sample count the escalation choice's floor reads.
    pub escalate_runs: u64,
    /// Share of the escalations whose own answer settled the request; 0
    /// until one runs.
    pub escalate_gain: f64,
    /// Runs that paid off - the raw count behind the cut's confidence bar.
    pub escalate_paid: u64,

    /// Share of requests that decomposed their input.
    pub decompose_used: f64,
    /// Requests the agent loop decomposed. A plain total: it is the
    /// sample count the decompose choice's floor reads.
    pub decompose_agent_runs: u64,
    /// Share of the agent runs whose answer the caller received; 0
    /// until one runs.
    pub decompose_agent_gain: f64,
    /// Requests map-reduce decomposed; the same reading as the agent's.
    pub decompose_map_runs: u64,
    /// Share of the map-reduce runs whose answer the caller received.
    pub decompose_map_gain: f64,
    /// Extra model calls per request.
    pub extra_calls: f64,
    /// Mean reasoning length of the pair's passing first attempts, in
    /// characters; 0 until one is measured.
    pub reasoning_chars: f64,
    /// Variance of the same lengths, in characters squared.
    pub reasoning_variance: f64,
    /// First attempts the two reasoning averages rest on.
    pub reasoning_samples: u64,
    /// First attempts whose reasoning was cut.
    pub reasoning_cuts: u64,
    /// Share of the cuts that ended with a passing answer; 0 until one.
    pub reasoning_cut_gain: f64,
    /// Requests that ran the tree search. A plain total: it is the
    /// sample count the search gate's floor reads.
    pub search_runs: u64,
    /// Share of the search runs that ended with the search's own
    /// answer; 0 until one runs.
    pub search_gain: f64,
    /// Model calls the pair's requests spent, first attempts included. A
    /// plain total since the daemon started.
    pub calls: u64,
    /// Requests that ended in an answer the lane stands behind. A plain
    /// total since the daemon started: cost per accepted answer is each
    /// total below (and `calls`) divided by it.
    pub accepted: u64,
    /// Prompt tokens the pair's rounds reported, every stage's rounds
    /// included. A plain total since the daemon started.
    pub prompt_tokens: u64,
    /// Completion tokens, counted the same way.
    pub completion_tokens: u64,
    /// Engine time over the pair's rounds that reported timings, in
    /// milliseconds. A plain total since the daemon started; engines that
    /// report none leave it at zero.
    pub engine_ms: u64,
    /// What each optional stage has cost the pair since the daemon
    /// started, filed apart so it can be read beside the stage's gain
    /// share.
    pub stage_spend: super::cost::StageSpendLedger,
}

impl FamilyStats {
    fn observe(&mut self, outcome: &RequestOutcome) {
        let flag = |on: bool| f64::from(u8::from(on));
        // The first sample seeds every average. Starting from zero would
        // read as a poor pair until the decay forgot the zero.
        if self.requests == 0 {
            *self = Self {
                requests: 1,
                first_pass: flag(outcome.first_pass),
                repairs: f64::from(outcome.repairs),
                repair_gained: flag(outcome.repair_gained),
                samples: f64::from(outcome.samples),
                agreement: outcome.agreement.map(flag),
                vote_samples: u64::from(outcome.agreement.is_some()),
                repair_runs: 0,
                repair_gain: 0.0,
                gain: flag(outcome.rescued),
                parallel_runs: 0,
                parallel_gain: 0.0,
                think_used: flag(outcome.think_used),
                think_runs: 0,
                think_gain: 0.0,
                escalate_runs: 0,
                escalate_gain: 0.0,
                escalate_paid: 0,
                parallel_paid: 0,
                think_paid: 0,
                decompose_used: flag(outcome.decompose_used),
                decompose_agent_runs: 0,
                decompose_agent_gain: 0.0,
                decompose_map_runs: 0,
                decompose_map_gain: 0.0,
                extra_calls: f64::from(outcome.extra_calls),
                reasoning_chars: 0.0,
                reasoning_variance: 0.0,
                reasoning_samples: 0,
                reasoning_cuts: 0,
                reasoning_cut_gain: 0.0,
                search_runs: 0,
                search_gain: 0.0,
                calls: 0,
                accepted: 0,
                prompt_tokens: 0,
                completion_tokens: 0,
                engine_ms: 0,
                stage_spend: super::cost::StageSpendLedger::default(),
            };
            self.observe_stages(outcome);
            return;
        }
        self.requests += 1;
        self.first_pass = step(self.first_pass, flag(outcome.first_pass));
        self.repairs = step(self.repairs, f64::from(outcome.repairs));
        self.repair_gained = step(self.repair_gained, flag(outcome.repair_gained));
        self.samples = step(self.samples, f64::from(outcome.samples));
        if let Some(agreed) = outcome.agreement {
            let sample = flag(agreed);
            self.agreement = Some(match self.agreement {
                Some(previous) => step(previous, sample),
                None => sample,
            });
            self.vote_samples += 1;
        }
        self.gain = step(self.gain, flag(outcome.rescued));
        self.think_used = step(self.think_used, flag(outcome.think_used));
        self.decompose_used = step(self.decompose_used, flag(outcome.decompose_used));
        self.extra_calls = step(self.extra_calls, f64::from(outcome.extra_calls));
        self.observe_stages(outcome);
    }

    /// Fold the outcome into every stage it ran, and into the pair's cost
    /// totals. A run-based share counts a request only when it ran the
    /// stage, so each one is the payoff of the stage itself, whatever the
    /// pair's other traffic.
    fn observe_stages(&mut self, outcome: &RequestOutcome) {
        self.observe_repair(outcome);
        self.observe_parallel(outcome);
        self.observe_think(outcome);
        self.observe_escalate(outcome);
        self.observe_reasoning(outcome.reasoning_chars);
        self.observe_cut(outcome);
        self.observe_search(outcome);
        self.observe_decompose(outcome);
        self.observe_cost(outcome);
    }

    /// Add the run's cost to the pair's totals. Plain sums since the
    /// daemon started: a decayed average would weigh yesterday's traffic
    /// out of a cost per accepted answer that an operator reads today.
    fn observe_cost(&mut self, outcome: &RequestOutcome) {
        self.calls += u64::from(outcome.extra_calls) + 1;
        self.accepted += u64::from(outcome.accepted);
        self.prompt_tokens = self.prompt_tokens.saturating_add(outcome.prompt_tokens);
        self.completion_tokens = self
            .completion_tokens
            .saturating_add(outcome.completion_tokens);
        self.engine_ms = self.engine_ms.saturating_add(outcome.engine_ms);
        self.stage_spend.add(outcome.stage_spend);
    }

    /// Fold one repair round into its count and its gain share.
    fn observe_repair(&mut self, outcome: &RequestOutcome) {
        if outcome.repairs == 0 {
            return;
        }
        fold_run(
            &mut self.repair_runs,
            &mut self.repair_gain,
            outcome.repair_gained,
        );
    }

    /// Fold one sampling run into its count and its gain share: the
    /// request issued extra samples, and the stage paid off when its own
    /// candidate replaced the first answer.
    fn observe_parallel(&mut self, outcome: &RequestOutcome) {
        if outcome.samples == 0 {
            return;
        }
        fold_run(
            &mut self.parallel_runs,
            &mut self.parallel_gain,
            outcome.parallel_gained,
        );
        self.parallel_paid += u64::from(outcome.parallel_gained);
    }

    /// Fold one thinking re-ask into its count and its gain share.
    fn observe_think(&mut self, outcome: &RequestOutcome) {
        if !outcome.think_used {
            return;
        }
        fold_run(
            &mut self.think_runs,
            &mut self.think_gain,
            outcome.think_gained,
        );
        self.think_paid += u64::from(outcome.think_gained);
    }

    /// Fold one terminal escalation into its count and its gain share.
    fn observe_escalate(&mut self, outcome: &RequestOutcome) {
        if !outcome.escalate_used {
            return;
        }
        fold_run(
            &mut self.escalate_runs,
            &mut self.escalate_gain,
            outcome.escalate_gained,
        );
        self.escalate_paid += u64::from(outcome.escalate_gained);
    }

    /// Fold one search run into its count and its gain share. Only
    /// requests that ran the search are counted, so the share is the
    /// rescue rate of the search itself, whatever the pair's other
    /// traffic.
    fn observe_search(&mut self, outcome: &RequestOutcome) {
        if !outcome.search_used {
            return;
        }
        fold_run(
            &mut self.search_runs,
            &mut self.search_gain,
            outcome.search_gained,
        );
    }

    /// Fold one decomposition into its mode's count and gain share: the
    /// two modes are measured apart, because the router chooses between
    /// them on exactly these numbers.
    fn observe_decompose(&mut self, outcome: &RequestOutcome) {
        if !outcome.decompose_used {
            return;
        }
        if outcome.decompose_agent {
            fold_run(
                &mut self.decompose_agent_runs,
                &mut self.decompose_agent_gain,
                outcome.decompose_gained,
            );
        } else {
            fold_run(
                &mut self.decompose_map_runs,
                &mut self.decompose_map_gain,
                outcome.decompose_gained,
            );
        }
    }

    /// Fold one cut into its count and its gain share.
    fn observe_cut(&mut self, outcome: &RequestOutcome) {
        if !outcome.reasoning_cut {
            return;
        }
        fold_run(
            &mut self.reasoning_cuts,
            &mut self.reasoning_cut_gain,
            outcome.reasoning_cut_gained,
        );
    }

    /// Fold one measured reasoning length into its mean and variance
    /// with West's weighted update: the mean takes its usual step toward
    /// the new length, and the variance follows the same decay, measured
    /// from where the mean stood before the step. The first length seeds
    /// both, like every other average here.
    fn observe_reasoning(&mut self, chars: Option<u32>) {
        let Some(chars) = chars else {
            return;
        };
        let sample = f64::from(chars);
        self.reasoning_samples += 1;
        if self.reasoning_samples == 1 {
            self.reasoning_chars = sample;
            self.reasoning_variance = 0.0;
            return;
        }
        let drift = sample - self.reasoning_chars;
        self.reasoning_chars += (1.0 - DECAY) * drift;
        self.reasoning_variance = DECAY * (self.reasoning_variance + (1.0 - DECAY) * drift * drift);
    }
}

/// One step of an average: mostly the past, a little the new sample.
fn step(previous: f64, sample: f64) -> f64 {
    DECAY * previous + (1.0 - DECAY) * sample
}

/// Fold one run of a stage into its count and its gain share: only the
/// requests that ran the stage count. Over the first [`RUN_WINDOW`] runs
/// the share is the plain average of their outcomes, so no single early
/// run holds it; from there it is a moving average that starts from that
/// average.
fn fold_run(runs: &mut u64, gain: &mut f64, gained: bool) {
    *runs += 1;
    let sample = f64::from(u8::from(gained));
    if *runs <= RUN_WINDOW {
        // Inside the window the count is small, so the conversion is
        // exact; past u32 it would only make the step smaller.
        let count = f64::from(u32::try_from(*runs).unwrap_or(u32::MAX));
        *gain += (sample - *gain) / count;
    } else {
        *gain = step(*gain, sample);
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct Entry {
    stats: FamilyStats,
    /// Stamp of the last update; the smallest one is the oldest pair.
    last_update: u64,
}

/// One pair's averaged counters, flattened for the stats endpoint.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct FamilySnapshot {
    /// Serving model name.
    pub model: String,
    /// Task family the averages belong to.
    pub task_family: String,
    /// The averaged counters, as flat fields beside the key.
    #[serde(flatten)]
    pub stats: FamilyStats,
}

/// The statistics of every pair the router has seen.
#[derive(Debug, Default)]
pub struct AdaptiveStats {
    entries: BTreeMap<StatsKey, Entry>,
    /// Advances on every update; never 0, so a stamp is never "unset".
    clock: u64,
}

/// Runs that paid off, read back from a smoothed share where no raw
/// count is kept. The stages a cut answers to count theirs directly.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn paid_of(runs: u64, gain: f64) -> u64 {
    (f64::from(u32::try_from(runs).unwrap_or(u32::MAX)) * gain).round() as u64
}

/// The class a model belongs to: the base name before the first `:`,
/// lowercased - the `base:tag` convention where the tag carries the
/// size and quant. Models spelled without a tag are their own class.
/// The class is what a cold pair borrows learned evidence from: other
/// builds of the same base model.
#[must_use]
pub fn model_class(model: &str) -> String {
    model.split(':').next().unwrap_or_default().to_lowercase()
}

/// Stage evidence pooled over the builds of one model class on one
/// task family: raw run counts and payoff counts, the same currency
/// the per-stage cut bars consume.
#[derive(Default)]
struct ClassSums {
    requests: u64,
    search_runs: u64,
    search_paid: u64,
    decompose_agent_runs: u64,
    decompose_agent_paid: u64,
    decompose_map_runs: u64,
    decompose_map_paid: u64,
    parallel_runs: u64,
    parallel_paid: u64,
    think_runs: u64,
    think_paid: u64,
    escalate_runs: u64,
    escalate_paid: u64,
}

impl ClassSums {
    fn add(&mut self, stats: &FamilyStats) {
        self.requests = self.requests.saturating_add(stats.requests);
        self.search_runs = self.search_runs.saturating_add(stats.search_runs);
        self.search_paid = self
            .search_paid
            .saturating_add(paid_of(stats.search_runs, stats.search_gain));
        self.decompose_agent_runs = self
            .decompose_agent_runs
            .saturating_add(stats.decompose_agent_runs);
        self.decompose_agent_paid = self.decompose_agent_paid.saturating_add(paid_of(
            stats.decompose_agent_runs,
            stats.decompose_agent_gain,
        ));
        self.decompose_map_runs = self
            .decompose_map_runs
            .saturating_add(stats.decompose_map_runs);
        self.decompose_map_paid = self
            .decompose_map_paid
            .saturating_add(paid_of(stats.decompose_map_runs, stats.decompose_map_gain));
        self.parallel_runs = self.parallel_runs.saturating_add(stats.parallel_runs);
        self.parallel_paid = self.parallel_paid.saturating_add(stats.parallel_paid);
        self.think_runs = self.think_runs.saturating_add(stats.think_runs);
        self.think_paid = self.think_paid.saturating_add(stats.think_paid);
        self.escalate_runs = self.escalate_runs.saturating_add(stats.escalate_runs);
        self.escalate_paid = self.escalate_paid.saturating_add(stats.escalate_paid);
    }

    fn search_share(&self) -> Share {
        share_of(self.search_runs, self.search_paid)
    }

    fn decompose_agent_share(&self) -> Share {
        share_of(self.decompose_agent_runs, self.decompose_agent_paid)
    }

    fn decompose_map_share(&self) -> Share {
        share_of(self.decompose_map_runs, self.decompose_map_paid)
    }

    fn parallel_share(&self) -> Share {
        share_of(self.parallel_runs, self.parallel_paid)
    }

    fn think_share(&self) -> Share {
        share_of(self.think_runs, self.think_paid)
    }

    fn escalate_share(&self) -> Share {
        share_of(self.escalate_runs, self.escalate_paid)
    }
}

/// The pooled share for one stage: the payoff rate read back as the
/// gain, the exact currency the cut bars judge.
fn share_of(runs: u64, paid: u64) -> Share {
    #[allow(clippy::cast_precision_loss)] // a payoff rate, not a measurement
    let gain = if runs == 0 {
        0.0
    } else {
        f64::from(u32::try_from(paid).unwrap_or(u32::MAX))
            / f64::from(u32::try_from(runs).unwrap_or(u32::MAX))
    };
    Share {
        samples: runs,
        gain,
        paid,
    }
}

impl AdaptiveStats {
    /// Fold one finished request into its pair's averages, creating the
    /// pair when it is new. Past [`MAX_ENTRIES`] pairs, the one updated
    /// longest ago makes room.
    pub fn record(&mut self, key: StatsKey, outcome: RequestOutcome) {
        self.clock = self.clock.wrapping_add(1).max(1);
        let stamp = self.clock;
        let pairs_before = self.entries.len();
        let entry = self.entries.entry(key).or_default();
        entry.stats.observe(&outcome);
        entry.last_update = stamp;
        let arrived = self.entries.len() > pairs_before;
        if arrived && self.entries.len() > MAX_ENTRIES {
            self.evict_oldest();
        }
    }

    /// Drop every pair recorded under one model. The file a lane
    /// serves changed under the same name: the evidence describes
    /// weights the lane no longer serves, so the pairs start cold.
    /// A restart of the same file never calls this.
    pub fn reset_model(&mut self, model: &str) {
        self.entries.retain(|key, _| key.model != model);
    }

    /// Every pair in (model, task family) order.
    #[must_use]
    pub fn snapshot(&self) -> Vec<FamilySnapshot> {
        self.entries
            .iter()
            .map(|(key, entry)| FamilySnapshot {
                model: key.model.clone(),
                task_family: key.task_family.clone(),
                stats: entry.stats,
            })
            .collect()
    }

    /// Pairs currently held.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// The learned-gate reading for one pair: the request count its
    /// floors read, the reasoning lengths the streaming cutoff budgets
    /// from, and what the search, decomposition, sampling and thinking
    /// runs each bought. `None` while nothing is known - the router
    /// then runs at full size. The stage evidence pools with the
    /// pair's class siblings - other builds of the same base model
    /// recorded under the same task family - so a cold or still-thin
    /// pair starts from the class record instead of blind full size,
    /// and its own record takes over by weight of numbers as it
    /// grows. Reasoning lengths and vote agreement stay per-model: a
    /// small build reasons differently than a large one, and voting
    /// agreement is the model's own habit. A family recorded under
    /// another model class never gates this one.
    #[must_use]
    pub fn gate(&self, model: &str, task_family: &str) -> Option<LearnedGate> {
        let own = self.entries.get(&StatsKey {
            model: model.to_string(),
            task_family: task_family.to_string(),
        });
        let class = model_class(model);
        let mut pool = ClassSums::default();
        for (key, entry) in &self.entries {
            if key.task_family == task_family && model_class(&key.model) == class {
                pool.add(&entry.stats);
            }
        }
        // Nothing of this pair and nothing of its class: a cold start.
        if own.is_none() && pool.requests == 0 {
            return None;
        }
        Some(LearnedGate {
            samples: pool.requests,
            reasoning: ReasoningRead {
                samples: own.map_or(0, |entry| entry.stats.reasoning_samples),
                mean: own.map_or(0.0, |entry| entry.stats.reasoning_chars),
                variance: own.map_or(0.0, |entry| entry.stats.reasoning_variance),
                cuts: own.map_or(0, |entry| entry.stats.reasoning_cuts),
                cut_gain: own.map_or(0.0, |entry| entry.stats.reasoning_cut_gain),
            },
            votes: VoteRead {
                samples: own.map_or(0, |entry| entry.stats.vote_samples),
                agreement: own
                    .and_then(|entry| entry.stats.agreement)
                    .unwrap_or_default(),
            },
            search: pool.search_share(),
            decompose: DecomposeRead {
                agent: pool.decompose_agent_share(),
                map: pool.decompose_map_share(),
            },
            parallel: pool.parallel_share(),
            think: pool.think_share(),
            escalate: pool.escalate_share(),
        })
    }

    /// True when no pair is held.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Drop the pair that went longest without an update.
    fn evict_oldest(&mut self) {
        let oldest = self
            .entries
            .iter()
            .min_by_key(|(_, entry)| entry.last_update)
            .map(|(key, _)| key.clone());
        if let Some(oldest) = oldest {
            self.entries.remove(&oldest);
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(non_snake_case)] // suite convention: unit__scenario__expected

    use serde_json::json;

    use super::super::router::learned::{MIN_GAIN, WILSON_CUT_RUNS, wilson_upper};

    use super::*;

    fn nearly(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-12
    }

    fn pair(model: &str, task_family: &str) -> StatsKey {
        StatsKey {
            model: model.into(),
            task_family: task_family.into(),
        }
    }

    fn passed() -> RequestOutcome {
        RequestOutcome {
            first_pass: true,
            accepted: true,
            ..RequestOutcome::default()
        }
    }

    fn failed(extra_calls: u32) -> RequestOutcome {
        RequestOutcome {
            first_pass: false,
            extra_calls,
            ..RequestOutcome::default()
        }
    }

    fn agreement_of(stats: &AdaptiveStats) -> f64 {
        stats.snapshot()[0]
            .stats
            .agreement
            .expect("a vote was taken")
    }

    fn runs_of(share: Share) -> (u64, f64) {
        (share.samples, share.gain)
    }

    #[test]
    fn unit__record__averages_decay_toward_the_new_value() {
        let mut stats = AdaptiveStats::default();
        stats.record(pair("m", "schema"), passed());
        // The first sample seeds the average.
        let first = stats.snapshot()[0].stats;
        assert!(nearly(first.first_pass, 1.0));
        assert!(nearly(first.extra_calls, 0.0));
        assert_eq!(first.requests, 1);

        // Three failures in a row. Closed form for a constant sample: the
        // start keeps DECAY^n and the sample takes the rest.
        stats.record(pair("m", "schema"), failed(2));
        let after_one = stats.snapshot()[0].stats;
        assert!(
            nearly(after_one.first_pass, DECAY),
            "{}",
            after_one.first_pass
        );
        for _ in 0..2 {
            stats.record(pair("m", "schema"), failed(2));
        }
        let later = stats.snapshot()[0].stats;
        let three_steps = DECAY * DECAY * DECAY;
        assert!(
            nearly(later.first_pass, three_steps),
            "{}",
            later.first_pass
        );
        assert!(
            nearly(later.extra_calls, (1.0 - three_steps) * 2.0),
            "{}",
            later.extra_calls
        );
        assert_eq!(later.requests, 4);

        // Another pair carries its own history.
        stats.record(pair("m", "consensus"), passed());
        let snapshot = stats.snapshot();
        assert_eq!(snapshot.len(), 2);
        assert_eq!(
            (snapshot[1].model.as_str(), snapshot[1].task_family.as_str()),
            ("m", "schema")
        );
        assert!(nearly(snapshot[1].stats.first_pass, three_steps));
        assert!(nearly(snapshot[0].stats.first_pass, 1.0));
    }

    #[test]
    fn unit__reset__a_changed_model_file_drops_only_that_models_pairs() {
        let mut stats = AdaptiveStats::default();
        for _ in 0..3 {
            stats.record(pair("m", "consensus"), failed(2));
            stats.record(pair("other", "consensus"), failed(2));
        }
        assert!(stats.gate("m", "consensus").is_some());
        stats.reset_model("m");
        assert_eq!(
            stats.gate("m", "consensus"),
            None,
            "the pairs under the swapped model start cold"
        );
        assert!(
            stats.gate("other", "consensus").is_some(),
            "another model's pairs are not the swapped lane's evidence"
        );
        stats.record(pair("m", "consensus"), passed());
        let fresh = stats.gate("m", "consensus").expect("the pair re-arms cold");
        assert_eq!(
            (fresh.samples, fresh.parallel.samples),
            (1, 0),
            "the new record starts from zero, not from the old evidence"
        );
    }

    #[test]
    fn unit__record__the_257th_pair_evicts_the_one_updated_longest_ago() {
        let mut stats = AdaptiveStats::default();
        for index in 0..MAX_ENTRIES {
            stats.record(pair("m", &index.to_string()), passed());
        }
        assert_eq!(stats.len(), MAX_ENTRIES);
        let families = |stats: &AdaptiveStats| -> Vec<String> {
            stats
                .snapshot()
                .iter()
                .map(|entry| entry.task_family.clone())
                .collect()
        };

        // Touch the first pair, so the second is now the one updated
        // longest ago, then let a new pair arrive.
        stats.record(pair("m", "0"), passed());
        stats.record(pair("m", &MAX_ENTRIES.to_string()), passed());
        assert_eq!(stats.len(), MAX_ENTRIES, "the cap holds");
        let kept = families(&stats);
        assert!(
            !kept.iter().any(|family| family == "1"),
            "the pair updated longest ago leaves"
        );
        assert!(
            kept.iter().any(|family| family == "0"),
            "the touched pair stays"
        );
        assert!(
            kept.iter().any(|family| family == &MAX_ENTRIES.to_string()),
            "the new pair stays"
        );

        // The next arrival takes the next oldest.
        stats.record(pair("m", &(MAX_ENTRIES + 1).to_string()), passed());
        let kept = families(&stats);
        assert_eq!(kept.len(), MAX_ENTRIES);
        assert!(!kept.iter().any(|family| family == "2"));
        assert!(
            kept.iter()
                .any(|family| family == &(MAX_ENTRIES + 1).to_string())
        );
    }

    #[test]
    fn unit__record__agreement_averages_only_over_votes() {
        let mut stats = AdaptiveStats::default();
        stats.record(pair("m", "consensus"), passed());
        assert_eq!(stats.snapshot()[0].stats.agreement, None, "no vote yet");

        // A split vote starts the average at zero; a request without a
        // vote leaves it where it is.
        let split = RequestOutcome {
            agreement: Some(false),
            ..passed()
        };
        stats.record(pair("m", "consensus"), split);
        assert!(nearly(agreement_of(&stats), 0.0));
        stats.record(pair("m", "consensus"), passed());
        assert!(nearly(agreement_of(&stats), 0.0));
        assert_eq!(stats.snapshot()[0].stats.requests, 3);

        // One agreeing vote moves it by exactly one step.
        let agreed = RequestOutcome {
            agreement: Some(true),
            ..passed()
        };
        stats.record(pair("m", "consensus"), agreed);
        assert!(nearly(agreement_of(&stats), 1.0 - DECAY));
        // The count the referee gate reads: only the requests that took a
        // vote shape it, whatever the pair's other traffic.
        assert_eq!(stats.snapshot()[0].stats.vote_samples, 2);
    }

    #[test]
    fn unit__gate__carries_the_vote_count_and_share_to_the_learned_gate() {
        let mut stats = AdaptiveStats::default();
        for agreement in [true, true, false, false, false] {
            stats.record(
                pair("m", "consensus"),
                RequestOutcome {
                    agreement: Some(agreement),
                    ..passed()
                },
            );
        }
        let gate = stats.gate("m", "consensus").expect("the pair is recorded");
        assert_eq!(gate.votes.samples, 5);
        // The decayed share, not the plain mean: a unanimous start keeps
        // DECAY^n after three later splits - the average remembers recent
        // votes stronger than old ones, exactly as every other field does.
        assert!(nearly(gate.votes.agreement, DECAY * DECAY * DECAY));
    }

    #[test]
    fn unit__snapshot__lists_pairs_in_key_order_with_flat_counters() {
        let mut stats = AdaptiveStats::default();
        assert!(stats.is_empty());
        assert_eq!(stats.snapshot().len(), 0, "a fresh recorder holds no pairs");
        stats.record(pair("b", "schema"), passed());
        stats.record(pair("a", "verifier"), passed());
        stats.record(pair("a", "consensus"), passed());

        let snapshot = stats.snapshot();
        let order: Vec<(&str, &str)> = snapshot
            .iter()
            .map(|entry| (entry.model.as_str(), entry.task_family.as_str()))
            .collect();
        assert_eq!(
            order,
            [("a", "consensus"), ("a", "verifier"), ("b", "schema")]
        );

        let json = serde_json::to_value(&snapshot).expect("snapshot serializes");
        let first = &json.as_array().expect("a list")[0];
        let mut keys: Vec<&str> = first
            .as_object()
            .expect("an object")
            .keys()
            .map(String::as_str)
            .collect();
        keys.sort_unstable();
        assert_eq!(
            keys,
            [
                "accepted",
                "agreement",
                "calls",
                "completion_tokens",
                "decompose_agent_gain",
                "decompose_agent_runs",
                "decompose_map_gain",
                "decompose_map_runs",
                "decompose_used",
                "engine_ms",
                "escalate_gain",
                "escalate_paid",
                "escalate_runs",
                "extra_calls",
                "first_pass",
                "gain",
                "model",
                "parallel_gain",
                "parallel_paid",
                "parallel_runs",
                "prompt_tokens",
                "reasoning_chars",
                "reasoning_cut_gain",
                "reasoning_cuts",
                "reasoning_samples",
                "reasoning_variance",
                "repair_gain",
                "repair_gained",
                "repair_runs",
                "repairs",
                "requests",
                "samples",
                "search_gain",
                "search_runs",
                "stage_spend",
                "task_family",
                "think_gain",
                "think_paid",
                "think_runs",
                "think_used",
                "vote_samples",
            ]
        );
        assert_eq!(first["model"], "a");
        assert_eq!(first["task_family"], "consensus");
        assert_eq!(first["requests"], json!(1));
        assert_eq!(first["first_pass"], json!(1.0));
        assert_eq!(first["gain"], json!(0.0));
        assert_eq!(first["agreement"], serde_json::Value::Null);
        assert_eq!(stats.len(), 3);
    }

    #[test]
    fn unit__record__search_gain_averages_only_over_requests_that_searched() {
        let searched = |gained: bool| RequestOutcome {
            search_used: true,
            search_gained: gained,
            ..failed(3)
        };
        let search_share = |stats: &AdaptiveStats| {
            let gate = stats.gate("m", "consensus").expect("the pair is held");
            (gate.search.samples, gate.search.gain)
        };
        let mut stats = AdaptiveStats::default();
        // A request that never searched leaves the search record cold.
        stats.record(pair("m", "consensus"), failed(3));
        assert_eq!(search_share(&stats), (0, 0.0));

        // The first search that answered opens the share, a fruitless
        // search makes it the plain average of the two, and a request
        // without a search leaves it where it is.
        stats.record(pair("m", "consensus"), searched(true));
        assert!(nearly(search_share(&stats).1, 1.0));
        stats.record(pair("m", "consensus"), searched(false));
        assert_eq!(search_share(&stats).0, 2);
        assert!(
            nearly(search_share(&stats).1, 0.5),
            "{}",
            search_share(&stats).1
        );
        stats.record(pair("m", "consensus"), failed(3));
        assert_eq!(search_share(&stats), (2, 0.5));
    }

    #[test]
    fn unit__record__decompose_gain_averages_each_mode_apart() {
        let decomposed = |agent: bool, gained: bool| RequestOutcome {
            decompose_used: true,
            decompose_agent: agent,
            decompose_gained: gained,
            ..failed(3)
        };
        let shares = |stats: &AdaptiveStats| {
            let gate = stats.gate("m", "chat").expect("the pair is held");
            (
                (gate.decompose.agent.samples, gate.decompose.agent.gain),
                (gate.decompose.map.samples, gate.decompose.map.gain),
            )
        };
        let mut stats = AdaptiveStats::default();
        // A request that never decomposed leaves both modes cold.
        stats.record(pair("m", "chat"), failed(3));
        assert_eq!(shares(&stats), ((0, 0.0), (0, 0.0)));

        // Each mode counts and opens its own share; the other one is
        // not touched by it.
        stats.record(pair("m", "chat"), decomposed(true, true));
        stats.record(pair("m", "chat"), decomposed(true, false));
        let ((agent_runs, agent_gain), map) = shares(&stats);
        assert_eq!((agent_runs, map), (2, (0, 0.0)));
        assert!(nearly(agent_gain, 0.5), "{agent_gain}");
        stats.record(pair("m", "chat"), decomposed(false, false));
        assert_eq!(shares(&stats).1, (1, 0.0));
        // The overall share still counts both modes, as a moving average.
        let overall = stats.snapshot()[0].stats.decompose_used;
        assert!(nearly(overall, 1.0 - DECAY * DECAY * DECAY), "{overall}");
    }

    #[test]
    fn unit__record__reasoning_length_averages_over_passing_first_attempts_only() {
        let thinking = |chars: u32| RequestOutcome {
            reasoning_chars: Some(chars),
            ..passed()
        };
        let mut stats = AdaptiveStats::default();
        // A failed first attempt measures nothing: its reasoning is a
        // ramble or a cut stream, not a healthy length.
        stats.record(pair("m", "chat"), failed(1));
        let unmeasured = stats.snapshot()[0].stats;
        assert_eq!(unmeasured.reasoning_samples, 0);
        assert!(nearly(unmeasured.reasoning_chars, 0.0));
        assert!(nearly(unmeasured.reasoning_variance, 0.0));

        // The first passing length seeds the mean with no spread.
        stats.record(pair("m", "chat"), thinking(1_000));
        let seeded = stats.snapshot()[0].stats;
        assert_eq!(seeded.reasoning_samples, 1);
        assert!(nearly(seeded.reasoning_chars, 1_000.0));
        assert!(nearly(seeded.reasoning_variance, 0.0));
        assert_eq!(seeded.requests, 2, "the request still counts once");

        // A longer passing length moves the mean one step and opens the
        // variance, measured from the mean before the step (West).
        stats.record(pair("m", "chat"), thinking(3_000));
        let spread = stats.snapshot()[0].stats;
        assert!(
            nearly(spread.reasoning_chars, 1_040.0),
            "{}",
            spread.reasoning_chars
        );
        let expected_variance = DECAY * (0.0 + (1.0 - DECAY) * 2_000.0 * 2_000.0);
        assert!(
            nearly(spread.reasoning_variance, expected_variance),
            "{}",
            spread.reasoning_variance
        );

        // A length exactly at the mean adds no spread, so the variance
        // only decays.
        stats.record(pair("m", "chat"), thinking(1_040));
        let settled = stats.snapshot()[0].stats;
        assert!(nearly(settled.reasoning_chars, 1_040.0));
        assert!(
            nearly(settled.reasoning_variance, DECAY * expected_variance),
            "{}",
            settled.reasoning_variance
        );
        assert_eq!(settled.reasoning_samples, 3);

        // A plain answer that never reasoned is a real measurement of
        // zero, not a missing one.
        stats.record(pair("m", "chat"), thinking(0));
        let zero = stats.snapshot()[0].stats;
        assert_eq!(zero.reasoning_samples, 4);
        assert!(
            nearly(zero.reasoning_chars, DECAY * 1_040.0),
            "{}",
            zero.reasoning_chars
        );
    }

    #[test]
    fn unit__record__gain_averages_the_rescued_share() {
        let mut stats = AdaptiveStats::default();
        // A rescued request seeds the average at one.
        stats.record(
            pair("m", "schema"),
            RequestOutcome {
                rescued: true,
                ..passed()
            },
        );
        assert!(nearly(stats.snapshot()[0].stats.gain, 1.0));
        // Three unrepaired, unrescued requests decay it toward zero.
        for _ in 0..3 {
            stats.record(pair("m", "schema"), passed());
        }
        let decayed = DECAY * DECAY * DECAY;
        assert!(
            nearly(stats.snapshot()[0].stats.gain, decayed),
            "{}",
            stats.snapshot()[0].stats.gain
        );
        // A repair-gained request is a rescue by definition (the
        // controller sets `rescued` alongside `repair_gained`).
        let mut stats = AdaptiveStats::default();
        stats.record(
            pair("m", "schema"),
            RequestOutcome {
                repair_gained: true,
                rescued: true,
                ..failed(1)
            },
        );
        assert!(nearly(stats.snapshot()[0].stats.gain, 1.0));
        // A plain first-pass never counts as a rescue.
        let mut stats = AdaptiveStats::default();
        stats.record(pair("m", "schema"), passed());
        assert!(nearly(stats.snapshot()[0].stats.gain, 0.0));
    }

    #[test]
    fn unit__gate__reads_one_pair_and_cold_starts_read_none() {
        let mut stats = AdaptiveStats::default();
        assert_eq!(stats.gate("m", "schema"), None, "no pair yet");
        stats.record(
            pair("m", "schema"),
            RequestOutcome {
                rescued: true,
                ..passed()
            },
        );
        let gate = stats.gate("m", "schema").expect("the pair is held");
        assert_eq!(gate.samples, 1);
        // A rescue by repair says nothing about the stages that never
        // ran: their shares stay cold.
        assert_eq!(runs_of(gate.parallel), (0, 0.0));
        assert_eq!(runs_of(gate.think), (0, 0.0));
        // Another family, even on the same model, is a different pair.
        assert_eq!(stats.gate("m", "consensus"), None);
        assert_eq!(stats.gate("other", "schema"), None);
    }

    /// A request that issued `samples` extra samples. When one of them
    /// replaced the first answer, the stage gained and the request was
    /// rescued, as the controller records it.
    fn sampled(samples: u32, gained: bool) -> RequestOutcome {
        RequestOutcome {
            samples,
            parallel_gained: gained,
            rescued: gained,
            ..failed(samples)
        }
    }

    /// A request that ran a thinking re-ask which settled it or not.
    fn reasked(gained: bool) -> RequestOutcome {
        RequestOutcome {
            think_used: true,
            think_gained: gained,
            ..failed(1)
        }
    }

    #[test]
    fn unit__record__parallel_gain_averages_only_over_requests_that_sampled() {
        let share = |stats: &AdaptiveStats| {
            let gate = stats.gate("m", "schema").expect("the pair is held");
            (gate.parallel.samples, gate.parallel.gain)
        };
        let mut stats = AdaptiveStats::default();
        // A request the repair alone saved leaves the sampling record
        // cold, however it ended.
        stats.record(
            pair("m", "schema"),
            RequestOutcome {
                repair_gained: true,
                rescued: true,
                ..failed(1)
            },
        );
        assert_eq!(share(&stats), (0, 0.0));

        // A resample that replaced the answer opens the share; one that
        // replaced nothing makes it the plain average of the two; a
        // request without samples leaves it where it is.
        stats.record(pair("m", "schema"), sampled(3, true));
        assert_eq!(share(&stats), (1, 1.0));
        stats.record(pair("m", "schema"), sampled(2, false));
        assert_eq!(share(&stats).0, 2);
        assert!(nearly(share(&stats).1, 0.5), "{}", share(&stats).1);
        stats.record(pair("m", "schema"), passed());
        assert_eq!(share(&stats), (2, 0.5));
    }

    #[test]
    fn unit__record__think_gain_averages_only_over_requests_that_reasked() {
        let share = |stats: &AdaptiveStats| {
            let gate = stats.gate("m", "schema").expect("the pair is held");
            (gate.think.samples, gate.think.gain)
        };
        let mut stats = AdaptiveStats::default();
        stats.record(pair("m", "schema"), sampled(3, true));
        assert_eq!(share(&stats), (0, 0.0), "a resample is not a re-ask");

        stats.record(pair("m", "schema"), reasked(true));
        assert_eq!(share(&stats), (1, 1.0));
        stats.record(pair("m", "schema"), reasked(false));
        assert_eq!(share(&stats).0, 2);
        assert!(nearly(share(&stats).1, 0.5), "{}", share(&stats).1);
        stats.record(pair("m", "schema"), sampled(2, false));
        assert_eq!(share(&stats), (2, 0.5));
    }

    #[test]
    fn unit__record__repair_gain_averages_only_over_requests_that_repaired() {
        let runs = |stats: &AdaptiveStats| {
            let stats = stats.snapshot()[0].stats;
            (stats.repair_runs, stats.repair_gain)
        };
        let mut stats = AdaptiveStats::default();
        stats.record(pair("m", "schema"), passed());
        assert_eq!(runs(&stats), (0, 0.0), "no repair yet");
        stats.record(
            pair("m", "schema"),
            RequestOutcome {
                repairs: 1,
                repair_gained: true,
                rescued: true,
                ..failed(1)
            },
        );
        assert_eq!(runs(&stats), (1, 1.0));
        stats.record(
            pair("m", "schema"),
            RequestOutcome {
                repairs: 1,
                ..failed(1)
            },
        );
        assert_eq!(runs(&stats).0, 2);
        assert!(nearly(runs(&stats).1, 0.5), "{}", runs(&stats).1);
    }

    #[test]
    fn unit__record__votes_count_every_vote_taken() {
        let mut stats = AdaptiveStats::default();
        stats.record(pair("m", "consensus"), passed());
        assert_eq!(stats.snapshot()[0].stats.vote_samples, 0);
        for agreed in [true, false] {
            stats.record(
                pair("m", "consensus"),
                RequestOutcome {
                    agreement: Some(agreed),
                    ..failed(2)
                },
            );
        }
        stats.record(pair("m", "consensus"), passed());
        assert_eq!(
            stats.snapshot()[0].stats.vote_samples,
            2,
            "one per vote, apart from its result"
        );
    }

    #[test]
    fn unit__record__cost_totals_sum_every_call_and_count_every_accepted_answer() {
        let mut stats = AdaptiveStats::default();
        stats.record(
            pair("m", "schema"),
            RequestOutcome {
                accepted: true,
                prompt_tokens: 100,
                completion_tokens: 20,
                engine_ms: 900,
                ..passed()
            },
        );
        stats.record(
            pair("m", "schema"),
            RequestOutcome {
                accepted: false,
                prompt_tokens: 310,
                completion_tokens: 75,
                engine_ms: 2_400,
                ..failed(2)
            },
        );
        // An engine that reports no usage still spent its calls.
        stats.record(pair("m", "schema"), passed());

        let totals = stats.snapshot()[0].stats;
        assert_eq!(
            totals.calls, 5,
            "each first attempt, plus the two extra calls"
        );
        assert_eq!(totals.accepted, 2);
        assert_eq!(totals.prompt_tokens, 410);
        assert_eq!(totals.completion_tokens, 95);
        assert_eq!(totals.engine_ms, 3_300);
    }

    #[test]
    fn unit__model_class__strips_the_tag_to_the_base() {
        assert_eq!(model_class("qwen3:0.6b"), "qwen3");
        assert_eq!(model_class("Qwen3:8B"), "qwen3");
        assert_eq!(model_class("m"), "m");
        assert_eq!(model_class(""), "");
    }

    #[test]
    fn unit__gate__a_cold_pair_borrows_its_class_record() {
        // A sibling build of the same base model, measured to a
        // confident zero-payoff vote: the cold pair starts from that
        // record instead of blind full size.
        let mut stats = AdaptiveStats::default();
        for _ in 0..WILSON_CUT_RUNS {
            stats.record(
                pair("qwen3:0.6b", "consensus"),
                RequestOutcome {
                    samples: 2,
                    ..failed(2)
                },
            );
        }
        let gate = stats
            .gate("qwen3:8b", "consensus")
            .expect("the class record arms the cold pair");
        assert_eq!(gate.samples, WILSON_CUT_RUNS);
        assert_eq!(gate.parallel.samples, WILSON_CUT_RUNS);
        assert_eq!(gate.parallel.paid, 0);
        // Reasoning lengths and vote agreement stay per-model.
        assert_eq!(gate.reasoning.samples, 0);
        assert_eq!(gate.votes.samples, 0);
        assert!(
            wilson_upper(gate.parallel.paid, gate.parallel.samples) < MIN_GAIN,
            "the borrowed record clears the cut bar"
        );
    }

    #[test]
    fn unit__gate__a_pairs_own_record_pools_with_its_class() {
        let mut stats = AdaptiveStats::default();
        for _ in 0..6 {
            stats.record(
                pair("qwen3:0.6b", "consensus"),
                RequestOutcome {
                    samples: 2,
                    ..failed(2)
                },
            );
        }
        for _ in 0..4 {
            stats.record(
                pair("qwen3:8b", "consensus"),
                RequestOutcome {
                    samples: 2,
                    ..failed(2)
                },
            );
        }
        let gate = stats
            .gate("qwen3:8b", "consensus")
            .expect("the pair is held");
        assert_eq!(gate.samples, 10);
        assert_eq!(gate.parallel.samples, 10);
    }

    #[test]
    fn unit__gate__another_class_or_family_never_borrows() {
        let mut stats = AdaptiveStats::default();
        stats.record(pair("qwen3:0.6b", "consensus"), failed(1));
        assert_eq!(
            stats.gate("llama3:8b", "consensus"),
            None,
            "another base model is a stranger"
        );
        assert_eq!(
            stats.gate("qwen3:8b", "schema"),
            None,
            "another task family is a stranger"
        );
    }

    #[test]
    fn unit__record__a_stage_share_is_a_plain_average_over_its_first_window_then_decays() {
        let mut stats = AdaptiveStats::default();
        // One payoff, then a window of fruitless runs: the share a stage
        // is first judged on is exactly one payoff in the window. Seeded
        // from the first run alone, a moving average would still read
        // that one run as more than half the share here.
        stats.record(
            pair("m", "consensus"),
            RequestOutcome {
                search_used: true,
                search_gained: true,
                ..failed(3)
            },
        );
        for _ in 1..RUN_WINDOW {
            stats.record(
                pair("m", "consensus"),
                RequestOutcome {
                    search_used: true,
                    search_gained: false,
                    ..failed(3)
                },
            );
        }
        // The gate reads the pooled payoff rate - the same currency the
        // cut bars judge - so the window's one payoff reads as exactly
        // one payoff over the window's runs.
        let at_window = stats
            .gate("m", "consensus")
            .expect("the pair is held")
            .search;
        assert_eq!(at_window.samples, RUN_WINDOW);
        let window = f64::from(u32::try_from(RUN_WINDOW).unwrap_or(u32::MAX));
        assert!(nearly(at_window.gain, 1.0 / window), "{}", at_window.gain);
        assert_eq!(at_window.paid, 1);

        // Past the window the share decays from that average, and a
        // payoff moves it by one step from wherever it stands. The decay
        // itself lives in the record's row; the gate sees it as the
        // payoff count the decaying share still amounts to.
        stats.record(
            pair("m", "consensus"),
            RequestOutcome {
                search_used: true,
                search_gained: false,
                ..failed(3)
            },
        );
        let decayed = stats
            .gate("m", "consensus")
            .expect("the pair is held")
            .search;
        let row = stats
            .snapshot()
            .into_iter()
            .find(|row| row.model == "m" && row.task_family == "consensus")
            .expect("the pair is held");
        assert!(nearly(row.stats.search_gain, DECAY / window));
        assert_eq!(decayed.paid, 1);
        stats.record(
            pair("m", "consensus"),
            RequestOutcome {
                search_used: true,
                search_gained: true,
                ..failed(3)
            },
        );
        let moved = stats
            .gate("m", "consensus")
            .expect("the pair is held")
            .search;
        let row = stats
            .snapshot()
            .into_iter()
            .find(|row| row.model == "m" && row.task_family == "consensus")
            .expect("the pair is held");
        assert!(
            nearly(
                row.stats.search_gain,
                DECAY * (DECAY / window) + 1.0 - DECAY
            ),
            "{}",
            row.stats.search_gain
        );
        // One step from wherever it stood: the decaying window was still
        // worth one payoff after rounding, the new payoff makes two.
        assert_eq!(moved.paid, 2);
    }

    #[test]
    fn unit__gate__a_strong_pair_keeps_a_paying_sampling_share_however_many_requests_passed() {
        let mut stats = AdaptiveStats::default();
        // Nearly every request passes on its first attempt; the few that
        // sampled were saved by it half the time.
        for _ in 0..96 {
            stats.record(pair("m", "schema"), passed());
        }
        for gained in [true, false, true, false] {
            stats.record(pair("m", "schema"), sampled(4, gained));
        }
        let gate = stats.gate("m", "schema").expect("the pair is held");
        assert_eq!(gate.samples, 100);
        assert_eq!(runs_of(gate.parallel), (4, 0.5));
        assert_eq!(runs_of(gate.think), (0, 0.0), "nothing re-asked");
        // The all-request rescue share is telemetry, and it reads low:
        // taken for the stages' worth, it would have cut a paying one.
        let rescue_share = stats.snapshot()[0].stats.gain;
        assert!(
            rescue_share < super::super::router::learned::MIN_GAIN,
            "{rescue_share}"
        );
    }

    #[test]
    fn unit__record__stage_spend_accumulates_per_stage_since_start() {
        use super::super::cost::{StageCost, StageSpend, Tokens};
        let mut stats = AdaptiveStats::default();
        let key = pair("m", "schema");

        let mut repaired = passed();
        repaired.stage_spend.charge(&StageCost {
            name: "repair",
            ms: 40,
            tokens: Some(Tokens {
                prompt: 30,
                completion: 2,
            }),
            engine_ms: Some(25),
        });
        stats.record(key, repaired);

        let mut sampled = passed();
        sampled.stage_spend.charge(&StageCost {
            name: "parallel",
            ms: 90,
            tokens: None,
            engine_ms: None,
        });
        stats.record(pair("m", "schema"), sampled);

        let snapshot = &stats.snapshot()[0].stats.stage_spend;
        assert_eq!(
            snapshot.repair,
            StageSpend {
                runs: 1,
                prompt_tokens: 30,
                completion_tokens: 2,
                engine_ms: 25,
                wall_ms: 40,
            }
        );
        assert_eq!(
            snapshot.parallel,
            StageSpend {
                runs: 1,
                wall_ms: 90,
                ..StageSpend::default()
            }
        );
        assert_eq!(snapshot.think, StageSpend::default());
    }
}
