//! Per-(model, task family) statistics for the adaptive router. Every
//! number except the request count is an exponential moving average, so
//! the learned gate reads what a pair does lately, not what it did when
//! it was first seen. Bounded by construction: past the cap, the pair
//! that went longest without an update makes room.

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
    /// Extra samples the request issued.
    pub samples: u32,
    /// `Some(true)` when a vote agreed, `Some(false)` when it split,
    /// `None` when none was taken.
    pub agreement: Option<bool>,
    /// A stage rescued the request: the repair was accepted, or a
    /// resample (a passing sample, or a consensus plurality) replaced
    /// the first answer. This is the numerator of `gain`.
    pub rescued: bool,
    /// The request ran a thinking re-ask.
    pub think_used: bool,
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
    /// Gain derivation: the share of adaptive requests that a stage
    /// rescued - the repair was accepted, or a resample replaced the
    /// baseline (a passing sample, or a consensus plurality) - divided
    /// by the adaptive requests recorded for the pair. It is the number
    /// the learned gate reads: extra calls bought a better answer this
    /// often, so a pair near zero should stop paying for them.
    pub gain: f64,
    /// Share of requests that ran a thinking re-ask.
    pub think_used: f64,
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
}

impl FamilyStats {
    fn observe(&mut self, outcome: RequestOutcome) {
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
                gain: flag(outcome.rescued),
                think_used: flag(outcome.think_used),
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
            };
            self.observe_reasoning(outcome.reasoning_chars);
            self.observe_cut(outcome);
            self.observe_search(outcome);
            self.observe_decompose(outcome);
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
        self.observe_reasoning(outcome.reasoning_chars);
        self.observe_cut(outcome);
        self.observe_search(outcome);
        self.observe_decompose(outcome);
    }

    /// Fold one search run into its count and its gain share. Only
    /// requests that ran the search are counted, so the share is the
    /// rescue rate of the search itself, whatever the pair's other
    /// traffic.
    fn observe_search(&mut self, outcome: RequestOutcome) {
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
    fn observe_decompose(&mut self, outcome: RequestOutcome) {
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
    fn observe_cut(&mut self, outcome: RequestOutcome) {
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
/// requests that ran the stage count, and the first run seeds the share
/// instead of averaging a zero into it.
fn fold_run(runs: &mut u64, gain: &mut f64, gained: bool) {
    *runs += 1;
    let sample = f64::from(u8::from(gained));
    *gain = if *runs == 1 {
        sample
    } else {
        step(*gain, sample)
    };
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

impl AdaptiveStats {
    /// Fold one finished request into its pair's averages, creating the
    /// pair when it is new. Past [`MAX_ENTRIES`] pairs, the one updated
    /// longest ago makes room.
    pub fn record(&mut self, key: StatsKey, outcome: RequestOutcome) {
        self.clock = self.clock.wrapping_add(1).max(1);
        let stamp = self.clock;
        let pairs_before = self.entries.len();
        let entry = self.entries.entry(key).or_default();
        entry.stats.observe(outcome);
        entry.last_update = stamp;
        let arrived = self.entries.len() > pairs_before;
        if arrived && self.entries.len() > MAX_ENTRIES {
            self.evict_oldest();
        }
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

    /// The learned-gate reading for one pair: the gain it measured, the
    /// request count that gain rests on, the reasoning lengths the
    /// streaming cutoff budgets from, and what the search runs bought.
    /// `None` while the pair is a cold start - the router then runs at
    /// full size. The lookup is exact: a pair recorded under another
    /// family never gates this one.
    #[must_use]
    pub fn gate(&self, model: &str, task_family: &str) -> Option<LearnedGate> {
        let entry = self.entries.get(&StatsKey {
            model: model.to_string(),
            task_family: task_family.to_string(),
        })?;
        Some(LearnedGate {
            gain: entry.stats.gain,
            samples: entry.stats.requests,
            reasoning: ReasoningRead {
                samples: entry.stats.reasoning_samples,
                mean: entry.stats.reasoning_chars,
                variance: entry.stats.reasoning_variance,
                cuts: entry.stats.reasoning_cuts,
                cut_gain: entry.stats.reasoning_cut_gain,
            },
            votes: VoteRead {
                samples: entry.stats.vote_samples,
                agreement: entry.stats.agreement.unwrap_or_default(),
            },
            search: Share {
                samples: entry.stats.search_runs,
                gain: entry.stats.search_gain,
            },
            decompose: DecomposeRead {
                agent: Share {
                    samples: entry.stats.decompose_agent_runs,
                    gain: entry.stats.decompose_agent_gain,
                },
                map: Share {
                    samples: entry.stats.decompose_map_runs,
                    gain: entry.stats.decompose_map_gain,
                },
            },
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
                "agreement",
                "decompose_agent_gain",
                "decompose_agent_runs",
                "decompose_map_gain",
                "decompose_map_runs",
                "decompose_used",
                "extra_calls",
                "first_pass",
                "gain",
                "model",
                "reasoning_chars",
                "reasoning_cut_gain",
                "reasoning_cuts",
                "reasoning_samples",
                "reasoning_variance",
                "repair_gained",
                "repairs",
                "requests",
                "samples",
                "search_gain",
                "search_runs",
                "task_family",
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

        // The first search that answered seeds the share at one, a
        // fruitless search moves it one step, and a request without a
        // search leaves it where it is.
        stats.record(pair("m", "consensus"), searched(true));
        assert!(nearly(search_share(&stats).1, 1.0));
        stats.record(pair("m", "consensus"), searched(false));
        assert_eq!(search_share(&stats).0, 2);
        assert!(
            nearly(search_share(&stats).1, DECAY),
            "{}",
            search_share(&stats).1
        );
        stats.record(pair("m", "consensus"), failed(3));
        assert_eq!(search_share(&stats), (2, DECAY));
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

        // Each mode counts and seeds its own share; the other one is
        // not touched by it.
        stats.record(pair("m", "chat"), decomposed(true, true));
        stats.record(pair("m", "chat"), decomposed(true, false));
        let ((agent_runs, agent_gain), map) = shares(&stats);
        assert_eq!((agent_runs, map), (2, (0, 0.0)));
        assert!(nearly(agent_gain, DECAY), "{agent_gain}");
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
        assert!(nearly(gate.gain, 1.0));
        assert_eq!(gate.samples, 1);
        // Another family, even on the same model, is a different pair.
        assert_eq!(stats.gate("m", "consensus"), None);
        assert_eq!(stats.gate("other", "schema"), None);
    }
}
