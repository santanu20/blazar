//! Learned gating: what the per-(model, task family) statistics say
//! about spending extra calls here, applied to a drawn plan. Statistics
//! can only take stages away or shrink a burst; they never add work.

use super::{RoutePlan, Stage, reason};
use crate::adaptive::budget::{self, Budget};

/// A pair is only judged once this many requests shaped its numbers.
pub const MIN_SAMPLES: u64 = 30;
/// Below this share of rescued escalations the optional stages are skipped.
pub const MIN_GAIN: f64 = 0.05;
/// Smallest burst multiplier: a weak gain still keeps a quarter of the burst.
const SCALE_FLOOR: f64 = 0.25;
/// Smallest reasoning budget any pair gets, in characters. A pair is
/// only ever cut once it is measured, so the floor never stands in for a
/// measurement; it keeps a pair of very short reasoners from cutting a
/// legitimately longer attempt after a single digit budget.
pub const REASONING_FLOOR: u32 = 4096;
/// Standard deviations above the mean a reasoning length may reach
/// before it is read as a ramble: about one healthy attempt in 30,000.
const CUT_SPREAD: f64 = 4.0;
/// The wider margin a pair gets once its cuts stopped paying off: cuts
/// that rarely end in a passing answer were landing on legitimate
/// reasoning, so the budget moves further out, never in.
const LOOSE_CUT_SPREAD: f64 = 6.0;
/// Share of cuts that must end with a passing answer for the margin to
/// stay at [`CUT_SPREAD`].
const CUT_GAIN_FLOOR: f64 = 0.5;
/// Share of search runs that must end with the search's own answer for
/// the `auto` policy to keep offering the search. The search only runs
/// on requests the rest of the ladder already failed, so even a modest
/// rescue rate is pure gain; under this it spends calls for nothing.
pub const SEARCH_MIN_GAIN: f64 = 0.1;

/// What the statistics of one (model, task family) pair measured.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LearnedGate {
    /// Share of escalations that ended with a passing or consensus candidate.
    pub gain: f64,
    /// Requests the share rests on.
    pub samples: u64,
    /// The pair's reasoning lengths: what a passing first attempt
    /// needed, and what cutting the others bought.
    pub reasoning: ReasoningRead,
    /// What the pair's search runs bought.
    pub search: SearchRead,
}

/// The search runs one pair measured.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SearchRead {
    /// Requests that ran the search.
    pub samples: u64,
    /// Share of the runs that ended with the search's own answer.
    pub gain: f64,
}

/// The reasoning lengths one pair measured.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ReasoningRead {
    /// Passing first attempts the two averages rest on.
    pub samples: u64,
    /// Mean reasoning length of a passing first attempt, in characters.
    pub mean: f64,
    /// Variance of the same lengths, in characters squared.
    pub variance: f64,
    /// First attempts whose reasoning was cut.
    pub cuts: u64,
    /// Share of the cuts that ended with a passing answer.
    pub cut_gain: f64,
}

/// The reasoning budget of one pair, in characters: a streaming first
/// attempt that reasons past it while showing no answer is cut. The
/// budget sits well above every length the pair's passing attempts
/// needed - the wider of four standard deviations over the mean and
/// three times the mean, never under [`REASONING_FLOOR`] - so it catches
/// a ramble early and leaves a legitimate long think alone. `None` while
/// fewer than [`MIN_SAMPLES`] passing attempts were measured: a budget
/// nobody measured would be a guess, and a wrong guess costs answers.
#[must_use]
pub fn reasoning_budget(gate: Option<LearnedGate>) -> Option<u32> {
    let reasoning = gate?.reasoning;
    if reasoning.samples < MIN_SAMPLES {
        return None;
    }
    let spread = if reasoning.cuts >= MIN_SAMPLES && reasoning.cut_gain < CUT_GAIN_FLOOR {
        LOOSE_CUT_SPREAD
    } else {
        CUT_SPREAD
    };
    let chars = (reasoning.mean + spread * reasoning.variance.sqrt())
        .max(reasoning.mean * 3.0)
        .max(f64::from(REASONING_FLOOR));
    Some(characters_of(chars))
}

/// A measured length in whole characters. The value is non-negative and
/// far below the integer range; the clamp only states it.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn characters_of(value: f64) -> u32 {
    value.clamp(0.0, f64::from(u32::MAX)).round() as u32
}

/// Burst multiplier for a measured gain: twice the gain, kept between
/// [`SCALE_FLOOR`] and full size. A pair with too few samples carries no
/// measurement yet and runs at full size.
#[must_use]
pub fn parallel_scale(gate: Option<LearnedGate>) -> f64 {
    match gate {
        Some(gate) if gate.samples >= MIN_SAMPLES => (2.0 * gate.gain).clamp(SCALE_FLOOR, 1.0),
        _ => 1.0,
    }
}

/// Whether the pair's record still speaks for the tree search. True for
/// a cold pair and until [`MIN_SAMPLES`] search runs were counted: an
/// unmeasured search is never switched off, only a measured fruitless
/// one. Consulted by the `auto` search policy alone - `on` is the
/// operator's explicit choice and `off` never asks.
#[must_use]
pub fn search_pays_off(gate: Option<LearnedGate>) -> bool {
    let Some(search) = gate.map(|gate| gate.search) else {
        return true;
    };
    search.samples < MIN_SAMPLES || search.gain >= SEARCH_MIN_GAIN
}

/// Apply learned gating to a drawn plan. For a pair whose measured gain
/// is about zero, the sampling and thinking stages are skipped and the
/// burst collapses to one call. Repair is never skipped: a failed schema
/// has to be answered whatever the statistics say.
#[must_use]
pub fn adjust(plan: RoutePlan, gate: Option<LearnedGate>) -> RoutePlan {
    let measured_nothing =
        gate.is_some_and(|gate| gate.samples >= MIN_SAMPLES && gate.gain < MIN_GAIN);
    if !measured_nothing {
        return plan;
    }
    let RoutePlan {
        ladder,
        budget,
        budget_source: _,
        mut reasons,
    } = plan;
    RoutePlan {
        ladder: ladder
            .into_iter()
            .filter(|stage| !matches!(stage, Stage::Parallel | Stage::Think))
            .collect(),
        budget: Budget {
            max_parallel: 1,
            ..budget
        },
        budget_source: budget::source::LEARNED,
        reasons: {
            reasons.push(reason::LEARNED_NO_GAIN);
            reasons
        },
    }
}

#[cfg(test)]
mod tests {
    #![allow(non_snake_case)] // suite convention: unit__scenario__expected

    use super::*;
    use blazar_core::DecomposeMode;

    fn nearly(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-9
    }

    fn drawn(ladder: &[Stage]) -> RoutePlan {
        RoutePlan {
            ladder: ladder.to_vec(),
            budget: Budget {
                max_calls: 7,
                max_parallel: 4,
                deadline_ms: 120_000,
            },
            budget_source: budget::source::HEADROOM,
            reasons: vec![reason::TRUSTED_CHECK, reason::DEEP_CONSENSUS],
        }
    }

    /// The statistics of a pair, as the router would receive them.
    fn reading(gain: f64, samples: u64) -> LearnedGate {
        LearnedGate {
            gain,
            samples,
            reasoning: ReasoningRead::default(),
            search: SearchRead::default(),
        }
    }

    /// The reasoning lengths of a measured pair.
    fn measured(mean: f64, sigma: f64, cuts: u64, cut_gain: f64) -> LearnedGate {
        LearnedGate {
            reasoning: ReasoningRead {
                samples: MIN_SAMPLES,
                mean,
                variance: sigma * sigma,
                cuts,
                cut_gain,
            },
            ..reading(1.0, MIN_SAMPLES)
        }
    }

    #[test]
    fn unit__reasoning_budget__none_until_the_pair_is_measured() {
        assert_eq!(reasoning_budget(None), None, "no statistics: cold start");
        let cold = LearnedGate {
            reasoning: ReasoningRead {
                samples: MIN_SAMPLES - 1,
                mean: 1000.0,
                ..ReasoningRead::default()
            },
            ..reading(1.0, 10_000)
        };
        assert_eq!(
            reasoning_budget(Some(cold)),
            None,
            "the request count does not stand in for measured lengths"
        );
        assert_eq!(
            reasoning_budget(Some(measured(1000.0, 0.0, 0, 0.0))),
            Some(REASONING_FLOOR),
            "at the floor"
        );
    }

    #[test]
    fn unit__reasoning_budget__sits_above_every_measured_length() {
        for (mean, sigma, expected) in [
            // mean + 4 sigma, three times the mean, the floor: the widest wins.
            (1000.0, 500.0, 4096),
            (5000.0, 2000.0, 15_000),
            (2000.0, 3000.0, 14_000),
            (100_000.0, 1.0, 300_000),
            (0.0, 0.0, REASONING_FLOOR),
        ] {
            assert_eq!(
                reasoning_budget(Some(measured(mean, sigma, 0, 0.0))),
                Some(expected),
                "mean {mean}, sigma {sigma}"
            );
        }
    }

    #[test]
    fn unit__reasoning_budget__loosens_once_the_cuts_stop_paying_off() {
        let budget =
            |cuts, cut_gain| reasoning_budget(Some(measured(5000.0, 2000.0, cuts, cut_gain)));
        assert_eq!(
            budget(MIN_SAMPLES, CUT_GAIN_FLOOR),
            Some(15_000),
            "cuts that pay off keep the margin"
        );
        assert_eq!(
            budget(MIN_SAMPLES, CUT_GAIN_FLOOR.next_down()),
            Some(17_000),
            "cuts that stopped paying off move it out"
        );
        assert_eq!(
            budget(MIN_SAMPLES - 1, 0.0),
            Some(15_000),
            "too few cuts to judge"
        );
        assert_eq!(budget(10_000, 1.0), Some(15_000), "every cut paid off");
    }

    #[test]
    fn unit__parallel_scale__full_size_until_the_pair_is_judged() {
        assert!(
            nearly(parallel_scale(None), 1.0),
            "no statistics: cold start"
        );
        assert!(
            nearly(parallel_scale(Some(reading(0.0, MIN_SAMPLES - 1))), 1.0),
            "one request short of the sample floor"
        );
        assert!(nearly(
            parallel_scale(Some(reading(0.25, MIN_SAMPLES))),
            0.5
        ));
    }

    #[test]
    fn unit__parallel_scale__twice_the_gain_between_floor_and_full_size() {
        for (gain, expected) in [
            (0.6, 1.0),
            (0.5, 1.0),
            (0.375, 0.75),
            (0.25, 0.5),
            (0.1, 0.25),
            (0.0, 0.25),
            (-1.0, 0.25),
        ] {
            assert!(
                nearly(parallel_scale(Some(reading(gain, 40))), expected),
                "gain {gain}"
            );
        }
    }

    #[test]
    fn unit__adjust__skips_parallel_and_think_once_the_gain_is_about_zero() {
        let everything = drawn(&[Stage::Direct, Stage::Repair, Stage::Think, Stage::Parallel]);
        let skipped = |gate| {
            !adjust(everything.clone(), gate)
                .ladder
                .contains(&Stage::Parallel)
        };

        // The sample floor: one request short keeps the stages.
        assert!(
            !skipped(Some(reading(0.0, MIN_SAMPLES - 1))),
            "below the floor"
        );
        assert!(skipped(Some(reading(0.0, MIN_SAMPLES))), "at the floor");
        // The gain edge: exactly the minimum is not below it.
        assert!(
            !skipped(Some(reading(MIN_GAIN, MIN_SAMPLES))),
            "at the gain edge"
        );
        assert!(
            skipped(Some(reading(MIN_GAIN.next_down(), MIN_SAMPLES))),
            "one representable step below the gain edge"
        );
        assert!(!skipped(Some(reading(0.4, 10_000))), "a healthy gain");
        assert!(!skipped(None), "no statistics: cold start");
    }

    #[test]
    fn unit__search_pays_off__only_a_measured_fruitless_search_is_switched_off() {
        let searched = |gain: f64, samples: u64| {
            let mut gate = reading(1.0, 10_000);
            gate.search = SearchRead { samples, gain };
            Some(gate)
        };
        assert!(search_pays_off(None), "no statistics: cold start");
        assert!(
            search_pays_off(searched(0.0, MIN_SAMPLES - 1)),
            "too few search runs to judge"
        );
        assert!(
            search_pays_off(searched(SEARCH_MIN_GAIN, MIN_SAMPLES)),
            "at the gain edge"
        );
        assert!(
            !search_pays_off(searched(SEARCH_MIN_GAIN.next_down(), MIN_SAMPLES)),
            "one representable step below the gain edge"
        );
        assert!(search_pays_off(searched(0.9, 10_000)), "a paying search");
    }

    #[test]
    fn unit__adjust__never_skips_repair_nor_the_stages_it_does_not_own() {
        let gated = adjust(
            drawn(&[
                Stage::Decompose(DecomposeMode::MapReduce),
                Stage::Direct,
                Stage::Repair,
                Stage::Parallel,
                Stage::Think,
                Stage::Search,
            ]),
            Some(reading(0.0, MIN_SAMPLES)),
        );
        assert_eq!(
            gated.ladder,
            [
                Stage::Decompose(DecomposeMode::MapReduce),
                Stage::Direct,
                Stage::Repair,
                Stage::Search
            ]
        );
        assert_eq!(
            gated.budget.max_parallel, 1,
            "the burst collapses to one call"
        );
        assert_eq!(gated.budget.max_calls, 7, "the call ceiling is untouched");
        assert_eq!(gated.budget.deadline_ms, 120_000);
        assert_eq!(gated.budget_source, budget::source::LEARNED);
        assert_eq!(
            gated.reasons,
            [
                reason::TRUSTED_CHECK,
                reason::DEEP_CONSENSUS,
                reason::LEARNED_NO_GAIN
            ],
            "the learned reason is appended after the rule reasons"
        );
    }

    #[test]
    fn unit__adjust__hands_back_the_plan_untouched_when_nothing_is_measured() {
        let plan = drawn(&[Stage::Direct, Stage::Parallel, Stage::Think]);
        assert_eq!(adjust(plan.clone(), None), plan);
        assert_eq!(
            adjust(plan.clone(), Some(reading(0.0, MIN_SAMPLES - 1))),
            plan
        );
        assert_eq!(adjust(plan.clone(), Some(reading(MIN_GAIN, 1_000))), plan);
    }
}
