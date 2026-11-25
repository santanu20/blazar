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

/// What the statistics of one (model, task family) pair measured.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LearnedGate {
    /// Share of escalations that ended with a passing or consensus candidate.
    pub gain: f64,
    /// Requests the share rests on.
    pub samples: u64,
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
        LearnedGate { gain, samples }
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
