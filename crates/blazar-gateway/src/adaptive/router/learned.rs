//! Learned gating: what the per-(model, task family) statistics say
//! about spending extra calls here, applied to a drawn plan. Statistics
//! can only take stages away or shrink a burst; they never add work. The
//! one choice they settle is between the two decompositions, which the
//! ladder already holds either way.

use super::{Decomposition, RoutePlan, Stage, reason};
use crate::adaptive::budget::{self, Budget};

/// A pair is only judged once this many requests shaped its numbers.
pub const MIN_SAMPLES: u64 = 30;
/// A stage whose runs paid off less often than this share is skipped,
/// once it ran often enough to be judged: [`MIN_SAMPLES`] times for the
/// sampling and thinking stages, [`DECOMPOSE_MIN_SAMPLES`] for a
/// decomposition.
pub const MIN_GAIN: f64 = 0.05;

/// Zero-payoff runs whose Wilson 95 percent upper bound sits under
/// [`MIN_GAIN`]: the least evidence a cut needs. 72 runs leave the
/// bound a hair above the bar, 73 puts it under.
pub const WILSON_CUT_RUNS: u64 = 73;
/// Runs one decomposition needs before its gain may overrule the fit
/// rule. Decompositions are rare next to ordinary traffic, so this sits
/// far below [`MIN_SAMPLES`].
pub const DECOMPOSE_MIN_SAMPLES: u64 = 6;
/// Every n-th request of a pair runs what its statistics would not have
/// picked - the other decomposition mode, or an escalation stage it cut
/// - so it is measured before it is judged for good.
pub const EXPLORE_EVERY: u64 = 4;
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
/// Votes a pair needs before its flip rate may arm the referee. Votes
/// cost whole bursts, so they arrive far slower than requests; ten of
/// them is a measured read, not a streak.
pub const VOTE_MIN_SAMPLES: u64 = 10;
/// Agreement share under which a measured pair owes the referee: when
/// more than one vote in ten splits, the plurality has a real chance of
/// beating the first answer, and the burst that buys it pays for
/// itself. Above it the pair's answers are stable and the vote would
/// re-confirm what the first attempt already said.
pub const REFEREE_AGREEMENT_FLOOR: f64 = 0.9;

/// What the statistics of one (model, task family) pair measured.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LearnedGate {
    /// Requests the pair answered.
    pub samples: u64,
    /// The pair's reasoning lengths: what a passing first attempt
    /// needed, and what cutting the others bought.
    pub reasoning: ReasoningRead,
    /// The pair's consensus votes: how often independent samples of the
    /// same request agreed with each other.
    pub votes: VoteRead,
    /// What the pair's sampling runs bought. Only requests that reached
    /// the sampling stage ran it, so this is read apart from `samples`:
    /// a strong pair answers most requests on the first attempt, and
    /// those requests say nothing about the stages they never needed.
    pub parallel: Share,
    /// What the pair's thinking re-asks bought, read apart for the same
    /// reason.
    pub think: Share,
    /// What the pair's terminal escalations to a warm sibling model
    /// bought, read apart for the same reason.
    pub escalate: Share,
    /// What the pair's search runs bought.
    pub search: Share,
    /// What the pair's decompositions bought, per mode.
    pub decompose: DecomposeRead,
}

/// Runs of one optional stage, and the share of them that paid off.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Share {
    /// Requests that ran the stage.
    pub samples: u64,
    /// Share of the runs that ended with the stage's own answer.
    pub gain: f64,
    /// Runs that paid off. The raw count behind the confidence bar a
    /// cut answers to; the gain is the same story, smoothed.
    pub paid: u64,
}

/// The decompose runs of one pair, one reading per mode.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DecomposeRead {
    /// The agent loop's runs.
    pub agent: Share,
    /// Map-reduce's runs.
    pub map: Share,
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

/// The consensus votes one pair took.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct VoteRead {
    /// Votes the agreement share rests on. A plain total, so the floor
    /// reads it directly; votes are rarer than requests, which is why
    /// their floor sits far below [`MIN_SAMPLES`].
    pub samples: u64,
    /// Share of the votes that agreed; 0 until one is taken.
    pub agreement: f64,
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

/// The thinking allowance one request's re-asks carry, in tokens: the
/// configured floor, scaled up to at most double once the pair's
/// passing first attempts measured a longer reasoning need (four
/// characters to the token, the wide average across templates). A cold
/// pair keeps the configured allowance: an unmeasured scale-up would
/// be a guess, and a wrong guess costs answers. The ceiling keeps the
/// raise a bounded concession; the caller's own completion cap is
/// never lowered - the allowance only ever adds to it, exactly as the
/// thinking re-ask always has.
#[must_use]
pub fn think_allowance(configured: u32, gate: Option<LearnedGate>) -> u32 {
    let Some(reasoning) = gate.map(|gate| gate.reasoning) else {
        return configured;
    };
    if reasoning.samples < MIN_SAMPLES {
        return configured;
    }
    let ceiling = configured.saturating_mul(2);
    let measured = reasoning.mean / CHARS_PER_TOKEN;
    let scaled = measured.clamp(f64::from(configured), f64::from(ceiling));
    // The value is bounded by the clamp above; the round only settles
    // which side of a half token it lands on.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let scaled = scaled.round() as u32;
    scaled.clamp(configured, ceiling)
}

/// Characters the allowance reads per token: the wide average across
/// chat templates, good enough for a clamped scale-up.
const CHARS_PER_TOKEN: f64 = 4.0;

/// Whether a measured flip rate pays for the answer-level vote: the
/// referee costs a burst of extra calls, so it is armed for the `auto`
/// policy only when the pair's own votes disagree often enough that a
/// plurality has a real chance of replacing the first answer. A cold or
/// stable pair keeps the plain first-pass settle; the `deep` policy
/// votes on its own reasoning-like evidence regardless of this gate.
#[must_use]
pub fn referee_pays_off(gate: Option<LearnedGate>) -> bool {
    let Some(votes) = gate.map(|gate| gate.votes) else {
        return false;
    };
    votes.samples >= VOTE_MIN_SAMPLES && votes.agreement < REFEREE_AGREEMENT_FLOOR
}

/// A measured length in whole characters. The value is non-negative and
/// far below the integer range; the clamp only states it.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn characters_of(value: f64) -> u32 {
    value.clamp(0.0, f64::from(u32::MAX)).round() as u32
}

/// Burst multiplier for the pair's sampling record: twice the share of
/// sampling runs that paid off, kept between [`SCALE_FLOOR`] and full
/// size. A pair with fewer than [`MIN_SAMPLES`] sampling runs carries no
/// measurement yet and runs at full size.
#[must_use]
pub fn parallel_scale(gate: Option<LearnedGate>) -> f64 {
    match gate {
        Some(gate) if gate.parallel.samples >= MIN_SAMPLES => {
            (2.0 * gate.parallel.gain).clamp(SCALE_FLOOR, 1.0)
        }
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

/// Whether the pair's own record measured the search paying off: enough
/// runs and a gain above the floor. Unlike [`search_pays_off`] an
/// untrained record is not evidence here - a search with nothing
/// external to score a candidate waits until the record speaks.
#[must_use]
pub fn search_measured_gain(gate: Option<LearnedGate>) -> bool {
    gate.is_some_and(|gate| {
        gate.search.samples >= MIN_SAMPLES && gate.search.gain >= SEARCH_MIN_GAIN
    })
}

/// Which decomposition the `auto` policy runs for one request. The fit
/// rule comes first: map-reduce while the call budget can extract every
/// chunk, otherwise the agent loop when the model can call tools, and
/// map-reduce over whatever it can cover when it cannot. Measurement
/// overrules the fit once both modes ran [`DECOMPOSE_MIN_SAMPLES`] times
/// for the pair - the mode whose answers stood more often wins, and a
/// tie keeps the fit. Until then every [`EXPLORE_EVERY`]-th
/// request of the pair runs the other mode, so the alternative is
/// measured; a fitted mode that already measured almost no gain is left
/// at once rather than after the full count.
#[must_use]
pub fn decompose(
    gate: Option<LearnedGate>,
    agent_available: bool,
    map_reduce_covers: bool,
) -> Decomposition {
    let fitted = if map_reduce_covers || !agent_available {
        Decomposition::MapReduce
    } else {
        Decomposition::Agent
    };
    let other = fitted.other();
    if other == Decomposition::Agent && !agent_available {
        return fitted;
    }
    let read = |mode| {
        let read = gate.map(|gate| gate.decompose);
        match mode {
            Decomposition::Agent => read.map(|read| read.agent),
            Decomposition::MapReduce => read.map(|read| read.map),
        }
    };
    let measured =
        |share: Option<Share>| share.is_some_and(|share| share.samples >= DECOMPOSE_MIN_SAMPLES);
    let gain_of = |share: Option<Share>| share.map_or(0.0, |share| share.gain);
    if measured(read(fitted)) && measured(read(other)) {
        return if gain_of(read(other)) > gain_of(read(fitted)) {
            other
        } else {
            fitted
        };
    }
    if measured(read(fitted)) && gain_of(read(fitted)) < MIN_GAIN {
        return other;
    }
    if gate.is_some_and(|gate| explores(gate.samples)) {
        other
    } else {
        fitted
    }
}

/// Whether a stage's own record says it stopped paying off: it ran
/// [`MIN_SAMPLES`] times and fewer than [`MIN_GAIN`] of its runs ended
/// with its own answer. A stage that ran less is unmeasured, and an
/// unmeasured stage is never cut.
#[must_use]
pub fn measured_fruitless(share: Share) -> bool {
    share.samples >= MIN_SAMPLES && wilson_upper(share.paid, share.samples) < MIN_GAIN
}

/// The normal quantile behind the 95 percent confidence bound.
pub const WILSON_Z: f64 = 1.96;

/// The Wilson score interval's upper bound for the share of runs that
/// paid off. With no payoffs at all it takes 73 runs for the bound to
/// fall under [`MIN_GAIN`], and one payoff among 75 keeps the stage.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn wilson_upper(paid: u64, samples: u64) -> f64 {
    if samples == 0 {
        return 1.0;
    }
    let n = f64::from(u32::try_from(samples).unwrap_or(u32::MAX));
    let k = f64::from(u32::try_from(paid).unwrap_or(u32::MAX));
    let z2 = WILSON_Z * WILSON_Z;
    let denominator = 1.0 + z2 / n;
    let centre = (k / n + z2 / (2.0 * n)) / denominator;
    let spread = WILSON_Z * (k * (n - k) / (n * n) + z2 / (4.0 * n * n)).sqrt() / denominator;
    centre + spread
}

/// Whether this request is the pair's explore slot: every
/// [`EXPLORE_EVERY`]-th request runs what the statistics cut, so a cut
/// stage keeps being measured and a pair that changed its ways is not
/// stuck with the verdict of its first runs.
#[must_use]
pub fn explores(samples: u64) -> bool {
    samples % EXPLORE_EVERY == EXPLORE_EVERY - 1
}

/// Apply learned gating to a drawn plan. Each optional escalation stage
/// is judged on its own record: the sampling stage once the pair's
/// sampling runs measured no gain, which also collapses the burst to one
/// call; the thinking stage once its re-asks measured no gain. Repair is
/// never skipped: a failed schema has to be answered whatever the
/// statistics say. On the pair's explore slot nothing is cut.
#[must_use]
pub fn adjust(plan: RoutePlan, gate: Option<LearnedGate>) -> RoutePlan {
    let Some(gate) = gate else {
        return plan;
    };
    let probing = explores(gate.samples);
    let cut_parallel = !probing && measured_fruitless(gate.parallel);
    let cut_think = !probing && measured_fruitless(gate.think);
    if !cut_parallel && !cut_think {
        return plan;
    }
    let RoutePlan {
        ladder,
        budget,
        budget_source,
        mut reasons,
    } = plan;
    let (budget, budget_source) = if cut_parallel {
        (
            Budget {
                max_parallel: 1,
                ..budget
            },
            budget::source::LEARNED,
        )
    } else {
        (budget, budget_source)
    };
    RoutePlan {
        ladder: ladder
            .into_iter()
            .filter(|stage| match stage {
                Stage::Parallel => !cut_parallel,
                Stage::Think => !cut_think,
                _ => true,
            })
            .collect(),
        budget,
        budget_source,
        reasons: {
            if cut_parallel {
                reasons.push(reason::LEARNED_NO_GAIN);
            }
            if cut_think {
                reasons.push(reason::LEARNED_THINK_NO_GAIN);
            }
            reasons
        },
    }
}

#[cfg(test)]
mod tests {
    #![allow(non_snake_case)] // suite convention: unit__scenario__expected

    use super::*;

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

    /// The statistics of a pair that answered so many requests.
    /// Runs that paid off, read back from the smoothed share a test
    /// hands in.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn paid_of(runs: u64, gain: f64) -> u64 {
        (f64::from(u32::try_from(runs).unwrap_or(u32::MAX)) * gain).round() as u64
    }

    fn reading(samples: u64) -> LearnedGate {
        LearnedGate {
            samples,
            ..LearnedGate::default()
        }
    }

    /// A pair whose sampling stage ran so many times, the share given as
    /// `(runs, gain)`.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn sampled(runs: u64, gain: f64, samples: u64) -> LearnedGate {
        LearnedGate {
            parallel: Share {
                samples: runs,
                gain,
                paid: paid_of(runs, gain),
            },
            ..reading(samples)
        }
    }

    /// A pair whose thinking stage ran so many times, `(runs, gain)`.
    fn reasked(runs: u64, gain: f64, samples: u64) -> LearnedGate {
        LearnedGate {
            think: Share {
                samples: runs,
                gain,
                paid: paid_of(runs, gain),
            },
            ..reading(samples)
        }
    }

    /// A pair whose sampling and thinking stages both ran enough times
    /// and never paid off, after answering so many requests.
    /// Both optional stages ran the given count of runs without one
    /// payoff - enough to clear the confidence bar once it reaches the
    /// Wilson threshold.
    fn fruitless(runs: u64, samples: u64) -> LearnedGate {
        LearnedGate {
            think: Share {
                samples: runs,
                gain: 0.0,
                paid: 0,
            },
            parallel: Share {
                samples: runs,
                gain: 0.0,
                paid: 0,
            },
            ..reading(samples)
        }
    }

    /// The statistics of a pair that decomposed so many times per mode,
    /// each reading given as `(runs, gain)`.
    fn decomposed(agent: (u64, f64), map: (u64, f64)) -> LearnedGate {
        let mut gate = reading(10_000);
        gate.decompose = DecomposeRead {
            agent: Share {
                samples: agent.0,
                gain: agent.1,
                paid: paid_of(agent.0, agent.1),
            },
            map: Share {
                samples: map.0,
                gain: map.1,
                paid: paid_of(map.0, map.1),
            },
        };
        gate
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
            ..reading(MIN_SAMPLES)
        }
    }

    #[test]
    fn unit__think_allowance__stays_at_the_configured_floor_until_measured() {
        assert_eq!(think_allowance(2048, None), 2048, "cold pair");
        let almost = LearnedGate {
            reasoning: ReasoningRead {
                samples: MIN_SAMPLES - 1,
                mean: 40_000.0,
                ..ReasoningRead::default()
            },
            ..reading(10_000)
        };
        assert_eq!(
            think_allowance(2048, Some(almost)),
            2048,
            "one sample short of the floor"
        );
    }

    #[test]
    fn unit__think_allowance__scales_with_the_measured_need_within_the_clamps() {
        for (mean_chars, expected) in [
            // Four characters to the token, between the configured
            // floor and double it; shorter needs keep the floor.
            (8_192.0, 2048),
            (10_755.0, 2689),
            (16_384.0, 4096),
            (40_000.0, 4096),
            (1_000.0, 2048),
        ] {
            assert_eq!(
                think_allowance(2048, Some(measured(mean_chars, 0.0, 0, 0.0))),
                expected,
                "mean {mean_chars} chars"
            );
        }
    }

    #[test]
    fn unit__think_allowance__a_higher_configured_floor_raises_the_whole_window() {
        // The window travels with the configuration: a floor of 4096
        // scales between 4096 and 8192, never below the operator's
        // setting.
        assert_eq!(
            think_allowance(4096, Some(measured(10_755.0, 0.0, 0, 0.0))),
            4096
        );
        assert_eq!(
            think_allowance(4096, Some(measured(20_000.0, 0.0, 0, 0.0))),
            5000
        );
        assert_eq!(
            think_allowance(4096, Some(measured(80_000.0, 0.0, 0, 0.0))),
            8192
        );
    }

    /// A pair whose votes split often enough that the plurality could
    /// beat the first answer.
    fn flipping(samples: u64, agreement: f64) -> LearnedGate {
        LearnedGate {
            votes: VoteRead { samples, agreement },
            ..reading(10_000)
        }
    }

    #[test]
    fn unit__referee_pays_off__only_a_measured_flip_rate_arms_the_vote() {
        assert!(!referee_pays_off(None), "no statistics: cold start");
        assert!(
            !referee_pays_off(Some(flipping(VOTE_MIN_SAMPLES, 1.0))),
            "a unanimous pair's vote would only re-confirm the first answer"
        );
        assert!(
            !referee_pays_off(Some(flipping(VOTE_MIN_SAMPLES, REFEREE_AGREEMENT_FLOOR))),
            "exactly at the floor the votes are stable enough to skip"
        );
        assert!(
            referee_pays_off(Some(flipping(
                VOTE_MIN_SAMPLES,
                REFEREE_AGREEMENT_FLOOR - 0.01
            ))),
            "one flip in ten pays for the second opinion"
        );
        assert!(
            !referee_pays_off(Some(flipping(VOTE_MIN_SAMPLES - 1, 0.0))),
            "one vote short of the floor is a streak, not a measurement"
        );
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
            ..reading(10_000)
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
    fn unit__parallel_scale__full_size_until_the_sampling_stage_is_judged() {
        assert!(
            nearly(parallel_scale(None), 1.0),
            "no statistics: cold start"
        );
        assert!(
            nearly(parallel_scale(Some(reading(MIN_SAMPLES))), 1.0),
            "enough requests, but the sampling stage never ran"
        );
        assert!(
            nearly(
                parallel_scale(Some(sampled(MIN_SAMPLES - 1, 0.0, 10_000))),
                1.0
            ),
            "one sampling run short of the floor"
        );
        assert!(
            nearly(
                parallel_scale(Some(sampled(MIN_SAMPLES, 0.25, 10_000))),
                0.5
            ),
            "a quarter of the sampling runs paid off"
        );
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
                nearly(parallel_scale(Some(sampled(40, gain, 10_000))), expected),
                "gain {gain}"
            );
        }
    }

    #[test]
    fn unit__parallel_scale__a_strong_pair_bursts_at_full_size() {
        // 96 of 100 requests passed on the first attempt and the other
        // four sampled at a payoff of one half: the share of rescued
        // requests over the whole hundred is 0.02, far under the gain
        // floor, yet the sampling stage itself is nothing short of
        // healthy. The request count must not shrink the burst.
        assert!(
            nearly(parallel_scale(Some(sampled(4, 0.5, 100))), 1.0),
            "too few sampling runs to judge the stage"
        );
        assert!(
            nearly(parallel_scale(Some(sampled(40, 0.5, 10_000))), 1.0),
            "half of the sampling runs paid off: full size"
        );
    }

    #[test]
    fn unit__adjust__cuts_the_sampling_stage_on_its_own_record() {
        let everything = drawn(&[Stage::Direct, Stage::Repair, Stage::Think, Stage::Parallel]);
        let cut = |gate| {
            !adjust(everything.clone(), gate)
                .ladder
                .contains(&Stage::Parallel)
        };

        assert!(!cut(None), "no statistics: cold start");
        assert!(
            !cut(Some(reading(MIN_SAMPLES))),
            "enough requests, but no sampling run to judge"
        );
        assert!(
            !cut(Some(sampled(MIN_SAMPLES - 1, 0.0, 10_000))),
            "one sampling run short of the floor"
        );
        assert!(
            !cut(Some(sampled(MIN_SAMPLES, 0.0, 10_000))),
            "a thirty-run zero streak is thin evidence, not a verdict"
        );
        assert!(
            cut(Some(sampled(WILSON_CUT_RUNS, 0.0, 10_000))),
            "a zero-payoff record long enough for the bound to fall under the bar"
        );
        assert!(
            !cut(Some(sampled(75, 1.0 / 75.0, 10_000))),
            "one payoff in seventy-five keeps the stage"
        );
        assert!(!cut(Some(sampled(10_000, 0.4, 10_000))), "a healthy gain");
    }

    #[test]
    fn unit__wilson_upper__the_bound_a_cut_answers_to() {
        // Zero payoffs: the bound crosses MIN_GAIN between 72 and 73 runs.
        assert!(wilson_upper(0, 72) > MIN_GAIN);
        assert!(wilson_upper(0, 73) < MIN_GAIN);
        assert!(wilson_upper(0, MIN_SAMPLES) > MIN_GAIN);
        // One payoff in seventy-five sits above the bar.
        assert!(wilson_upper(1, 75) > MIN_GAIN);
        // No runs at all: nothing is known, the bound stays at one.
        assert_eq!(wilson_upper(0, 0), 1.0);
    }

    #[test]
    fn unit__adjust__cuts_the_thinking_stage_on_its_own_record() {
        let everything = drawn(&[Stage::Direct, Stage::Repair, Stage::Think, Stage::Parallel]);
        let cut = |gate| {
            let gated = adjust(everything.clone(), gate);
            gated.ladder.contains(&Stage::Parallel) && !gated.ladder.contains(&Stage::Think)
        };

        assert!(!cut(None), "no statistics: cold start");
        assert!(
            !cut(Some(reading(MIN_SAMPLES))),
            "enough requests, but no re-ask to judge"
        );
        assert!(
            !cut(Some(reasked(MIN_SAMPLES - 1, 0.0, 10_000))),
            "one re-ask short of the floor"
        );
        assert!(
            !cut(Some(reasked(MIN_SAMPLES, 0.0, 10_000))),
            "a thirty-run zero streak is thin evidence, not a verdict"
        );
        assert!(
            cut(Some(reasked(WILSON_CUT_RUNS, 0.0, 10_000))),
            "a zero-payoff record long enough for the bound to fall under the bar"
        );
        assert!(
            !cut(Some(reasked(75, 1.0 / 75.0, 10_000))),
            "one payoff in seventy-five keeps the stage"
        );
        assert!(!cut(Some(reasked(10_000, 0.4, 10_000))), "a healthy gain");
    }

    #[test]
    fn unit__adjust__a_strong_pair_keeps_its_stages_however_many_requests_passed() {
        // The same strong pair as the burst scale test: 100 requests,
        // four sampled at a payoff of one half, none re-asked. Judged
        // over every request its rescued share is 0.02 and the pair
        // would lose both stages; judged on the stages' own runs it
        // keeps them.
        let everything = drawn(&[Stage::Direct, Stage::Repair, Stage::Think, Stage::Parallel]);
        assert_eq!(
            adjust(everything.clone(), Some(sampled(4, 0.5, 100))),
            everything
        );
        let twice_reasked = LearnedGate {
            think: Share {
                samples: 2,
                gain: 0.0,
                paid: 0,
            },
            ..sampled(4, 0.5, 100)
        };
        assert_eq!(
            adjust(everything.clone(), Some(twice_reasked)),
            everything,
            "two fruitless re-asks are not a record either"
        );
    }

    #[test]
    fn unit__search_pays_off__only_a_measured_fruitless_search_is_switched_off() {
        let searched = |gain: f64, samples: u64| {
            let mut gate = reading(10_000);
            gate.search = Share {
                samples,
                gain,
                paid: paid_of(samples, gain),
            };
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
                Stage::Decompose(Decomposition::MapReduce),
                Stage::Direct,
                Stage::Repair,
                Stage::Parallel,
                Stage::Think,
                Stage::Search,
            ]),
            Some(fruitless(WILSON_CUT_RUNS, MIN_SAMPLES)),
        );
        assert_eq!(
            gated.ladder,
            [
                Stage::Decompose(Decomposition::MapReduce),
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
                reason::LEARNED_NO_GAIN,
                reason::LEARNED_THINK_NO_GAIN
            ],
            "the learned reasons follow the rule reasons, sampling first"
        );
    }

    #[test]
    fn unit__adjust__cuts_the_thinking_stage_alone_without_touching_the_burst() {
        let gated = adjust(
            drawn(&[Stage::Direct, Stage::Repair, Stage::Parallel, Stage::Think]),
            Some(LearnedGate {
                think: Share {
                    samples: WILSON_CUT_RUNS,
                    gain: 0.0,
                    paid: 0,
                },
                ..sampled(10_000, 0.5, 10_000)
            }),
        );
        assert_eq!(
            gated.ladder,
            [Stage::Direct, Stage::Repair, Stage::Parallel]
        );
        assert_eq!(gated.budget.max_parallel, 4, "the burst keeps its width");
        assert_eq!(
            gated.budget_source,
            budget::source::HEADROOM,
            "only the sampling cut re-labels the budget"
        );
        assert_eq!(
            gated.reasons,
            [
                reason::TRUSTED_CHECK,
                reason::DEEP_CONSENSUS,
                reason::LEARNED_THINK_NO_GAIN
            ]
        );
    }

    #[test]
    fn unit__adjust__a_cut_pair_probes_the_removed_stages_every_fourth_request() {
        let everything = drawn(&[Stage::Direct, Stage::Repair, Stage::Think, Stage::Parallel]);
        for (requests, probes) in [(43_u64, true), (44, false), (47, true), (48, false)] {
            let gated = adjust(
                everything.clone(),
                Some(fruitless(WILSON_CUT_RUNS, requests)),
            );
            assert_eq!(
                gated.ladder.contains(&Stage::Parallel),
                probes,
                "{requests} requests answered: the explore slot keeps the stages"
            );
            assert_eq!(
                gated.ladder.contains(&Stage::Think),
                probes,
                "{requests} requests answered: the explore slot keeps the stages"
            );
            if probes {
                assert_eq!(
                    gated, everything,
                    "an explore request runs the plan as drawn"
                );
            }
        }
    }

    #[test]
    fn unit__adjust__hands_back_the_plan_untouched_when_nothing_is_measured() {
        let plan = drawn(&[Stage::Direct, Stage::Parallel, Stage::Think]);
        assert_eq!(adjust(plan.clone(), None), plan);
        assert_eq!(adjust(plan.clone(), Some(reading(MIN_SAMPLES - 1))), plan);
        assert_eq!(adjust(plan.clone(), Some(reading(10_000))), plan);
        assert_eq!(
            adjust(plan.clone(), Some(sampled(MIN_SAMPLES - 1, 0.0, 10_000))),
            plan
        );
        assert_eq!(
            adjust(plan.clone(), Some(reasked(MIN_SAMPLES - 1, 0.0, 10_000))),
            plan
        );
        assert_eq!(
            adjust(plan.clone(), Some(sampled(10_000, MIN_GAIN, 10_000))),
            plan
        );
        assert_eq!(
            adjust(plan.clone(), Some(reasked(10_000, MIN_GAIN, 10_000))),
            plan
        );
    }

    #[test]
    fn unit__decompose__fit_rule_first_on_a_cold_pair() {
        assert_eq!(
            decompose(None, true, true),
            Decomposition::MapReduce,
            "a covered input is extracted chunk by chunk"
        );
        assert_eq!(
            decompose(None, true, false),
            Decomposition::Agent,
            "an input the budget cannot cover is searched instead"
        );
        assert_eq!(
            decompose(None, false, false),
            Decomposition::MapReduce,
            "without tools map-reduce covers what it can"
        );
        assert_eq!(
            decompose(Some(decomposed((0, 0.0), (0, 0.0))), true, true),
            Decomposition::MapReduce,
            "held statistics without a decompose run decide nothing"
        );
    }

    #[test]
    fn unit__decompose__explores_the_other_mode_every_fourth_request() {
        let mut gate = decomposed((0, 0.0), (0, 0.0));
        gate.samples = EXPLORE_EVERY - 1;
        assert_eq!(
            decompose(Some(gate), true, true),
            Decomposition::Agent,
            "the explore slot tries what the fit would not"
        );
        assert_eq!(
            decompose(Some(gate), true, false),
            Decomposition::MapReduce,
            "and the other way round when the agent loop is the fit"
        );
        assert_eq!(
            decompose(Some(gate), false, true),
            Decomposition::MapReduce,
            "nothing to explore for a model without tools"
        );
        gate.samples = EXPLORE_EVERY;
        assert_eq!(
            decompose(Some(gate), true, true),
            Decomposition::MapReduce,
            "off the slot the fit stands"
        );
    }

    #[test]
    fn unit__decompose__measured_gain_overrules_the_fit_once_both_modes_ran() {
        assert_eq!(
            decompose(
                Some(decomposed(
                    (DECOMPOSE_MIN_SAMPLES, 0.9),
                    (DECOMPOSE_MIN_SAMPLES, 0.2)
                )),
                true,
                true
            ),
            Decomposition::Agent,
            "a better measured agent wins over the fit"
        );
        assert_eq!(
            decompose(
                Some(decomposed(
                    (DECOMPOSE_MIN_SAMPLES, 0.2),
                    (DECOMPOSE_MIN_SAMPLES, 0.9)
                )),
                true,
                false
            ),
            Decomposition::MapReduce,
            "a better measured map-reduce wins over the fit"
        );
        assert_eq!(
            decompose(
                Some(decomposed(
                    (DECOMPOSE_MIN_SAMPLES, 0.5),
                    (DECOMPOSE_MIN_SAMPLES, 0.5)
                )),
                true,
                false
            ),
            Decomposition::Agent,
            "a tie keeps the fit"
        );
        assert_eq!(
            decompose(
                Some(decomposed(
                    (DECOMPOSE_MIN_SAMPLES, 0.9),
                    (DECOMPOSE_MIN_SAMPLES - 1, 0.2),
                )),
                true,
                true
            ),
            Decomposition::MapReduce,
            "one mode a run short of the floor is not a measurement"
        );
    }

    #[test]
    fn unit__decompose__drops_a_fitted_mode_that_measured_no_gain() {
        let fruitless = Some(decomposed((0, 0.0), (DECOMPOSE_MIN_SAMPLES, 0.0)));
        assert_eq!(
            decompose(fruitless, true, true),
            Decomposition::Agent,
            "a map-reduce that never answered is left at once"
        );
        assert_eq!(
            decompose(fruitless, false, true),
            Decomposition::MapReduce,
            "unless there is nothing to run instead"
        );
        assert_eq!(
            decompose(
                Some(decomposed((0, 0.0), (DECOMPOSE_MIN_SAMPLES, MIN_GAIN))),
                true,
                true
            ),
            Decomposition::MapReduce,
            "exactly the minimum gain is not below it"
        );
    }
}
