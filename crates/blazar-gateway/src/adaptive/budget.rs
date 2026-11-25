//! Budget for one adaptive request: what the server allows, what the
//! caller may tighten, and what live headroom and the learned gate then
//! take away. The budget is the one number set every stage spends
//! against, so "never more calls than budgeted" has a single source.

use blazar_core::AdaptiveConfig;

/// Which step of [`resolve`] bound the budget last. Plain strings,
/// because the receipt echoes them verbatim.
pub mod source {
    /// Nothing is below the server ceilings.
    pub const STATIC: &str = "static";
    /// The caller's budget header lowered a ceiling.
    pub const HEADER: &str = "header";
    /// Live headroom left room for fewer concurrent samples.
    pub const HEADROOM: &str = "headroom";
    /// The learned gate scaled the burst down.
    pub const LEARNED: &str = "learned";
}

/// Ceilings for one adaptive request, in the units the budget uses:
/// total model calls with the first attempt included, concurrent
/// samples in one burst, and wall-clock milliseconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BudgetCeilings {
    /// Total model calls the request may spend.
    pub max_calls: u32,
    /// Concurrent samples in one burst.
    pub max_parallel: u32,
    /// Wall-clock ceiling.
    pub deadline_ms: u64,
}

impl BudgetCeilings {
    /// The server's `[adaptive]` ceilings. One call belongs to the first
    /// attempt, so the extras are what the router may add.
    #[must_use]
    pub fn from_config(config: &AdaptiveConfig) -> Self {
        Self {
            max_calls: config.max_extra_calls.saturating_add(1),
            max_parallel: config.max_parallel,
            deadline_ms: config.deadline_secs.saturating_mul(1000),
        }
    }

    /// These ceilings tightened by a caller's. Field-wise minimum, so a
    /// caller can only lower a ceiling and never raise one.
    #[must_use]
    pub fn tightened_by(self, caller: Self) -> Self {
        Self {
            max_calls: self.max_calls.min(caller.max_calls),
            max_parallel: self.max_parallel.min(caller.max_parallel),
            deadline_ms: self.deadline_ms.min(caller.deadline_ms),
        }
    }
}

/// Accepted keys of the `X-Blazar-Adaptive-Budget` header, each with
/// the range its value must fall in.
const HEADER_KEYS: [(&str, std::ops::RangeInclusive<u64>); 3] = [
    ("max_calls", 1..=32),
    ("max_parallel", 1..=16),
    ("deadline_ms", 1_000..=600_000),
];

/// The one spelling the budget header accepts; every refusal quotes it.
const HEADER_GRAMMAR: &str = "max_calls=<1..=32>;max_parallel=<1..=16>;deadline_ms=<1000..=600000>";

/// Parse the `X-Blazar-Adaptive-Budget` header. It states all three keys
/// exactly once as `key=value` pairs joined by `;`, in any order, and
/// every value is a decimal integer inside its range. Anything else is
/// refused with the accepted grammar in the message, so a typo becomes a
/// 400 at the edge instead of a limit that is silently not applied.
pub fn parse_budget_header(raw: &str) -> Result<BudgetCeilings, String> {
    let mut values = [0_u32; HEADER_KEYS.len()];
    let mut seen = [false; HEADER_KEYS.len()];
    for part in raw.trim().split(';') {
        let Some((key, value)) = part.split_once('=') else {
            return Err(format!(
                "budget header part {part:?} is not key=value; expected {HEADER_GRAMMAR}"
            ));
        };
        let Some((index, (_, range))) = HEADER_KEYS
            .iter()
            .enumerate()
            .find(|(_, (name, _))| *name == key)
        else {
            return Err(format!(
                "unknown budget key {key:?}; expected {HEADER_GRAMMAR}"
            ));
        };
        if seen[index] {
            return Err(format!("budget key {key} is stated twice"));
        }
        seen[index] = true;
        values[index] = bounded_uint(key, value, range)?;
    }
    let Some(unstated) = HEADER_KEYS
        .iter()
        .zip(seen)
        .find_map(|((name, _), seen)| (!seen).then_some(name))
    else {
        return Ok(BudgetCeilings {
            max_calls: values[0],
            max_parallel: values[1],
            deadline_ms: u64::from(values[2]),
        });
    };
    Err(format!(
        "budget header does not state {unstated}; expected {HEADER_GRAMMAR}"
    ))
}

/// A header value: decimal digits with no sign and no leading zero,
/// inside `range`. Every range is small enough for `u32`.
fn bounded_uint(
    key: &str,
    value: &str,
    range: &std::ops::RangeInclusive<u64>,
) -> Result<u32, String> {
    let out_of_range = || format!("{key} must be in {range:?}, got {value:?}");
    let digits_only = value
        .as_bytes()
        .first()
        .is_some_and(|first| matches!(first, b'1'..=b'9'))
        && value.bytes().all(|byte| byte.is_ascii_digit());
    let number = digits_only
        .then(|| value.parse::<u64>())
        .and_then(Result::ok);
    match number.filter(|number| range.contains(number)) {
        Some(number) => u32::try_from(number).map_err(|_| out_of_range()),
        None => Err(out_of_range()),
    }
}

/// What one adaptive request may spend once every limit applied.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Budget {
    /// Total model calls, the first attempt included.
    pub max_calls: u32,
    /// Largest burst the request may issue now. Never below 1: with no
    /// headroom at all the stages still run one call at a time.
    pub max_parallel: u32,
    /// Wall-clock ceiling.
    pub deadline_ms: u64,
}

/// Resolve the budget in order: server ceilings, header tightening,
/// headroom, learned scale. Returns the budget and the step that bound
/// it last (see [`source`]). `parallel_capacity` is what live headroom
/// allows, 0 for none; `learned_scale` is the burst multiplier the
/// learned gate settled on, 1 for full size.
#[must_use]
pub fn resolve(
    server: BudgetCeilings,
    header: Option<BudgetCeilings>,
    parallel_capacity: u64,
    learned_scale: f64,
) -> (Budget, &'static str) {
    let (ceilings, mut bound_by) = match header {
        Some(caller) => {
            let tightened = server.tightened_by(caller);
            let source = if tightened == server {
                source::STATIC
            } else {
                source::HEADER
            };
            (tightened, source)
        }
        None => (server, source::STATIC),
    };
    // A burst never spends more calls than are left after the first attempt.
    let by_ceiling = ceilings
        .max_parallel
        .min(ceilings.max_calls.saturating_sub(1))
        .max(1);
    let capacity = u32::try_from(parallel_capacity).unwrap_or(u32::MAX);
    let by_headroom = by_ceiling.min(capacity).max(1);
    if by_headroom < by_ceiling {
        bound_by = source::HEADROOM;
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    // floor of a non-negative product; the max(1) below owns the floor
    let scaled = (f64::from(by_headroom) * learned_scale).floor() as u32;
    // max(1) sits after the cast, in integer space: a non-finite scale
    // casts to 0 and lands on one sample instead of none.
    let max_parallel = scaled.min(by_headroom).max(1);
    if max_parallel < by_headroom {
        bound_by = source::LEARNED;
    }
    (
        Budget {
            max_calls: ceilings.max_calls,
            max_parallel,
            deadline_ms: ceilings.deadline_ms,
        },
        bound_by,
    )
}

#[cfg(test)]
mod tests {
    #![allow(non_snake_case)] // suite convention: unit__scenario__expected

    use super::*;

    const SERVER: BudgetCeilings = BudgetCeilings {
        max_calls: 7,
        max_parallel: 4,
        deadline_ms: 120_000,
    };

    const CANONICAL: &str = "max_calls=3;max_parallel=2;deadline_ms=5000";

    fn refused() -> Vec<(&'static str, &'static str)> {
        vec![
            ("", "not key=value"),
            ("max_calls=3", "does not state max_parallel"),
            ("max_calls=3;max_parallel=2", "does not state deadline_ms"),
            (
                "max_calls=3;max_calls=4;max_parallel=2;deadline_ms=5000",
                "is stated twice",
            ),
            (
                "max_calls=3;max_parallel=2;deadline_ms=5000;extra=1",
                "unknown budget key \"extra\"",
            ),
            (
                "max_calls=0;max_parallel=2;deadline_ms=5000",
                "max_calls must be in 1..=32",
            ),
            (
                "max_calls=33;max_parallel=2;deadline_ms=5000",
                "max_calls must be in 1..=32",
            ),
            (
                "max_calls=3;max_parallel=0;deadline_ms=5000",
                "max_parallel must be in 1..=16",
            ),
            (
                "max_calls=3;max_parallel=17;deadline_ms=5000",
                "max_parallel must be in 1..=16",
            ),
            (
                "max_calls=3;max_parallel=2;deadline_ms=999",
                "deadline_ms must be in 1000..=600000",
            ),
            (
                "max_calls=3;max_parallel=2;deadline_ms=600001",
                "deadline_ms must be in 1000..=600000",
            ),
            (
                "max_calls=+3;max_parallel=2;deadline_ms=5000",
                "max_calls must be in",
            ),
            (
                "max_calls=-3;max_parallel=2;deadline_ms=5000",
                "max_calls must be in",
            ),
            (
                "max_calls=03;max_parallel=2;deadline_ms=5000",
                "max_calls must be in",
            ),
            (
                "max_calls=3.0;max_parallel=2;deadline_ms=5000",
                "max_calls must be in",
            ),
            (
                "max_calls= 3;max_parallel=2;deadline_ms=5000",
                "max_calls must be in",
            ),
            (
                "max_calls =3;max_parallel=2;deadline_ms=5000",
                "unknown budget key",
            ),
            (
                "max_calls=3; max_parallel=2;deadline_ms=5000",
                "unknown budget key",
            ),
            (
                "max_calls=3;max_parallel=2;deadline_ms=5000;",
                "not key=value",
            ),
            (
                "max_calls==3;max_parallel=2;deadline_ms=5000",
                "max_calls must be in",
            ),
        ]
    }

    #[test]
    fn unit__parse_budget_header__accepts_the_documented_grammar_in_any_order() {
        let expected = BudgetCeilings {
            max_calls: 3,
            max_parallel: 2,
            deadline_ms: 5000,
        };
        for raw in [
            CANONICAL,
            "deadline_ms=5000;max_calls=3;max_parallel=2",
            "  max_calls=3;max_parallel=2;deadline_ms=5000\t",
        ] {
            assert_eq!(
                parse_budget_header(raw).unwrap_or_else(|e| panic!("{raw:?} must parse: {e}")),
                expected,
                "header {raw:?}"
            );
        }
    }

    #[test]
    fn unit__parse_budget_header__accepts_both_edges_of_every_range() {
        assert_eq!(
            parse_budget_header("max_calls=1;max_parallel=1;deadline_ms=1000")
                .expect("lower edges"),
            BudgetCeilings {
                max_calls: 1,
                max_parallel: 1,
                deadline_ms: 1000
            }
        );
        assert_eq!(
            parse_budget_header("max_calls=32;max_parallel=16;deadline_ms=600000")
                .expect("upper edges"),
            BudgetCeilings {
                max_calls: 32,
                max_parallel: 16,
                deadline_ms: 600_000
            }
        );
    }

    #[test]
    fn unit__parse_budget_header__refuses_everything_else_with_the_reason() {
        let shape_faults = ["not key=value", "unknown budget key", "does not state"];
        for (raw, fault) in refused() {
            let err = parse_budget_header(raw).expect_err("only the documented grammar parses");
            assert!(
                err.contains(fault),
                "refusal for {raw:?} must contain {fault:?}: {err}"
            );
            // A malformed header teaches the whole grammar; a value out of
            // range already names the one it broke.
            if shape_faults.iter().any(|shape| err.contains(shape)) {
                assert!(
                    err.contains(HEADER_GRAMMAR),
                    "refusal for {raw:?} must quote the grammar: {err}"
                );
            } else {
                assert!(
                    err.contains("is stated twice") || err.contains("must be in"),
                    "refusal for {raw:?} must name its exact fault: {err}"
                );
            }
        }
    }

    #[test]
    fn unit__tightened_by__caller_can_only_lower_a_ceiling() {
        let lower_everywhere = SERVER.tightened_by(BudgetCeilings {
            max_calls: 1,
            max_parallel: 1,
            deadline_ms: 1000,
        });
        assert_eq!(
            lower_everywhere,
            BudgetCeilings {
                max_calls: 1,
                max_parallel: 1,
                deadline_ms: 1000
            }
        );
        // Higher on every field: nothing moves.
        let raised = SERVER.tightened_by(BudgetCeilings {
            max_calls: 32,
            max_parallel: 16,
            deadline_ms: 600_000,
        });
        assert_eq!(raised, SERVER, "a header can never raise a ceiling");
        // Each field on its own, one lowered and the others left alone.
        let one_field = SERVER.tightened_by(BudgetCeilings {
            max_calls: 32,
            max_parallel: 1,
            deadline_ms: 600_000,
        });
        assert_eq!(one_field.max_parallel, 1);
        assert_eq!(one_field.max_calls, SERVER.max_calls);
        assert_eq!(one_field.deadline_ms, SERVER.deadline_ms);
    }

    #[test]
    fn unit__from_config__the_first_attempt_is_one_of_the_calls() {
        assert_eq!(
            BudgetCeilings::from_config(&AdaptiveConfig::default()),
            BudgetCeilings {
                max_calls: 7,
                max_parallel: 4,
                deadline_ms: 120_000
            }
        );
        let no_extras = AdaptiveConfig {
            max_extra_calls: 0,
            ..AdaptiveConfig::default()
        };
        assert_eq!(BudgetCeilings::from_config(&no_extras).max_calls, 1);
    }

    #[test]
    fn unit__resolve__reports_the_step_that_bound_the_budget_last() {
        let full = Budget {
            max_calls: 7,
            max_parallel: 4,
            deadline_ms: 120_000,
        };
        assert_eq!(resolve(SERVER, None, 64, 1.0), (full, source::STATIC));
        let caller = BudgetCeilings {
            max_calls: 3,
            max_parallel: 2,
            deadline_ms: 5000,
        };
        assert_eq!(
            resolve(SERVER, Some(caller), 64, 1.0),
            (
                Budget {
                    max_calls: 3,
                    max_parallel: 2,
                    deadline_ms: 5000
                },
                source::HEADER
            )
        );
        // A header that changes nothing does not claim to have bound it.
        assert_eq!(
            resolve(SERVER, Some(SERVER), 2, 1.0),
            (
                Budget {
                    max_parallel: 2,
                    ..full
                },
                source::HEADROOM
            )
        );
        // Headroom applies after the header, so it is the last to bind.
        assert_eq!(
            resolve(SERVER, Some(caller), 1, 1.0).1,
            source::HEADROOM,
            "headroom bound the budget after the header did"
        );
        // The learned scale applies last of all.
        assert_eq!(resolve(SERVER, Some(caller), 64, 0.5).1, source::LEARNED);
        // A scale that changes nothing does not claim to have bound it.
        assert_eq!(resolve(SERVER, None, 64, 1.0).1, source::STATIC);
    }

    #[test]
    fn unit__resolve__zero_headroom_still_allows_one_sample() {
        for capacity in [0_u64, 1] {
            let (budget, bound_by) = resolve(SERVER, None, capacity, 1.0);
            assert_eq!(budget.max_parallel, 1, "capacity {capacity}");
            assert_eq!(bound_by, source::HEADROOM, "capacity {capacity}");
        }
    }

    #[test]
    fn unit__resolve__a_burst_never_exceeds_the_calls_left() {
        let one_call = BudgetCeilings {
            max_calls: 1,
            max_parallel: 16,
            deadline_ms: 120_000,
        };
        assert_eq!(
            resolve(one_call, None, 64, 1.0),
            (
                Budget {
                    max_calls: 1,
                    max_parallel: 1,
                    deadline_ms: 120_000
                },
                source::STATIC
            )
        );
        let three_calls = BudgetCeilings {
            max_calls: 3,
            ..one_call
        };
        assert_eq!(resolve(three_calls, None, 64, 1.0).0.max_parallel, 2);
        // A header lowers the calls, and the burst follows.
        assert_eq!(
            resolve(three_calls, Some(one_call), 64, 1.0).0.max_parallel,
            1
        );
    }

    #[test]
    fn unit__resolve__learned_scale_floors_at_one_sample_and_never_raises() {
        let parallel_with = |scale: f64| resolve(SERVER, None, 64, scale).0.max_parallel;
        assert_eq!(parallel_with(0.75), 3, "floor(4 * 0.75)");
        assert_eq!(parallel_with(0.5), 2, "half the ceiling");
        assert_eq!(parallel_with(0.25), 1, "floor(4 * 0.25)");
        assert_eq!(parallel_with(0.1), 1, "a weak scale keeps one sample");
        assert_eq!(parallel_with(0.0), 1, "zero keeps one sample");
        assert_eq!(
            parallel_with(1.5),
            4,
            "a scale above 1 never raises the ceiling"
        );
        assert_eq!(
            parallel_with(f64::NAN),
            1,
            "a non-finite scale lands on one sample"
        );
    }
}
