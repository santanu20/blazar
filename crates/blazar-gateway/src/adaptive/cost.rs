//! What an adaptive run spent. Every model round is tallied once, at the
//! transport seam ([`super::transport::CountedRounds`]), whichever stage
//! issued it - the ladder's rounds, a burst's, the search's expansions, a
//! decomposition's extracts and sub-queries - so the stage ledger and the
//! pair's statistics see the whole cost, not only the rounds filed as
//! samples.
//!
//! Engines differ in what a round reports. Every OpenAI-format engine
//! answers `usage`; llama-server additionally answers `timings` (prompt
//! and generation, milliseconds); the venv lanes (litert, sglang, vllm)
//! answer none. A round that reports nothing adds zero, and a reading
//! stays absent until a round reported it, so the receipt never renders an
//! unmeasured zero as a measurement.

use std::sync::atomic::{AtomicU64, Ordering};

use serde::Deserialize;
use serde_json::Value;

/// The prompt and completion tokens one round, one stage or one run
/// reported.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Tokens {
    pub(crate) prompt: u64,
    pub(crate) completion: u64,
}

impl Tokens {
    /// What was spent between an earlier reading and this one.
    pub(crate) fn since(self, before: Self) -> Self {
        Self {
            prompt: self.prompt.saturating_sub(before.prompt),
            completion: self.completion.saturating_sub(before.completion),
        }
    }
}

/// A round's cost report: the two parts of its body that carry a cost.
/// Every field the engine leaves out reads as absent.
#[derive(Deserialize)]
struct RoundReport {
    #[serde(default)]
    usage: Option<ReportedUsage>,
    #[serde(default)]
    timings: Option<ReportedTimings>,
}

#[derive(Deserialize)]
struct ReportedUsage {
    #[serde(default)]
    prompt_tokens: Option<u64>,
    #[serde(default)]
    completion_tokens: Option<u64>,
}

/// llama-server's non-stream `timings`, in milliseconds.
#[derive(Deserialize)]
struct ReportedTimings {
    #[serde(default)]
    prompt_ms: Option<f64>,
    #[serde(default)]
    predicted_ms: Option<f64>,
}

/// Everything the run's rounds reported, added as rounds finish. The
/// rounds of one burst finish concurrently, so the counters are atomic.
#[derive(Debug, Default)]
pub(crate) struct RoundTally {
    prompt_tokens: AtomicU64,
    completion_tokens: AtomicU64,
    /// Rounds that answered `usage`.
    usage_rounds: AtomicU64,
    engine_ms: AtomicU64,
    /// Rounds that answered `timings`.
    timed_rounds: AtomicU64,
}

impl RoundTally {
    /// Adds one finished round's body; a body that carries no report adds
    /// nothing.
    pub(crate) fn add(&self, body: &[u8]) {
        let Ok(report) = serde_json::from_slice::<RoundReport>(body) else {
            return;
        };
        self.add_report(report);
    }

    /// Adds a round that reported usage alone, as a streamed first attempt
    /// does through its final usage frame; a usage that is not an object
    /// adds nothing.
    pub(crate) fn add_usage(&self, usage: &Value) {
        let report = serde_json::from_value::<RoundReport>(serde_json::json!({ "usage": usage }));
        if let Ok(report) = report {
            self.add_report(report);
        }
    }

    fn add_report(&self, report: RoundReport) {
        if let Some(usage) = report.usage {
            add(&self.prompt_tokens, usage.prompt_tokens.unwrap_or(0));
            add(
                &self.completion_tokens,
                usage.completion_tokens.unwrap_or(0),
            );
            self.usage_rounds.fetch_add(1, Ordering::Relaxed);
        }
        if let Some(timings) = report.timings {
            add(&self.engine_ms, engine_ms(&timings));
            self.timed_rounds.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// The tokens reported so far; absent until a round reported usage.
    pub(crate) fn tokens(&self) -> Option<Tokens> {
        (self.usage_rounds.load(Ordering::Relaxed) > 0).then(|| Tokens {
            prompt: self.prompt_tokens.load(Ordering::Relaxed),
            completion: self.completion_tokens.load(Ordering::Relaxed),
        })
    }

    /// Engine time summed over the rounds that reported it; absent until
    /// one did.
    pub(crate) fn engine_ms(&self) -> Option<u64> {
        (self.timed_rounds.load(Ordering::Relaxed) > 0)
            .then(|| self.engine_ms.load(Ordering::Relaxed))
    }
}

fn add(counter: &AtomicU64, amount: u64) {
    counter.fetch_add(amount, Ordering::Relaxed);
}

/// One round's engine time. Durations are non-negative by construction
/// and milliseconds past the u64 range cannot occur with real requests.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn engine_ms(timings: &ReportedTimings) -> u64 {
    let millis = timings.prompt_ms.unwrap_or(0.0) + timings.predicted_ms.unwrap_or(0.0);
    millis.max(0.0).round() as u64
}

/// What one finished stage charged itself: its wall time from opening to
/// closing, and the tokens its rounds reported.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StageCost {
    pub(crate) name: &'static str,
    pub(crate) ms: u64,
    pub(crate) tokens: Option<Tokens>,
}

impl StageCost {
    /// The receipt's spelling: `name:ms`, plus `/prompt/completion` once
    /// the engine reported tokens.
    pub(crate) fn label(&self) -> String {
        match self.tokens {
            Some(tokens) => format!(
                "{}:{}/{}/{}",
                self.name, self.ms, tokens.prompt, tokens.completion
            ),
            None => format!("{}:{}", self.name, self.ms),
        }
    }
}

/// What the run cost in total, filed with its outcome.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct RunCost {
    /// Whether the run ended in an answer the lane stands behind: every
    /// applicable check passed on it, a tool handoff, or a search answer.
    /// Cost per accepted answer divides the totals by the accepted count.
    pub(crate) accepted: bool,
    /// Zero when no round reported usage.
    pub(crate) tokens: Tokens,
    /// Zero when no round reported timings.
    pub(crate) engine_ms: u64,
}

impl RunCost {
    pub(crate) fn of(tally: &RoundTally, accepted: bool) -> Self {
        Self {
            accepted,
            tokens: tally.tokens().unwrap_or_default(),
            engine_ms: tally.engine_ms().unwrap_or(0),
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(non_snake_case)]

    use super::*;

    fn reported(prompt_tokens: u64, completion_tokens: u64) -> String {
        format!(
            "{{\"choices\":[],\"usage\":{{\"prompt_tokens\":{prompt_tokens},\"completion_tokens\":{completion_tokens},\"total_tokens\":{},\"completion_tokens_details\":{{\"reasoning_tokens\":3}}}}}}",
            prompt_tokens + completion_tokens
        )
    }

    fn llama_round(prompt_ms: f64, predicted_ms: f64) -> String {
        format!(
            "{{\"usage\":{{\"prompt_tokens\":120,\"completion_tokens\":45}},\"timings\":{{\"prompt_n\":30,\"prompt_ms\":{prompt_ms},\"predicted_n\":90,\"predicted_ms\":{predicted_ms}}}}}"
        )
    }

    #[test]
    fn unit__round_tally__adds_usage_and_engine_time_over_rounds() {
        let tally = RoundTally::default();
        tally.add(reported(10, 5).as_bytes());
        tally.add(reported(7, 2).as_bytes());
        tally.add(llama_round(12.4, 30.6).as_bytes());

        assert_eq!(
            tally.tokens(),
            Some(Tokens {
                prompt: 137,
                completion: 52
            })
        );
        assert_eq!(tally.engine_ms(), Some(43), "12.4 + 30.6 rounds to 43");
    }

    #[test]
    fn unit__round_tally__a_round_without_a_report_adds_nothing() {
        let tally = RoundTally::default();
        tally.add(reported(10, 5).as_bytes());
        let before = tally.tokens();

        tally.add(b"<html>502 Bad Gateway</html>");
        tally.add(b"{\"choices\":[{\"message\":{\"content\":\"ok\"}}]}");
        tally.add(b"{\"usage\":null}");
        tally.add(b"{\"error\":{\"message\":\"boom\"}}");

        assert_eq!(tally.tokens(), before);
        assert_eq!(tally.engine_ms(), None);
    }

    #[test]
    fn unit__round_tally__add_usage_counts_a_streamed_attempt_usage_frame() {
        let tally = RoundTally::default();
        tally.add(reported(9, 2).as_bytes());

        tally.add_usage(&serde_json::json!({"prompt_tokens": 40, "completion_tokens": 9}));

        assert_eq!(
            tally.tokens(),
            Some(Tokens {
                prompt: 49,
                completion: 11
            })
        );
        assert_eq!(
            tally.engine_ms(),
            None,
            "a usage frame carries no engine time"
        );

        let before = tally.tokens();
        tally.add_usage(&Value::Null);
        tally.add_usage(&serde_json::json!("not a usage object"));
        assert_eq!(tally.tokens(), before);
    }

    #[test]
    fn unit__round_tally__a_reading_stays_absent_until_a_round_reports_it() {
        let tally = RoundTally::default();
        assert_eq!(tally.tokens(), None, "no round yet");
        assert_eq!(tally.engine_ms(), None);

        tally.add(b"{\"timings\":{\"prompt_ms\":5.0,\"predicted_ms\":0.0}}");
        assert_eq!(tally.tokens(), None, "timings alone are not usage");
        assert_eq!(tally.engine_ms(), Some(5));

        tally.add(reported(0, 0).as_bytes());
        assert_eq!(
            tally.tokens(),
            Some(Tokens::default()),
            "a reported zero is a measurement"
        );
    }

    #[test]
    fn unit__round_tally__reads_only_the_counters_it_names() {
        let tally = RoundTally::default();
        tally.add(
            b"{\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":6,\"prompt_tokens_details\":{\"cached_tokens\":100}},\"model\":\"m\",\"x\":\"y\"}",
        );
        tally.add(b"{\"timings\":{\"prompt_ms\":0.4,\"predicted_ms\":1.0}}");

        assert_eq!(
            tally.tokens(),
            Some(Tokens {
                prompt: 4,
                completion: 6
            })
        );
        assert_eq!(tally.engine_ms(), Some(1), "0.4 + 1.0 rounds to 1");

        tally.add(b"{\"timings\":{\"prompt_ms\":-3.0}}");
        assert_eq!(
            tally.engine_ms(),
            Some(1),
            "a negative duration adds nothing"
        );
    }

    #[test]
    fn unit__round_tally__counts_concurrent_rounds_without_losing_one() {
        let tally = RoundTally::default();
        let rounds: Vec<String> = (0..64).map(|_| reported(1, 1)).collect();
        std::thread::scope(|scope| {
            for round in &rounds {
                scope.spawn(|| tally.add(round.as_bytes()));
            }
        });

        assert_eq!(
            tally.tokens(),
            Some(Tokens {
                prompt: 64,
                completion: 64
            })
        );
    }

    #[test]
    fn unit__tokens__since_never_runs_below_zero() {
        let later = Tokens {
            prompt: 9,
            completion: 4,
        };
        assert_eq!(
            later.since(Tokens {
                prompt: 4,
                completion: 4
            }),
            Tokens {
                prompt: 5,
                completion: 0
            }
        );
        assert_eq!(
            later.since(Tokens {
                prompt: 90,
                completion: 0
            }),
            Tokens {
                prompt: 0,
                completion: 4
            }
        );
    }

    #[test]
    fn unit__stage_cost__label_carries_time_then_tokens_once_reported() {
        let wall_only = StageCost {
            name: "first",
            ms: 83,
            tokens: None,
        };
        assert_eq!(wall_only.label(), "first:83");

        let counted = StageCost {
            name: "repair",
            ms: 12,
            tokens: Some(Tokens {
                prompt: 80,
                completion: 30,
            }),
        };
        assert_eq!(counted.label(), "repair:12/80/30");
    }

    #[test]
    fn unit__run_cost__reads_the_tally_and_keeps_unread_reports_at_zero() {
        let tally = RoundTally::default();
        assert_eq!(
            RunCost::of(&tally, true),
            RunCost {
                accepted: true,
                ..RunCost::default()
            }
        );

        tally.add(llama_round(10.0, 5.5).as_bytes());
        assert_eq!(
            RunCost::of(&tally, false),
            RunCost {
                accepted: false,
                tokens: Tokens {
                    prompt: 120,
                    completion: 45
                },
                engine_ms: 16,
            }
        );
    }
}
