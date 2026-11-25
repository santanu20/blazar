//! The answer-verifier HTTP adapter: the trusted check that asks an
//! independently configured endpoint whether an answer is acceptable
//! (v2 §5, check 3). One small client base is shared with the
//! process-reward model adapter (see [`super::eval`]).
//!
//! Data egress, documented per the design contract: the task text
//! (the latest user message, at most 8,192 characters) and the
//! candidate answer (at most 16,384 characters) are sent to the
//! configured endpoint. Nothing else leaves the gateway.
//!
//! Verdict protocol `blazar-answer-verifier-v1`:
//!
//! ```text
//! POST {url}
//! { "protocol": "blazar-answer-verifier-v1", "task": "...", "answer": "..." }
//! 200 { "verdict": "pass" | "fail", "feedback": "..."? }
//! ```
//!
//! A transport error, a non-200 status or an open circuit breaker
//! reads as "unavailable" (the check abstains), never as "fail": an
//! unreachable verifier must not reject an answer.

use std::sync::Arc;
use std::time::Duration;

use serde_json::Value;

use super::checks::{Check, Verdict};
use super::eval::EvalHttp;

/// Task text sent to the verifier: the latest user turn, capped.
pub(crate) const MAX_TASK_CHARS: usize = 8_192;
/// Answer text sent to the verifier, capped so a runaway generation
/// cannot turn one verdict request into a payload of its own.
pub(crate) const MAX_ANSWER_CHARS: usize = 16_384;
/// Feedback is truncated to this many characters before it can enter a
/// conversation as repair-prompt text (v2 §8).
pub(crate) const MAX_FEEDBACK_CHARS: usize = 512;

/// The configured verifier, or `None` when `[reasoning_verifier]` is
/// absent. The Arc shares the gateway's single evaluator HTTP base.
#[derive(Clone)]
pub(crate) struct HttpVerifier {
    eval: Arc<EvalHttp>,
    endpoint: String,
    bearer: Option<String>,
    timeout: Duration,
}

impl HttpVerifier {
    /// Build the verifier from the validated config. The bearer key is
    /// read from the named environment variable once per gateway boot
    /// pattern established by the PRM adapter: a missing variable
    /// leaves the check unconfigured rather than half-configured.
    pub(crate) fn from_config(
        config: &blazar_core::ReasoningVerifierConfig,
        eval: Arc<EvalHttp>,
    ) -> Result<Self, String> {
        if config.url.trim().is_empty() {
            return Err("reasoning_verifier.url is empty".into());
        }
        let bearer = config
            .api_key_env
            .as_deref()
            .map(std::env::var)
            .transpose()
            .map_err(|_| {
                format!(
                    "reasoning verifier API key environment variable {:?} is not set",
                    config.api_key_env
                )
            })?;
        Ok(Self {
            eval,
            endpoint: config.url.clone(),
            bearer,
            timeout: Duration::from_millis(config.timeout_ms),
        })
    }

    /// Ask the endpoint to judge one answer. `task` and `answer` are
    /// truncated to the egress caps above before anything is sent. The
    /// verdict carries the bounded feedback, which the repair stage
    /// quotes verbatim. The call is bounded by the configured timeout;
    /// the controller additionally bounds it by the request's
    /// remaining wall clock.
    pub(crate) async fn verify(&self, task: &str, answer: &str) -> Verdict {
        let payload = serde_json::json!({
            "protocol": "blazar-answer-verifier-v1",
            "task": truncate_chars(task, MAX_TASK_CHARS),
            "answer": truncate_chars(answer, MAX_ANSWER_CHARS),
        });
        let body = match self
            .eval
            .post_json(
                &self.endpoint,
                self.bearer.as_deref(),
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
                    "answer verifier unavailable; the check abstains"
                );
                return Verdict {
                    passed: None,
                    detail: String::new(),
                    source: Check::Verifier,
                };
            }
        };
        let parsed: Value = match serde_json::from_str(&body) {
            Ok(parsed) => parsed,
            Err(_) => return unavailable(),
        };
        match parsed.get("verdict").and_then(Value::as_str) {
            Some("pass") => Verdict {
                passed: Some(true),
                detail: String::new(),
                source: Check::Verifier,
            },
            Some("fail") => Verdict {
                passed: Some(false),
                detail: parsed
                    .get("feedback")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .map(|feedback| truncate_chars(&feedback, MAX_FEEDBACK_CHARS))
                    .unwrap_or_else(|| {
                        "the answer verifier rejected the answer without feedback".into()
                    }),
                source: Check::Verifier,
            },
            // Any other shape is the endpoint misbehaving, not the
            // answer failing: the check abstains.
            _ => unavailable(),
        }
    }
}

fn unavailable() -> Verdict {
    Verdict {
        passed: None,
        detail: String::new(),
        source: Check::Verifier,
    }
}

/// Take at most `cap` characters, on character boundaries.
fn truncate_chars(text: &str, cap: usize) -> String {
    text.chars().take(cap).collect()
}

#[cfg(test)]
mod tests {
    #![allow(non_snake_case)] // suite convention: unit__scenario__expected

    use std::net::TcpListener;

    use super::*;

    async fn verdict_from(status: &str, json_body: &str) -> Verdict {
        let reply = format!(
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{json_body}",
            json_body.len()
        );
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            use std::io::{Read, Write};
            let (mut stream, _) = listener.accept().unwrap();
            let mut seen = Vec::new();
            let mut scratch = [0_u8; 8192];
            let header_end = loop {
                if let Some(at) = seen.windows(4).position(|window| window == b"\r\n\r\n") {
                    break at + 4;
                }
                let read = match stream.read(&mut scratch) {
                    Ok(read) => read,
                    Err(_) => return,
                };
                if read == 0 {
                    return;
                }
                seen.extend_from_slice(&scratch[..read]);
            };
            let length = String::from_utf8_lossy(&seen[..header_end])
                .lines()
                .find_map(|line| {
                    line.split_once(':')
                        .filter(|(name, _)| name.trim().eq_ignore_ascii_case("content-length"))
                        .and_then(|(_, value)| value.trim().parse::<usize>().ok())
                })
                .unwrap_or(0);
            while seen.len() < header_end + length {
                let read = match stream.read(&mut scratch) {
                    Ok(read) => read,
                    Err(_) => break,
                };
                if read == 0 {
                    break;
                }
                seen.extend_from_slice(&scratch[..read]);
            }
            let _ = stream.write_all(reply.as_bytes());
        });
        let verifier = HttpVerifier::from_config(
            &blazar_core::ReasoningVerifierConfig {
                url: format!("http://{addr}/score"),
                ..blazar_core::ReasoningVerifierConfig::default()
            },
            std::sync::Arc::new(EvalHttp::new()),
        )
        .expect("loopback verifier builds");
        verifier.verify("What is 2 + 2?", "4").await
    }

    #[tokio::test]
    async fn unit__verifier__a_pass_verdict_has_no_detail() {
        let verdict = verdict_from("200 OK", "{\"verdict\":\"pass\"}").await;
        assert_eq!(verdict.passed, Some(true));
        assert_eq!(verdict.detail, "");
        assert_eq!(verdict.source, Check::Verifier);
    }

    #[tokio::test]
    async fn unit__verifier__a_fail_verdict_carries_the_feedback() {
        let verdict = verdict_from(
            "200 OK",
            "{\"verdict\":\"fail\",\"feedback\":\"the units are wrong\"}",
        )
        .await;
        assert_eq!(verdict.passed, Some(false));
        assert_eq!(verdict.detail, "the units are wrong");
        assert_eq!(verdict.source, Check::Verifier);
    }

    #[tokio::test]
    async fn unit__verifier__a_transport_failure_abstains_instead_of_failing() {
        // A port with no listener: connection refused is "unavailable".
        let verifier = HttpVerifier::from_config(
            &blazar_core::ReasoningVerifierConfig {
                url: "http://127.0.0.1:1/score".into(),
                timeout_ms: 500,
                ..blazar_core::ReasoningVerifierConfig::default()
            },
            std::sync::Arc::new(EvalHttp::new()),
        )
        .expect("loopback verifier builds");
        let verdict = verifier.verify("task", "answer").await;
        assert_eq!(verdict.passed, None);
        assert_eq!(verdict.detail, "");
        assert!(!verdict.failed(), "an abstained verdict never repairs");
    }

    #[tokio::test]
    async fn unit__verifier__a_non_200_status_abstains() {
        let verdict = verdict_from("503 Service Unavailable", "").await;
        assert_eq!(verdict.passed, None);
    }

    #[tokio::test]
    async fn unit__verifier__an_unparseable_verdict_abstains() {
        let verdict = verdict_from("200 OK", "nope!").await;
        assert_eq!(verdict.passed, None);
    }

    #[test]
    fn unit__verifier__feedback_is_truncated_to_512_characters() {
        assert_eq!(
            truncate_chars(&"x".repeat(600), MAX_FEEDBACK_CHARS).len(),
            512
        );
        assert_eq!(truncate_chars("short", MAX_FEEDBACK_CHARS), "short");
    }

    #[test]
    fn unit__verifier__empty_url_is_refused() {
        let error = HttpVerifier::from_config(
            &blazar_core::ReasoningVerifierConfig::default(),
            std::sync::Arc::new(EvalHttp::new()),
        )
        .err()
        .expect("empty url cannot build a verifier");
        assert!(error.contains("empty"));
    }
}
