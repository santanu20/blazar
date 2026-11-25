//! One shared HTTP base for the adaptive evaluators (the process-reward
//! model and the answer verifier): a single pooled client, per-request
//! timeouts, a capped body read, and one circuit breaker per endpoint.
//!
//! The breaker exists so a dead evaluator endpoint degrades search and
//! verification to "unavailable" in one round trip instead of one per
//! proposal: three consecutive failures open the circuit for thirty
//! seconds, then a single half-open probe decides whether it closes
//! again. Every state change logs one `warn` line and bumps a counter,
//! because an evaluator silently going away is a quality regression the
//! operator must be able to see.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Consecutive request failures that open the breaker.
const OPEN_FAILURES: u32 = 3;
/// How long an open breaker stays open before one half-open probe.
const OPEN_SECS: u64 = 30;
/// Response-body cap for evaluator endpoints: a score or a verdict is a
/// few hundred bytes. A lying content-length or an oversized body is
/// read chunk-wise up to this cap and then refused, so a hostile
/// endpoint cannot turn a verdict request into an unbounded read.
const MAX_BODY_BYTES: u64 = 64 * 1024;

/// Why one evaluator request did not produce a usable body. The caller
/// maps every variant to "unavailable", never to a failed answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EvalFailure {
    /// The breaker is open for this endpoint; the request never left.
    BreakerOpen,
    /// Transport error (connect, send, timeout).
    Transport(String),
    /// The endpoint answered a non-success status.
    Status(u16),
    /// The body exceeded the read cap, failed to read, or was not UTF-8.
    Body(String),
}

impl EvalFailure {
    /// The one-line reason for logs and tests.
    #[must_use]
    pub fn as_str(&self) -> &str {
        match self {
            Self::BreakerOpen => "breaker_open",
            Self::Transport(_) => "transport",
            Self::Status(_) => "status",
            Self::Body(_) => "body",
        }
    }
}

/// Breaker state for one endpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Breaker {
    /// Requests pass through; failures count toward opening.
    Closed { consecutive: u32 },
    /// Requests are refused until the deadline, then one probe passes.
    Open { until: Instant },
    /// Exactly one in-flight probe decides the next state.
    HalfOpen,
}

/// Counters and state for one endpoint, as tests and the stats
/// endpoint read them.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct BreakerSnapshot {
    /// Current state as a stable label.
    pub state: &'static str,
    /// Consecutive failures while closed.
    pub consecutive_failures: u32,
    /// State changes since startup (each one logged one `warn`).
    pub state_changes: u32,
    /// Requests refused because the breaker was open.
    pub rejected: u32,
    /// Requests that failed (transport, status or body).
    pub failures: u32,
    /// Requests that succeeded.
    pub successes: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Counters {
    state_changes: u32,
    rejected: u32,
    failures: u32,
    successes: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Entry {
    breaker: Breaker,
    consecutive: u32,
    counters: Counters,
}

impl Default for Entry {
    fn default() -> Self {
        Self {
            breaker: Breaker::Closed { consecutive: 0 },
            consecutive: 0,
            counters: Counters {
                state_changes: 0,
                rejected: 0,
                failures: 0,
                successes: 0,
            },
        }
    }
}

/// The shared evaluator HTTP base. One instance lives in
/// [`crate::adaptive::runtime::AdaptiveRuntime`], so every request in
/// the process reuses one connection pool and one breaker per endpoint.
#[derive(Debug)]
pub struct EvalHttp {
    client: reqwest::Client,
    breakers: Mutex<HashMap<String, Entry>>,
}

impl Default for EvalHttp {
    fn default() -> Self {
        Self::new()
    }
}

impl EvalHttp {
    /// Build the shared base. The client has no total timeout: the
    /// per-request deadline comes from each call, bounded by the
    /// adapter's configured timeout and the request's remaining wall
    /// clock.
    #[must_use]
    pub fn new() -> Self {
        let client = crate::http_pool::tuned(reqwest::Client::builder())
            .build()
            .expect("evaluator HTTP client");
        Self {
            client,
            breakers: Mutex::new(HashMap::new()),
        }
    }

    /// POST one JSON payload and read the capped body back as text.
    /// `timeout` is this request's whole-call deadline. A failure of any
    /// kind is recorded against the endpoint's breaker; the caller
    /// treats every [`EvalFailure`] as "unavailable", never "fail".
    pub async fn post_json<T: serde::Serialize + Sync>(
        &self,
        endpoint: &str,
        bearer: Option<&str>,
        timeout: Duration,
        payload: &T,
    ) -> Result<String, EvalFailure> {
        self.admit(endpoint)?;
        let mut request = self.client.post(endpoint).timeout(timeout).json(payload);
        if let Some(token) = bearer {
            request = request.bearer_auth(token);
        }
        let response = request.send().await.map_err(|error| {
            self.record_failure(endpoint);
            EvalFailure::Transport(error.to_string())
        })?;
        let status = response.status();
        if !status.is_success() {
            self.record_failure(endpoint);
            return Err(EvalFailure::Status(status.as_u16()));
        }
        // The MCP lane's capped reader: chunk-wise, so a lying or absent
        // content-length cannot smuggle an unbounded read past the cap.
        let body = crate::mcp::read_body_capped(response, Some(MAX_BODY_BYTES), "evaluator")
            .await
            .map_err(|error| {
                self.record_failure(endpoint);
                EvalFailure::Body(error)
            })?;
        self.record_success(endpoint);
        Ok(body)
    }

    /// Read one endpoint's breaker state and counters.
    #[must_use]
    pub fn breaker(&self, endpoint: &str) -> Option<BreakerSnapshot> {
        let breakers = self
            .breakers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        breakers.get(endpoint).map(|entry| BreakerSnapshot {
            state: breaker_label(&entry.breaker),
            consecutive_failures: entry.consecutive,
            state_changes: entry.counters.state_changes,
            rejected: entry.counters.rejected,
            failures: entry.counters.failures,
            successes: entry.counters.successes,
        })
    }

    /// Every endpoint the base holds breaker state for, in endpoint
    /// order, with the same counters [`Self::breaker`] reads. The stats
    /// endpoint serves this so an operator can see a dead evaluator
    /// without tailing logs.
    #[must_use]
    pub fn breakers(&self) -> Vec<(String, BreakerSnapshot)> {
        let breakers = self
            .breakers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut out: Vec<(String, BreakerSnapshot)> = breakers
            .iter()
            .map(|(endpoint, entry)| {
                (
                    endpoint.clone(),
                    BreakerSnapshot {
                        state: breaker_label(&entry.breaker),
                        consecutive_failures: entry.consecutive,
                        state_changes: entry.counters.state_changes,
                        rejected: entry.counters.rejected,
                        failures: entry.counters.failures,
                        successes: entry.counters.successes,
                    },
                )
            })
            .collect();
        out.sort_by(|left, right| left.0.cmp(&right.0));
        out
    }

    /// Whether the breaker lets a request through right now; a half-open
    /// breaker transitions to `HalfOpen` so the next result (success or
    /// failure) is the probe's verdict.
    fn admit(&self, endpoint: &str) -> Result<(), EvalFailure> {
        let mut breakers = self
            .breakers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = breakers.entry(endpoint.to_string()).or_default();
        let now = Instant::now();
        let outcome = match entry.breaker.clone() {
            Breaker::Closed { .. } => Ok(()),
            Breaker::Open { until } => {
                if now < until {
                    Err(())
                } else {
                    warn_state_change(endpoint, "open", "half-open");
                    entry.counters.state_changes = entry.counters.state_changes.saturating_add(1);
                    entry.breaker = Breaker::HalfOpen;
                    Ok(())
                }
            }
            // A second request racing the in-flight probe is refused
            // rather than counted as a second probe.
            Breaker::HalfOpen => Err(()),
        };
        if outcome.is_err() {
            entry.counters.rejected = entry.counters.rejected.saturating_add(1);
            return Err(EvalFailure::BreakerOpen);
        }
        Ok(())
    }

    fn record_failure(&self, endpoint: &str) {
        let mut breakers = self
            .breakers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = breakers.entry(endpoint.to_string()).or_default();
        entry.counters.failures = entry.counters.failures.saturating_add(1);
        entry.consecutive = entry.consecutive.saturating_add(1);
        match entry.breaker.clone() {
            // Three consecutive failures while closed open the breaker.
            Breaker::Closed { .. } if entry.consecutive >= OPEN_FAILURES => {
                warn_state_change(endpoint, "closed", "open");
                entry.counters.state_changes = entry.counters.state_changes.saturating_add(1);
                entry.breaker = Breaker::Open {
                    until: Instant::now() + Duration::from_secs(OPEN_SECS),
                };
            }
            // The half-open probe failed: open again for another window.
            Breaker::HalfOpen => {
                warn_state_change(endpoint, "half-open", "open");
                entry.counters.state_changes = entry.counters.state_changes.saturating_add(1);
                entry.breaker = Breaker::Open {
                    until: Instant::now() + Duration::from_secs(OPEN_SECS),
                };
            }
            _ => {}
        }
    }

    fn record_success(&self, endpoint: &str) {
        let mut breakers = self
            .breakers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = breakers.entry(endpoint.to_string()).or_default();
        entry.counters.successes = entry.counters.successes.saturating_add(1);
        entry.consecutive = 0;
        if let Breaker::HalfOpen = entry.breaker {
            warn_state_change(endpoint, "half-open", "closed");
            entry.counters.state_changes = entry.counters.state_changes.saturating_add(1);
            entry.breaker = Breaker::Closed { consecutive: 0 };
        }
    }
}

fn breaker_label(breaker: &Breaker) -> &'static str {
    match breaker {
        Breaker::Closed { .. } => "closed",
        Breaker::Open { .. } => "open",
        Breaker::HalfOpen => "half-open",
    }
}

fn warn_state_change(endpoint: &str, from: &str, to: &str) {
    tracing::warn!(
        target: "blazar::adaptive",
        endpoint,
        from,
        to,
        "evaluator endpoint breaker changed state"
    );
}

#[cfg(test)]
mod tests {
    #![allow(non_snake_case)] // suite convention: unit__scenario__expected

    use super::*;

    /// Drive the breaker by recording raw outcomes, without any HTTP.
    fn drive(base: &EvalHttp, endpoint: &str, failures: u32, successes: u32) {
        for _ in 0..failures {
            base.record_failure(endpoint);
        }
        for _ in 0..successes {
            base.record_success(endpoint);
        }
    }

    #[test]
    fn unit__breaker__opens_after_three_consecutive_failures_once() {
        let base = EvalHttp::new();
        let endpoint = "https://eval.example/score";
        drive(&base, endpoint, 2, 0);
        assert_eq!(base.breaker(endpoint).map(|b| b.state), Some("closed"));
        drive(&base, endpoint, 1, 0);
        let snapshot = base.breaker(endpoint).expect("entry exists");
        assert_eq!(snapshot.state, "open");
        assert_eq!(snapshot.state_changes, 1, "one warn per change");
        assert_eq!(snapshot.failures, 3);
        // One more failure while open only counts as a rejection.
        drive(&base, endpoint, 1, 0);
        let snapshot = base.breaker(endpoint).expect("entry exists");
        assert_eq!(snapshot.state_changes, 1, "still one state change");
    }

    #[test]
    fn unit__breaker__success_resets_the_consecutive_count() {
        let base = EvalHttp::new();
        let endpoint = "https://eval.example/score";
        for (failures, successes) in [(2, 1), (2, 1), (2, 1)] {
            drive(&base, endpoint, failures, successes);
        }
        let snapshot = base.breaker(endpoint).expect("entry exists");
        assert_eq!(snapshot.state, "closed");
        assert_eq!(snapshot.failures, 6);
        assert_eq!(
            snapshot.state_changes, 0,
            "six failures, never three in a row"
        );
    }

    #[test]
    fn unit__breaker__admission_is_refused_while_open() {
        let base = EvalHttp::new();
        let endpoint = "https://eval.example/score";
        drive(&base, endpoint, OPEN_FAILURES, 0);
        let rejected = base.admit(endpoint);
        let rejected = rejected.err().map(|failure| failure.as_str().to_string());
        assert_eq!(
            rejected.as_deref(),
            Some("breaker_open"),
            "open breaker refuses without a request"
        );
        let snapshot = base.breaker(endpoint).expect("entry exists");
        assert_eq!(snapshot.rejected, 1);
    }

    #[test]
    fn unit__breaker__half_open_probe_closes_or_reopens() {
        let base = EvalHttp::new();
        let endpoint = "https://eval.example/score";
        drive(&base, endpoint, OPEN_FAILURES, 0);
        // Force the open window to elapse.
        {
            let mut breakers = base
                .breakers
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let entry = breakers.get_mut(endpoint).expect("entry exists");
            entry.breaker = Breaker::Open {
                until: expire_yesterday(),
            };
        }
        assert_eq!(base.admit(endpoint), Ok(()), "the probe passes");
        assert_eq!(base.breaker(endpoint).map(|b| b.state), Some("half-open"));
        // A second request while the probe is in flight is refused.
        assert!(base.admit(endpoint).is_err());
        // The probe succeeds: closed again, with a warn and a state change.
        base.record_success(endpoint);
        let snapshot = base.breaker(endpoint).expect("entry exists");
        assert_eq!(snapshot.state, "closed");
        // closed->open, open->half-open, half-open->closed.
        assert_eq!(snapshot.state_changes, 3);
        assert_eq!(snapshot.consecutive_failures, 0);

        // The failing variant: the probe re-opens the breaker.
        drive(&base, endpoint, OPEN_FAILURES, 0);
        {
            let mut breakers = base
                .breakers
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let entry = breakers.get_mut(endpoint).expect("entry exists");
            entry.breaker = Breaker::Open {
                until: expire_yesterday(),
            };
        }
        assert_eq!(base.admit(endpoint), Ok(()));
        base.record_failure(endpoint);
        let snapshot = base.breaker(endpoint).expect("entry exists");
        assert_eq!(snapshot.state, "open");
        // ... plus closed->open, open->half-open, half-open->open.
        assert_eq!(snapshot.state_changes, 6);
    }

    /// A `now` in the past: the open window is guaranteed elapsed
    /// without depending on how long the test ran.
    fn expire_yesterday() -> Instant {
        Instant::now()
            .checked_sub(Duration::from_secs(1))
            .expect("one second ago is representable")
    }

    #[test]
    fn unit__breaker__endpoints_are_independent() {
        let base = EvalHttp::new();
        drive(&base, "https://a.example/score", OPEN_FAILURES, 0);
        assert_eq!(base.breaker("https://b.example/score"), None);
        assert_eq!(
            base.breaker("https://a.example/score").map(|b| b.state),
            Some("open")
        );
    }

    #[test]
    fn unit__breakers__lists_every_endpoint_in_endpoint_order() {
        let base = EvalHttp::new();
        assert!(base.breakers().is_empty(), "nothing contacted yet");
        drive(&base, "https://b.example/score", 1, 0);
        drive(&base, "https://a.example/score", 2, 0);
        let listed = base.breakers();
        let endpoints: Vec<&str> = listed
            .iter()
            .map(|(endpoint, _)| endpoint.as_str())
            .collect();
        assert_eq!(
            endpoints,
            ["https://a.example/score", "https://b.example/score"]
        );
        assert_eq!(listed[0].1.failures, 2);
        assert_eq!(listed[1].1.failures, 1);
    }

    /// One request/response exchange against a throwaway local server.
    /// Reads exactly one request (headers plus its content-length body -
    /// the body often arrives in the same read as the headers), then
    /// answers with `status` and `json_body`.
    fn exchange(listener: std::net::TcpListener, status: &str, json_body: &str) {
        let reply = format!(
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{json_body}",
            json_body.len()
        );
        std::thread::spawn(move || {
            use std::io::{Read, Write};
            let (mut stream, _) = listener.accept().unwrap();
            let mut seen = Vec::new();
            let mut scratch = [0_u8; 8192];
            let header_end = loop {
                if let Some(at) = seen.windows(4).position(|window| window == b"\r\n\r\n") {
                    break at + 4;
                }
                let Ok(read) = stream.read(&mut scratch) else {
                    return;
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
                let Ok(read) = stream.read(&mut scratch) else {
                    break;
                };
                if read == 0 {
                    break;
                }
                seen.extend_from_slice(&scratch[..read]);
            }
            let _ = stream.write_all(reply.as_bytes());
        });
    }

    #[tokio::test]
    async fn unit__post_json__reads_a_capped_success_body() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        exchange(listener, "200 OK", "{\"verdict\":\"pass\"}");
        let base = EvalHttp::new();
        let endpoint = format!("http://{addr}/score");
        let body = base
            .post_json(
                &endpoint,
                None,
                Duration::from_secs(5),
                &serde_json::json!({"task": "t"}),
            )
            .await
            .expect("round trip succeeds");
        assert_eq!(body, "{\"verdict\":\"pass\"}");
        let snapshot = base.breaker(&endpoint).expect("entry exists");
        assert_eq!(snapshot.successes, 1);
        assert_eq!(snapshot.state, "closed");
    }

    #[tokio::test]
    async fn unit__post_json__non_success_status_is_a_failure_not_a_verdict() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        exchange(listener, "500 Internal Server Error", "");
        let base = EvalHttp::new();
        let endpoint = format!("http://{addr}/score");
        let failure = base
            .post_json(
                &endpoint,
                None,
                Duration::from_secs(5),
                &serde_json::json!({"task": "t"}),
            )
            .await
            .expect_err("a 500 is not a verdict");
        assert_eq!(failure.as_str(), "status");
        let snapshot = base.breaker(&endpoint).expect("entry exists");
        assert_eq!(snapshot.failures, 1);
    }
}
