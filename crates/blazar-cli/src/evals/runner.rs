//! Eval runner: drives a `RUNNING` daemon's `OpenAI` chat surface
//! (`/v1/chat/completions`, greedy, streaming off) and scores every
//! task against its checker.
//!
//! The request shape mirrors the benchmark harness' `chat_greedy`:
//! temperature 0, per-suite `max_tokens`, `chat_template_kwargs`
//! thinking on for the reasoning lane (the 8192 budget is what
//! separates convergers from ruminators there), and one retry without
//! the `stream` field when a server rejects the body - the retry that
//! taught us some frontends 4xx on `stream:false` before serving it.
//!
//! Transport failures are task failures (the suite keeps going), the
//! first failure is recorded once for the receipt's error field, and
//! a run where EVERY task failed transport is reported as a lane
//! outage, not a zero-quality model - the same failure-class split
//! the benchmark receipts make.

use std::time::{Duration, Instant};

use anyhow::Result;
use serde::Serialize;

use super::suites::{self, Task};

/// Per-suite request policy (mirrors `run_quality_suites`).
struct SuitePolicy {
    max_tokens: u32,
    /// Thinking budget flag for `chat_template_kwargs`.
    think: bool,
    /// Per-request timeout; the reasoning lane gets 600s for long
    /// chain-of-thought runs, everything else 300s.
    timeout: Duration,
}

fn suite_policy(suite: &str) -> SuitePolicy {
    match suite {
        "reason" => SuitePolicy {
            max_tokens: 8192,
            think: true,
            timeout: Duration::from_secs(600),
        },
        "niah" => SuitePolicy {
            max_tokens: 48,
            think: false,
            timeout: Duration::from_secs(300),
        },
        "code" => SuitePolicy {
            max_tokens: 400,
            think: false,
            timeout: Duration::from_secs(300),
        },
        _ => SuitePolicy {
            max_tokens: 200,
            think: false,
            timeout: Duration::from_secs(300),
        },
    }
}

/// Result of one scored task.
#[derive(Debug, Clone, Serialize)]
pub struct TaskResult {
    pub id: String,
    pub checker: &'static str,
    pub passed: bool,
    /// Round-trip latency in ms (0 for checker-local failures).
    #[serde(rename = "latency_ms")]
    pub latency_ms: f64,
    /// First `EXCERPT_PROMPT` chars of the prompt.
    pub prompt_excerpt: String,
    /// First `EXCERPT_RAW` chars of the model's response.
    pub raw_excerpt: String,
    /// Set when the request itself failed (task counted as failed).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Result of one suite.
#[derive(Debug, Clone, Serialize)]
pub struct SuiteResult {
    pub suite: String,
    pub passed: usize,
    pub total: usize,
    /// pass/total, 3 decimals; absent when the suite had no tasks.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rate: Option<f64>,
    /// Why a suite produced no scored tasks (e.g. python3 missing for
    /// the code suite) - the observable-degradation note.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub skipped: Option<String>,
    pub tasks: Vec<TaskResult>,
}

/// One greedy chat turn against the daemon. Returns the response text
/// ("" when the model produced none) and the wall latency.
///
/// Retries once WITHOUT the `stream` field when the first attempt
/// fails - servers that reject the field outright then serve the
/// identical body. Both attempts failing is a transport error whose
/// message carries the server's own error body (e.g. a gateway
/// `MODEL_NOT_FOUND` names the model and hints `blazar list`).
/// One or two consecutive user messages: the multi-turn suite sends
/// the fact-stating turn first and the recall question second in a
/// single request (chat templates accept consecutive user turns).
fn followup_message(prompt: &str, followup: Option<&str>) -> serde_json::Value {
    let mut messages = vec![serde_json::json!({ "role": "user", "content": prompt })];
    if let Some(second) = followup {
        messages.push(serde_json::json!({ "role": "user", "content": second }));
    }
    serde_json::Value::Array(messages)
}

async fn chat_greedy(
    base: &str,
    model: &str,
    prompt: &str,
    followup: Option<&str>,
    max_tokens: u32,
    think: bool,
    timeout: Duration,
) -> std::result::Result<(String, f64), String> {
    let url = format!("{base}/v1/chat/completions");
    let make_body = |with_stream: bool| {
        let mut body = serde_json::json!({
            "model": model,
            "messages": followup_message(prompt, followup),
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "chat_template_kwargs": { "enable_thinking": think },
        });
        if with_stream {
            body["stream"] = serde_json::json!(false);
        }
        body
    };
    let started = Instant::now();

    let client = reqwest::Client::builder()
        .timeout(timeout)
        .build()
        .map_err(|e| e.to_string())?;

    let send = |body: serde_json::Value| {
        let client = client.clone();
        let url = url.clone();
        async move { client.post(url).json(&body).send().await }
    };

    // first attempt carries stream:false; on any request failure
    // (transport or HTTP status) retry once without the field
    let first = send(make_body(true)).await;
    let resp = match first {
        Ok(r) if r.status().is_success() => r,
        _ => match send(make_body(false)).await {
            Ok(r) if r.status().is_success() => r,
            Ok(r) => {
                let status = r.status();
                let body_text = r.text().await.unwrap_or_default();
                return Err(format!(
                    "http {}: {}",
                    status,
                    error_message_from_body(&body_text)
                ));
            }
            Err(e) => return Err(e.to_string()),
        },
    };
    let latency_ms = started.elapsed().as_secs_f64() * 1000.0;

    let body: serde_json::Value = resp.json().await.map_err(|e| e.to_string())?;
    let text = body
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|c| c.as_str())
        .unwrap_or("")
        .to_string();
    Ok((text, latency_ms))
}

/// Run the selected suites sequentially, returning per-suite results
/// plus the first transport failure (for the outage heuristic).
pub async fn run(
    base: &str,
    model: &str,
    suite_names: &[String],
    seed: u64,
    limit: Option<usize>,
    python3: bool,
) -> Result<(Vec<SuiteResult>, Option<String>)> {
    let mut results: Vec<SuiteResult> = Vec::new();
    let mut first_transport: Option<String> = None;
    let mut total_tasks = 0usize;
    let mut transport_failed = 0usize;

    for name in suite_names {
        // observable degradation: the code suite needs a python3
        // interpreter; skip it with a note instead of failing 5 tasks
        if name == "code" && !python3 {
            results.push(SuiteResult {
                suite: name.clone(),
                passed: 0,
                total: 0,
                rate: None,
                skipped: Some("python3 not found on PATH - code suite not run".into()),
                tasks: Vec::new(),
            });
            continue;
        }
        let tasks: Vec<Task> =
            suites::build_suite(name, seed, limit).map_err(|e| anyhow::anyhow!("{e}"))?;
        let policy = suite_policy(name);
        let mut task_results: Vec<TaskResult> = Vec::with_capacity(tasks.len());
        let mut passed = 0usize;
        let total = tasks.len();
        for task in &tasks {
            let outcome = chat_greedy(
                base,
                model,
                &task.prompt,
                task.followup.as_deref(),
                policy.max_tokens,
                policy.think,
                policy.timeout,
            )
            .await;
            total_tasks += 1;
            let task_result = match outcome {
                Ok((text, ms)) => {
                    let ok = suites::check(task, &text).await;
                    if ok {
                        passed += 1;
                    } else {
                        transport_failed += 0;
                    }
                    TaskResult {
                        id: task.id.clone(),
                        checker: task.checker.name(),
                        passed: ok,
                        latency_ms: (ms * 10.0).round() / 10.0,
                        prompt_excerpt: excerpt(&task.prompt, suites::EXCERPT_PROMPT),
                        raw_excerpt: excerpt(&text, suites::EXCERPT_RAW),
                        error: None,
                    }
                }
                Err(e) => {
                    transport_failed += 1;
                    if first_transport.is_none() {
                        let detail = format!("{name}/{}: {e}", task.id);
                        first_transport = Some(truncate_chars(&detail, 160));
                    }
                    // the receipt carries the real cause (a gateway 502
                    // names the fault; a refused connection names the
                    // daemon) instead of a bare "transport" label
                    let detail = format!("transport: {e}");
                    TaskResult {
                        id: task.id.clone(),
                        checker: task.checker.name(),
                        passed: false,
                        latency_ms: 0.0,
                        prompt_excerpt: excerpt(&task.prompt, suites::EXCERPT_PROMPT),
                        raw_excerpt: String::new(),
                        error: Some(truncate_chars(&detail, 120)),
                    }
                }
            };
            task_results.push(task_result);
        }
        // counts live far below 2^53: the division is exact enough for a rate
        #[allow(clippy::cast_precision_loss)]
        let rate = if total > 0 {
            Some(((passed as f64 / total as f64) * 1000.0).round() / 1000.0)
        } else {
            None
        };
        results.push(SuiteResult {
            suite: name.clone(),
            passed,
            total,
            rate,
            skipped: None,
            tasks: task_results,
        });
    }

    // Lane outage heuristic (mirrors the bench receipts): if the very
    // first transport failure exists AND every task across every
    // suite failed, the score is an outage, not a model verdict.
    let error = match (&first_transport, total_tasks) {
        (Some(first), n) if n > 0 && transport_failed == n => Some(format!(
            "evals: first task transport failure ({first}) - every task failed; daemon/model \
             reachability problem, not a model score"
        )),
        _ => None,
    };
    Ok((results, error))
}

/// Char-bounded excerpt (python's [:n] semantics).
fn excerpt(s: &str, cap: usize) -> String {
    if s.chars().count() <= cap {
        s.to_string()
    } else {
        s.chars().take(cap).collect()
    }
}

/// Char-bounded truncate for error fields.
/// Pull the human-readable message out of a gateway error body
/// (`{"error":{"message":..}}` shape) so a 404/400 tells the user what
/// to fix instead of a bare status line; fall back to the raw body.
fn error_message_from_body(body: &str) -> String {
    serde_json::from_str::<serde_json::Value>(body)
        .ok()
        .and_then(|v| {
            v.get("error")
                .and_then(|e| e.get("message"))
                .and_then(|m| m.as_str())
                .map(str::to_owned)
        })
        .unwrap_or_else(|| truncate_chars(body.trim(), 160))
}

fn truncate_chars(s: &str, cap: usize) -> String {
    excerpt(s, cap)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Policy table sanity: the reasoning lane is the only thinking
    /// lane and carries the 8192 budget; niah is the terse one.
    #[test]
    #[allow(non_snake_case)]
    fn unit__policy__reason_thinks_others_dont() {
        assert!(suite_policy("reason").think);
        assert_eq!(suite_policy("reason").max_tokens, 8192);
        assert!(!suite_policy("niah").think);
        assert_eq!(suite_policy("niah").max_tokens, 48);
        assert_eq!(suite_policy("instruct").max_tokens, 200);
    }

    /// The error body parser surfaces the gateway's own guidance
    /// (`MODEL_NOT_FOUND` names the model and hints `blazar list`)
    /// and falls back to the raw body when the shape differs.
    #[test]
    #[allow(non_snake_case)]
    fn unit__error_body__gateway_message_surfaces_over_status_line() {
        let gateway = r#"{"error":{"blazar_code":"MODEL_NOT_FOUND","code":404,"message":"model \"x\" not found; try `blazar list`","type":"blazar_error"}}"#;
        assert!(error_message_from_body(gateway).contains("blazar list"));
        assert_eq!(error_message_from_body("plain text"), "plain text");
        assert_eq!(error_message_from_body(""), "");
    }

    /// Excerpt cap is char-based (never splits a multibyte char).
    #[test]
    #[allow(non_snake_case)]
    fn unit__excerpt__char_bound_not_byte() {
        let s = "टोक्यो".repeat(100);
        assert_eq!(excerpt(&s, 5).chars().count(), 5);
        assert_eq!(excerpt("short", 200), "short");
    }
}
