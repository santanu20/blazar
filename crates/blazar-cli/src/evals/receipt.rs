//! Eval run receipts: the durable, on-disk record of one
//! `blazar evals` run. Everything a quality claim must carry to be
//! auditable later - model, engine stamp, suite version, seed,
//! per-suite scores and per-task detail - lands in one JSON file
//! under `<data_dir>/evals/<run-id>/run.json`.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;

use super::runner::SuiteResult;

/// Receipt schema tag; bump on any breaking record-shape change.
pub const RECEIPT_SCHEMA: &str = "blazar-evals/1";

/// Which serving binary produced the scores, as far as the daemon
/// could tell. Every field is optional: the explain endpoint is
/// best-effort and a receipt must survive an unreachable one.
#[derive(Debug, Clone, Default, Serialize)]
pub struct EngineStamp {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tag: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}

/// One complete eval run.
#[derive(Debug, Serialize)]
pub struct EvalReceipt {
    pub schema: String,
    /// Wall-clock seconds since the unix epoch at run start.
    pub created_unix: u64,
    /// Model id exactly as requested (the gateway resolves it).
    pub model: String,
    /// Suite generation contract this run scored against.
    pub suite_version: String,
    pub seed: u64,
    pub engine: EngineStamp,
    pub suites: Vec<SuiteResult>,
    /// Run-level error (e.g. the all-tasks transport outage heuristic).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Percent-encode a model id for a URL path segment - tags carry `:`
/// and other non-path bytes (`qwen3:q4_k_m`).
fn encode_path_segment(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            // String fmt writes are infallible; push_str(format!) trips the lint
            _ => {
                use std::fmt::Write as _;
                let _ = write!(out, "%{b:02X}");
            }
        }
    }
    out
}

fn str_field(v: &serde_json::Value, key: &str) -> Option<String> {
    v.get(key).and_then(|f| f.as_str()).map(str::to_owned)
}

/// Ask the daemon which engine serves `model`. Best-effort: any
/// transport or shape failure yields an empty stamp, never an error -
/// a missing stamp is honest, a failed run is not.
pub async fn fetch_engine_stamp(base: &str, model: &str) -> EngineStamp {
    let url = format!("{base}/api/explain/{}", encode_path_segment(model));
    let Ok(client) = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(10))
        .build()
    else {
        return EngineStamp::default();
    };
    let Ok(resp) = client.get(&url).send().await else {
        return EngineStamp::default();
    };
    let Ok(body) = resp.json::<serde_json::Value>().await else {
        return EngineStamp::default();
    };
    let Some(engine) = body.get("engine") else {
        return EngineStamp::default();
    };
    EngineStamp {
        kind: str_field(engine, "kind"),
        tag: str_field(engine, "tag"),
        source: str_field(engine, "source"),
    }
}

/// Non-alphanumeric bytes collapse to `-` so a model tag becomes a
/// safe directory name component.
fn sanitize_model(model: &str) -> String {
    let mut out = String::with_capacity(model.len());
    for c in model.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c);
        } else {
            out.push('-');
        }
    }
    out
}

/// Unique-per-second run directory: `<data_dir>/evals/<unix>-<model>`.
pub fn run_dir(data_dir: &Path, model: &str) -> PathBuf {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    data_dir
        .join("evals")
        .join(format!("{ts}-{}", sanitize_model(model)))
}

/// Write the receipt as pretty JSON. Returns the file path so the CLI
/// can print it (the receipt is only useful if the user can find it).
pub fn save(dir: &Path, receipt: &EvalReceipt) -> Result<PathBuf, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
    let path = dir.join("run.json");
    let body =
        serde_json::to_string_pretty(receipt).map_err(|e| format!("serialize receipt: {e}"))?;
    std::fs::write(&path, body).map_err(|e| format!("write {}: {e}", path.display()))?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(non_snake_case)]
    fn unit__sanitize__keeps_alnum_collapses_the_rest() {
        assert_eq!(sanitize_model("qwen2.5:q4_k_m"), "qwen2-5-q4-k-m");
        assert_eq!(sanitize_model("plain"), "plain");
    }

    #[test]
    #[allow(non_snake_case)]
    fn unit__encode_path_segment__percent_encodes_colons() {
        assert_eq!(encode_path_segment("a:b c"), "a%3Ab%20c");
        assert_eq!(encode_path_segment("safe-1.~_"), "safe-1.~_");
    }

    #[test]
    #[allow(non_snake_case)]
    fn unit__run_dir__carries_timestamp_and_model() {
        let dir = run_dir(Path::new("/tmp/data"), "m:1");
        let name = dir.file_name().unwrap().to_str().unwrap().to_owned();
        assert!(dir.starts_with("/tmp/data/evals"));
        assert!(name.ends_with("-m-1"));
        assert!(
            name.split('-')
                .next()
                .is_some_and(|p| p.parse::<u64>().is_ok())
        );
    }

    #[test]
    #[allow(non_snake_case)]
    fn unit__str_field__reads_only_strings() {
        let v = serde_json::json!({"kind": "llamacpp", "tag": 5});
        assert_eq!(str_field(&v, "kind").as_deref(), Some("llamacpp"));
        assert_eq!(str_field(&v, "tag"), None);
        assert_eq!(str_field(&v, "missing"), None);
    }
}
