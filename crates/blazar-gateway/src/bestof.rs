//! Best-of-N request fan-out: one client ask, N engine candidates, one
//! judged winner. Opt-in per request (`best_of` body field on the
//! OpenAI/Ollama dialects, `X-Blazar-Best-Of` header on every dialect);
//! the fan-out happens on the TRANSLATED child body, so the winning
//! response flows back through each dialect's unchanged response path.
//!
//! Contract:
//! - non-streaming only (`stream: true` + best-of is rejected 400 - a
//!   winner cannot be picked before completion, and streaming N
//!   candidates to the client is a different feature);
//! - the winner is chosen by a deterministic ladder: schema-valid (when
//!   the request carries a schema) > `finish_reason: stop` > candidate
//!   index (arrival order);
//! - usage is the SUM across candidates (every candidate generated and
//!   is billed; the response extension itemizes the split);
//! - the fan-out never queues behind live traffic: candidates are
//!   capped by the model's free decode slots, and any queue depth at
//!   admission collapses the fan-out to 1 with a response header
//!   saying so.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use axum::http::HeaderMap;
use serde_json::Value;

use crate::state::AppState;

pub const HEADER: &str = "x-blazar-best-of";
pub(crate) const MAX_BEST_OF: u64 = 4;

/// Process-wide counters surfaced as gauges in `/metrics` (every public
/// surface emits; these are plain totals, not histograms).
pub(crate) static FANOUT_ACTIVE: AtomicU64 = AtomicU64::new(0);
pub(crate) static FANOUT_DEGRADED: AtomicU64 = AtomicU64::new(0);

fn parse_u64(v: &str) -> Option<u64> {
    v.parse::<u64>().ok()
}

/// Merge the header and body spellings of the knob into one validated
/// value. `Ok(None)` = fan-out not requested (the default path).
/// Header wins on conflict (it is the explicit, dialect-universal
/// spelling); values below 2 mean "no fan-out" (single-send path),
/// values above the cap clamp to `MAX_BEST_OF` and the response
/// header reports `asked=<requested> used=<clamped>` so the client
/// sees the ceiling it got.
pub fn resolve_best_of(
    headers: &HeaderMap,
    body_field: Option<&Value>,
) -> Result<Option<u64>, String> {
    let header_raw = headers.get(HEADER).and_then(|v| v.to_str().ok());
    let header_val = header_raw.and_then(parse_u64);
    if let (Some(raw), None) = (header_raw, header_val) {
        return Err(format!(
            "{HEADER} must be an integer in 2..={MAX_BEST_OF}, got {raw:?}"
        ));
    }
    let body_val = body_field
        .filter(|v| v.is_u64() || v.is_string())
        .and_then(|v| v.as_u64().or_else(|| v.as_str().and_then(parse_u64)));
    if let Some(v) = body_field.filter(|v| !v.is_null())
        && v.as_u64().is_none()
        && v.as_str().and_then(parse_u64).is_none()
    {
        return Err(format!("best_of must be an integer in 2..={MAX_BEST_OF}"));
    }
    if let (Some(h), Some(b)) = (header_val, body_val)
        && h != b
    {
        return Err(format!(
            "{HEADER} header ({h}) and best_of body field ({b}) disagree - send one"
        ));
    }
    Ok(header_val
        .or(body_val)
        .filter(|n| *n >= 2)
        .map(|n| n.min(MAX_BEST_OF)))
}

/// Pure decision core of the saturation guard: the fan-out size plus the
/// degrade reason when it shrank. Reasons are stable header vocabulary:
/// `queue` (real traffic is waiting - candidates must never push it
/// back), `headroom` (the child has no free decode slot to judge on).
/// A partial shrink that still runs (headroom >= 2) needs no reason -
/// the ran header already reports `asked`/`used` truthfully.
pub(crate) fn decide_n(queue_depth: u64, headroom: u64, want: u64) -> (u64, Option<&'static str>) {
    if queue_depth > 0 {
        return (1, Some("queue"));
    }
    if headroom < want {
        let reason = (headroom < 2).then_some("headroom");
        return (headroom.max(1), reason);
    }
    (want, None)
}

/// The lane's answer to one fan-out ask, held for the fan-out's life.
/// `n` candidates may run together and `reason` names why fewer than
/// asked; the claim keeps other requests' bursts out of the seats these
/// candidates are about to fill, and the squeeze makes a starved child
/// recent for the slot reaper without parking a phantom request in the
/// admission gauge.
pub(crate) struct FanOutAdmission {
    pub(crate) n: u64,
    pub(crate) reason: Option<&'static str>,
    claim: Option<blazar_runtime::BurstClaim>,
    squeeze: Option<SlotSqueeze>,
}

impl FanOutAdmission {
    /// Seats claimed beyond the request's own, held for the fan-out's life.
    fn held_seats(&self) -> u32 {
        self.claim
            .as_ref()
            .map_or(0, blazar_runtime::BurstClaim::slots)
    }

    /// Whether the child was too small for the ask, which the reaper
    /// hears about for as long as the fan-out runs.
    fn squeezed(&self) -> bool {
        self.squeeze.is_some()
    }
}

/// A note in the admission-pressure gauge that lasts exactly as long as
/// the fan-out it describes. That gauge is a LEVEL of requests parked in
/// the admission queue: a note without its release reads as one request
/// parked forever, which keeps the spec governor disarmed and the slot
/// reaper streaking long after the fan-out is gone.
struct SlotSqueeze {
    sup: Arc<blazar_runtime::Supervisor>,
    model: String,
}

impl Drop for SlotSqueeze {
    fn drop(&mut self) {
        self.sup.note_slot_pressure_release(&self.model);
    }
}

/// Admit one fan-out against the lane's live state. See `decide_n` for
/// the reason taxonomy; this wrapper counts the degrade. The seats are
/// CLAIMED, not merely read: two fan-outs admitted at the same instant
/// would else each size themselves to the same free slots and
/// oversubscribe the child.
pub(crate) fn admit_fan_out(state: &Arc<AppState>, model: &str, want: u64) -> FanOutAdmission {
    let depth = u64::try_from(state.queue.depth()).unwrap_or(0);
    if depth > 0 {
        FANOUT_DEGRADED.fetch_add(1, Ordering::Relaxed);
        return FanOutAdmission {
            n: 1,
            reason: Some("queue"),
            claim: None,
            squeeze: None,
        };
    }
    let claim = state
        .sup
        .claim_burst_slots(model, u32::try_from(want).unwrap_or(u32::MAX));
    let (n, reason) = decide_n(0, u64::from(claim.slots()), want);
    if n < want {
        FANOUT_DEGRADED.fetch_add(1, Ordering::Relaxed);
    }
    let squeeze = (reason == Some("headroom")).then(|| {
        state.sup.note_slot_pressure(model);
        SlotSqueeze {
            sup: Arc::clone(&state.sup),
            model: model.to_string(),
        }
    });
    FanOutAdmission {
        n,
        reason,
        claim: Some(claim),
        squeeze,
    }
}

/// The schema a candidate must satisfy, read off the TRANSLATED child
/// body: `response_format.json_schema.schema`, else the forced tool's
/// `parameters` when the request pins a specific function.
pub(crate) fn request_schema(child_body: &Value) -> Option<Value> {
    if let Some(schema) = child_body
        .pointer("/response_format/json_schema/schema")
        .filter(|s| s.is_object())
    {
        return Some(schema.clone());
    }
    let forced = child_body
        .pointer("/tool_choice/function/name")
        .and_then(Value::as_str)?;
    child_body
        .get("tools")
        .and_then(Value::as_array)?
        .iter()
        .find(|t| {
            t.pointer("/function/name")
                .and_then(Value::as_str)
                .is_some_and(|n| n == forced)
        })
        .and_then(|t| t.pointer("/function/parameters").cloned())
        .filter(Value::is_object)
}

/// Deterministic judge: schema-valid beats invalid, `finish_reason:
/// stop` beats other endings, lower candidate index breaks ties.
/// Non-2xx candidates rank last (they carry no content to judge).
pub(crate) fn pick_winner(
    sentinel: &crate::sentinel::Sentinel,
    candidates: &[(u16, Value)],
    schema: Option<&Value>,
) -> usize {
    let score = |(status, body): &(u16, Value)| -> (u8, u8) {
        if !(200..300).contains(status) {
            return (0, 0);
        }
        // No schema in the request: the rung is neutral (true for all).
        let schema_ok = match schema {
            None => true,
            Some(s) => {
                let content = body
                    .pointer("/choices/0/message/content")
                    .and_then(|c| c.as_str())
                    .and_then(|c| serde_json::from_str::<Value>(c).ok());
                match content {
                    Some(v) => sentinel.schema_check(s, &v).is_none(),
                    None => false,
                }
            }
        };
        let stop = body
            .pointer("/choices/0/finish_reason")
            .and_then(Value::as_str)
            .is_some_and(|r| r == "stop");
        (u8::from(schema_ok), u8::from(stop))
    };
    candidates
        .iter()
        .enumerate()
        .max_by_key(|(i, c)| (score(c), std::cmp::Reverse(*i)))
        .map_or(0, |(i, _)| i)
}

/// Bodies above this size skip the fan-out (degrade to the normal
/// path): N copies of a huge prompt multiply child memory pressure for
/// little judging benefit (long prompts are prefix-cached anyway).
pub(crate) const MAX_FANOUT_BODY_BYTES: usize = 1024 * 1024;

/// One judged fan-out outcome: the winning candidate reconstructed as a
/// normal child response (winner body, usage summed across candidates,
/// real status preserved) so every dialect's unchanged response path
/// can consume it, plus what the caller needs for observability.
pub(crate) struct FanOutOutcome {
    pub resp: reqwest::Response,
    pub elapsed: std::time::Duration,
    pub hdr: String,
}

/// What `fan_out` decided, for the caller's path choice.
pub(crate) enum FanOut {
    /// Fan-out ran; the judged winner rides inside.
    Ran(FanOutOutcome),
    /// Take the normal single-send path; nothing to surface (knob off,
    /// non-JSON body, or first-copy transport failure - the normal
    /// path's respawn-retry contract owns crash recovery).
    Skip,
    /// The saturation guard or the body cap collapsed the fan-out to a
    /// single send. Take the normal path unchanged, then stamp this
    /// transparency header so the client sees the ask was heard and why
    /// it shrank.
    Degraded(String),
}

/// Run the fan-out and judge it. See `FanOut` for the outcomes - every
/// non-`Ran` variant falls back to the caller's single-send path, whose
/// respawn-retry contract then owns crash recovery (re-running the
/// request once through that path beats failing a live lane because one
/// of N speculative copies died).
// One cohesive candidate state machine (send all, read all, pick, rebuild);
// splitting it would scatter the fallback contract across helpers.
#[allow(clippy::too_many_lines)]
pub(crate) async fn fan_out(
    state: &Arc<AppState>,
    engine: &blazar_runtime::EngineRef,
    url: &str,
    child_body: &[u8],
    want: u64,
) -> FanOut {
    // The admission stays alive until the fan-out returns on every path:
    // its claim holds the candidates' seats and its squeeze note ends
    // with the fan-out it describes.
    let admitted = admit_fan_out(state, &engine.name, want);
    tracing::debug!(
        target: "blazar::bestof",
        model = %engine.name,
        asked = want,
        admitted = admitted.n,
        seats = admitted.held_seats(),
        squeezed = admitted.squeezed(),
        reason = admitted.reason.unwrap_or("none"),
        "fan-out admitted"
    );
    let (n, reason) = (admitted.n, admitted.reason);
    if n < 2 {
        return match reason {
            Some(r) => FanOut::Degraded(format!("asked={want} used=1 reason={r}")),
            None => FanOut::Skip,
        };
    }
    if child_body.len() > MAX_FANOUT_BODY_BYTES {
        tracing::warn!(
            target: "blazar::bestof",
            model = %engine.name,
            "body {} bytes exceeds the fan-out cap - single-send path",
            child_body.len()
        );
        FANOUT_DEGRADED.fetch_add(1, Ordering::Relaxed);
        return FanOut::Degraded(format!("asked={want} used=1 reason=body-cap"));
    }
    let parsed: Value = match serde_json::from_slice(child_body) {
        Ok(v) => v,
        Err(_) => return FanOut::Skip,
    };
    let schema = request_schema(&parsed);
    FANOUT_ACTIVE.fetch_add(1, Ordering::Relaxed);
    let t0 = std::time::Instant::now();
    // The concurrent-issue seam shared with the adaptive Parallel
    // stage; the candidate bodies stay identical here, so the issue
    // index is unused. `n` is already clamped to MAX_BEST_OF by the
    // resolve/degrade ladder above, so the narrowing cast cannot lose
    // a candidate.
    let results = crate::burst::issue(u32::try_from(n).unwrap_or(u32::MAX), |_| {
        let rb = crate::proxy::child_auth(
            crate::state::child_client(state, &engine.endpoint)
                .post(url)
                .header("content-type", "application/json")
                .body(child_body.to_vec()),
            engine,
        );
        crate::proxy::child_send(state, engine, rb.send())
    })
    .await;
    if results.first().is_some_and(std::result::Result::is_err) {
        tracing::warn!(
            target: "blazar::bestof",
            model = %engine.name,
            "candidate 0 failed transport ({}) - falling back to the single-send path",
            results[0].as_ref().unwrap_err()
        );
        return FanOut::Skip;
    }
    // Buffer + parse the completed candidates; a candidate that fails
    // body-read is a lost candidate, not a failed request.
    let mut cands: Vec<(u16, Value, axum::body::Bytes)> = Vec::with_capacity(results.len());
    for (i, r) in results.into_iter().enumerate() {
        // Every transport loss (candidate 0 above, any later one here)
        // falls back to the single-send path - but never silently.
        let resp = match r {
            Ok(resp) => resp,
            Err(e) => {
                tracing::warn!(
                    target: "blazar::bestof",
                    model = %engine.name,
                    "candidate {i} failed transport ({e}) - falling back to the single-send path"
                );
                return FanOut::Skip;
            }
        };
        let status = resp.status().as_u16();
        let bytes = match resp.bytes().await {
            Ok(bytes) => bytes,
            Err(e) => {
                tracing::warn!(
                    target: "blazar::bestof",
                    model = %engine.name,
                    "candidate {i} body read failed ({e}) - falling back to the single-send path"
                );
                return FanOut::Skip;
            }
        };
        let value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
        cands.push((status, value, bytes));
    }
    if cands.is_empty() {
        return FanOut::Skip;
    }
    let used = u64::try_from(cands.len()).unwrap_or(u64::MAX);
    let judged: Vec<(u16, Value)> = cands.iter().map(|c| (c.0, c.1.clone())).collect();
    let winner = pick_winner(&state.sentinel, &judged, schema.as_ref());
    let others: Vec<Value> = judged
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != winner)
        .map(|(_, c)| c.1.clone())
        .collect();
    let (status, winner_val, raw) = &mut cands[winner];
    // The header names what the client asked for, not what the lane
    // admitted: a fan-out shrunk by the free slots must say so.
    let hdr = patch_winner(winner_val, &others, want, used);
    let status = *status;
    let raw = raw.clone();
    // A non-JSON winner body (degenerate case - the ladder ranks those
    // last) keeps its raw bytes so error text survives reconstruction.
    let body = if winner_val.is_null() {
        raw.clone()
    } else {
        serde_json::to_vec(winner_val).map_or_else(|_| raw.clone(), axum::body::Bytes::from)
    };
    let built = axum::http::Response::builder()
        .status(
            axum::http::StatusCode::from_u16(status).unwrap_or(axum::http::StatusCode::BAD_GATEWAY),
        )
        .header("content-type", "application/json")
        .header(HEADER, &hdr)
        .body(body)
        .ok();
    match built {
        Some(http_resp) => FanOut::Ran(FanOutOutcome {
            resp: reqwest::Response::from(http_resp),
            elapsed: t0.elapsed(),
            hdr,
        }),
        // The builder rejects only absurd header input; the judged winner
        // is unusable, so the normal path re-sends once.
        None => FanOut::Skip,
    }
}

/// Stamp the transparency header onto a client-facing response (the
/// child-facing copy already rides inside the reconstructed winner).
pub fn stamp(resp: &mut axum::response::Response, hdr: Option<&str>) {
    if let Some(h) = hdr
        && let Ok(v) = axum::http::HeaderValue::from_str(h)
    {
        resp.headers_mut().insert(HEADER, v);
    }
}

/// Sum usage across candidates onto the winner so every generated
/// token is billed exactly once, and stamp the transparency header.
pub(crate) fn patch_winner(winner: &mut Value, others: &[Value], asked: u64, used: u64) -> String {
    let mut prompt = winner
        .pointer("/usage/prompt_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let mut completion = winner
        .pointer("/usage/completion_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    for o in others {
        prompt = prompt.saturating_add(
            o.pointer("/usage/prompt_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0),
        );
        completion = completion.saturating_add(
            o.pointer("/usage/completion_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0),
        );
    }
    if let Some(usage) = winner.get_mut("usage").and_then(|u| u.as_object_mut()) {
        usage.insert("prompt_tokens".into(), Value::from(prompt));
        usage.insert("completion_tokens".into(), Value::from(completion));
    }
    format!("asked={asked} used={used} usage=prompt:{prompt} completion:{completion}")
}

#[cfg(test)]
mod tests {
    #![allow(non_snake_case)] // suite convention: unit__scenario__expected

    use super::*;
    use serde_json::json;

    fn hdr(n: &str) -> HeaderMap {
        let mut h = HeaderMap::new();
        h.insert(HEADER, n.parse().unwrap());
        h
    }

    #[test]
    fn unit__resolve_best_of__header_body_and_range_gates() {
        assert_eq!(resolve_best_of(&hdr("3"), None).unwrap(), Some(3));
        assert_eq!(
            resolve_best_of(&HeaderMap::new(), Some(&json!(2))).unwrap(),
            Some(2)
        );
        // below 2 = not a fan-out (1 copy is the normal path, not an error)
        assert_eq!(resolve_best_of(&hdr("1"), None).unwrap(), None);
        // above the cap clamps with the documented ceiling
        assert_eq!(resolve_best_of(&hdr("9"), None).unwrap(), Some(MAX_BEST_OF));
        // garbage fails fast
        assert!(resolve_best_of(&hdr("two"), None).is_err());
        // header/body disagreement fails fast (one knob, one source of truth)
        assert!(resolve_best_of(&hdr("2"), Some(&json!(3))).is_err());
    }

    #[test]
    fn unit__pick_winner__ladder_schema_then_stop_then_index() {
        let s = crate::sentinel::Sentinel::new(false, 0, None);
        let schema =
            json!({"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]});
        let ok =
            |c: &str| json!({"choices": [{"message": {"content": c}, "finish_reason": "stop"}]});
        let schema_pass = ok(r#"{"a": 1}"#);
        let schema_fail = ok("not json at all");
        let truncated =
            json!({"choices": [{"message": {"content": "hi"}, "finish_reason": "length"}]});
        // schema-pass wins over everything
        let cands = vec![(200u16, schema_fail.clone()), (200, schema_pass.clone())];
        assert_eq!(pick_winner(&s, &cands, Some(&schema)), 1);
        // no schema: stop beats length
        let cands = vec![(200, truncated.clone()), (200, ok("fine"))];
        assert_eq!(pick_winner(&s, &cands, None), 1);
        // full tie: lowest index wins (deterministic)
        let cands = vec![(200, ok("x")), (200, ok("y"))];
        assert_eq!(pick_winner(&s, &cands, None), 0);
        // a 500 with valid shape ranks below a clean 200
        let cands = vec![(500, ok("partial")), (200, ok("fine"))];
        assert_eq!(pick_winner(&s, &cands, None), 1);
    }

    #[test]
    fn unit__request_schema__response_format_then_forced_tool() {
        let rf = json!({"response_format": {"type": "json_schema", "json_schema": {"schema": {"type": "object"}}}});
        assert_eq!(request_schema(&rf), Some(json!({"type": "object"})));
        let forced = json!({
            "tools": [{"type": "function", "function": {"name": "x", "parameters": {"type": "object"}}}],
            "tool_choice": {"type": "function", "function": {"name": "x"}}
        });
        assert_eq!(request_schema(&forced), Some(json!({"type": "object"})));
        assert_eq!(request_schema(&json!({"messages": []})), None);
    }

    #[test]
    fn unit__patch_winner__usage_sums_across_candidates() {
        let mut winner =
            json!({"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5}});
        let others = vec![
            json!({"usage": {"prompt_tokens": 10, "completion_tokens": 7}}),
            json!({"usage": {"prompt_tokens": 10, "completion_tokens": 9}}),
        ];
        let header = patch_winner(&mut winner, &others, 3, 3);
        assert_eq!(winner["usage"]["prompt_tokens"], json!(30));
        assert_eq!(winner["usage"]["completion_tokens"], json!(21));
        assert!(header.contains("asked=3 used=3"), "{header}");
    }

    #[test]
    fn unit__decide_n__degrade_reason_taxonomy() {
        // Queued real traffic always wins: candidates collapse to 1.
        assert_eq!(decide_n(1, 8, 2), (1, Some("queue")));
        // No free decode slot on an idle child: degrade with the reason
        // the adaptive-slot growth path keys on.
        assert_eq!(decide_n(0, 0, 2), (1, Some("headroom")));
        assert_eq!(decide_n(0, 1, 2), (1, Some("headroom")));
        // Partial shrink that still runs: header's asked/used already
        // tells the truth - no extra reason.
        assert_eq!(decide_n(0, 3, 4), (3, None));
        // Full headroom: run the ask as-is.
        assert_eq!(decide_n(0, 8, 2), (2, None));
    }
}
