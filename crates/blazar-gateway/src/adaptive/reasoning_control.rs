//! Realtime reasoning control on a `llama.cpp` lane.
//!
//! A thinking model that is still reasoning shows nothing an answer
//! check can judge, so a ramble only ends when the model stops or the
//! token limit cuts it. A `llama.cpp` engine can be told, while the
//! completion is still streaming, to end its reasoning block and move
//! on to the answer: `reasoning_control: true` arms the completion, and
//! `POST /v1/chat/completions/control` with `action: reasoning_end`
//! fires it. The answer then arrives in the same stream - nothing is
//! re-prefilled and no second call is spent.
//!
//! Whether an engine build takes the control is probed once per lane
//! and remembered; it is never assumed from a version string. A build
//! that has the route refuses an empty control request (it carries no
//! completion id); a build without it has no such route. The probe
//! sends `{}` and changes nothing on the engine.

use std::sync::Arc;
use std::time::Duration;

use blazar_core::engine_kind::EngineKind;
use blazar_runtime::EngineRef;
use serde_json::{Value, json};

use crate::state::AppState;

use super::runtime::AdaptiveRuntime;

/// The control route, relative to the child's base URL.
const CONTROL_PATH: &str = "/v1/chat/completions/control";

/// Bound on the probe and on the live control call: both run beside a
/// stream that is waiting for its answer.
const CONTROL_TIMEOUT: Duration = Duration::from_secs(2);

/// Whether one lane's engine takes realtime reasoning control.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningControl {
    /// Never asked, or asked with no answer.
    Unknown,
    /// A probe is in flight.
    Probing,
    /// The engine answers the control route.
    Supported,
    /// The engine has no control route, or stopped honouring it.
    Unsupported,
}

/// The live reasoning control of one streaming completion's lane.
#[derive(Clone)]
pub(crate) struct ReasoningEnd {
    engine: EngineRef,
}

impl ReasoningEnd {
    /// Tell the engine to end the reasoning of one streaming completion.
    ///
    /// `Ok(true)` when the engine acted. `Ok(false)` when the engine
    /// answered without acting. A missing route, an error status, or a
    /// refusal that says the completion was not armed marks the lane as
    /// not taking control, so later requests stop arming it; a refusal
    /// because the completion is no longer active says nothing about
    /// the lane, which keeps its marking. `Err` when nothing came back;
    /// a stream that is still open proves the engine alive and the fault
    /// may be momentary.
    pub(crate) async fn end(
        &self,
        state: &AppState,
        runtime: &AdaptiveRuntime,
        completion: &str,
    ) -> Result<bool, String> {
        let request = json!({"id": completion, "action": "reasoning_end"});
        let response = post_control(state, &self.engine, &request).await?;
        if !response.status().is_success() {
            runtime.set_reasoning_control(&self.engine.key, ReasoningControl::Unsupported);
            return Ok(false);
        }
        let body: Value = response.json().await.unwrap_or(Value::Null);
        // The engine reports a refused control as a success with
        // `success: false`; a body without the field is a plain success.
        if body.pointer("/success").and_then(Value::as_bool) == Some(false) {
            let not_armed = body
                .pointer("/message")
                .and_then(Value::as_str)
                .is_some_and(|message| message.contains("not enabled"));
            if not_armed {
                runtime.set_reasoning_control(&self.engine.key, ReasoningControl::Unsupported);
            }
            return Ok(false);
        }
        Ok(true)
    }
}

/// The reasoning control for one streaming recovery, when its lane can
/// take it: a `llama.cpp` child serving a thinking model whose probe
/// said `Supported`. A lane that was never probed gets its probe now,
/// in the background - the request that triggered it runs unarmed, like
/// a lane that has no control.
pub(crate) fn handle(
    state: &Arc<AppState>,
    engine: &EngineRef,
    can_think: bool,
) -> Option<ReasoningEnd> {
    if !can_think || engine.kind != EngineKind::LlamaCpp {
        return None;
    }
    match state.adaptive_runtime.reasoning_control(&engine.key) {
        ReasoningControl::Supported => Some(ReasoningEnd {
            engine: engine.clone(),
        }),
        ReasoningControl::Unknown => {
            spawn_probe(state, engine);
            None
        }
        ReasoningControl::Probing | ReasoningControl::Unsupported => None,
    }
}

/// What a probe's answer says about the lane.
fn verdict_of(answer: Option<u16>) -> ReasoningControl {
    match answer {
        // Nothing came back: a later request asks again.
        None => ReasoningControl::Unknown,
        // The route exists and refused a request without a completion id.
        Some(400 | 422) => ReasoningControl::Supported,
        // No such route, or an answer that proves nothing: never arm on it.
        Some(_) => ReasoningControl::Unsupported,
    }
}

/// Ask one lane's engine, once, whether it takes reasoning control.
/// Detached: the request that triggered it does not wait.
fn spawn_probe(state: &Arc<AppState>, engine: &EngineRef) {
    if !state
        .adaptive_runtime
        .begin_reasoning_control_probe(&engine.key)
    {
        return;
    }
    let runtime = Arc::clone(&state.adaptive_runtime);
    let state = Arc::clone(state);
    let engine = engine.clone();
    tokio::spawn(async move {
        let verdict = match post_control(&state, &engine, &json!({})).await {
            Err(_) => verdict_of(None),
            Ok(response) => verdict_of(Some(response.status().as_u16())),
        };
        if verdict == ReasoningControl::Unknown {
            tracing::debug!(
                model = %engine.key,
                "reasoning control probe got no answer; a later request asks again"
            );
        } else {
            tracing::debug!(model = %engine.key, "reasoning control probe: {verdict:?}");
        }
        runtime.set_reasoning_control(&engine.key, verdict);
    });
}

/// One bounded control call to the child, on the same authenticated
/// client every other child request uses.
async fn post_control(
    state: &AppState,
    engine: &EngineRef,
    body: &Value,
) -> Result<reqwest::Response, String> {
    let url = format!(
        "{}{CONTROL_PATH}",
        crate::proxy::child_base(&engine.endpoint)
    );
    let request = crate::proxy::child_auth(
        crate::state::child_client(state, &engine.endpoint)
            .post(&url)
            .json(body),
        engine,
    );
    tokio::time::timeout(CONTROL_TIMEOUT, request.send())
        .await
        .map_err(|_| "the engine did not answer the reasoning control in time".to_string())?
        .map_err(|error| format!("the reasoning control could not reach the engine: {error}"))
}

#[cfg(test)]
mod tests {
    #![allow(non_snake_case)] // suite convention: unit__scenario__expected

    use super::*;

    #[test]
    fn unit__verdict_of__only_a_refused_empty_request_proves_the_route() {
        assert_eq!(verdict_of(None), ReasoningControl::Unknown, "no answer");
        for status in [400, 422] {
            assert_eq!(
                verdict_of(Some(status)),
                ReasoningControl::Supported,
                "{status}"
            );
        }
        for status in [200, 201, 401, 404, 405, 500, 503] {
            assert_eq!(
                verdict_of(Some(status)),
                ReasoningControl::Unsupported,
                "{status} proves nothing"
            );
        }
    }
}
