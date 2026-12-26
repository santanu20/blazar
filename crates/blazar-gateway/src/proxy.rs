//! Byte-stream reverse proxy: the zero-tax path. Bodies stream between
//! client and child verbatim (no aggregation, no SSE parsing) for the
//! `OpenAI` surface; only the ollama-compat layer translates.
//!
//! Cancellation: when the client disconnects, the handler future is
//! dropped, dropping the upstream reqwest stream - llama-server frees the
//! slot on connection close. No orphan generations.

use std::sync::Arc;
use std::time::Instant;

use axum::body::Body;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use futures::StreamExt;

use blazar_core::ModelRow;
use blazar_core::engine_kind::EngineKind;
use blazar_core::store::Store;

use crate::queue::Priority;
use crate::sentinel;
use crate::state::AppState;
use blazar_runtime::{EngineRef, PrefixKey, SupervisionError};

/// Headers never forwarded client->child (hop-by-hop / blazar-internal).
pub(crate) const STRIP_REQUEST: &[&str] = &[
    "host",
    "authorization",
    "connection",
    "content-length",
    "transfer-encoding",
    "x-blazar-priority",
    "x-blazar-num-ctx",
    "x-blazar-enforce",
    "x-blazar-failover-attempt",
    "accept-encoding",
];
pub(crate) const STRIP_RESPONSE: &[&str] = &[
    "connection",
    "content-length",
    "transfer-encoding",
    "content-encoding",
    "keep-alive",
];

#[must_use]
pub fn child_base(ep: &blazar_core::Endpoint) -> String {
    match ep {
        blazar_core::Endpoint::Tcp { host, port } => format!("http://{host}:{port}"),
        // The unix connector dials the socket path pinned on the client
        // and ignores the URL host; the base exists only so
        // `{base}{path}` formatting keeps producing parseable URLs.
        // Dial through [`crate::state::child_client`], not the shared
        // TCP pool, or the request lands on a phantom localhost port.
        blazar_core::Endpoint::Unix { .. } => "http://localhost".to_string(),
    }
}

/// Resolve a user-visible model name to the stored row: exact match
/// (case-insensitive) -> ollama-migrant `model:tag` `:`->`-` swap onto an
/// existing row (the shared `Store::resolve_model_name` rule the CLI and
/// supervisor use) -> unique bare prefix -> levenshtein-3 suggestion.
/// The tag is never discarded: a colon form that swaps onto no row falls
/// to the prefix ladder, which reports ambiguity instead of guessing.
/// An on-demand `LoRA` variant suffix (`model+adapter`) resolves the BASE
/// row here; the stem rides the caller's request string through to the
/// supervisor's variant lane (see `ensure_with_admission`).
pub fn resolve_model(store: &Store, requested: &str) -> Result<ModelRow, String> {
    match resolve_model_typed(store, requested) {
        Ok(found) => found,
        Err(store_error) => Err(store_error.to_string()),
    }
}

/// [`resolve_model`]'s ladder with the two failure classes kept apart:
/// the outer `Err` is a store that could not answer (a caller turning
/// the answer into an HTTP or routing decision must never read it as
/// "no such model"), the inner `Err` is a store that answered and
/// found no unique row (the user-facing teaching message).
pub(crate) fn resolve_model_typed(
    store: &Store,
    requested: &str,
) -> Result<Result<ModelRow, String>, blazar_core::CoreError> {
    match resolve_model_checked(store, requested)? {
        ModelResolution::Found(row) => Ok(Ok(*row)),
        ModelResolution::Ambiguous(names) => {
            Ok(Err(format!("model {requested:?} is ambiguous: {names:?}")))
        }
        ModelResolution::NotFound => {
            let models = store.list_models()?;
            let colonless = requested
                .split(':')
                .next()
                .unwrap_or(requested)
                .to_lowercase();
            let near: Vec<&str> = models
                .iter()
                .filter(|m| blazar_core::catalog::levenshtein(&m.name, &colonless) <= 3)
                .map(|m| m.name.as_str())
                .collect();
            if near.is_empty() {
                Ok(Err(format!(
                    "model {requested:?} not found; try `blazar list`"
                )))
            } else {
                Ok(Err(format!(
                    "model {requested:?} not found; did you mean: {}?",
                    near.join(", ")
                )))
            }
        }
    }
}

/// Outcome of the model ladder with a store failure kept apart: the
/// ladder's `Err(String)` folds "store could not answer" into the same
/// channel as "no such model", and callers that turn the answer into a
/// routing or HTTP decision must never read a broken store as "absent".
#[derive(Debug)]
pub(crate) enum ModelResolution {
    /// Boxed: the row dwarfs the other two variants, and every ladder
    /// miss would otherwise pay for its size.
    Found(Box<ModelRow>),
    /// Several rows share the requested prefix - a naming problem, not
    /// a store problem.
    Ambiguous(Vec<String>),
    NotFound,
}

impl ModelResolution {
    /// The row, or `None` for every non-found outcome.
    pub(crate) fn found(self) -> Option<ModelRow> {
        match self {
            Self::Found(row) => Some(*row),
            _ => None,
        }
    }
}

/// [`resolve_model`] for request handlers, failure classes kept apart:
/// `Ok(Ok(row))` resolved; `Ok(Err(message))` the store answered and no
/// unique row exists (a 404); `Err(message)` the store could not answer
/// (a 503, never "model not found"). Store failures are counted and
/// logged once per incident by [`AppState::read_store`].
pub(crate) fn resolve_model_for_handler(
    state: &AppState,
    model: &str,
) -> Result<Result<ModelRow, String>, String> {
    // A store query failure is the closure's own error, so it lands on
    // the OUTER `Err`; an unopened store arrives there as well (the
    // helper's own "store unavailable"). The closure always hands back
    // `Some`, so flattening never invents an answer.
    state
        .read_store("models.resolve", |s| {
            resolve_model_typed(s, model).map(Some)
        })
        .map(|handed| handed.unwrap_or_else(|| Err("store unavailable".to_string())))
}

/// `true` when the row's weights file is a vision projector: a GGUF whose
/// architecture is `clip` can only be a model's `mmproj` sidecar. The
/// safetensors image-embedding lane spells its class `CLIPModel`, which is
/// a different string and must keep loading.
pub(crate) fn weights_are_projector(row: &ModelRow) -> bool {
    row.arch
        .as_deref()
        .is_some_and(|arch| arch.eq_ignore_ascii_case("clip"))
}

/// [`resolve_model_for_handler`] on the `OpenAI` error shape: the row, or
/// the response to return (404 `MODEL_NOT_FOUND` for a ladder miss, 503
/// for a store that could not answer).
#[allow(clippy::result_large_err)] // Response is the handlers' currency here
pub(crate) fn resolve_model_openai(state: &AppState, model: &str) -> Result<ModelRow, Response> {
    match resolve_model_for_handler(state, model) {
        Ok(Ok(row)) => Ok(row),
        Ok(Err(message)) => Err(openai_error_code(
            crate::error_codes::BlazarCode::ModelNotFound,
            &message,
        )),
        Err(message) => Err(openai_error(
            503,
            &format!(
                "store could not resolve model {model:?} ({message}) - retry once the store recovers"
            ),
        )),
    }
}

/// [`resolve_model`]'s ladder with the store error as its own outcome.
pub(crate) fn resolve_model_checked(
    store: &Store,
    requested: &str,
) -> Result<ModelResolution, blazar_core::CoreError> {
    let (base, _lora) = blazar_core::catalog::split_lora_suffix(requested);
    let canonical = store.resolve_model_name(&base.to_lowercase());
    if let Some(m) = store.get_model(&canonical)? {
        return Ok(ModelResolution::Found(Box::new(m)));
    }
    let colonless = base.split(':').next().unwrap_or(base).to_lowercase();
    let models = store.list_models()?;
    if let Some(m) = models.iter().find(|m| m.name == colonless) {
        return Ok(ModelResolution::Found(Box::new(m.clone())));
    }
    let prefixed: Vec<&ModelRow> = models
        .iter()
        .filter(|m| m.name.starts_with(&colonless))
        .collect();
    match prefixed.len() {
        1 => Ok(ModelResolution::Found(Box::new(prefixed[0].clone()))),
        0 => Ok(ModelResolution::NotFound),
        _ => Ok(ModelResolution::Ambiguous(
            prefixed.iter().map(|m| m.name.clone()).collect(),
        )),
    }
}

/// Resolve `model` for a request handler: `Ok(row)`, or the response to
/// return instead - 404 with the ladder's own message for a genuinely
/// unknown name, 503 when the store could not answer (the row may well
/// exist; a 404 would send the user hunting for a model that is there).
#[allow(clippy::result_large_err)] // Response is the handlers' currency here
pub(crate) fn resolve_model_or_503(
    state: &AppState,
    model: &str,
) -> Result<Option<ModelRow>, Response> {
    state
        .read_store("models.resolve", |s| {
            resolve_model_checked(s, model).map(ModelResolution::found)
        })
        .map_err(|message| {
            openai_error(
                503,
                &format!(
                    "store could not resolve model {model:?} ({message}) - retry once the store recovers"
                ),
            )
        })
}

pub struct ProxyOutcome {
    pub status: u16,
    pub model: String,
    pub duration_ms: u128,
}

/// Run a supervisor load on a detached task. Dropping the request future
/// (client disconnect mid-spawn) would otherwise cancel an in-flight
/// spawn - leaking a half-started child and stranding the loader
/// protocol (live-repro'd wedge: one timed-out generate wedged every
/// later generate on that model). A dropped `JoinHandle` detaches, so the
/// load always runs to completion; only this request stops waiting.
pub(crate) async fn ensure_detached(
    sup: &std::sync::Arc<blazar_runtime::Supervisor>,
    name: &str,
    prefix: Option<PrefixKey>,
) -> Result<EngineRef, SupervisionError> {
    let sup = std::sync::Arc::clone(sup);
    let name = name.to_string();
    tokio::spawn(async move { sup.ensure_routed(&name, prefix).await })
        .await
        .unwrap_or_else(|e| {
            Err(SupervisionError::Internal(anyhow::anyhow!(
                "load task panicked: {e}"
            )))
        })
}

/// Generation-surface variant of [`ensure_detached`]: routes through
/// `Supervisor::ensure_generation` so a `model+adapter` request on the
/// llama.cpp lane rides the dense base child (per-request `lora`
/// selection) instead of spawning a dedicated variant child.
pub(crate) async fn ensure_generation_detached(
    sup: &std::sync::Arc<blazar_runtime::Supervisor>,
    name: &str,
    prefix: Option<PrefixKey>,
) -> Result<EngineRef, SupervisionError> {
    let sup = std::sync::Arc::clone(sup);
    let name = name.to_string();
    tokio::spawn(async move { sup.ensure_generation(&name, prefix).await })
        .await
        .unwrap_or_else(|e| {
            Err(SupervisionError::Internal(anyhow::anyhow!(
                "load task panicked: {e}"
            )))
        })
}

/// Vision-aware variant of [`ensure_detached`]: routes through
/// `Supervisor::ensure_vision` so a `mmproj = "lazy"` spawn respawns
/// WITH the projector when the request carries images. Text requests
/// keep the plain path - zero overhead, zero behavior change.
pub(crate) async fn ensure_vision_detached(
    sup: &std::sync::Arc<blazar_runtime::Supervisor>,
    name: &str,
    prefix: Option<PrefixKey>,
) -> Result<EngineRef, SupervisionError> {
    let sup = std::sync::Arc::clone(sup);
    let name = name.to_string();
    tokio::spawn(async move { sup.ensure_vision(&name, prefix).await })
        .await
        .unwrap_or_else(|e| {
            Err(SupervisionError::Internal(anyhow::anyhow!(
                "vision load task panicked: {e}"
            )))
        })
}

/// Captive variant of [`ensure_detached`]: the load refuses under
/// admission pressure instead of evicting resident models. Same detach
/// contract - the spawn (or its refusal) always runs to completion.
pub(crate) async fn ensure_detached_captive(
    sup: &std::sync::Arc<blazar_runtime::Supervisor>,
    name: &str,
) -> Result<EngineRef, SupervisionError> {
    let sup = std::sync::Arc::clone(sup);
    let name = name.to_string();
    tokio::spawn(async move { sup.ensure_routed_captive(&name).await })
        .await
        .unwrap_or_else(|e| {
            Err(SupervisionError::Internal(anyhow::anyhow!(
                "captive load task panicked: {e}"
            )))
        })
}

/// Does this parsed chat body carry non-text media? Shapes covered:
///
/// - `OpenAI` chat: `messages[].content[]` items with an `image`/`video`-
///   prefixed [`type`] (or a bare `image_url`/`video_url` key - some
///   clients omit the tag; `input_video` is the responses-lane alias)
/// - `OpenAI` chat/responses: `input_audio` items (typed, bare key, or
///   the Anthropic `type: "audio"` block) - upstream accepts data or a
///   URL (raw base64 / remote / local file path), so audio rides the
///   same projector-replica lane as images (audit MM6)
/// - `OpenAI` responses: `input[]` items with an `image`/`video`-prefixed
///   [`type`], plus nested `function_call_output.output[]` items - a tool
///   result may return an image (`{type: "input_image", image_url: ...}`),
///   which the child renders as an image part on the tool message
/// - Anthropic messages: `messages[].content[]` items `type: "image"`
///   (the prefix check covers it)
/// - Ollama chat/generate: `messages[].images` non-empty or a
///   top-level `images` array (generate shape)
///
/// Pure inspection of the single-parsed body - no re-parse on lanes
/// that already hold one; the responses lane parses once here (it
/// parses again downstream for translation - one bounded extra parse,
/// noted, not silently hot-pathed).
#[must_use]
pub fn body_needs_vision(parsed: &serde_json::Value, ollama_shape: bool) -> bool {
    fn media_item(it: &serde_json::Value) -> bool {
        it.get("type").and_then(|t| t.as_str()).is_some_and(|t| {
            t.starts_with("image") || t.starts_with("video") || t == "input_audio" || t == "audio"
        }) || it.get("image_url").is_some()
            || it.get("video_url").is_some()
            || it.get("input_video").is_some()
            || it.get("input_audio").is_some()
    }
    // Responses-lane tool results: `function_call_output.output[]` can
    // carry `input_image` items (#22575) - the child converts them to
    // image parts, so they need a projector replica like user images.
    fn tool_media(it: &serde_json::Value) -> bool {
        it.get("type").and_then(|t| t.as_str()) == Some("function_call_output")
            && it
                .get("output")
                .and_then(|o| o.as_array())
                .is_some_and(|outs| outs.iter().any(media_item))
    }
    if ollama_shape {
        let msgs = parsed
            .get("messages")
            .and_then(|m| m.as_array())
            .is_some_and(|ms| {
                ms.iter().any(|msg| {
                    msg.get("images")
                        .and_then(|i| i.as_array())
                        .is_some_and(|a| !a.is_empty())
                })
            });
        let top = parsed
            .get("images")
            .and_then(|i| i.as_array())
            .is_some_and(|a| !a.is_empty());
        return msgs || top;
    }
    let msgs = parsed
        .get("messages")
        .and_then(|m| m.as_array())
        .is_some_and(|ms| {
            ms.iter().any(|msg| {
                msg.get("content")
                    .and_then(|c| c.as_array())
                    .is_some_and(|items| items.iter().any(media_item))
            })
        });
    // Multimodal /v1/embeddings elements arrive as objects wrapping a
    // content array (the OpenRouter shape llama-server accepts - verified
    // live on b12069: content-array image parts return embeddings, the
    // direct element shape is refused). The media parts live one level
    // down; without this scan the child spawns without its projector and
    // rejects the very request that asked for it.
    let input = parsed
        .get("input")
        .and_then(|i| i.as_array())
        .is_some_and(|items| {
            items.iter().any(|it| {
                media_item(it)
                    || tool_media(it)
                    || it
                        .get("content")
                        .and_then(|c| c.as_array())
                        .is_some_and(|parts| parts.iter().any(media_item))
            })
        });
    msgs || input
}

/// Router-mode variant: plain ensure on the router key, same detach
/// contract ([`ensure_detached`]).
pub(crate) async fn ensure_router_detached(
    sup: &std::sync::Arc<blazar_runtime::Supervisor>,
) -> Result<EngineRef, SupervisionError> {
    let sup = std::sync::Arc::clone(sup);
    tokio::spawn(async move { sup.ensure(blazar_runtime::ROUTER_KEY).await })
        .await
        .unwrap_or_else(|e| {
            Err(SupervisionError::Internal(anyhow::anyhow!(
                "router task panicked: {e}"
            )))
        })
}

/// Ensure the model is running (priority-aware admission) and hand back
/// the engine reference. Errors map to typed HTTP statuses. `prefix`
/// carries the prompt-affinity hash (B1): chat-family callers pass it
/// so repeat conversations land on their warm replica; everything else
/// passes `None`. `needs_vision` routes the first ensure through the
/// lazy-attach path (projector respawn) - chat callers derive it from
/// the single-parsed body via [`body_needs_vision`]; every other lane
/// passes `false`. `allow_diffusion` mirrors [`crate::images::images_gate`]:
/// the images handlers pass `true` (component sets are their cargo);
/// every text/embedding surface passes `false` and gets a teaching 400
/// instead of an sd-server child that 404s every chat-shaped route.
/// `generation` marks surfaces whose requests flow through the llama.cpp
/// completion schema (chat/completions/responses/anthropic/ollama
/// chat+generate): there a `model+adapter` variant rides the dense base
/// child with per-request adapter selection. Embeddings/rerank/images
/// lanes pass `false` - those tasks never see the per-request `lora`
/// field, so their variants keep the dedicated child.
#[allow(clippy::duration_suboptimal_units)] // 120s admission bound per plan
#[allow(clippy::too_many_arguments)] // mirrors proxy_request: flat call params, one seam
#[allow(clippy::fn_params_excessive_bools)] // the four bools are independent surface axes
pub async fn ensure_with_admission(
    state: &Arc<AppState>,
    model: &str,
    priority: Priority,
    class: crate::queue::WorkClass,
    prefix: Option<PrefixKey>,
    needs_vision: bool,
    allow_diffusion: bool,
    no_evict: bool,
    generation: bool,
) -> Result<(EngineRef, u128), Box<Response>> {
    ensure_admission_inner(
        state,
        model,
        priority,
        class,
        prefix,
        needs_vision,
        allow_diffusion,
        no_evict,
        generation,
    )
    .await
}

/// The admission gate for a request that was cancelled by preemption:
/// the same park as every other request at its own priority and class,
/// never a preemptor (it already cost one cancel).
pub(crate) async fn admission_gate_replay(
    state: &Arc<AppState>,
    model: &str,
    priority: Priority,
    class: crate::queue::WorkClass,
) -> Result<InFlightGuard, String> {
    admission_gate_slo_opts(state, model, priority, class, None, 0, None, false, false)
        .await
        .map_err(|boxed| {
            format!(
                "re-admission was refused with HTTP {}",
                boxed.status().as_u16()
            )
        })
}

/// Admission for a request that was cancelled by preemption and is
/// queued again: same model, same lane, own priority and class, never a
/// preemptor itself (it already cost one cancel).
pub(crate) async fn ensure_replay_admission(
    state: &Arc<AppState>,
    model: &str,
    priority: Priority,
    class: crate::queue::WorkClass,
) -> Result<EngineRef, String> {
    ensure_admission_inner(
        state, model, priority, class, None, false, true, false, true,
    )
    .await
    .map(|(engine, _)| engine)
    .map_err(|refusal| {
        format!(
            "re-admission was refused with HTTP {}",
            refusal.status().as_u16()
        )
    })
}

#[allow(clippy::too_many_arguments)] // mirrors proxy_request: flat call params, one seam
#[allow(clippy::fn_params_excessive_bools)]
async fn ensure_admission_inner(
    state: &Arc<AppState>,
    model: &str,
    priority: Priority,
    class: crate::queue::WorkClass,
    prefix: Option<PrefixKey>,
    needs_vision: bool,
    allow_diffusion: bool,
    no_evict: bool,
    generation: bool,
) -> Result<(EngineRef, u128), Box<Response>> {
    let started = Instant::now();
    // Model resolution is the only store need; it completes inside the
    // cached-connection visit (sync, guard never crosses an await).
    let row = resolve_model_openai(state, model).map_err(Box::new)?;
    // Disk intelligence: stamp spawn activity so `blazar prune --unused`
    // ages models by real use. Only cold starts touch the store - a
    // resident model is fresh by definition, so the hot path never pays
    // the write.
    if !state.sup.ps().iter().any(|r| r.name == row.name) {
        let _ = state.with_store(|s| s.touch_model_used(&row.name));
    }
    // A legacy row may point its weights at a vision projector. Such a row
    // cannot spawn - the engine loads the projector as the main model and
    // dies - so teach up front instead of paying the admission wait for a
    // 502 on every request.
    if weights_are_projector(&row) {
        return Err(Box::new(openai_error_code(
            crate::error_codes::BlazarCode::Unprocessable,
            &format!(
                "{} points its weights at a vision projector ({}): a GGUF with architecture \
                 `clip` can only be an mmproj sidecar. Re-fetch the main weights with \
                 `blazar pull {}`, or attach the projector with \
                 `blazar mmproj <model> <mmproj.gguf path>`",
                row.name, row.path, row.name
            ),
        )));
    }
    // Domain mirror of images::images_gate: a diffusion component set on a
    // text/embedding surface must teach the images lane up front. Spawning
    // sd-server for it would "succeed" and then 404 every chat-shaped
    // route the caller could possibly use.
    if row.has_component_set() && !allow_diffusion {
        return Err(Box::new(openai_error_code(
            crate::error_codes::BlazarCode::DiffusionTextRefusal,
            &crate::images::diffusion_text_refusal(&row.name),
        )));
    }
    // Same teaching contract one hop earlier: a vision request against
    // a model that cannot serve images would reach the lane and die
    // inside the engine with a buried 500 hint. The row already knows:
    // llama.cpp vision is mmproj-evidenced; safetensors lanes (sglang,
    // mistral.rs) carry the tower in the weights themselves, evidenced
    // by the same config.json facts their spawn gate reads.
    if needs_vision
        && row.mmproj_path.is_none()
        && !blazar_core::hfmeta::lane_vision_capable(&row.path)
    {
        return Err(Box::new(openai_error_code(
            crate::error_codes::BlazarCode::VisionProjectorMissing,
            &crate::preflight::vision_missing_refusal(&row.name),
        )));
    }
    // On-demand LoRA variant (`model+adapter`): re-attach the stem to
    // the CANONICAL base row so the supervisor spawns/looks up the
    // variant lane (`base+adapter`) regardless of how the caller spelled
    // the base (prefix, colon tag, case).
    let lane = match blazar_core::catalog::split_lora_suffix(model).1 {
        Some(stem) => format!("{}+{}", row.name, stem),
        None => row.name.clone(),
    };
    let lane = lane.as_str();
    // Stage timing: model resolved + lane chosen - closes the "body"
    // stage (request parse through routing decision).
    crate::stage_timing::mark_model_resolved();

    let ensure_first = |needs: bool| -> std::pin::Pin<
        Box<dyn std::future::Future<Output = Result<EngineRef, SupervisionError>> + Send>,
    > {
        if needs {
            Box::pin(ensure_vision_detached(&state.sup, lane, prefix))
        } else if no_evict {
            Box::pin(ensure_detached_captive(&state.sup, lane))
        } else if generation {
            Box::pin(ensure_generation_detached(&state.sup, lane, prefix))
        } else {
            Box::pin(ensure_detached(&state.sup, lane, prefix))
        }
    };
    let first = ensure_first(needs_vision).await;
    // (Bank restore happens inside the supervisor at spawn-readiness.)
    let engine = match first {
        Ok(ep) => ep,
        Err(SupervisionError::AllSlotsBusy) if no_evict => {
            // Captive loads never queue for capacity: waiting two
            // minutes for the right to evict a generation model is
            // exactly the side-effect a cache probe must not have.
            // Fail fast - callers treat this as "side load skipped".
            return Err(Box::new(openai_error(
                503,
                "load refused: model would need to evict resident models \
                 (no-evict admission); retry when capacity frees up",
            )));
        }
        Err(SupervisionError::AllSlotsBusy) => {
            // Capacity exhausted: queue at our priority, bounded wait.
            // Report the pressure - sustained queueing is the demand
            // signal that drives adaptive slot adoption. Enter/leave
            // bracketing keeps it a gauge (a level the reaper can see
            // on every tick, not a one-shot event).
            state.sup.note_slot_pressure(&row.name);
            state.bus.publish(blazar_runtime::BlazarEvent::QueueDepth {
                n: state.queue.depth() + 1,
            });
            let waited = state
                .queue
                .wait(
                    &row.name,
                    priority,
                    class,
                    None,
                    0,
                    std::time::Duration::from_mins(2),
                    None,
                )
                .await;
            state.sup.note_slot_pressure_release(&row.name);
            waited.map_err(|e| Box::new(openai_error(503, &e)))?;
            ensure_first(needs_vision)
                .await
                .map_err(|e| Box::new(supervision_error(&e)))?
        }
        Err(e) => return Err(Box::new(supervision_error(&e))),
    };
    // Stage timing: slot granted (immediately or after queue wait) -
    // closes the "admission" stage.
    crate::stage_timing::mark_admitted();
    Ok((engine, started.elapsed().as_millis()))
}

/// Prompt-prefix affinity hash (B1) from a parsed request body, stable
/// across conversation turns and blind to samplers/options on purpose:
/// chat/completions -> system + first user turn; generate -> `prompt`;
/// responses -> `input` (string or parts array). Sys-half hashes the
/// system prompt at 256 B (F33: comment previously claimed 1 KiB);
/// convo-half hashes system + first user turn at 1 KiB each. `None`
/// when no recognizable prompt (embeddings, tools) - no affinity,
/// plain load-balance.
#[must_use]
pub fn affinity_hash(req: &serde_json::Value) -> Option<PrefixKey> {
    use std::hash::{Hash, Hasher};
    type H = std::collections::hash_map::DefaultHasher;
    let head = |s: &str, h: &mut H, cap: usize| {
        s.as_bytes()[..s.len().min(cap)].hash(h);
    };
    // F8: `sys` = shared-prefix class (system prompt head), `convo` =
    // full conversation identity (system + first user head).
    let mut hs = H::new();
    let mut hc = H::new();
    if let Some(messages) = req.get("messages").and_then(serde_json::Value::as_array) {
        if messages.is_empty() {
            return None;
        }
        let content = |m: &serde_json::Value| -> String {
            match m.get("content") {
                Some(serde_json::Value::String(s)) => s.clone(),
                Some(other) => other.to_string(), // multimodal parts array
                None => String::new(),
            }
        };
        let role_is = |m: &serde_json::Value, role: &str| {
            m.get("role").and_then(serde_json::Value::as_str) == Some(role)
        };
        let system = messages
            .iter()
            .find(|m| role_is(m, "system"))
            .map(content)
            .unwrap_or_default();
        let user = messages
            .iter()
            .find(|m| role_is(m, "user"))
            .or_else(|| messages.first())
            .map(content)?;
        head(&system, &mut hs, 256);
        head(&system, &mut hc, 1024);
        head(&user, &mut hc, 1024);
    } else {
        let prompt = req
            .get("prompt")
            .and_then(serde_json::Value::as_str)
            .map(str::to_string)
            .or_else(|| {
                req.get("input").map(|v| match v {
                    serde_json::Value::String(s) => s.clone(),
                    other => other.to_string(),
                })
            })?;
        head(&prompt, &mut hs, 256);
        head(&prompt, &mut hc, 1024);
    }
    Some(PrefixKey {
        sys: hs.finish(),
        convo: hc.finish(),
    })
}

/// Byte-slice wrapper for raw-body handlers (one parse).
#[must_use]
pub fn affinity_hash_bytes(body: &[u8]) -> Option<PrefixKey> {
    affinity_hash(&serde_json::from_slice::<serde_json::Value>(body).ok()?)
}

/// Typed fault for a supervision failure: the stable `blazar_code` (which
/// also fixes the HTTP status) plus the operator-facing message that
/// names the cause and the remedy. Single source for every lane -
/// [`supervision_error`] renders it for the model-resolution paths, and
/// the crash-window retry arms embed it when a lane cannot be revived.
#[must_use]
pub fn supervision_fault(e: &SupervisionError) -> (crate::error_codes::BlazarCode, String) {
    use crate::error_codes::BlazarCode as C;
    match e {
        SupervisionError::ModelNotFound(m) => (C::ModelNotFound, format!("no such model: {m}")),
        // Wrong-lane model (safetensors dir on llama.cpp, GGUF on
        // sglang): the message carries the engine-kind remedy.
        SupervisionError::UnsupportedModel(m) => (C::ModelUnsupportedEngine, m.clone()),
        SupervisionError::ModelLoadTimeout(m) => (
            C::ModelLoadTimeout,
            format!("model {m} failed to become healthy (model_load_timeout); check `blazar ps`"),
        ),
        SupervisionError::CircuitOpen(m) => (
            C::EngineCircuitOpen,
            format!("circuit open for {m}: engine keeps crashing; run `blazar ps --reset`"),
        ),
        SupervisionError::AllSlotsBusy => (C::AllSlotsBusy, "all slots busy".to_string()),
        // Physically unschedulable load: teaching refusal with numbers,
        // served immediately - queueing this could only burn the caller's
        // two-minute admission budget for a verdict known at entry.
        SupervisionError::ModelTooLarge(m) => (C::ModelTooLarge, m.clone()),
        // J3 memory floor: the box is exhausted, not broken - 507 until
        // co-resident engines free their memory (the message names them).
        SupervisionError::InsufficientMemory(m) => (C::InsufficientMemory, m.clone()),
        SupervisionError::EngineCrashed(m) => (C::EngineCrashed, format!("engine crashed: {m}")),
        // F1 preflight refusal: the fleet member named in rpc_servers is
        // down - infrastructure-unavailable (503) with a precise code,
        // the remedy stays in the message.
        SupervisionError::RpcEndpointsUnreachable(m) => (C::RpcEndpointUnreachable, m.clone()),
        SupervisionError::Internal(e) => (C::Internal, format!("{e:#}")),
    }
}

/// OpenAI-shaped rendering of [`supervision_fault`].
#[must_use]
pub fn supervision_error(e: &SupervisionError) -> Response {
    let (code, message) = supervision_fault(e);
    openai_error_code(code, &message)
}

/// OpenAI-shaped error body with a PRECISE stable code (typed choke
/// points). See `error_codes` for the catalog and the generic lane.
#[must_use]
pub fn openai_error_code(code: crate::error_codes::BlazarCode, message: &str) -> Response {
    crate::error_codes::error_response(code, message)
}

/// OpenAI-shaped error body. The `blazar_code` field is derived from
/// the (normalized) HTTP status - generic but stable; typed call
/// sites use [`openai_error_code`] for precise codes.
#[must_use]
pub fn openai_error(status: u16, message: &str) -> Response {
    let effective = if StatusCode::from_u16(status).is_ok() {
        status
    } else {
        500
    };
    let body = serde_json::json!({
        "error": {"message": message, "type": "blazar_error", "code": effective,
                  "blazar_code": crate::error_codes::generic_for_status(effective).as_str()}
    });
    (
        StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
        axum::Json(body),
    )
        .into_response()
}

/// A media-lane fault (ASR, speech, diffusion): typed code, the lane's
/// own account of what happened, and the recovery hint a client can act
/// on without reading the log. The hint rides `details`; a lane that
/// passes no hint gets the code's own remediation (its catalog
/// description only if the code has none) so the field is never blank
/// and always says what to do. Logged here once, so every lane reports
/// a fault the same way.
#[must_use]
pub fn lane_fault_with_hint(
    code: crate::error_codes::BlazarCode,
    message: &str,
    hint: &str,
) -> Response {
    let hint = if !hint.is_empty() {
        hint
    } else if !code.remediation().is_empty() {
        code.remediation()
    } else {
        code.description()
    };
    tracing::warn!(
        blazar_code = code.as_str(),
        http = code.http(),
        %message,
        hint,
        "media lane fault"
    );
    crate::error_codes::error_response_details(code, message, hint)
}

/// Stamp the per-child bearer secret (child `--api-key` hardening) on
/// a child-bound request. SINGLE CHOKE POINT: every gateway lane that
/// talks HTTP to a spawned engine child must route its
/// `reqwest::RequestBuilder` through here - a missed site fails loudly
/// (the child answers 401), not silently.
pub fn child_auth(rb: reqwest::RequestBuilder, engine: &EngineRef) -> reqwest::RequestBuilder {
    match &engine.auth {
        Some(secret) => rb.bearer_auth(secret),
        None => rb,
    }
}

/// Forward a request to the child byte-for-byte and stream the response
/// back. `path_query` includes the leading `/`.
/// Forward one request to the child. Eight distinct request components
/// (engine, model, method, path, headers, body, load timing) - a struct
/// here would only shuffle the same data.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::items_after_statements
)] // one cohesive forwarding path: headers -> sentinel/enforce -> stream
/// Child-bound send with the crash-window retry the text-lane forward
/// has: a transport failure means the child stopped serving between the
/// health gate and this send (capacity eviction, warm-up crash under
/// VRAM pressure). Triage the lane, revive the EXACT lane, retry ONCE
/// in-band (H16); the circuit breaker inside `ensure_key` bounds
/// crash-looping. `build` receives the (possibly fresh) engine ref so
/// bodied/multipart requests are rebuilt per attempt - reqwest
/// builders are single-use. Rides [`child_send`], so the header-phase
/// bound (and its synchronous wedged-child eviction) covers the image
/// lanes exactly as it covers every text lane.
/// In-flight bracket for one supervisor-owned child send. `begin`
/// marks the instance busy - the host-pressure reaper never evicts a
/// resident that is serving a request - and `Drop` releases the mark
/// and refreshes `last_used`. The text lanes hold the same bracket via
/// `InFlightGuard` around their body streams; the media lanes ride it
/// inside `send_with_child_retry` (one funnel, every child send) and
/// the native poll arms hold it around their loops.
pub(crate) struct ChildActivityGuard {
    sup: std::sync::Arc<blazar_runtime::Supervisor>,
    name: String,
}

impl ChildActivityGuard {
    /// Mark `name` in-flight for the lifetime of the returned guard.
    pub(crate) fn begin(sup: std::sync::Arc<blazar_runtime::Supervisor>, name: &str) -> Self {
        sup.begin_request(name);
        Self {
            sup,
            name: name.to_string(),
        }
    }
}

impl Drop for ChildActivityGuard {
    fn drop(&mut self) {
        self.sup.end_request(&self.name);
    }
}

pub(crate) async fn send_with_child_retry(
    state: &AppState,
    engine: &EngineRef,
    build: impl Fn(&EngineRef) -> reqwest::RequestBuilder,
) -> Result<reqwest::Response, ChildRetryFailure> {
    // Bracket the whole send (first attempt, revival, retry) with the
    // activity guard: a media child serving a render reads as busy to
    // the host-pressure reaper, not as an evictable idle resident. The
    // sdcpp 502 receipt (2026-12-03) came from the opposite - the
    // compat image forward held a POST open for the whole render while
    // the supervisor saw `in_flight == 0`, so the reaper evicted the
    // rendering child mid-load and the retry met a lane it could not
    // revive.
    let _activity = ChildActivityGuard::begin(Arc::clone(&state.sup), &engine.name);
    let first = match child_send(state, engine, build(engine).send()).await {
        Ok(r) => return Ok(r),
        Err(e) => e,
    };
    tracing::warn!(
        model = %engine.key,
        "child send failure ({first}); retrying once on the revived lane"
    );
    // A header-stall child is already gone (`child_send` evicted it
    // synchronously), so the lane triage finds nothing to settle and
    // goes straight to the respawn.
    match respawn_lane(state, &engine.key, &engine.endpoint).await {
        Ok(fresh) => match child_send(state, &fresh, build(&fresh).send()).await {
            Ok(r) => Ok(r),
            Err(e2) => Err(ChildRetryFailure::Retry(format!(
                "engine request failed: {first}; retry on respawned child: {e2}"
            ))),
        },
        Err(re) => Err(ChildRetryFailure::Revive(revive_failure(
            state,
            &engine.key,
            &first,
            &re,
        ))),
    }
}

/// Why a child-bound send gave up, in the shape the media callers must
/// answer: a healthy-but-busy child stays a teaching gateway timeout,
/// an unrevivable lane carries the typed supervision fault (with the
/// `Retry-After` header while the circuit holds the lane), and a retry
/// that failed on the fresh child is the 502 naming both causes. The
/// text lanes take these paths through their own arms; this type is
/// what the image, speech, and transcription lanes render.
#[must_use]
pub(crate) enum ChildRetryFailure {
    /// The lane could not be revived: the typed fault.
    Revive(ReviveFailure),
    /// The retry on the respawned child failed too: both causes.
    Retry(String),
}

impl ChildRetryFailure {
    /// The prose form, for probe sites that wrap the failure in their
    /// own sentence instead of answering the caller.
    #[must_use]
    pub(crate) fn message(&self) -> String {
        match self {
            Self::Retry(s) => s.clone(),
            Self::Revive(re) => re.message.clone(),
        }
    }

    /// The OpenAI-dialect answer a media caller returns verbatim.
    #[must_use]
    pub(crate) fn openai_response(&self) -> Response {
        match self {
            Self::Revive(re) => re.openai_response(),
            Self::Retry(msg) => openai_error(StatusCode::BAD_GATEWAY.as_u16(), msg),
        }
    }
}

impl std::fmt::Display for ChildRetryFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message())
    }
}

/// Reconnect after a failed child send: triage the exact instance lane
/// that answered with a transport failure, then hand back a lane that is
/// known to serve - the same one when its listener still accepts, a
/// fresh one otherwise. `failed_endpoint` identifies the instance the
/// caller talked to, so a replica that replaced it meanwhile is never
/// touched. Requesters that hit the same dead lane join the one triage
/// and respawn instead of each repeating it. Shared by every in-band
/// retry arm; detached, because the revival must survive a dropped
/// request future.
pub(crate) async fn respawn_lane(
    state: &AppState,
    key: &str,
    failed_endpoint: &blazar_core::Endpoint,
) -> Result<EngineRef, SupervisionError> {
    let sup = std::sync::Arc::clone(&state.sup);
    let key = key.to_string();
    let failed_endpoint = failed_endpoint.clone();
    tokio::spawn(async move { sup.revive_lane(&key, &failed_endpoint).await })
        .await
        .unwrap_or_else(|e| {
            Err(SupervisionError::Internal(anyhow::anyhow!(
                "respawn task panicked: {e}"
            )))
        })
}

/// Why a lane could not be revived after a failed child send: the typed
/// supervision fault, prefixed with the failure that started the retry.
/// The code fixes the HTTP status (an engine the host cannot bring back
/// is unavailable, not a bad gateway). Rendered per API dialect -
/// `OpenAI` bodies carry `blazar_code`, Ollama bodies carry the status
/// and the message.
#[must_use]
pub(crate) struct ReviveFailure {
    code: crate::error_codes::BlazarCode,
    message: String,
    /// Set only when the circuit breaker refused the respawn: the time
    /// until it admits the lane again.
    retry_after: Option<std::time::Duration>,
}

impl ReviveFailure {
    #[must_use]
    pub(crate) fn openai_response(&self) -> Response {
        let mut response = openai_error_code(self.code, &self.message);
        self.stamp_retry_after(response.headers_mut());
        response
    }

    #[must_use]
    pub(crate) fn ollama_response(&self) -> Response {
        let mut response = crate::ollama::api_error(self.code.http(), &self.message);
        self.stamp_retry_after(response.headers_mut());
        response
    }

    fn stamp_retry_after(&self, headers: &mut HeaderMap) {
        if let Some(wait) = self.retry_after {
            // Whole seconds, rounded up: never shorter than the window.
            let secs = wait.as_millis().div_ceil(1000);
            let value = axum::http::HeaderValue::from_str(&secs.to_string())
                .expect("a decimal count is a valid header value");
            headers.insert(axum::http::header::RETRY_AFTER, value);
        }
    }
}

/// Build the fault for a child send (`first`) whose lane could not be
/// revived (`revive`).
pub(crate) fn revive_failure(
    state: &AppState,
    key: &str,
    first: &ChildSendError,
    revive: &SupervisionError,
) -> ReviveFailure {
    let (code, cause) = supervision_fault(revive);
    let retry_after = match revive {
        SupervisionError::CircuitOpen(_) => state.sup.circuit_remaining(key),
        _ => None,
    };
    ReviveFailure {
        code,
        message: format!("engine request failed: {first}; the lane could not be revived: {cause}"),
        retry_after,
    }
}

/// Child-bound send failure classes: transport errors mean the child is
/// gone (crash-window semantics, 502); a header-phase stall means the
/// child is ALIVE but wedged (504) - [`child_send`] has already evicted
/// it synchronously by the time this reaches a caller. A child that is
/// still generating never lands here: [`child_send`] keeps waiting on it.
pub(crate) enum ChildSendError {
    Transport(reqwest::Error),
    HeaderTimeout {
        secs: u64,
        /// Config knob governing the ceiling, named in the error body
        /// so the remedy is actionable without doc lookup.
        knob: &'static str,
    },
}

impl ChildSendError {
    /// Terminal status for the caller's error response.
    pub(crate) fn status_u16(&self) -> u16 {
        match self {
            Self::Transport(_) => 502,
            Self::HeaderTimeout { .. } => 504,
        }
    }
}

impl std::fmt::Display for ChildSendError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Transport(e) => write!(f, "{e:#}"),
            Self::HeaderTimeout { secs, knob } => write!(
                f,
                "no response headers from child within {secs}s - wedged child evicted ({knob})"
            ),
        }
    }
}

/// Does this model pin a launch-global `grammar/json_schema` constraint?
/// (Grammar-family overrides from the 0.32.0 knob wave; the four fields
/// are mutually exclusive by config validation, so `any` is exact.)
fn overlay_has_constraint(cfg: &blazar_core::Config, model: &str) -> bool {
    let o = cfg.overlay_for(model);
    o.grammar.is_some()
        || o.grammar_file.is_some()
        || o.json_schema.is_some()
        || o.json_schema_file.is_some()
}

/// Teaching line for the engine error emitted when a constraint-pinned
/// model meets the chat route. Pure decision core (unit-testable without
/// an `AppState`): fires only on the exact sampler-init signature AND a
/// pinned constraint, so an unrelated sampler failure passes through
/// untouched and the signature without a pin (request-side constraint)
/// is never mis-attributed to the model override.
fn constraint_chat_failure_text(engine_error: &str, pinned: bool) -> Option<&'static str> {
    if !pinned || !engine_error.contains("Failed to initialize samplers") {
        return None;
    }
    Some(
        "this model pins a launch-global grammar/json_schema constraint and the engine's \
         chat route rejects sampler init while constrained (known llama.cpp issue) - serve \
         constrained generation via /completion, or remove the model's grammar/json_schema \
         override and send per-request response_format instead",
    )
}

/// [`constraint_chat_failure_text`] resolved against the live config.
/// Callers hand over the request's model spelling (`name:quant` tags
/// included); overlays key on the canonical store name, so resolve
/// through the same ladder the spawn path uses before the pin check.
pub(crate) fn constraint_chat_failure_teaching(
    state: &Arc<AppState>,
    model: &str,
    engine_error: &str,
) -> Option<String> {
    if !engine_error.contains("Failed to initialize samplers") {
        return None; // cheap gate before any store round trip
    }
    let canonical = state
        .read_store_or_absent("models.resolve", |s| {
            resolve_model_checked(s, model).map(ModelResolution::found)
        })
        .map_or_else(|| model.to_string(), |r| r.name);
    constraint_chat_failure_text(
        engine_error,
        overlay_has_constraint(&state.cfg(), &canonical),
    )
    .map(str::to_string)
}

/// Rewrite an engine error body (`{"error":{"message": ...}}`) with the
/// constraint teaching appended. `None` = no rewrite (missing signature,
/// unpinned model, or a shape the rewriter cannot hold verbatim); the
/// caller relays the original bytes unchanged.
fn teach_constraint_chat_failure(
    state: &Arc<AppState>,
    model: &str,
    buf: &[u8],
) -> Option<axum::body::Bytes> {
    let mut v = serde_json::from_slice::<serde_json::Value>(buf).ok()?;
    let msg = v
        .pointer("/error/message")
        .and_then(serde_json::Value::as_str)?
        .to_string();
    let teach = constraint_chat_failure_teaching(state, model, &msg)?;
    v["error"]["message"] = serde_json::Value::String(format!("{msg} - {teach}"));
    serde_json::to_vec(&v).ok().map(axum::body::Bytes::from)
}

/// Engine message llama.cpp answers with when a unified-KV child runs out
/// of shared cache cells and cancels a queued task.
const CONTEXT_POOL_EXHAUSTED: &str = "Context size has been exceeded";

static CONTEXT_POOL_FAILURES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[must_use]
fn context_pool_failure_text(pool_tokens: u32, slots: u32) -> String {
    let slots = slots.max(1);
    let per_slot = pool_tokens / slots;
    format!(
        "the engine's shared KV pool is full ({pool_tokens} tokens shared by {slots} slots = {per_slot} tokens per slot at full occupancy): with kv_unified every running request draws from one pool, and llama.cpp cancels queued requests instead of waiting them out - raise ctx (config or [model_overrides] ctx), give this model fewer slots, or set kv_unified = false for hard per-slot limits"
    )
}

/// `None` unless the model is resident under a shared pool larger than one
/// slot's context: then this engine error is the pool-cancellation case.
fn context_pool_failure_teaching(
    state: &Arc<AppState>,
    model: &str,
    engine_message: &str,
) -> Option<String> {
    if !engine_message.contains(CONTEXT_POOL_EXHAUSTED) {
        return None;
    }
    let pool_tokens = state.sup.prompt_ctx(model).filter(|ctx| *ctx > 0)?;
    let slot_ctx = state
        .sup
        .ps()
        .into_iter()
        .find(|p| p.name == model && p.ctx > 0)
        .map(|p| p.ctx)?;
    if pool_tokens <= slot_ctx {
        return None;
    }
    let slots = u32::try_from(state.sup.slot_cap(model)).unwrap_or(1).max(1);
    Some(context_pool_failure_text(pool_tokens, slots))
}

/// Append the pool numbers and the remedies to the engine's own error body
/// (`{"error":{"message": ...}}`). `None` = no rewrite; the caller relays
/// the original bytes unchanged.
fn teach_context_pool_failure(
    state: &Arc<AppState>,
    model: &str,
    buf: &[u8],
) -> Option<axum::body::Bytes> {
    let mut v = serde_json::from_slice::<serde_json::Value>(buf).ok()?;
    let msg = v
        .pointer("/error/message")
        .and_then(serde_json::Value::as_str)?
        .to_string();
    let teach = context_pool_failure_teaching(state, model, &msg)?;
    CONTEXT_POOL_FAILURES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    tracing::warn!(
        target: "blazar::gateway",
        model,
        "engine cancelled a request because the shared KV pool is full - {teach}"
    );
    v["error"]["message"] = serde_json::Value::String(format!("{msg} - {teach}"));
    serde_json::to_vec(&v).ok().map(axum::body::Bytes::from)
}

#[must_use]
pub(crate) fn context_pool_failure_metrics() -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# HELP blazar_context_pool_failures_total Requests the engine cancelled because the shared KV pool was full.\n# TYPE blazar_context_pool_failures_total counter\nblazar_context_pool_failures_total {}",
        CONTEXT_POOL_FAILURES.load(std::sync::atomic::Ordering::Relaxed)
    );
    out
}

/// One sample of the child's own slot activity. `generating` is the busy
/// flag; `progress` holds, per processing slot, the counters that must move
/// while work is really advancing: `(id_task, n_prompt_tokens_processed,
/// n_decoded)`. A slot that reports none of them contributes nothing, so an
/// engine without counters reads as "busy, progress unknown".
#[derive(Debug, Clone, PartialEq, Eq)]
struct SlotActivity {
    generating: bool,
    progress: Vec<(Option<i64>, Option<i64>, Option<i64>)>,
}

/// `GET /slots` body -> slot activity. `None` when the shape is not a bare
/// array of slot objects (unknown is not guessed as idle).
fn slots_activity(body: &serde_json::Value) -> Option<SlotActivity> {
    let slots = body.as_array()?;
    let mut activity = SlotActivity {
        generating: false,
        progress: Vec::new(),
    };
    for slot in slots {
        let processing = slot
            .get("is_processing")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        if !processing {
            continue;
        }
        activity.generating = true;
        let task = slot.get("id_task").and_then(serde_json::Value::as_i64);
        let processed = slot
            .get("n_prompt_tokens_processed")
            .and_then(serde_json::Value::as_i64);
        let decoded = slot
            .pointer("/next_token/0/n_decoded")
            .and_then(serde_json::Value::as_i64);
        if task.is_some() || processed.is_some() || decoded.is_some() {
            activity.progress.push((task, processed, decoded));
        }
    }
    Some(activity)
}

/// What two slot samples one window apart say about a silent child.
#[derive(Debug, PartialEq, Eq)]
enum HeaderStall {
    /// Keep waiting: no baseline yet, or the counters moved.
    Generating,
    /// Slots claim to be processing while nothing advanced for a window.
    Stalled,
}

/// `previous` is the sample taken one window ago (`None` on the first
/// elapse, which only records the baseline). Unknown progress (no counters
/// on this engine) never reads as a stall: the probe must not make the
/// decision less safe than the busy flag alone.
fn header_stall(previous: Option<&SlotActivity>, now: &SlotActivity) -> HeaderStall {
    match previous {
        Some(before) if !now.progress.is_empty() && before.progress == now.progress => {
            HeaderStall::Stalled
        }
        _ => HeaderStall::Generating,
    }
}

#[cfg(test)]
#[test]
#[allow(non_snake_case)] // suite convention: unit__scenario__expected
fn unit__context_pool_failure_text__names_the_pool_the_slots_and_the_remedies() {
    let text = context_pool_failure_text(16_384, 8);
    assert!(
        text.contains("16384 tokens shared by 8 slots = 2048"),
        "{text}"
    );
    assert!(text.contains("kv_unified = false"), "{text}");
    let no_slots = context_pool_failure_text(8_192, 0);
    assert!(
        no_slots.contains("8192 tokens shared by 1 slots = 8192"),
        "{no_slots}"
    );
}

#[cfg(test)]
#[test]
#[allow(non_snake_case)] // suite convention: unit__scenario__expected
fn unit__constraint_chat_failure_text__signature_and_pin_matrix() {
    let sig = "Failed to initialize samplers: std::exception";
    // Fires: exact signature + pinned constraint.
    assert!(constraint_chat_failure_text(sig, true).is_some());
    // No pin (request-side constraint): never mis-attributed.
    assert!(constraint_chat_failure_text(sig, false).is_none());
    // Pin without the signature: unrelated sampler failure passes through.
    assert!(constraint_chat_failure_text("some other engine error", true).is_none());
    // The teaching must name both remedies.
    let text = constraint_chat_failure_text(sig, true).unwrap();
    assert!(text.contains("/completion") && text.contains("response_format"));
}

#[cfg(test)]
#[test]
#[allow(non_snake_case)] // suite convention: unit__scenario__expected
fn unit__overlay_has_constraint__grammar_family_fields() {
    use blazar_core::{Config, ModelOverride};
    let mut cfg = Config::default();
    assert!(!overlay_has_constraint(&cfg, "m"));
    for pin in [
        ModelOverride {
            grammar: Some("root ::= \"ok\"".into()),
            ..Default::default()
        },
        ModelOverride {
            grammar_file: Some("/tmp/g.gbnf".into()),
            ..Default::default()
        },
        ModelOverride {
            json_schema: Some("{}".into()),
            ..Default::default()
        },
        ModelOverride {
            json_schema_file: Some("/tmp/s.json".into()),
            ..Default::default()
        },
    ] {
        cfg.model_overrides.insert("m".into(), pin);
        assert!(overlay_has_constraint(&cfg, "m"));
        assert!(!overlay_has_constraint(&cfg, "other"));
        cfg.model_overrides.remove("m");
    }
}

/// Probe the child's own slot activity - the discriminator between a
/// WEDGED child (parked, slots idle: evict) and a HEALTHY one
/// mid-generation on a buffered request (slots busy: teach and keep).
/// LlamaCpp-only (`/slots` is a llama-server surface); any probe
/// failure returns `None` and the caller falls back to the legacy
/// wedged-child semantics - the probe must never make the decision
/// LESS safe. Bounded at 2s: this runs on an already-degraded path.
async fn child_slot_activity(state: &AppState, engine: &EngineRef) -> Option<SlotActivity> {
    if engine.kind != EngineKind::LlamaCpp {
        return None;
    }
    let url = format!("{}/slots", child_base(&engine.endpoint));
    let probe = child_auth(
        crate::state::child_client(state, &engine.endpoint).get(&url),
        engine,
    );
    let resp = tokio::time::timeout(std::time::Duration::from_secs(2), probe.send())
        .await
        .ok()?
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let body: serde_json::Value = resp.json().await.ok()?;
    slots_activity(&body)
}

/// Bounded child-bound send - the transport choke point for EVERY
/// user-facing child request (proxy lanes AND the ollama dialect's own
/// sends). The header phase (request written -> first response byte)
/// must not ride the blanket transport ceiling: a live-wedged child
/// (observed live: a slot restore raced traffic and one /api/chat
/// parked 300s+ pre-first-byte while the child served every later
/// request) parks the client invisibly instead. On expiry the wedged
/// child is evicted SYNCHRONOUSLY here - state flip, TERM then KILL,
/// map entry drop - because every caller that retries in-band needs the
/// respawn to be guaranteed fresh: `ensure_key`'s fast path would hand
/// the retry the same wedged endpoint (the async J5 eviction lane
/// debounces 1/min per model, far too slow to gate a retry). 0 disables
/// the bound (legacy ceiling only). The ceiling is lane-aware: a
/// diffusion child answers with the finished artifact, so time to first
/// header IS the full generation time (minutes at 1024px on an
/// offloaded box, longer for video) - the text-lane ceiling would evict
/// healthy generations mid-flight. `SdCpp` children therefore ride
/// `sdcpp_child_header_timeout_secs`.
pub(crate) async fn child_send(
    state: &AppState,
    engine: &EngineRef,
    send: impl std::future::Future<Output = Result<reqwest::Response, reqwest::Error>>,
) -> Result<reqwest::Response, ChildSendError> {
    let (ceiling, knob) = if engine.kind == EngineKind::SdCpp {
        (
            state.cfg().sdcpp_child_header_timeout_secs,
            "sdcpp_child_header_timeout_secs",
        )
    } else {
        (
            state.cfg().child_header_timeout_secs,
            "child_header_timeout_secs",
        )
    };
    match ceiling {
        0 => send
            .await
            .inspect(|_| crate::stage_timing::mark_child_dispatched())
            .map_err(ChildSendError::Transport),
        secs => {
            // Wedged or busy? A buffered (non-stream) long generation
            // emits headers only at completion - byte-identical to a
            // wedged child from this bound's point of view. So the bound
            // is a liveness CHECK, not a deadline: each time it elapses,
            // ask the child itself. Slots mid-generation means healthy -
            // keep waiting on the same request, because failing it would
            // drop an answer the child is about to deliver (live receipt
            // 2026-11-28: a 6000-token buffered completion on a 9B model
            // was failed at 120 s while its slot was generating). Probe
            // unknown or slots idle means a wedged child, and the
            // synchronous eviction stands.
            let mut last: Option<SlotActivity> = None;
            tokio::pin!(send);
            loop {
                tokio::select! {
                    result = &mut send => {
                        break result
                            .inspect(|_| crate::stage_timing::mark_child_dispatched())
                            .map_err(ChildSendError::Transport);
                    }
                    () = tokio::time::sleep(std::time::Duration::from_secs(secs)) => {
                        match child_slot_activity(state, engine).await {
                            Some(activity) if activity.generating => {
                                // Busy is not the same as alive: after a system suspend the
                                // slots keep claiming `is_processing` while the GPU sits idle
                                // (live 2026-12-19: every request answered 504 / ALL_SLOTS_BUSY
                                // until a manual evict). So the busy flag is believed only while
                                // the slot counters move. The first elapse records the baseline,
                                // so a stall is declared one window later; unknown counters keep
                                // waiting.
                                if let HeaderStall::Stalled =
                                    header_stall(last.as_ref(), &activity)
                                {
                                    tracing::warn!(
                                        target: "blazar::proxy",
                                        model = %engine.key,
                                        "child silent for {secs}s and its slots stopped advancing - \
                                         evicting synchronously ({knob})"
                                    );
                                    if let Err(e) = state.sup.evict(&engine.key).await {
                                        tracing::warn!("header-timeout evict failed for {}: {e}", engine.key);
                                    }
                                    break Err(ChildSendError::HeaderTimeout { secs, knob });
                                }
                                tracing::warn!(
                                    target: "blazar::proxy",
                                    model = %engine.key,
                                    "child silent for {secs}s but its slots are generating - \
                                     buffered long generation kept waiting ({knob})"
                                );
                                last = Some(activity);
                            }
                            slots => {
                                tracing::warn!(
                                    target: "blazar::proxy",
                                    model = %engine.key,
                                    "child produced no response headers in {secs}s - evicting \
                                     synchronously ({knob}; slot probe: {:?})",
                                    slots.as_ref().map_or("unavailable".to_string(), |a| {
                                        a.generating.to_string()
                                    })
                                );
                                if let Err(e) = state.sup.evict(&engine.key).await {
                                    tracing::warn!("header-timeout evict failed for {}: {e}", engine.key);
                                }
                                break Err(ChildSendError::HeaderTimeout { secs, knob });
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Deterministic JSON truncation repair: append the missing closing
/// quote for an unterminated string, then close every still-open
/// bracket in reverse order. Escape-aware (a quoted `"` never toggles
/// string state); a mismatched closer means the input is corrupt
/// beyond truncation and returns `None`.
fn balance_close_json(raw: &str) -> Option<String> {
    let mut in_string = false;
    let mut escaped = false;
    let mut stack: Vec<char> = Vec::new();
    for ch in raw.chars() {
        if escaped {
            escaped = false;
            continue;
        }
        if in_string {
            match ch {
                '\\' => escaped = true,
                '"' => in_string = false,
                _ => {}
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '{' | '[' => stack.push(ch),
            '}' => {
                if stack.pop() != Some('{') {
                    return None;
                }
            }
            ']' if stack.pop() != Some('[') => return None,
            _ => {}
        }
    }
    let mut out = String::with_capacity(raw.len() + stack.len() + 1);
    out.push_str(raw);
    if in_string {
        out.push('"');
    }
    while let Some(open) = stack.pop() {
        out.push(if open == '{' { '}' } else { ']' });
    }
    (out != raw).then_some(out)
}

/// Whether a child error body is llama-server's JSON-arguments parse
/// rejection (nlohmann embeds both `json.exception` and `parse_error`
/// in the message): the only 500 shape the repair lane may touch.
/// Cheap substring gates before any parse.
fn is_llamacpp_parse_error_500(buf: &[u8]) -> bool {
    crate::keys::find_sub(buf, b"json.exception").is_some()
        && crate::keys::find_sub(buf, b"parse_error").is_some()
}

/// Repair an `OpenAI` chat history whose `tool_calls` carry arguments
/// strings that are not valid JSON - spec-legal for the client (the
/// contract treats arguments as an opaque string), fatal for
/// llama.cpp's parser. Truncation-class strings are closed losslessly
/// ([`balance_close_json`]); anything still unparseable has its
/// `tool_call` entry and the matching tool-result message dropped, so
/// the child never sees an orphaned tool answer. Returns a
/// "repaired=N dropped=M" receipt when the body changed, `None` when
/// nothing needed (or could be) fixed.
fn repair_tool_args_history(v: &mut serde_json::Value) -> Option<String> {
    let messages = v.get_mut("messages").and_then(|m| m.as_array_mut())?;
    let mut repaired = 0usize;
    let mut dropped_ids: Vec<String> = Vec::new();
    for msg in messages.iter_mut() {
        let Some(calls) = msg.get_mut("tool_calls").and_then(|t| t.as_array_mut()) else {
            continue;
        };
        for call in calls.iter_mut() {
            let args = call
                .pointer_mut("/function/arguments")
                .and_then(|a| a.as_str())
                .map(str::to_string);
            let Some(args) = args else { continue };
            if serde_json::from_str::<serde_json::Value>(&args).is_ok() {
                continue;
            }
            let fixed = balance_close_json(&args)
                .filter(|candidate| serde_json::from_str::<serde_json::Value>(candidate).is_ok());
            if let Some(fixed) = fixed {
                if let Some(a) = call.pointer_mut("/function/arguments") {
                    *a = serde_json::Value::String(fixed);
                }
                repaired += 1;
            } else {
                if let Some(id) = call.get("id").and_then(serde_json::Value::as_str) {
                    dropped_ids.push(id.to_string());
                }
                if let Some(obj) = call.as_object_mut() {
                    // Marker is retained away with the entry - it
                    // never reaches serialization.
                    obj.insert("__blazar_drop".to_string(), serde_json::Value::Bool(true));
                }
            }
        }
        if let Some(arr) = msg.get_mut("tool_calls").and_then(|t| t.as_array_mut()) {
            arr.retain(|c| c.get("__blazar_drop").is_none());
        }
    }
    // Orphaned tool results would still poison the child - remove
    // them by tool_call_id.
    if !dropped_ids.is_empty() {
        messages.retain(|msg| {
            !(msg.get("role").and_then(serde_json::Value::as_str) == Some("tool")
                && msg
                    .get("tool_call_id")
                    .and_then(serde_json::Value::as_str)
                    .is_some_and(|id| dropped_ids.iter().any(|d| d == id)))
        });
    }
    // Assistant messages the drop emptied (no tool calls left, no
    // content of any shape) carry no signal - remove them whole.
    messages.retain(|msg| {
        !(msg.get("role").and_then(serde_json::Value::as_str) == Some("assistant")
            && msg
                .get("tool_calls")
                .is_some_and(|t| t.as_array().is_some_and(std::vec::Vec::is_empty))
            && msg.get("content").is_none_or(serde_json::Value::is_null))
    });
    (repaired > 0 || !dropped_ids.is_empty())
        .then(|| format!("repaired={repaired} dropped={}", dropped_ids.len()))
}

/// Rebuild a child response from its own saved parts so a buffered
/// probe leaves the relay contract intact - identical status,
/// headers, and body bytes flow downstream whether or not the repair
/// lane decided to act.
fn rebuild_child_response(
    status: reqwest::StatusCode,
    headers: &reqwest::header::HeaderMap,
    body: axum::body::Bytes,
) -> reqwest::Response {
    let mut builder = axum::http::Response::builder().status(status);
    for (name, value) in headers {
        builder = builder.header(name, value);
    }
    builder.body(body.clone()).map_or_else(
        |_| reqwest::Response::from(axum::http::Response::new(body)),
        reqwest::Response::from,
    )
}

/// Reactive repair lane for the llama.cpp tool-args 500: buffers the
/// error body (the caller already gated on engine, chat lane, status
/// and a bounded declared length), checks the nlohmann signature,
/// repairs the request's tool-args history, re-applies the same child
/// mutations the first send received, and retries exactly once. Every
/// miss - wrong signature, unrepairable body, failed retry - returns
/// the ORIGINAL response rebuilt from its own parts, so non-matching
/// failures relay byte-identically. The retry rides the same engine
/// ref; after a crash-window respawn this ref may be dead, in which
/// case the retry fails transport and the original 500 stands.
#[allow(clippy::too_many_arguments)]
async fn repair_tool_args_500_retry(
    state: &Arc<AppState>,
    engine: &EngineRef,
    method: &axum::http::Method,
    url: &str,
    path_query: &str,
    headers: &HeaderMap,
    request_body: &axum::body::Bytes,
    resp: reqwest::Response,
    model: &str,
) -> (reqwest::Response, Option<String>) {
    let status = resp.status();
    let hdrs = resp.headers().clone();
    let Ok(buf) = resp.bytes().await else {
        return (
            rebuild_child_response(status, &hdrs, axum::body::Bytes::new()),
            None,
        );
    };
    let unchanged = || rebuild_child_response(status, &hdrs, buf.clone());
    if !is_llamacpp_parse_error_500(&buf) {
        return (unchanged(), None);
    }
    let Ok(mut repaired_req) = serde_json::from_slice::<serde_json::Value>(request_body) else {
        return (unchanged(), None);
    };
    let Some(note) = repair_tool_args_history(&mut repaired_req) else {
        return (unchanged(), None);
    };
    // The retried body gets the same mutation treatment as the first
    // send (model stamps, dialect fixes, LoRA pairs) or the child
    // rejects a shape it otherwise accepts.
    let model_field = repaired_req
        .get("model")
        .and_then(serde_json::Value::as_str)
        .unwrap_or(model);
    let stamp = sglang_variant_stamp(state, engine, Some(model_field));
    let lora = match llamacpp_variant_lora(state, engine, Some(model_field)).await {
        Some(Ok(pairs)) => Some(pairs),
        // A teach on the retry means the LoRA pin cannot be rebuilt:
        // the original 500 stands rather than a degraded retry.
        Some(Err(_)) | None => None,
    };
    let Ok(repaired_bytes) = serde_json::to_vec(&repaired_req) else {
        return (unchanged(), None);
    };
    let retry_body = apply_child_request_mutations_stamped(
        engine,
        path_query,
        axum::body::Bytes::from(repaired_bytes),
        Some(&repaired_req),
        stamp.as_deref(),
        lora.as_deref(),
    );
    match forward_once(state, engine, method, url, headers, retry_body).await {
        Ok(r2) => {
            tracing::info!(
                target: "blazar::proxy",
                model,
                repair = %note,
                "repaired spec-legal malformed tool-args history after child 500; single retry"
            );
            (r2, Some(note))
        }
        Err(e2) => {
            tracing::warn!(
                target: "blazar::proxy",
                model,
                "repair retry failed ({e2}); relaying original child 500"
            );
            (unchanged(), None)
        }
    }
}

/// The same transport attempt for a request replayed after preemption:
/// identical auth and header hygiene to the cancelled one.
pub(crate) async fn forward_for_replay(
    state: &Arc<AppState>,
    engine: &EngineRef,
    method: &axum::http::Method,
    url: &str,
    headers: &HeaderMap,
    body: axum::body::Bytes,
) -> Result<reqwest::Response, ChildSendError> {
    forward_once(state, engine, method, url, headers, body).await
}

/// One child-engine transport attempt: child auth, hop-by-hop header
/// filtering, send. The hot path and the crash-window retry both ride
/// it, so a retry carries identical auth and header hygiene.
async fn forward_once(
    state: &Arc<AppState>,
    engine: &EngineRef,
    method: &axum::http::Method,
    url: &str,
    headers: &HeaderMap,
    body: axum::body::Bytes,
) -> Result<reqwest::Response, ChildSendError> {
    let mut req = crate::state::child_client(state, &engine.endpoint).request(method.clone(), url);
    // Client `Authorization` was stripped above; the child secret is
    // stamped fresh here (never the caller's gateway key).
    req = child_auth(req, engine);
    for (name, value) in headers {
        if !STRIP_REQUEST.contains(&name.as_str()) {
            req = req.header(name, value);
        }
    }
    // Complete-body send, never a chunked stream: children with simple
    // HTTP handlers (mlx_lm.server's http.server class) reject chunked
    // request bodies outright. `Body::from(bytes)` declares the exact
    // Content-Length; full-stream engines accept it identically.
    let send = req.body(reqwest::Body::from(body)).send();
    child_send(state, engine, send).await
}

/// Abort-safe finisher: `Drop` runs on clean drain AND client abort.
struct FinishSniffer(
    Option<crate::keys::UsageSniffer>,
    std::sync::Arc<crate::keys::KeysLimiter>,
    Option<crate::keys::BudgetLease>,
    // Carried, never read: dropping this field stamps the EWMA.
    #[allow(dead_code)] Option<crate::keys::LocalServiceStamp>,
);
impl Drop for FinishSniffer {
    fn drop(&mut self) {
        let lease = self.2.take();
        match self.0.take() {
            Some(s) => {
                let mut s = s;
                let total = s.sniff();
                match lease {
                    Some(l) => l.settle(total),
                    None => {
                        if total > 0 {
                            self.1.charge_tokens(s.key(), total);
                        }
                    }
                }
            }
            None => {
                if let Some(l) = lease {
                    l.settle(0);
                }
            }
        }
    }
}

/// Buffered-lane settlement: push the final body bytes through the
/// sniffer, then either settle the strict-lane reservation to the
/// sniffed total or charge on measure. Shared by every buffered charge
/// site (the F30 error returns included) so reservation release can
/// never be skipped on an early exit.
fn settle_buffered_sniff(
    sniffer: Option<crate::keys::UsageSniffer>,
    lease: Option<crate::keys::BudgetLease>,
    buf: &[u8],
    limiter: &crate::keys::KeysLimiter,
) {
    let Some(mut s) = sniffer else {
        // Snifferless wrap with a lease (lease implies budgets implies
        // sniffer on this lane): release against zero so headroom is
        // never stranded.
        if let Some(l) = lease {
            l.settle(0);
        }
        return;
    };
    s.push(buf);
    let total = s.sniff();
    match lease {
        Some(l) => l.settle(total),
        None => {
            if total > 0 {
                limiter.charge_tokens(s.key(), total);
            }
        }
    }
}

// The forwarding core: every per-request concern (auth, tracing, model
// rewrite, singleflight, sentinel) is deliberately threaded through this
// one signature rather than hidden in shared state.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub async fn proxy_request(
    state: &Arc<AppState>,
    engine: &EngineRef,
    model: &str,
    method: &axum::http::Method,
    path_query: &str,
    headers: &HeaderMap,
    body: axum::body::Bytes,
    load_ms: u128,
    trace: Option<String>,
    body_guard: Option<InFlightGuard>,
    key: Option<crate::keys::KeyCtx>,
    // Hot-lane pre-parse of `body` (one parse, many consumers). `None`
    // = caller had no parse; consumers that need JSON fall back to
    // parsing `body` themselves (legacy behavior).
    parsed: Option<serde_json::Value>,
    // Pre-admission single-flight phase (chat lanes with a parsed body
    // acquire BEFORE slot admission so duplicates wait guard-free).
    sf_gate: SfGate,
    // Pinned-recipe lane (chat surface speaking the neutralized
    // gateway render over the child's raw completion surface). `Some`
    // rewrites the FORWARD path to /v1/completions and adapts the
    // child's raw responses back to chat; every response-side gate
    // keeps operating on the client's own `path_query`.
    recipe: Option<crate::prompt_recipe::RecipeLane>,
    // The client-facing lane behind an adaptive round: the local round
    // always forwards on the OpenAI chat path, but its sentinel records
    // must file under the lane the CALLER used. `None` (every legacy
    // caller) derives the route from `path_query` as before.
    sentinel_route: Option<&'static str>,
) -> Response {
    let lane_route = sentinel_route.unwrap_or_else(|| route_name(path_query));
    let base = child_base(&engine.endpoint);
    // Recipe lane forwards to the raw completion surface; everything
    // else speaks the caller's dialect natively.
    let fwd_path = if recipe.is_some() {
        "/v1/completions"
    } else {
        path_query
    };
    let url = format!("{base}{fwd_path}");
    let began = std::time::Instant::now();

    // A `--kv-unified` child shares one KV pool between its sequences:
    // before a request that carries a prompt reaches the child, it
    // promises its share of that pool (see `hold_kv_pool`).
    let body_guard = match body_guard {
        Some(guard) => {
            let json = match parsed.clone() {
                Some(json) => Some(json),
                None => serde_json::from_slice::<serde_json::Value>(&body).ok(),
            };
            let num_predict = json.as_ref().and_then(|json| {
                [
                    "/max_tokens",
                    "/max_completion_tokens",
                    "/max_output_tokens",
                ]
                .iter()
                .find_map(|pointer| json.pointer(pointer).and_then(serde_json::Value::as_i64))
            });
            match hold_kv_pool(guard, state, model, engine, json.as_ref(), num_predict).await {
                Ok(guard) => Some(guard),
                Err(resp) => return *resp,
            }
        }
        None => None,
    };

    // SGLang LoRA-variant stamp (`base:adapter` - the engine's own
    // per-request adapter selection), computed from the body's model
    // spelling; recomputed on the mid-request respawn retry below so
    // the fresh child sees the identical body.
    let variant_stamp = sglang_variant_stamp(
        state,
        engine,
        parsed
            .as_ref()
            .and_then(|v| v.get("model"))
            .and_then(serde_json::Value::as_str)
            .or(Some(model)),
    );

    // llama.cpp LoRA-variant ride (`base+adapter` on a resident llama.cpp
    // child): resolve the per-request adapter list from the child's own
    // GET /lora-adapters answer. `Some(Err)` = the ride cannot be
    // honored - surface the teaching BEFORE any child traffic; falling
    // back to base weights silently is the wrong-answer failure mode
    // this stamp exists to prevent. Recomputed on the respawn retry
    // below so the fresh child sees the identical body.
    let variant_lora = match llamacpp_variant_lora(
        state,
        engine,
        parsed
            .as_ref()
            .and_then(|v| v.get("model"))
            .and_then(serde_json::Value::as_str)
            .or(Some(model)),
    )
    .await
    {
        Some(Ok(pairs)) => Some(pairs),
        Some(Err(teach)) => {
            return openai_error(StatusCode::BAD_GATEWAY.as_u16(), &teach);
        }
        None => None,
    };

    // Child-boundary body mutations, composed on the hot lane's single
    // parse: R6 include_usage forcing (stream warm/cold classification
    // data; ollama lane does the same in its translator), the per-engine
    // model stamp, and the mistral.rs think bridge. One parse, one
    // serialization - a chain of per-mutator re-serializations would
    // silently drop whichever mutations ran first (each rebuilt the body
    // from the ORIGINAL parse, not its predecessor's output).
    //
    // Recipe lane: the contract here is body == serialize(parsed); the
    // recipe's completion dialect BREAKS that invariant (parsed is the
    // caller's chat shape, body is the gateway render), so the render
    // must be the mutation source of truth - pass no parse and let the
    // mutators evaluate the actual forwarded bytes (model-less
    // completion body: every mutator is a documented no-op).
    let body = apply_child_request_mutations_stamped(
        engine,
        fwd_path,
        body,
        if recipe.is_some() {
            None
        } else {
            parsed.as_ref()
        },
        variant_stamp.as_deref(),
        variant_lora.as_deref(),
    );

    // Single-flight (B8, FIX2): identical NON-STREAM chat requests
    // coalesce AT THE CHILD-CALL BOUNDARY. Two acquisition phases:
    // chat lanes that pre-acquired in `sf_gate_before_admission` (held
    // BEFORE slot admission - duplicates wait without occupying
    // in_flight capacity) arrive as `Held`/`TimedOut` and skip this
    // block; everyone else takes the legacy in-function acquire after
    // admission (queued duplicates are not serialized behind queue
    // waits). Stream detection rides the pre-parsed Value - prompt
    // text containing `{"stream":true}` cannot fool it (real JSON, not
    // a sniff). Neither mutation above touches the `stream` field, so
    // the pre-parse stays authoritative for it. Bounded wait: after 5s
    // the twin proceeds uncoalesced (long generations never serialize
    // their duplicates indefinitely).
    let mut sf: Option<SingleFlight> = None;
    match sf_gate {
        // Adaptive direct and timed-out requests both proceed uncoalesced.
        SfGate::AdaptiveDirect | SfGate::TimedOut => {}
        SfGate::Held(g) => sf = Some(g),
        SfGate::Ineligible => {
            if state.cfg().singleflight && is_chat_route(path_query) && body.len() <= 32 * 1024 {
                let asks_stream = parsed
                    .as_ref()
                    .and_then(|v| v.get("stream").and_then(serde_json::Value::as_bool))
                    .unwrap_or(false);
                if !asks_stream {
                    let key = sentinel::singleflight_key(model, &body, false);
                    let lock =
                        {
                            let mut map = state
                                .singleflight
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            if map.len() > 256 {
                                map.clear(); // bounded; a cleared key elects a new leader
                            }
                            std::sync::Arc::clone(map.entry(key).or_insert_with(|| {
                                std::sync::Arc::new(tokio::sync::Mutex::new(()))
                            }))
                        };
                    if let Ok(guard) = tokio::time::timeout(
                        std::time::Duration::from_secs(5),
                        lock.clone().lock_owned(),
                    )
                    .await
                    {
                        sf = Some(SingleFlight {
                            key,
                            map: std::sync::Arc::clone(&state.singleflight),
                            _guard: guard,
                        });
                    }
                }
            }
        }
    }

    // Bytes clone = refcount bump: the sentinel request-side parse reads
    // this snapshot after `body` moved into the upstream stream. The
    // crash-window retry below also rebuilds from it.
    let mut body_snapshot = body.clone();
    // Strict token-budget lane (`reserve_budgets`): hold the request's
    // completion ceiling against tpm/daily headroom BEFORE any engine
    // I/O - a saturated budget refuses here, 429-early, with no child
    // work started. Chat routes only: embeddings/rerank/admin surfaces
    // have no generation to bound (exact-charge or request-count lanes
    // keep their own accounting). The reservation settles from the
    // sniffed usage tail at every charge site below (streaming Drop,
    // buffered sites, F30 error returns); any pre-charge exit path
    // drops it -> full release.
    let mut budget_lease = None;
    if state.cfg().reserve_budgets
        && is_chat_route(path_query)
        && let Some(k) = key.as_ref()
        && let Some(entry) = state.keys.entry(&k.name)
    {
        // parsed=None only on cold callers; parse the snapshot for the
        // estimate then (the strict lane is opt-in, so the parse rides
        // it rather than taxing every request).
        let per_call_estimate = match parsed.as_ref() {
            Some(v) => crate::keys::completion_ceiling(v, state.cfg().reserve_default_tokens),
            None => match serde_json::from_slice::<serde_json::Value>(&body_snapshot) {
                Ok(v) => crate::keys::completion_ceiling(&v, state.cfg().reserve_default_tokens),
                Err(_) => state.cfg().reserve_default_tokens,
            },
        };
        let estimate = per_call_estimate;
        match state.keys.reserve(&entry, estimate) {
            Ok(l) => budget_lease = l,
            Err(rej) => {
                drop(sf); // F31: Drop removes the singleflight entry
                return rej.to_response();
            }
        }
    }
    let mut service_stamp = (is_chat_route(path_query) && !model.is_empty()).then(|| {
        // Full-service clock from admission (pre-forward): the wrap
        // below carries it to stream/buffered completion.
        crate::keys::LocalServiceStamp::new(std::sync::Arc::clone(&state.service_ewma_local), model)
    });
    // Cancel-and-replay preemption (opt-in). A replay needs the child
    // request as sent and the request's own queue class, both captured
    // here, before `body` moves into the first send.
    let replay = crate::preempt::ReplayPlan::new(
        state,
        model,
        path_query,
        method,
        fwd_path,
        headers,
        &body_snapshot,
        body_guard.is_some(),
        recipe.is_none(),
    )
    .map(std::sync::Arc::new);
    let (guard_slot, guard_cell) = match replay.as_ref() {
        Some(_) => {
            let (slot, cell) = crate::preempt::GuardSlot::shared(body_guard);
            (slot, Some(cell))
        }
        None => (crate::preempt::GuardSlot::Fixed(body_guard), None),
    };
    let (upstream, preempt_ticket) = match replay.as_ref() {
        Some(plan) => {
            drop(body);
            let ticket = state.preempt.register(plan.model(), plan.urgency());
            let (result, ticket) =
                crate::preempt::send_preemptable(plan, &guard_slot, engine, ticket).await;
            (result, Some(ticket))
        }
        None => (
            forward_once(state, engine, method, &url, headers, body).await,
            None,
        ),
    };
    let mut resp = match upstream {
        Ok(r) => r,
        Err(e) => {
            if let Some(s) = service_stamp.take() {
                s.cancel(); // failed forward never samples
            }
            // Terminal status reflects the dominant failure: a wedged
            // LIVE child is a gateway timeout (504); a child whose retry
            // failed at the transport layer is a bad gateway (502). A
            // lane that could not be revived carries its own typed
            // status instead of this one.
            let terminal = match &e {
                ChildSendError::HeaderTimeout { secs, .. } => {
                    tracing::warn!(
                        target: "blazar::proxy",
                        model,
                        trace = ?trace,
                        "child produced no response headers in {secs}s - evicting synchronously, retrying once in-band (child_header_timeout_secs)"
                    );
                    StatusCode::GATEWAY_TIMEOUT
                }
                ChildSendError::Transport(_) => {
                    tracing::error!(model, "proxy {path_query}: {e}");
                    StatusCode::BAD_GATEWAY
                }
            };
            // The child stopped serving in the crash window between the
            // health gate and this forward. Triage the exact lane,
            // revive it, and retry ONCE in-band - single-shot clients (run
            // --verbose) otherwise eat a 502 for a child they never
            // got to talk to. The supervisor settles the lane first: an
            // exited child is reaped, a child whose listener is gone is
            // evicted, and requesters that hit the same dead lane join
            // the one respawn instead of each repeating it. A WEDGED
            // child - process alive, HTTP listener silent - was already
            // evicted synchronously inside `child_send` before this
            // error surfaced; the respawn is guaranteed a fresh lane.
            // The circuit breaker inside `ensure_key` bounds
            // crash-looping; exactly one retry (H16).
            match respawn_lane(state, &engine.key, &engine.endpoint).await {
                Ok(fresh) => {
                    let fresh_url = format!("{}{fwd_path}", child_base(&fresh.endpoint));
                    tracing::warn!(
                        model,
                        "proxy {path_query}: child stopped serving mid-request; retrying once on lane {}",
                        fresh.key
                    );
                    let retry_stamp = sglang_variant_stamp(
                        state,
                        &fresh,
                        parsed
                            .as_ref()
                            .and_then(|v| v.get("model"))
                            .and_then(serde_json::Value::as_str)
                            .or(Some(model)),
                    );
                    // The respawn rebuilds argv from the CURRENT store
                    // rows, so re-resolve the adapter id instead of
                    // reusing the pre-crash answer.
                    let retry_lora = match llamacpp_variant_lora(
                        state,
                        &fresh,
                        parsed
                            .as_ref()
                            .and_then(|v| v.get("model"))
                            .and_then(serde_json::Value::as_str)
                            .or(Some(model)),
                    )
                    .await
                    {
                        Some(Ok(pairs)) => Some(pairs),
                        Some(Err(teach)) => {
                            drop(sf); // F31: Drop removes the singleflight entry
                            return openai_error(StatusCode::BAD_GATEWAY.as_u16(), &teach);
                        }
                        None => None,
                    };
                    let retry_body = apply_child_request_mutations_stamped(
                        &fresh,
                        fwd_path,
                        body_snapshot.clone(),
                        if recipe.is_some() {
                            None
                        } else {
                            parsed.as_ref()
                        },
                        retry_stamp.as_deref(),
                        retry_lora.as_deref(),
                    );
                    body_snapshot = retry_body.clone();
                    match forward_once(state, &fresh, method, &fresh_url, headers, retry_body).await
                    {
                        Ok(r) => r,
                        Err(e2) => {
                            let status = match e2 {
                                ChildSendError::HeaderTimeout { .. } => StatusCode::GATEWAY_TIMEOUT,
                                ChildSendError::Transport(_) => terminal,
                            };
                            drop(sf); // F31: Drop removes the singleflight entry
                            return openai_error(
                                status.as_u16(),
                                &format!(
                                    "engine request failed: {e}; retry on respawned child: {e2}"
                                ),
                            );
                        }
                    }
                }
                Err(re) => {
                    drop(sf); // F31: Drop removes the singleflight entry
                    return revive_failure(state, &engine.key, &e, &re).openai_response();
                }
            }
        }
    };

    // llama.cpp tool-args 500 repair (spec-legal malformed history):
    // gated on engine + status + chat lane + a bounded declared body
    // length, so the common path never buffers a byte. The helper
    // rebuilds the original response from its own parts on every
    // non-matching arm - relay behavior is preserved exactly.
    let mut repair_note: Option<String> = None;
    if engine.kind == EngineKind::LlamaCpp
        && resp.status() == StatusCode::INTERNAL_SERVER_ERROR
        && is_chat_path(path_query)
        && resp.content_length().is_some_and(|cl| cl <= 64 * 1024)
    {
        let (r, note) = repair_tool_args_500_retry(
            state,
            engine,
            method,
            &url,
            path_query,
            headers,
            &body_snapshot,
            resp,
            model,
        )
        .await;
        resp = r;
        repair_note = note;
    }

    let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let mut builder = Response::builder().status(status);
    for (name, value) in resp.headers() {
        if !STRIP_RESPONSE.contains(&name.as_str()) {
            builder = builder.header(name, value);
        }
    }
    // Loading transparency (complaint #10): requests that waited on a
    // cold load say so.
    if load_ms > 100 {
        builder = builder.header("x-blazar-status", "loading");
    }
    // Repair-lane receipt (see [`repair_tool_args_500_retry`]): the
    // client sees exactly what the gateway changed on its behalf.
    if let Some(note) = repair_note {
        builder = builder.header("x-blazar-repair", note);
    }
    // Structured-output receipt (E2-δ): successful responses that rode
    // a constraint say WHICH one - clients auditing schema conformance
    // get a machine-readable guarantee marker instead of inferring
    // from the body shape. Error responses carry no receipt (the
    // constraint was not served).
    if status.is_success()
        && let Some(kind) = structured_output_kind(parsed.as_ref())
    {
        builder = builder.header("x-blazar-structured-output", kind);
    }
    // Sentinel (semantic reliability layer): warn-only observation of
    // response semantics. Bytes are cloned onto a bounded side-channel;
    // parsing and detection run off the hot path, and an overloaded or
    // failed analyzer only degrades the diagnostic record. `Drop` on the
    // feed (owned by the stream closure below) signals completion for
    // clean drain AND client aborts.
    let content_type = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_string();
    let sse = content_type.contains("text/event-stream");
    // Constraint-pinned chat failure (see [`constraint_chat_failure_text`]):
    // the engine 400 names neither the pin nor the workaround. Buffer the
    // error body - bounded at 64 KiB, far above any real error body, and
    // declared-length-gated so a pathological child cannot force an
    // unbounded read - to decide and teach. SSE errors stream untouched.
    let enrich_error = !status.is_success()
        && !sse
        && resp.content_length().is_some_and(|cl| cl <= 64 * 1024)
        && overlay_has_constraint(&state.cfg(), model);
    // llama.cpp cancels a queued task with a bare one-line error once its
    // shared KV pool is full: same bounded body, same relay rules. The
    // recipe lane keeps its verbatim child-error contract.
    let teach_pool = !status.is_success()
        && !sse
        && recipe.is_none()
        && engine.kind == EngineKind::LlamaCpp
        && resp.content_length().is_some_and(|cl| cl <= 64 * 1024);
    // Per-key token accounting: a bounded tail-sniffer constructed ONLY
    // when the requesting key carries tpm/daily budgets (everyone else
    // pays nothing - the zero-tax contract holds for unlimited keys).
    // Dropped with the stream closure: clean drains AND client aborts
    // both charge (same lifetime trick as the sentinel feed).
    // F7 (OpenAI `n`, multi-choice): derive the requested choice count
    // once - reused by both the token-accounting multiplier below and
    // the non-stream shape verify in the buffered branch. `parsed` (the
    // hot lane's single body parse) is preferred; only when the caller
    // had no parse does a cheap substring gate precede the fallback
    // parse (zero tax for bodies that never mention "n").
    let n_asked = match parsed.as_ref() {
        Some(v) => requested_choices(path_query, v).ok().flatten(),
        None => crate::keys::find_sub(&body_snapshot, b"\"n\"")
            .and_then(|_| serde_json::from_slice::<serde_json::Value>(&body_snapshot).ok())
            .and_then(|v| requested_choices(path_query, &v).ok().flatten()),
    }
    .filter(|n| *n > 1);
    // llama-server accounts completion tokens per choice (live probe),
    // so its sniffer multiplies the completion side by n. sglang sums
    // natively; mistral.rs is unprobed and stays at honest 1x.
    let completion_multiplier = match (n_asked, engine.kind) {
        (Some(n), EngineKind::LlamaCpp) => n,
        _ => 1,
    };
    let mut sniffer = key
        .as_ref()
        .and_then(|k| state.keys.entry(&k.name))
        .filter(|e| e.tpm > 0 || e.daily_tokens > 0)
        .map(|e| {
            crate::keys::UsageSniffer::new(&e.name)
                .with_completion_multiplier(completion_multiplier)
                // SSE bodies whose engine never emits a usage chunk
                // still settle budgets from the token-frame count.
                .with_frame_counting(sse)
        });
    // Non-success child responses cancel the probe (error bodies
    // must not sample the service EWMA).
    if !status.is_success()
        && let Some(s) = service_stamp.take()
    {
        s.cancel();
    }
    // Enforce (opt-in): non-stream chat requests get judged BEFORE any
    // byte is released - the client waits for the full JSON anyway, so
    // buffering costs no extra round trip. F62: bodies whose declared
    // content-length already exceeds ENFORCE_BODY_CAP skip the
    // buffering branch (streamed through) - the cap bounds judging,
    // never the read. Streaming stays warn-only (bytes on the wire).
    let enforce_oversized = resp
        .content_length()
        .is_some_and(|cl| cl > u64::try_from(sentinel::ENFORCE_BODY_CAP).unwrap_or(u64::MAX));
    if enforce_oversized {
        tracing::warn!(
            target: "blazar::sentinel",
            trace = ?trace,
            "enforce skipped: declared body exceeds cap (streamed, not buffered)"
        );
    }
    // Sentinel enforce is tracked separately from the F7 choice-count
    // verify: the same buffered branch serves both, but each keeps its
    // own conditions (verify never judges semantics; the judge never
    // counts choices).
    let sentinel_active = state.cfg().sentinel
        && !sse
        && status.is_success()
        && is_chat_route(path_query)
        && sentinel::enforce_enabled(&state.cfg(), headers)
        && !enforce_oversized;
    // F7: a non-stream multi-choice success response gets a shape
    // check - an engine that ignored `n` (returned 1 choice for n=3)
    // is a silent capability lie; fail loud with a teaching 502.
    // Streaming and oversized bodies pass unverified (documented in
    // the API spec).
    let want_choice_verify = n_asked.is_some() && !sse && status.is_success() && !enforce_oversized;
    // Raw `<think>` suppression (openai chat lane; ollama-lane parity):
    // when the effective request did not ask for thinking, a template
    // that ignores the off-kwargs would leak reasoning into plain
    // content. Gate mirrors the ollama lane's - only the not-asked case
    // is touched; an already-split response passes through idempotently.
    // Non-stream bodies ride the buffered branch below (the client waits
    // for the full JSON anyway); SSE streams filter per-delta in the
    // forwarding loop. Oversized declared bodies stream unfiltered (same
    // cap contract as enforce).
    let suppress_think = status.is_success()
        && is_chat_path(path_query)
        && !enforce_oversized
        && !crate::translate::request_asks_thinking(&body_snapshot);
    // Model round-trip (stamped lanes): the request carried the child's
    // stamp (`default`, sanitized sglang name, full mlx path); the
    // response must carry the CALLER's spelling back. The hot lane's
    // parse holds that spelling exactly; the resolved `model` is the
    // fallback for parse-less lanes. Cap-busting bodies skip the
    // buffering branch (same contract as enforce) and stream un-restamped.
    let caller_model = parsed
        .as_ref()
        .and_then(|v| v.get("model"))
        .and_then(serde_json::Value::as_str)
        .unwrap_or(model)
        .to_string();
    let restamp = !enforce_oversized && status.is_success() && child_model_stamp(engine).is_some();
    // JSON-fence normalization (deliverable-side): a `response_format`
    // JSON demand on a lane without decoder-level grammar still comes
    // back markdown-fenced - strip the whole-content fence in the
    // buffered branch so the contract "content parses as JSON" holds on
    // every lane. `gbnf` demands never fence (decoder-constrained) and
    // stay out of this path. Plain chat fences are PRESERVED - the
    // demand is what licenses the strip.
    let json_fence = !sse
        && !enforce_oversized
        && status.is_success()
        && is_chat_path(path_query)
        && matches!(
            structured_output_kind(parsed.as_ref()),
            Some("json_schema" | "json_object")
        );
    // Recipe lane (chat surface over the raw completion child): the
    // dialect swap happens gateway-side, so a SUCCESSFUL non-stream
    // recipe response ALWAYS rides the buffered branch - streaming raw
    // completion bytes to a chat caller is silent dialect corruption.
    // Child errors keep their own body and status verbatim (the error
    // dialect is shape-neutral; adapting it would mask the teaching).
    // A declared-over-cap body is refused loudly rather than read:
    // the cap bounds the read, never the contract.
    if recipe.is_some() && !sse && status.is_success() && enforce_oversized {
        if let Some(s) = sniffer.take() {
            s.finish(&state.keys);
        }
        drop(sf); // F31: Drop removes the singleflight entry
        return openai_error(
            502,
            "recipe lane: raw completion body exceeds enforce cap; refusing dialect swap",
        );
    }
    if sentinel_active
        || want_choice_verify
        || (suppress_think && !sse)
        || (restamp && !sse)
        || json_fence
        || enrich_error
        || teach_pool
        || (recipe.is_some() && !sse && status.is_success())
    {
        let ctx = if sentinel_active {
            let (ctx, warnings) =
                sentinel::request_ctx(state, lane_route, model, &body_snapshot, trace.clone(), sse);
            if !warnings.is_empty() {
                builder = builder.header("x-blazar-warnings", warnings.join(","));
            }
            Some(ctx)
        } else {
            None
        };
        // The think-suppress buffered path takes requests the streaming
        // path previously served - those got a sentinel observation
        // (records + precheck warning header). Preserve that contract:
        // begin the same observation here, feed it the RAW engine bytes
        // (detections judge engine truth, not the suppressed view), and
        // let the feed's Drop finalize the record. Only fires when THIS
        // path's disjunct is the trigger - n-verify and sentinel-active
        // requests keep their pre-existing observation behavior.
        let mut suppress_feed = if suppress_think && !sse && !sentinel_active && !want_choice_verify
        {
            let (feed, warnings) = sentinel::begin_chat_observation(
                state,
                lane_route,
                model,
                &body_snapshot,
                trace.clone(),
                status.as_u16(),
                sse,
            );
            if !warnings.is_empty() {
                builder = builder.header("x-blazar-warnings", warnings.join(","));
            }
            Some(feed)
        } else {
            None
        };
        match resp.bytes().await {
            // F30: the buffered read failed - finish the sniffer (nothing
            // chargeable was generated) and release the single-flight
            // entry before returning; previously both leaked on this arm.
            Err(e) => {
                if let Some(s) = sniffer.take() {
                    s.finish(&state.keys);
                }
                drop(sf); // F31: Drop removes the singleflight entry
                return openai_error(502, &format!("engine body: {e}"));
            }
            Ok(buf) => {
                // Constraint teaching fires only on the signature+pin
                // pair (see constraint_chat_failure_text); every other
                // buffered error body relays byte-identical through the
                // same return path below.
                let buf = if enrich_error {
                    teach_constraint_chat_failure(state, model, &buf).unwrap_or(buf)
                } else if teach_pool {
                    teach_context_pool_failure(state, model, &buf).unwrap_or(buf)
                } else {
                    buf
                };
                // Recipe lane: translate the child's raw completion body
                // into the chat dialect the caller speaks, then let every
                // downstream concern (n-verify, sentinel, sniffing,
                // telemetry, metadata, restamp, fence) operate on the
                // caller-dialect bytes - the same posture as the ollama
                // recipe lane. A body that does not round-trip fails
                // CLOSED: the alternative (serving raw dialect to a chat
                // caller) is silent corruption.
                let buf = match &recipe {
                    Some(lane) => {
                        let adapted = serde_json::from_slice::<serde_json::Value>(&buf)
                            .map_err(|e| format!("unparseable completion body: {e}"))
                            .and_then(|raw| {
                                serde_json::to_vec(&crate::prompt_recipe::raw_json_to_chat_stamped(
                                    &raw,
                                    &lane.tool_names,
                                    &lane.stamp,
                                ))
                                .map_err(|e| format!("reserialize failed: {e}"))
                            });
                        match adapted {
                            Ok(b) => axum::body::Bytes::from(b),
                            Err(why) => {
                                settle_buffered_sniff(
                                    sniffer.take(),
                                    budget_lease.take(),
                                    &[],
                                    &state.keys,
                                );
                                drop(sf); // F31: Drop removes the singleflight entry
                                return openai_error(502, &format!("recipe lane: {why}"));
                            }
                        }
                    }
                    None => buf,
                };
                if let Some(n) = n_asked {
                    if buf.len() > sentinel::ENFORCE_BODY_CAP {
                        tracing::warn!(
                            target: "blazar::proxy",
                            "n-verify skipped: body {} bytes exceeds cap",
                            buf.len()
                        );
                    } else {
                        let returned = serde_json::from_slice::<serde_json::Value>(&buf)
                            .ok()
                            .and_then(|v| {
                                v.get("choices")
                                    .and_then(|c| c.as_array())
                                    .map(|a| a.len() as u64)
                            });
                        match returned {
                            Some(m) if m == n => {}
                            Some(m) => {
                                // Tokens were generated for the choices
                                // that DID come back - charge before
                                // failing (F30 pattern).
                                settle_buffered_sniff(
                                    sniffer.take(),
                                    budget_lease.take(),
                                    &buf,
                                    &state.keys,
                                );
                                drop(sf); // F31: Drop removes the singleflight entry
                                return openai_error(
                                    502,
                                    &format!(
                                        "asked n={n} choices, engine returned {m} \
                                         - lane ignored n; report this, do not retry blindly"
                                    ),
                                );
                            }
                            None => tracing::warn!(
                                target: "blazar::proxy",
                                "n-verify skipped: response is not JSON with a choices array"
                            ),
                        }
                    }
                }
                if buf.len() > sentinel::ENFORCE_BODY_CAP {
                    if let Some(c) = ctx.as_ref() {
                        tracing::warn!(
                            target: "blazar::sentinel",
                            trace = %c.trace,
                            "enforce skipped: body {} bytes exceeds cap",
                            buf.len()
                        );
                    }
                } else if let Some(c) = ctx.as_ref() {
                    let hard = state.sentinel.judge(c, &buf, status.as_u16());
                    if !hard.is_empty() {
                        let detail = hard
                            .iter()
                            .map(|d| format!("[{}] {}", d.code.as_str(), d.detail))
                            .collect::<Vec<_>>()
                            .join("; ");
                        // F30: a fully-generated enforce-rejected response
                        // still consumed child tokens - charge the key's
                        // budgets and release the single-flight entry.
                        settle_buffered_sniff(
                            sniffer.take(),
                            budget_lease.take(),
                            &buf,
                            &state.keys,
                        );
                        drop(sf); // F31: Drop removes the singleflight entry
                        return openai_error(422, &format!("sentinel enforce: {detail}"));
                    }
                }
                // Pass (or oversize passthrough): re-emit the buffered body
                // with the original headers; the guard chain keeps
                // in-flight accounting for the send.
                settle_buffered_sniff(sniffer.take(), budget_lease.take(), &buf, &state.keys);
                // R6: buffered non-stream chat - classify from the exact
                // JSON (no substring heuristics on this path).
                record_buffered_chat(&state.obs, model, &buf, began.elapsed().as_secs_f64());
                // Metadata cards: the one buffered site where the full
                // completion body and the original request parse are in
                // hand - persist the id->metadata card when the caller
                // tagged the create.
                if path_query.starts_with("/v1/chat/completions") {
                    crate::metadata_card::persist_from_response(
                        state,
                        model,
                        parsed.as_ref(),
                        &buf,
                    );
                }
                if let Some(feed) = suppress_feed.take() {
                    // RAW engine bytes (pre-suppression): sentinel
                    // detections judge what the engine actually returned.
                    // Drop finalizes the record (sends End).
                    feed.bytes(buf.clone());
                }
                drop(sf); // F31: Drop removes the singleflight entry
                // Same contract as the ollama lanes: when the caller did not
                // ask for thinking, strip raw <think> blocks before the body
                // reaches the client. Parse failure fails open (original body).
                let buf = finalize_buffered_body(
                    &buf,
                    suppress_think,
                    restamp,
                    json_fence,
                    &caller_model,
                );
                let stream = futures::stream::once(async move { Ok::<_, std::io::Error>(buf) })
                    .chain(futures::stream::unfold(guard_slot, |slot| async move {
                        slot.finish();
                        None
                    }));
                return builder
                    .body(Body::from_stream(stream))
                    .unwrap_or_else(|e| openai_error(500, &format!("proxy body: {e}")));
            }
        }
    }
    let (sentinel_feed, sentinel_warnings) = if is_chat_route(path_query) {
        sentinel::begin_chat_observation(
            state,
            lane_route,
            model,
            &body_snapshot,
            trace,
            status.as_u16(),
            sse,
        )
    } else {
        (sentinel::SentinelFeed::inert(), Vec::new())
    };
    if !sentinel_warnings.is_empty() {
        builder = builder.header("x-blazar-warnings", sentinel_warnings.join(","));
    }
    // Evidence loop: measure TTFT (first body byte) and inter-chunk cadence
    // for this generation. Observing is infallible (atomics only); the
    // stream's data/errors pass through untouched. The in-flight guard
    // chain below still owns the body lifetime.
    let start = std::time::Instant::now();
    let mut first_chunk = true;
    let mut last_chunk = start;
    let hist_state = std::sync::Arc::clone(state);
    let sniffer_finisher = std::sync::Arc::new(std::sync::Mutex::new(FinishSniffer(
        sniffer,
        Arc::clone(&state.keys),
        budget_lease,
        service_stamp,
    )));
    let cache_tap = std::sync::Arc::new(CacheTap::new());
    let tap_map = std::sync::Arc::clone(&cache_tap);
    let first_ns = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let tap_first = std::sync::Arc::clone(&first_ns);
    let cache_finisher = std::sync::Arc::new(CacheObsFinisher {
        tap: cache_tap,
        obs: std::sync::Arc::clone(&state.obs),
        first_ns,
        chat: is_chat_route(path_query),
        model: model.to_string(),
    });
    let model_owned = model.to_string();
    let path_owned = path_query.to_string();
    // SSE counterpart of the buffered suppressor above: take think
    // blocks out of delta frames - the OpenAI plane re-lands them as
    // `delta.reasoning_content` (the splitter's reasoning half) instead
    // of vanishing them - while leaving accounting (sentinel/taps/
    // sniffer) fed with the raw upstream bytes. Shared cell so the
    // flush unfold below can drain any tail the child left
    // un-terminated.
    let think_filter_cell = std::sync::Arc::new(std::sync::Mutex::new(if suppress_think && sse {
        Some(crate::translate::SseThinkFilter::new())
    } else {
        None
    }));
    let think_filter_stream = std::sync::Arc::clone(&think_filter_cell);
    // SSE counterpart of the buffered model re-stamp above: per-frame
    // rewrite of the child's echoed id back to the caller's spelling.
    // Held separately from the think filter - each fires on its own
    // lanes (thinking-asked streams still restamp).
    let restamp_cell = std::sync::Arc::new(std::sync::Mutex::new(if restamp && sse {
        Some(crate::translate::SseRestamper::new(caller_model))
    } else {
        None
    }));
    let restamp_stream = std::sync::Arc::clone(&restamp_cell);
    // Recipe lane: adapt the child's raw completion SSE into chat SSE
    // BEFORE the evidence loop - sentinel/taps/sniffer/think-filter/
    // restamper all observe the caller-dialect frames, the same
    // posture as the ollama recipe lane (which feeds its adapted chat
    // value to the sentinel). reqwest errors map to io::Error for the
    // adapter's Item contract; the truncated-stream discipline below
    // emits the same legal-close terminal frames. SSE only: a
    // non-stream body reaching this path is a child error passing
    // through verbatim (error dialect is shape-neutral - adapting it
    // would mask the teaching).
    let upstream = {
        let raw = resp
            .bytes_stream()
            .map(|r| r.map_err(|e| std::io::Error::other(e.to_string())));
        match recipe.filter(|_| sse) {
            Some(lane) => Box::pin(crate::prompt_recipe::raw_sse_to_chat_sse_stamped(
                raw,
                lane.tool_names,
                lane.stamp,
            ))
                as std::pin::Pin<
                    Box<dyn futures::Stream<Item = std::io::Result<axum::body::Bytes>> + Send>,
                >,
            None => Box::pin(raw)
                as std::pin::Pin<
                    Box<dyn futures::Stream<Item = std::io::Result<axum::body::Bytes>> + Send>,
                >,
        }
    };
    // Preemption, body phase: bytes pass straight through; while none
    // has passed a cancel swaps in the replay (the plan excludes recipe
    // lanes, so a replayed upstream is the plain child stream).
    let upstream = match (replay.as_ref(), preempt_ticket) {
        (Some(plan), Some(ticket)) => {
            let cell = guard_cell.expect("a replay plan always carries a shared guard slot");
            Box::pin(crate::preempt::Preemptable::new(
                std::sync::Arc::clone(plan),
                ticket,
                cell,
                upstream,
            ))
                as std::pin::Pin<
                    Box<dyn futures::Stream<Item = std::io::Result<axum::body::Bytes>> + Send>,
                >
        }
        _ => upstream,
    };
    let stream = upstream.flat_map(move |r| {
        match r {
            Ok(bytes) => {
                let now = std::time::Instant::now();
                if first_chunk {
                    hist_state.ttft.observe_secs((now - start).as_secs_f64());
                    tap_first.store(
                        u64::try_from((now - began).as_nanos()).unwrap_or(u64::MAX),
                        std::sync::atomic::Ordering::Relaxed,
                    );
                    first_chunk = false;
                } else {
                    hist_state
                        .tpot
                        .observe_secs((now - last_chunk).as_secs_f64());
                }
                last_chunk = now;
                sentinel_feed.bytes(bytes.clone());
                tap_map.push(bytes.as_ref());
                if let Some(s) = sniffer_finisher.lock().expect("sniffer").0.as_mut() {
                    s.push(bytes.as_ref());
                }
                let bytes = match think_filter_stream.lock().expect("think filter").as_mut() {
                    Some(f) => axum::body::Bytes::from(f.feed(&bytes)),
                    None => bytes,
                };
                let bytes = match restamp_stream.lock().expect("model restamper").as_mut() {
                    Some(f) => axum::body::Bytes::from(f.feed(&bytes)),
                    None => bytes,
                };
                futures::stream::iter(vec![Ok(bytes)])
            }
            // Mid-body upstream failure (sentinel-evicted wedged child,
            // conn churn, respawn race): once headers are committed the
            // only legal SSE close is a semantic one - an Err item here
            // aborts the HTTP body and the client eats a protocol error
            // instead of a readable terminal event.
            Err(e) => {
                tracing::warn!(
                    model = model_owned.as_str(),
                    "proxy {path_owned}: upstream body failed: {e:#}",
                );
                if sse {
                    let frame = serde_json::json!({
                        "error": {
                            "code": "stream_truncated",
                            "message": e.to_string(),
                        }
                    });
                    futures::stream::iter(vec![
                        Ok(axum::body::Bytes::from(format!("data: {frame}\n\n"))),
                        Ok(axum::body::Bytes::from_static(b"data: [DONE]\n\n")),
                    ])
                } else {
                    futures::stream::iter(vec![Err(std::io::Error::other(e.to_string()))])
                }
            }
        }
    });
    // Flush any tail the think filter still holds (child ended the body
    // without a `data: [DONE]` line); finish() is a drain, so a second
    // poll returns empty and the unfold terminates.
    let stream = stream.chain(futures::stream::unfold(
        think_filter_cell,
        |cell| async move {
            let tail = match cell.lock().expect("think filter").as_mut() {
                Some(f) => f.finish(),
                None => Vec::new(),
            };
            if tail.is_empty() {
                None
            } else {
                Some((Ok::<_, std::io::Error>(axum::body::Bytes::from(tail)), cell))
            }
        },
    ));
    // Flush any incomplete line the model restamper still holds (child
    // ended the body mid-frame): ships verbatim.
    let stream = stream.chain(futures::stream::unfold(restamp_cell, |cell| async move {
        let tail = match cell.lock().expect("model restamper").as_mut() {
            Some(f) => f.finish(),
            None => Vec::new(),
        };
        if tail.is_empty() {
            None
        } else {
            Some((Ok::<_, std::io::Error>(axum::body::Bytes::from(tail)), cell))
        }
    }));
    // Hold in-flight accounting for the body's lifetime: the guard drops
    // when the client drains (or aborts) the stream.
    let stream = stream.chain(futures::stream::unfold(
        (guard_slot, sf, cache_finisher),
        move |(slot, sf, cache_finisher)| {
            async move {
                slot.finish(); // in-flight lease of the current attempt
                drop(cache_finisher); // classify at stream end (or abort)
                drop(sf); // F31: Drop releases singleflight at stream end or abort
                None
            }
        },
    ));
    builder
        .body(Body::from_stream(stream))
        .unwrap_or_else(|e| openai_error(500, &format!("proxy body: {e}")))
}

/// Single-flight token: held from child-call to response-stream end
/// (FIX2 - the guard rides the SAME drop chain as the in-flight guard,
/// so clean drains, client aborts, and early errors all release it).
pub struct SingleFlight {
    key: u64,
    map: std::sync::Arc<
        std::sync::Mutex<std::collections::HashMap<u64, std::sync::Arc<tokio::sync::Mutex<()>>>>,
    >,
    _guard: tokio::sync::OwnedMutexGuard<()>,
}

/// Result of the pre-admission single-flight phase (see
/// `sf_gate_before_admission`). Handed straight to `proxy_request`,
/// which skips its internal acquire for `Held`/`TimedOut` - re-locking
/// the same entry from the same task would deadlock (tokio mutexes are
/// not reentrant), and a timed-out waiter must not pay a second 5s.
pub enum SfGate {
    /// Not eligible (config off / non-chat route / stream / oversized
    /// body): `proxy_request`'s legacy internal block stays the owner.
    Ineligible,
    /// Adaptive direct round: the adaptive controller owns admission and
    /// deliberately does not coalesce its distinct internal model calls.
    AdaptiveDirect,
    /// Waited (bounded) and now holding the single-flight: the caller
    /// may proceed to slot admission; duplicates coalesce behind this.
    Held(SingleFlight),
    /// Eligible but the bounded wait expired while the leader was still
    /// generating: proceed uncoalesced, exactly as the legacy in-function
    /// path does after its own 5s timeout.
    TimedOut,
}

/// Single-flight BEFORE slot admission: the bounded coalescing wait
/// runs while the caller holds NO `InFlightGuard`, so identical
/// duplicates do not occupy gateway slots (`in_flight` capacity, queue
/// headroom) while merely waiting for the leader. Eligibility mirrors
/// `proxy_request`'s internal block exactly - same route check, size
/// cap, stream bit, and key material - so the two phases always agree
/// on ownership. The key folds the pre-mutation body here (the handler
/// runs before `apply_child_request_mutations`); the
/// legacy block folds the post-mutation body. Twins hashing identically
/// within their own phase is what matters - the two key spaces never
/// mix for one request because `Held`/`TimedOut` bypass the internal
/// acquire.
pub(crate) async fn sf_gate_before_admission(
    state: &Arc<AppState>,
    model: &str,
    path_query: &str,
    body: &[u8],
    parsed: Option<&serde_json::Value>,
) -> SfGate {
    if !(state.cfg().singleflight && is_chat_route(path_query) && body.len() <= 32 * 1024) {
        return SfGate::Ineligible;
    }
    let asks_stream = parsed
        .and_then(|v| v.get("stream").and_then(serde_json::Value::as_bool))
        .unwrap_or(false);
    if asks_stream {
        return SfGate::Ineligible;
    }
    let key = sentinel::singleflight_key(model, body, false);
    let lock = {
        let mut map = state
            .singleflight
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if map.len() > 256 {
            map.clear(); // bounded; a cleared key elects a new leader
        }
        std::sync::Arc::clone(
            map.entry(key)
                .or_insert_with(|| std::sync::Arc::new(tokio::sync::Mutex::new(()))),
        )
    };
    match tokio::time::timeout(std::time::Duration::from_secs(5), lock.lock_owned()).await {
        Ok(guard) => SfGate::Held(SingleFlight {
            key,
            map: std::sync::Arc::clone(&state.singleflight),
            _guard: guard,
        }),
        Err(_) => SfGate::TimedOut,
    }
}

// F31: Drop-safe release - client aborts drop the unfold future before
// any explicit cleanup ran, leaking the map entry until the 256-clear.
impl Drop for SingleFlight {
    fn drop(&mut self) {
        self.map
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&self.key);
    }
}

/// Chat-family routes the sentinel observes (the only ones whose
/// semantics the current detection set understands).
pub(crate) fn is_chat_route(path_query: &str) -> bool {
    let p = path_query.split('?').next().unwrap_or(path_query);
    p.ends_with("/chat/completions") || p.ends_with("/completions") || p.ends_with("/responses")
}

/// `OpenAI` `n` (choices per request) upper bound - cost scales with n,
/// so one request must not fan into an unbounded bill.
pub(crate) const MAX_N_CHOICES: u64 = 8;

/// Routes that accept `OpenAI`'s `n` parameter: the completions family.
/// `/v1/responses` uses `best_of` instead (judged N->1, different knob).
fn accepts_n(path_query: &str) -> bool {
    let p = path_query.split('?').next().unwrap_or(path_query);
    p.ends_with("/chat/completions") || p.ends_with("/completions")
}

/// Strict `n` extraction for the completions family: absent/null ->
/// `Ok(None)` (`OpenAI` default n=1), integer `1..=MAX_N_CHOICES` ->
/// `Ok(Some(n))`, anything else -> `Err(teaching)`. Strictness is the
/// contract: a `"n": 2.0` that silently meant one choice would be a
/// quiet capability lie. Pure; unit-pinned.
pub(crate) fn requested_choices(
    path_query: &str,
    body: &serde_json::Value,
) -> Result<Option<u64>, String> {
    if !accepts_n(path_query) {
        return Ok(None);
    }
    match body.get("n") {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(v) if v.is_u64() => {
            let n = v.as_u64().unwrap_or_default();
            if (1..=MAX_N_CHOICES).contains(&n) {
                Ok(Some(n))
            } else {
                Err(format!(
                    "n must be an integer in 1..={MAX_N_CHOICES} (generation cost scales with n), got {n}"
                ))
            }
        }
        Some(v) => Err(format!(
            "n must be an integer in 1..={MAX_N_CHOICES}, got {v}"
        )),
    }
}

/// Additive `stream_options.include_usage = true` on /v1 chat STREAM
/// requests (R6): the final usage chunk is what the gateway's warm/cold
/// cache classification reads. Never touches non-stream requests, other
/// routes, or bodies that already opted in; any parse/serialize failure
/// returns the original bytes untouched (the child remains the judge).
/// mistral.rs children register models under derived ids ("default" +
/// the staging dir path - verified against v0.9.3), not Blazar names;
/// their CLI has no `--alias` equivalent. The gateway owns the facade,
/// Per-model serving resolution for sites that must answer BEFORE a
/// spawn exists (request translation + model listings). `tag` is the
/// engine row that WOULD serve this model right now - the routed lane's
/// tag, or the global active row's tag when manual mode (or a pin)
/// resolves to the global engine. `None` from the fn = store
/// unavailable; `tag: None` inside = nothing can serve this model.
pub(crate) struct LaneResolution {
    pub tag: Option<String>,
    pub kind: blazar_core::engine_kind::EngineKind,
}

/// Kind of the engine the router will use for `model` - the ROUTED lane,
/// not the global active row: since auto-routing the active tag is a
/// coincidence for anything but manual mode, so surface gates keyed on it
/// (llama-only endpoints, slot checkpoints) wrongly 400 models that route
/// to a llamacpp child. Unknown model: the global active kind (`None`
/// when no engines, mirroring the old gate-skip). Err lanes resolve to
/// the global kind inside [`resolve_serving`] - the spawn delivers the
/// real teaching error.
/// Per-lane ceiling on `OpenAI` `n` (choices per request). The plane-wide
/// contract is `1..=MAX_N_CHOICES`, but the serving engine may cap lower:
/// llama-server accepts `n <= 2` (live-probed on b11339 and b11344).
/// Lanes not yet probed keep the plane-wide ceiling so this never
/// under-promises what a lane will do.
pub(crate) fn lane_max_n(kind: blazar_core::engine_kind::EngineKind) -> u64 {
    use blazar_core::engine_kind::EngineKind;
    match kind {
        EngineKind::LlamaCpp => 2,
        _ => MAX_N_CHOICES,
    }
}

pub(crate) fn routed_kind_for(
    state: &Arc<AppState>,
    model: &str,
) -> Option<blazar_core::engine_kind::EngineKind> {
    // Ladder-resolve: gate callers feed the raw request name, and the
    // tags-rendered alias must pick the model's real lane (falling to
    // the global kind on a resolvable miss silently mis-gates).
    // A store that cannot answer reads as "no gate" here: the lane's
    // own error then decides, and the failure is counted and logged.
    let row = state.read_store_or_absent("models.resolve", |s| {
        resolve_model_checked(s, model).map(ModelResolution::found)
    })?;
    resolve_serving(state, model, &row.path)
        .map(|lane| lane.kind)
        .or_else(|| {
            state
                .read_store_or_absent("engines.active", blazar_core::Store::active_engine)
                .map(|e| e.kind)
        })
}

pub(crate) fn resolve_serving(
    state: &Arc<AppState>,
    model_name: &str,
    model_path: &str,
) -> Option<LaneResolution> {
    // A store that cannot answer means "nothing can serve" (the spawn
    // path delivers the teaching error) - never a default lane picked
    // from an engine list that merely failed to load.
    let view = state.engine_view()?;
    resolve_serving_with(state, &view, model_name, model_path)
}

/// [`resolve_serving`] against an already decoded engine view: callers
/// that resolve many models (listings) decode the rows once.
pub(crate) fn resolve_serving_with(
    state: &Arc<AppState>,
    view: &blazar_runtime::EngineView,
    model_name: &str,
    model_path: &str,
) -> Option<LaneResolution> {
    use blazar_core::engine_kind::{self, EngineKind};
    // Names arriving from the header-extension gates may be the
    // tags-rendered alias (`m1:q4_k_m`) rather than the store key -
    // canonicalize through the shared ladder so overlays, arch probes,
    // and quant signals key on the same name the spawn will use.
    let canonical = state
        .read_store_or_absent("models.resolve", |s| {
            resolve_model_checked(s, model_name).map(ModelResolution::found)
        })
        .map_or_else(|| model_name.to_string(), |r| r.name);
    let overlay = state.cfg().overlay_for(&canonical);
    state.read_store_or_absent("routing.resolve_lane", |s| {
        fn lane(
            s: &blazar_core::Store,
            state: &AppState,
            view: &blazar_runtime::EngineView,
            model_path: &str,
            canonical: &str,
            overlay: &blazar_core::config::ModelOverride,
        ) -> blazar_core::CoreResult<Option<LaneResolution>> {
            // Lane classes, kinds and the global row come from the
            // decoded view (fork provenance included: core
            // `serving_lane` prefers mainstream builds for overlapping
            // formats); only the model row is read per call.
            let model_row = s.get_model(canonical)?;
            let arch = model_row.as_ref().and_then(|r| r.arch.clone());
            // Capability-rescue preview: when the picked lane provably
            // cannot load the model's GGUF arch and another installed
            // lane advertises it, spawn re-routes after one bounded
            // crash - predict that end-state lane here so listings and
            // routing can never disagree. Never fires under a user pin
            // (the spawn rescue has the same gate) or when the picked
            // lane's arch set is unknown (honest unknown).
            let rescue_preview = |tag: &str, kind: EngineKind| -> Option<String> {
                view.rescue_lane(arch.as_deref(), overlay.engine.as_deref(), tag, kind)
            };
            let shape = engine_kind::FormatShape {
                diffusion: model_row
                    .as_ref()
                    .is_some_and(blazar_core::ModelRow::has_component_set),
                // The three detection signals collapse in detect(): the
                // MLX marker + dir gate is the same discriminator the
                // supervisor threads; keeps the router and this
                // rescue-path verdict on one axis.
                shards: engine_kind::ShardFormat::detect(
                    std::path::Path::new(model_path).is_dir(),
                    blazar_core::store::quantized_safetensors_signal(canonical, "", model_path),
                    model_row
                        .as_ref()
                        .is_some_and(blazar_core::ModelRow::is_mlx),
                    model_path.to_ascii_lowercase().ends_with(".litertlm"),
                ),
            };
            let global = view.global().map_or(EngineKind::LlamaCpp, |(_, kind)| kind);
            // Under the policy the spawn would apply for this model
            // (its own workload derives it when engine_routing.
            // workload_aware is on), so the predicted lane is the lane
            // that really spawns.
            let lane = engine_kind::serving_lane_for(
                s,
                &state.cfg().engine_routing,
                canonical,
                overlay.engine.as_deref(),
                shape,
                global,
                view.installed(),
                &view.tuning_affinity(overlay),
            );
            match lane {
                // Routed lane, its row is the answer, unless the
                // rescue preview sees a provably-unservable arch.
                Ok(Some((tag, kind))) => Ok(Some(LaneResolution {
                    tag: rescue_preview(&tag, kind).or(Some(tag)),
                    kind,
                })),
                // Manual mode (or a pin resolving to the global engine): the
                // GLOBAL engine serves - same contract the pre-routing
                // daemon-lifetime cache had (rescue preview applies here
                // too: spawn's re-route is not mode-gated).
                Ok(None) => {
                    let tag = view.global().and_then(|(tag, kind)| {
                        rescue_preview(tag, kind).or_else(|| Some(tag.to_string()))
                    });
                    Ok(Some(LaneResolution { tag, kind: global }))
                }
                // Nothing can serve (or a bad pin): no tag to advertise; the
                // spawn path delivers the teaching error on use.
                Err(_) => Ok(Some(LaneResolution {
                    tag: None,
                    kind: global,
                })),
            }
        }
        lane(s, state, view, model_path, &canonical, &overlay)
    })
}

/// Pre-spawn prediction of [`child_model_stamp`] for sites that mutate
/// the request BEFORE the engine exists (ollama chat translation).
/// Consults the SAME core `serving_lane` the supervisor routes by, so
/// the prediction and the actual spawn can never disagree - the
/// daemon-global kind cache this replaces was wrong under
/// `[engine_routing]` (routed mistral.rs children kept the caller's
/// model name and answered `model ... was not found`).
pub(crate) fn child_model_stamp_predicted(
    state: &Arc<AppState>,
    model_name: &str,
    model_path: &str,
) -> Option<String> {
    use blazar_core::engine_kind::EngineKind;
    // `tag: None` = nothing can serve (or a bad pin) - the spawn path
    // delivers the teaching error, so no rewrite fires; matching the
    // pre-refactor contract where every Err predicted "no rewrite".
    let lane = resolve_serving(state, model_name, model_path)?;
    lane.tag.as_ref()?;
    match lane.kind {
        EngineKind::MistralRs => Some("default".to_string()),
        EngineKind::Sglang => {
            // Router-mode variant requests ride the base child and name
            // the adapter through sglang's own `base:adapter` syntax.
            // The stem is used as spelled: this is a PRE-spawn
            // prediction (store rows are not re-read here); the
            // supervisor validates the adapter at ensure time.
            let (base, stem) = blazar_core::catalog::split_lora_suffix(model_name);
            match stem {
                Some(stem) => Some(format!(
                    "{}:{stem}",
                    blazar_core::engine_kind::sglang_child_model_name(base)
                )),
                None => Some(blazar_core::engine_kind::sglang_child_model_name(
                    model_name,
                )),
            }
        }
        // same mlx contract as `child_model_stamp` - the spawn-time
        // prediction must equal what the running child registers.
        EngineKind::Mlx => Some(model_path.to_string()),
        // vllm registers --served-model-name through the same core
        // sanitizer the argv uses (VllmEngine::vllm_argv), so the
        // pre-spawn prediction must mirror it exactly - vllm 404s any
        // body `model` that diverges from the registered name.
        EngineKind::Vllm => Some(blazar_core::engine_kind::sglang_child_model_name(
            model_name,
        )),
        _ => None,
    }
}

/// Stamp the child-facing model id into a request body. Never invents a
/// `model` field (absent stays absent - children judge bodies without
/// one). Returns whether the field actually changed, so composition
/// callers can keep byte-identical passthrough for untouched bodies.
pub(crate) fn set_child_model(v: &mut serde_json::Value, stamp: &str) -> bool {
    match v.get("model").and_then(serde_json::Value::as_str) {
        Some(current) if current == stamp => false,
        Some(_) => {
            v["model"] = serde_json::Value::String(stamp.to_string());
            true
        }
        None => false,
    }
}

/// llama.cpp variant ride stamp: the per-request `lora: [{id, scale}]`
/// completion-schema field that selects the adapter for THIS request
/// (every spawn-loaded adapter absent from the list deactivates for it).
/// Unlike the model stamp this INSERTS the field when missing - the
/// adapter only rides when the list rides the body - and is idempotent:
/// an identical list leaves the body byte-identical.
pub(crate) fn set_child_lora(v: &mut serde_json::Value, pairs: &[(i64, f64)]) -> bool {
    let list = serde_json::Value::Array(
        pairs
            .iter()
            .map(|(id, scale)| serde_json::json!({"id": id, "scale": scale}))
            .collect(),
    );
    if v.get("lora") == Some(&list) {
        return false;
    }
    v["lora"] = list;
    true
}

/// Think-dialect bridge for mistral.rs children (chat lane only).
/// mistral.rs reads TOP-LEVEL body fields - `enable_thinking` (bool) and
/// `reasoning_effort` (`off|low|medium|high|xhigh`) - and enables
/// thinking by DEFAULT when both are omitted; it does not read
/// `chat_template_kwargs`, so the gateway's kwargs dialect silently
/// no-ops there (upstream: docs.mistralrs.dev, `OpenAI` compatibility).
/// This bridge mirrors the kwargs think state into the top-level fields:
/// an explicit on-toggle becomes `enable_thinking: true`, an effort
/// request rides natively (kwargs copy stays for the template), and a
/// request with NO think controls gets the ollama-parity default-off
/// (`enable_thinking: false`) - the same teaching stance the other lanes
/// take against the reasoning-eats-the-budget spiral. Add-only: kwargs
/// and user fields are never removed. Returns whether `v` changed;
/// callers keep the body byte-identical when it does not.
pub(crate) fn normalize_think_in_value(kind: EngineKind, v: &mut serde_json::Value) -> bool {
    if kind != EngineKind::MistralRs || !v.is_object() {
        return false;
    }
    // Blazar's effort vocabulary is wider than mistral.rs's tiers; map
    // the out-of-range ends onto the nearest accepted level.
    let effort = v
        .get("reasoning_effort")
        .and_then(serde_json::Value::as_str)
        .map(str::to_string);
    let kwargs_on = v
        .pointer("/chat_template_kwargs/thinking")
        .and_then(serde_json::Value::as_bool)
        .or_else(|| {
            v.pointer("/chat_template_kwargs/enable_thinking")
                .and_then(serde_json::Value::as_bool)
        });
    let top_level = v
        .get("enable_thinking")
        .and_then(serde_json::Value::as_bool);
    let mut changed = false;
    if let Some(effort) = effort.filter(|e| !e.is_empty()) {
        let mapped = match effort.as_str() {
            "minimal" => "off".to_string(),
            "max" => "xhigh".to_string(),
            other => other.to_string(),
        };
        if v.get("enable_thinking").is_none() && kwargs_on != Some(false) {
            v["enable_thinking"] = serde_json::Value::Bool(true);
            changed = true;
        }
        if v["reasoning_effort"].as_str() != Some(mapped.as_str()) {
            v["reasoning_effort"] = serde_json::Value::String(mapped);
            changed = true;
        }
    } else if let Some(on) = kwargs_on.or(top_level) {
        // Explicit toggle in either dialect: make the native one agree.
        if top_level != Some(on) {
            v["enable_thinking"] = serde_json::Value::Bool(on);
            changed = true;
        }
    } else if top_level.is_none() {
        // No think controls at all: mistral.rs defaults thinking ON -
        // pin it OFF to match every other lane's default.
        v["enable_thinking"] = serde_json::Value::Bool(false);
        changed = true;
    }
    changed
}

/// Whether the child-facing path is the chat-completions lane (the only
/// surface whose think dialect is defined here; `/responses` keeps its
/// passthrough contract).
fn is_chat_path(path_query: &str) -> bool {
    path_query
        .split('?')
        .next()
        .unwrap_or(path_query)
        .ends_with("/v1/chat/completions")
}

/// The model string each child engine must see in request bodies.
/// mistral.rs derives /v1 model ids from the `-f` path (no --alias
/// equivalent); Blazar spawns one model per child, so their stable
/// `default` id is the unambiguous target. sglang parses `model:tail`
/// as ITS lora-suffix convention AND asserts at startup that the
/// registered `--served-model-name` carries no colon, so it must see
/// the sanitized registration name (argv and this stamp derive from
/// the same core `sglang_child_model_name`). vllm has no sglang-style
/// colon constraint but enforces registered-name equality, so it
/// rides the same sanitize-pair (`VllmEngine::vllm_argv` stamps the
/// identical value into --served-model-name). llamacpp is
/// indifferent (a single-model server answers any model string), so
/// the caller's own spelling survives for response-echo fidelity on
/// the raw passthrough lanes. `None` = no rewrite. Owned `String`
/// because the sglang/vllm stamps are derived, not borrowed from the
/// row.
pub(crate) fn child_model_stamp(engine: &EngineRef) -> Option<String> {
    use blazar_core::engine_kind::EngineKind;
    match engine.kind {
        EngineKind::MistralRs => Some("default".to_string()),
        // sglang treats the colon as its lora-suffix convention and vllm
        // enforces registered-name equality - both must see the SAME
        // sanitized value their argv stamp carries (the doc above).
        EngineKind::Sglang | EngineKind::Vllm => Some(
            blazar_core::engine_kind::sglang_child_model_name(&engine.name),
        ),
        // mlx_lm serves the model under its FULL path (it has no
        // --served-model-name flag, probe-verified) - anything else in
        // the body falls through to its HF-hub resolution and 401s.
        EngineKind::Mlx => Some(engine.model_path.clone()),
        _ => None,
    }
}

/// sglang variant stamp: a `model+adapter` request riding the base
/// child must NAME the adapter in the child's native `base:adapter`
/// model syntax - the engine's own per-request adapter selection; the
/// caller's `+stem` spelling selects nothing there. The registered
/// adapter name is the adapter path's file stem (see
/// `profile::push_sglang_loras`), resolved through the same matching the
/// supervisor's lane resolution accepts (file-name OR file-stem), so
/// every accepted spelling maps to the name the child registered.
/// `None` = not an sglang variant (the caller keeps the plain stamp).
pub(crate) fn sglang_variant_stamp(
    state: &Arc<AppState>,
    engine: &EngineRef,
    requested_model: Option<&str>,
) -> Option<String> {
    use blazar_core::engine_kind::EngineKind;
    if engine.kind != EngineKind::Sglang {
        return None;
    }
    let requested = requested_model?;
    let (base, stem) = blazar_core::catalog::split_lora_suffix(requested);
    let stem = stem?;
    // The base half may arrive in any spelling the resolver accepts
    // (tag alias, prefix); canonicalize before comparing to the
    // child's registered name so `m1:q4+ad` stamps `m1:ad`.
    let canonical = state.read_store_or_absent("models.resolve", |s| {
        resolve_model_checked(s, base).map(ModelResolution::found)
    });
    if canonical
        .as_ref()
        .is_some_and(|row| row.name != engine.name)
    {
        return None;
    }
    let rows = state.read_store_list_or_empty("loras.list", |s| s.list_loras(Some(&engine.name)));
    let registered = blazar_core::catalog::lora_registered_name(&rows, stem)?;
    Some(format!("{}:{registered}", engine.name))
}

/// llama.cpp LoRA-variant stamp: a `base+adapter` request resolved to a
/// resident llama.cpp child rides that child (see
/// `Supervisor::ensure_generation`), selecting the adapter per request
/// through the body field `lora: [{id, scale}]` - the engine addresses
/// adapters by argv index, and every adapter absent from the list
/// deactivates for that one request (completion-schema semantics).
/// The id is resolved from the child's own GET /lora-adapters answer -
/// the only authoritative mapping - and the scale is the store row's
/// (user intent), so the request sees exactly the dedicated variant
/// child's posture without a second weights load.
/// `None` = not a llama.cpp variant request (caller keeps the plain
/// stamp). `Some(Err)` = the ride cannot be honored - surface the
/// teaching; NEVER fall back silently to base weights (the
/// wrong-answer failure mode this stamp exists to prevent).
pub(crate) async fn llamacpp_variant_lora(
    state: &Arc<AppState>,
    engine: &EngineRef,
    requested_model: Option<&str>,
) -> Option<Result<Vec<(i64, f64)>, String>> {
    use blazar_core::engine_kind::EngineKind;
    if engine.kind != EngineKind::LlamaCpp {
        return None;
    }
    let requested = requested_model?;
    let (base, stem) = blazar_core::catalog::split_lora_suffix(requested);
    let stem = stem?;
    // The base half may arrive in any spelling the resolver accepts;
    // canonicalize before comparing to the child's registered name so
    // `m1:q4+ad` rides the `m1` child.
    let canonical = state.read_store_or_absent("models.resolve", |s| {
        resolve_model_checked(s, base).map(ModelResolution::found)
    });
    if canonical
        .as_ref()
        .is_some_and(|row| row.name != engine.name)
    {
        return None;
    }
    let rows = state.read_store_list_or_empty("loras.list", |s| s.list_loras(Some(&engine.name)));
    let registered = blazar_core::catalog::lora_registered_name(&rows, stem)?;
    let row = rows.iter().find(|l| {
        let p = std::path::Path::new(&l.path);
        let registered = std::ffi::OsStr::new(registered.as_str());
        p.file_name().is_some_and(|s| s == registered)
            || p.file_stem().is_some_and(|s| s == registered)
    })?;
    let url = format!("{}/lora-adapters", child_base(&engine.endpoint));
    let client = crate::state::child_client(state, &engine.endpoint);
    let resp = match child_auth(
        client.get(&url).timeout(std::time::Duration::from_secs(10)),
        engine,
    )
    .send()
    .await
    {
        Ok(r) => r,
        Err(e) => {
            return Some(Err(format!(
                "variant ride check failed: child {url} unreachable: {e}"
            )));
        }
    };
    if !resp.status().is_success() {
        return Some(Err(format!(
            "variant ride check failed: child answered {} from GET /lora-adapters",
            resp.status()
        )));
    }
    let adapters = resp.json::<serde_json::Value>().await.ok()?;
    let hit = adapters.as_array()?.iter().find_map(|e| {
        // b11982+ GET /lora-adapters entries key the file as "path"
        // (older builds said "name"); accept both.
        let loaded = e
            .get("path")
            .or_else(|| e.get("name"))
            .and_then(serde_json::Value::as_str)?;
        let id = e.get("id")?.as_i64()?;
        (loaded == row.path).then_some(id)
    });
    if let Some(id) = hit {
        return Some(Ok(vec![(id, row.scale)]));
    }
    // Name the observed set so a drifted spawn reads as a mis-loaded
    // child, not a phantom adapter (first three entries, basenames
    // only - never a wall of paths).
    let observed = adapters.as_array().map_or_else(
        || "<unparseable>".to_string(),
        |entries| {
            let parts: Vec<String> = entries
                .iter()
                .take(3)
                .filter_map(|e| {
                    let p = e.get("path").or_else(|| e.get("name"))?.as_str()?;
                    let id = e.get("id")?.as_i64()?;
                    Some(format!(
                        "{id}:{}",
                        std::path::Path::new(p)
                            .file_name()
                            .map_or_else(|| p.to_string(), |n| n.to_string_lossy().into_owned())
                    ))
                })
                .collect();
            let suffix = entries.len().saturating_sub(3);
            let more = if suffix > 0 {
                format!(" +{suffix} more")
            } else {
                String::new()
            };
            format!("[{}{more}]", parts.join(", "))
        },
    );
    Some(Err(format!(
        "adapter {registered} is not loaded on the resident child (spawn loaded a \
         different set: {observed}) - `blazar stop {base}` then re-request respawns \
         with the current store rows"
    )))
}

/// Per-engine child stamp with the sglang LoRA-variant override folded
/// in - the single derivation every direct-stamp callsite should use:
/// a `base+adapter` request on the sglang lane stamps the engine's
/// native `base:adapter` form, everything else keeps the plain stamp.
pub(crate) fn child_model_stamp_for(
    state: &Arc<AppState>,
    engine: &EngineRef,
    requested_model: Option<&str>,
) -> Option<String> {
    sglang_variant_stamp(state, engine, requested_model).or_else(|| child_model_stamp(engine))
}

/// One parse, one `Value`, one serialization for ALL child-boundary body
/// mutations, in order: `R6` `include_usage` forcing (chat streams), the
/// per-engine model stamp (`child_model_stamp`), and the mistral.rs
/// think bridge. `parsed` = the request body pre-parsed by the hot lane;
/// `None` = caller had no parse (fallback lanes parse here). Bodies that
/// need no change - or cannot be parsed - return byte-identical
/// (fail-open: the child reports its own error). This composition
/// replaced a chain of per-mutator wrappers that each re-serialized from
/// the ORIGINAL parse, silently dropping every earlier mutation
/// (mistral.rs chats lost their `default` model stamp whenever the think
/// bridge fired, and stamped lanes lost `include_usage`).
/// Plain-stamp convenience wrapper - test-call sites and any lane
/// without a variant stamp to thread.
#[cfg(test)]
pub(crate) fn apply_child_request_mutations(
    engine: &EngineRef,
    path_query: &str,
    body: axum::body::Bytes,
    parsed: Option<&serde_json::Value>,
) -> axum::body::Bytes {
    apply_child_request_mutations_stamped(engine, path_query, body, parsed, None, None)
}

/// [`apply_child_request_mutations`] with explicit stamp overrides: the
/// hot proxy lanes pass the sglang LoRA-variant colon stamp (see
/// [`sglang_variant_stamp`]) and the llama.cpp per-request adapter list
/// (see [`llamacpp_variant_lora`]) here; `None` keeps the plain
/// per-engine stamp / no adapter field.
pub(crate) fn apply_child_request_mutations_stamped(
    engine: &EngineRef,
    path_query: &str,
    body: axum::body::Bytes,
    parsed: Option<&serde_json::Value>,
    variant_stamp: Option<&str>,
    lora_stamp: Option<&[(i64, f64)]>,
) -> axum::body::Bytes {
    let path = path_query.split('?').next().unwrap_or(path_query);
    let usage_lane = path.ends_with("/chat/completions");
    let think_lane = engine.kind == EngineKind::MistralRs && is_chat_path(path_query);
    let stamp = variant_stamp
        .map(str::to_string)
        .or_else(|| child_model_stamp(engine));
    if body.is_empty() || !(usage_lane || think_lane || stamp.is_some() || lora_stamp.is_some()) {
        return body;
    }
    // Decide before cloning: the deep `Value` clone is only worth its
    // cost when some mutator will actually fire. Checking the change
    // predicates on the borrowed parse keeps no-op bodies - plain
    // non-stream chats, already-conforming streams - byte-identical
    // without paying clone + re-serialization for nothing.
    let mut owned_parse: Option<serde_json::Value> = None;
    let v_ref: &serde_json::Value = match parsed {
        Some(v) => v,
        None => match serde_json::from_slice::<serde_json::Value>(&body) {
            Ok(v) => owned_parse.insert(v),
            Err(_) => return body, // fail-open: the child reports its own error
        },
    };
    let needed = (usage_lane
        && (include_usage_needed(v_ref) || normalize_system_first_needed(v_ref)))
        || stamp.as_deref().is_some_and(|s| stamp_needed(v_ref, s))
        || lora_stamp.is_some_and(|p| lora_stamp_needed(v_ref, p))
        || (think_lane && normalize_think_needed(v_ref));
    if !needed {
        return body;
    }
    let mut v = match owned_parse {
        Some(v) => v,
        None => parsed.expect("parsed borrowed above").clone(),
    };
    let mut changed = false;
    if usage_lane {
        changed |= include_usage_in_value(&mut v);
        changed |= normalize_system_first_in_value(&mut v);
    }
    if let Some(stamp) = stamp.as_deref() {
        changed |= set_child_model(&mut v, stamp);
    }
    if let Some(pairs) = lora_stamp {
        changed |= set_child_lora(&mut v, pairs);
    }
    if think_lane {
        changed |= normalize_think_in_value(engine.kind, &mut v);
    }
    if !changed {
        return body;
    }
    match serde_json::to_vec(&v) {
        Ok(bytes) => axum::body::Bytes::from(bytes),
        Err(_) => body,
    }
}

/// Read-only mirror of [`include_usage_in_value`]'s change decision -
/// keep the two in lockstep (the unit pins assert predicate and
/// mutator agree on the shared corpus).
fn include_usage_needed(v: &serde_json::Value) -> bool {
    v.get("stream").and_then(serde_json::Value::as_bool) == Some(true)
        && v.pointer("/stream_options/include_usage")
            .and_then(serde_json::Value::as_bool)
            != Some(true)
}

/// Read-only mirror of [`normalize_system_first_in_value`]'s change
/// decision: any non-empty plain-string system text with the list not
/// already conforming (zero texts, or exactly one text sitting first)
/// means the hoist/merge will rewrite the list.
fn normalize_system_first_needed(v: &serde_json::Value) -> bool {
    let Some(messages) = v.get("messages").and_then(serde_json::Value::as_array) else {
        return false;
    };
    let mut texts = 0usize;
    for m in messages {
        if !is_system_message(m) {
            continue;
        }
        match m.get("content").and_then(serde_json::Value::as_str) {
            Some(t) if !t.is_empty() => texts += 1,
            Some(_) => {}
            // Structured (or missing) system content poisons the merge -
            // the mutator leaves the list untouched.
            None => return false,
        }
    }
    !(texts == 0 || (texts == 1 && messages.first().is_some_and(is_system_message)))
}

/// Read-only mirror of [`set_child_model`]'s change decision.
fn stamp_needed(v: &serde_json::Value, stamp: &str) -> bool {
    match v.get("model").and_then(serde_json::Value::as_str) {
        Some(current) => current != stamp,
        None => false,
    }
}

/// Read-only mirror of [`set_child_lora`]'s change decision: the stamp
/// fires on ANY mismatch - wrong ids/scales, wrong length, wrong shape,
/// or the field missing entirely (it must be inserted).
fn lora_stamp_needed(v: &serde_json::Value, pairs: &[(i64, f64)]) -> bool {
    match v.get("lora") {
        Some(serde_json::Value::Array(arr)) if arr.len() == pairs.len() => {
            arr.iter().zip(pairs).any(|(e, (id, scale))| {
                e.get("id").and_then(serde_json::Value::as_i64) != Some(*id)
                    || e.get("scale").and_then(serde_json::Value::as_f64) != Some(*scale)
            })
        }
        _ => true,
    }
}

/// Read-only mirror of [`normalize_think_in_value`]'s change decision
/// for the mistral.rs think bridge.
fn normalize_think_needed(v: &serde_json::Value) -> bool {
    if !v.is_object() {
        return false;
    }
    let effort = v
        .get("reasoning_effort")
        .and_then(serde_json::Value::as_str)
        .map(str::to_string);
    let kwargs_on = v
        .pointer("/chat_template_kwargs/thinking")
        .and_then(serde_json::Value::as_bool)
        .or_else(|| {
            v.pointer("/chat_template_kwargs/enable_thinking")
                .and_then(serde_json::Value::as_bool)
        });
    let top_level = v
        .get("enable_thinking")
        .and_then(serde_json::Value::as_bool);
    if let Some(effort) = effort.filter(|e| !e.is_empty()) {
        let mapped = match effort.as_str() {
            "minimal" => "off",
            "max" => "xhigh",
            other => other,
        };
        (v.get("enable_thinking").is_none() && kwargs_on != Some(false))
            || v.get("reasoning_effort")
                .and_then(serde_json::Value::as_str)
                != Some(mapped)
    } else {
        match kwargs_on.or(top_level) {
            Some(on) => top_level != Some(on),
            None => true,
        }
    }
}

/// Value-level core of R6: force the final usage chunk on chat streams
/// so warm/cold classification has data - most clients never opt in.
/// Additive and spec-compliant (usage-only extra chunk; ollama lane
/// does the same in its translator). Legacy `/completions` and non-chat
/// routes never reach this core (path-gated by the caller). Returns
/// whether `v` changed.
fn include_usage_in_value(v: &mut serde_json::Value) -> bool {
    if v.get("stream").and_then(serde_json::Value::as_bool) != Some(true) {
        return false;
    }
    if v.pointer("/stream_options/include_usage")
        .and_then(serde_json::Value::as_bool)
        == Some(true)
    {
        return false;
    }
    v["stream_options"]["include_usage"] = serde_json::Value::Bool(true);
    true
}

/// Hoist `system` messages to the head of the chat list and merge them
/// into ONE leading system message (blocks joined by a blank line).
/// The OpenAI-compatible dialect permits system messages anywhere in
/// the list, but
/// many model chat templates (Qwen3-class) raise a Jinja exception for
/// a system message after the first position - agent harnesses
/// (opencode & friends) legitimately send mid-list system blocks, so
/// the gateway adapts the order at the engine boundary instead of
/// leaking the template error as a 500. Only plain-string contents
/// merge; any structured (multi-part) system content leaves the list
/// untouched (fail-open: the child reports its own error). Returns
/// whether `v` changed.
fn normalize_system_first_in_value(v: &mut serde_json::Value) -> bool {
    let Some(messages) = v
        .get_mut("messages")
        .and_then(serde_json::Value::as_array_mut)
    else {
        return false;
    };
    let system_texts: Vec<String> = messages
        .iter()
        .filter(|m| m.get("role").and_then(serde_json::Value::as_str) == Some("system"))
        .map(|m| m.get("content").and_then(serde_json::Value::as_str))
        .collect::<Option<Vec<_>>>()
        .map(|texts| {
            texts
                .into_iter()
                .filter(|t| !t.is_empty())
                .map(str::to_string)
                .collect::<Vec<String>>()
        })
        .unwrap_or_default();
    match system_texts.len() {
        0 => return false,
        1 if messages.first().is_some_and(is_system_message) => return false,
        _ => {}
    }
    messages.retain(|m| !is_system_message(m));
    messages.insert(
        0,
        serde_json::json!({"role": "system", "content": system_texts.join("\n\n")}),
    );
    true
}

fn is_system_message(m: &serde_json::Value) -> bool {
    m.get("role").and_then(serde_json::Value::as_str) == Some("system")
}

/// Which output constraint a request body carries, as the receipt
/// value for `x-blazar-structured-output`. `json_schema` and
/// `json_object` come from the `OpenAI` `response_format` field; `gbnf`
/// from a raw grammar (llama.cpp lane passthrough). `None` = the
/// request asked for no constraint (plain text is not a receipt).
#[must_use]
pub fn structured_output_kind(v: Option<&serde_json::Value>) -> Option<&'static str> {
    let v = v?;
    if let Some(t) = v
        .pointer("/response_format/type")
        .and_then(serde_json::Value::as_str)
    {
        match t {
            "json_schema" => return Some("json_schema"),
            "json_object" => return Some("json_object"),
            _ => {}
        }
    }
    if v.get("grammar")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|g| !g.is_empty())
    {
        return Some("gbnf");
    }
    None
}

/// Strip a WHOLE-CONTENT markdown fence (```` ```json ... ``` ````) down to
/// the fenced body. Only fires when the trimmed content both starts with
/// an opening fence (info string tolerated) and ends with a closing one -
/// prose-wrapped fences, unterminated fences, and fence-free strings come
/// back verbatim. `gbnf`-constrained lanes never need this (the decoder
/// cannot emit fences); `response_format` lanes without decoder-level
/// grammar (mlx, mistralrs native) decorate their JSON anyway.
#[must_use]
pub fn strip_json_fence(content: &str) -> &str {
    let t = content.trim();
    let Some(after_open) = t.strip_prefix("```") else {
        return content;
    };
    // Opening fence may carry an info string (`json`, `JSON`, ...) up to
    // the first newline; a fence with no newline treats the rest as body.
    let body = match after_open.find('\n') {
        Some(nl) => &after_open[nl + 1..],
        None => after_open,
    };
    let Some(body) = body.strip_suffix("```") else {
        return content;
    };
    body.trim()
}

/// Strip whole-content fences from every choice's `message.content` in a
/// chat-completion response - the deliverable-side normalization for a
/// request that demanded JSON via `response_format` (see
/// [`structured_output_kind`]). Returns whether anything changed so
/// callers skip a pointless re-serialization.
///
/// Models on grammar-less lanes decorate beyond the whole-content fence
/// the fast path handles: a fence followed by commentary ("Note: the
/// value above is..."), or prose introducing a fenced/raw object. For a
/// request that DEMANDED JSON the contract is "content parses as JSON",
/// so the fallback extracts the first balanced object/array span and
/// keeps it only when it parses - decorated garbage without any valid
/// JSON span ships verbatim (no silent invention).
pub fn normalize_json_fences(v: &mut serde_json::Value) -> bool {
    let Some(choices) = v
        .get_mut("choices")
        .and_then(serde_json::Value::as_array_mut)
    else {
        return false;
    };
    let mut touched = false;
    for choice in choices.iter_mut() {
        let Some(message) = choice.get_mut("message") else {
            continue;
        };
        let Some(content) = message.get_mut("content") else {
            continue;
        };
        let Some(text) = content.as_str() else {
            continue;
        };
        let whole = strip_json_fence(text);
        let extracted = if whole == text {
            extract_json_span(text)
        } else {
            Some(whole)
        };
        let Some(candidate) = extracted else {
            continue;
        };
        // Accept only spans that parse to an object or array - a demand
        // for JSON is satisfied by a JSON document, not a bare scalar.
        let valid = serde_json::from_str::<serde_json::Value>(candidate)
            .is_ok_and(|parsed| parsed.is_object() || parsed.is_array());
        if valid && candidate != text {
            let owned = candidate.to_string();
            *content = serde_json::Value::String(owned);
            touched = true;
        }
    }
    touched
}

/// First balanced `{ ... }` / `[ ... ]` span in `content`, string- and
/// escape-aware, or `None` when no complete span exists. Slicing only -
/// validation belongs to the caller.
fn extract_json_span(content: &str) -> Option<&str> {
    let bytes = content.as_bytes();
    let start = bytes.iter().position(|b| *b == b'{' || *b == b'[')?;
    let open = bytes[start];
    let close = if open == b'{' { b'}' } else { b']' };
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    for (i, &b) in bytes.iter().enumerate().skip(start) {
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            continue;
        }
        match b {
            b'"' => in_string = true,
            _ if b == open => depth += 1,
            _ if b == close => {
                depth -= 1;
                if depth == 0 {
                    return content.get(start..=i);
                }
            }
            _ => {}
        }
    }
    None
}

/// Final buffered-body bytes for the guarded non-stream lanes (think
/// suppression, model restamp, JSON-fence normalization - applied in
/// that order, one parse, one conditional re-serialization).
///
/// Zero-parse fast path: a think-only lane (no restamp, no fence
/// demand) whose body carries no marker-risk bytes provably cannot
/// contain `<think>` in any decoded string, so suppression is an
/// identity and the engine's ORIGINAL bytes ship untouched - no parse,
/// no re-serialization, no key reordering. The same holds after the
/// parse when nothing changed (`touched` is accurate per mutator), so
/// clean bodies keep engine byte order even when a risk byte forced
/// the full path. Parse failure fails open (original body).
fn finalize_buffered_body(
    buf: &[u8],
    suppress_think: bool,
    restamp: bool,
    json_fence: bool,
    caller_model: &str,
) -> Vec<u8> {
    if !(suppress_think || restamp || json_fence) {
        return buf.to_vec();
    }
    if suppress_think && !restamp && !json_fence && !crate::translate::marker_risk(buf) {
        return buf.to_vec();
    }
    let Ok(mut v) = serde_json::from_slice::<serde_json::Value>(buf) else {
        return buf.to_vec();
    };
    let mut touched = false;
    if json_fence {
        touched |= normalize_json_fences(&mut v);
    }
    if restamp
        && let Some(m) = v.get_mut("model")
        && m.is_string()
        && m.as_str() != Some(caller_model)
    {
        *m = serde_json::Value::String(caller_model.to_string());
        touched = true;
    }
    if suppress_think {
        touched |= crate::translate::suppress_raw_think_response(&mut v);
    }
    if touched {
        serde_json::to_vec(&v).unwrap_or_else(|_| buf.to_vec())
    } else {
        buf.to_vec()
    }
}

/// Classify a fully-buffered non-stream chat body (enforce path) from
/// its exact usage object - no substring heuristics on this route.
fn record_buffered_chat(
    obs: &std::sync::Arc<crate::state::CacheObs>,
    model: &str,
    buf: &[u8],
    ttft_secs: f64,
) {
    match serde_json::from_slice::<serde_json::Value>(buf) {
        Ok(v) => match v.get("usage") {
            Some(u) => obs.record(
                model,
                u.get("prompt_tokens")
                    .and_then(serde_json::Value::as_u64)
                    .unwrap_or(0),
                crate::translate::cached_prompt_tokens(Some(u)),
                Some(ttft_secs),
            ),
            None => obs.miss(),
        },
        Err(_) => obs.miss(),
    }
}

/// R6 per-stream cache tap: bounded tail owned by the map closure,
/// classified once by the Drop finisher at stream end (clean drain
/// or abort). Same lifetime trick as the usage sniffer.
struct CacheTap {
    tail: std::sync::Mutex<Vec<u8>>,
}
impl CacheTap {
    fn new() -> Self {
        Self {
            tail: std::sync::Mutex::new(Vec::new()),
        }
    }
    fn push(&self, b: &[u8]) {
        const CAP: usize = 8 * 1024;
        let mut t = self.tail.lock().expect("cache tap");
        if b.len() >= CAP {
            t.clear();
            t.extend_from_slice(&b[b.len() - CAP..]);
        } else if t.len() + b.len() > CAP {
            let over = t.len() + b.len() - CAP;
            t.drain(..over);
            t.extend_from_slice(b);
        } else {
            t.extend_from_slice(b);
        }
    }
}

/// Classifies once from the tap tail at stream end. Last-match
/// (`last_int_after`): the usage payload is always the FINAL event,
/// so a literal appearing in generated prose earlier cannot win.
struct CacheObsFinisher {
    tap: std::sync::Arc<CacheTap>,
    obs: std::sync::Arc<crate::state::CacheObs>,
    first_ns: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// Chat routes only - embeddings/other bodies would pollute the
    /// generation warm/cold split.
    chat: bool,
    /// Per-model attribution for the cache-hit surfaces.
    model: String,
}
impl Drop for CacheObsFinisher {
    fn drop(&mut self) {
        if !self.chat {
            return;
        }
        let tail = self.tap.tail.lock().expect("cache tap").clone();
        if crate::keys::find_sub(&tail, b"\"prompt_tokens\"").is_none() {
            self.obs.miss();
            return;
        }
        let prompt = crate::keys::last_int_after(&tail, "\"prompt_tokens\"").unwrap_or(0);
        let cached = crate::keys::last_int_after(&tail, "\"cached_tokens\"").unwrap_or(0);
        let first = self.first_ns.load(std::sync::atomic::Ordering::Relaxed);
        let ttft = (first > 0).then(|| std::time::Duration::from_nanos(first).as_secs_f64());
        self.obs.record(&self.model, prompt, cached, ttft);
    }
}

fn route_name(path_query: &str) -> &'static str {
    let p = path_query.split('?').next().unwrap_or(path_query);
    if p.ends_with("/chat/completions") {
        "openai-chat"
    } else if p.ends_with("/responses") {
        "openai-responses"
    } else {
        "openai-completions"
    }
}

/// Holds in-flight accounting until dropped. The gateway wraps every
/// streamed response body in one, so a 30-minute generation still counts
/// as in-flight (the reaper never evicts under load). `exclusive` marks a
/// deterministic-isolation holder: its `Drop` releases the per-model
/// exclusivity claim AFTER ending accounting, so woken waiters see a
/// fully quiescent model. `kv` is this request's share of a
/// `--kv-unified` child's shared KV pool; its `Drop` returns the share
/// BEFORE ending accounting, so a waiter woken by `signal_free()` finds
/// the room already there.
pub struct InFlightGuard {
    state: Arc<AppState>,
    model: String,
    exclusive: bool,
    kv: Option<blazar_runtime::KvLease>,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        drop(self.kv.take());
        self.state.sup.end_request(&self.model);
        if self.exclusive {
            self.state.sup.release_exclusive(&self.model);
        }
        self.state.queue.signal_free();
    }
}

/// Minimum samples in a TTFT histogram before its p90 is trusted for
/// predictive rejection (below this, admit and measure instead).
const PREDICTIVE_MIN_SAMPLES: u64 = 20;
/// Reject only when the OPTIMISTIC p90 estimate exceeds this multiple of
/// the caller's explicit deadline - a wide margin so we only early-reject
/// requests that are near-certain to blow their SLO anyway.
const PREDICTIVE_MARGIN: f64 = 2.0;

/// Predictive admission (#28): when the caller pinned an explicit
/// deadline and the gateway's TTFT evidence says even the OPTIMISTIC
/// p90 (best of warm/cold, whichever has enough samples) overshoots the
/// deadline by a wide margin, reject fast with a `Retry-After` hint
/// instead of burning queue time on a request that cannot land in time.
/// Returns `Some(retry_after_secs)` when rejection is warranted.
/// Pure decision - unit-tested in isolation from histogram state.
#[must_use]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "p90 latencies are small positive seconds; Retry-After wants whole seconds"
)]
pub fn predictive_retry(
    deadline_ms: u64,
    warm_p90_ms: Option<(f64, u64)>,
    cold_p90_ms: Option<(f64, u64)>,
) -> Option<u64> {
    // Optimistic estimate: the best p90 among sufficiently-sampled
    // histograms ((p90_ms, sample_count) pairs; None = no data).
    let est_ms = [warm_p90_ms, cold_p90_ms]
        .into_iter()
        .flatten()
        .filter(|&(_, n)| n >= PREDICTIVE_MIN_SAMPLES)
        .map(|(p90, _)| p90)
        .reduce(f64::min)?;
    let deadline_ms_f = deadline_ms as f64;
    if est_ms > PREDICTIVE_MARGIN * deadline_ms_f && deadline_ms > 0 {
        // Retry-After is whole seconds; ceil the optimistic p90.
        Some((est_ms / 1000.0).ceil().max(1.0) as u64)
    } else {
        None
    }
}

/// Slots-aware admission: when the instance already has `slots` requests
/// in flight (1 by default), WAIT at the caller's priority instead of
/// colliding with the engine's single slot (instant rejects). Bounded by
/// the queue timeout -> 503.
/// SLO-aware admission: `deadline_ms` (the `x-blazar-deadline-ms`
/// header) and `body_len` (prefill-heavy demotion) feed the EDF queue;
/// `wfq` = (API key name, weight) enables weighted fair queuing among
/// same-tier waiters under contention.
#[allow(clippy::too_many_arguments)]
pub async fn admission_gate_slo(
    state: &Arc<AppState>,
    model: &str,
    priority: Priority,
    class: crate::queue::WorkClass,
    deadline_ms: Option<u64>,
    body_len: usize,
    wfq: Option<(&str, u32)>,
    exclusive: bool,
) -> Result<InFlightGuard, Box<Response>> {
    admission_gate_slo_opts(
        state,
        model,
        priority,
        class,
        deadline_ms,
        body_len,
        wfq,
        exclusive,
        true,
    )
    .await
}

/// How a parked request left the real same-model park.
enum ParkOutcome {
    /// The queue admitted it: a slot was released, a reshape landed, or
    /// the wait timed out.
    Queued(Result<(), String>),
    /// A request cancelled for this one handed its lease over; `None`
    /// means the attempt ended without a lease.
    Handed(Option<InFlightGuard>),
}

/// Predictive early-reject (#28): an explicit deadline that measured TTFT
/// p90 says we cannot possibly meet fails fast, with the numbers.
fn predictive_deadline_refusal(
    state: &Arc<AppState>,
    deadline_ms: Option<u64>,
) -> Option<Box<Response>> {
    let ms = deadline_ms?;
    let warm = (
        state.obs.ttft_warm.quantile(0.9) * 1e3,
        state.obs.ttft_warm.count(),
    );
    let cold = (
        state.obs.ttft_cold.quantile(0.9) * 1e3,
        state.obs.ttft_cold.count(),
    );
    let retry = predictive_retry(ms, Some(warm), Some(cold))?;
    let mut resp = openai_error(
        429,
        &format!(
            "predicted TTFT p90 ~{retry}s exceeds 2x your explicit \
             deadline {ms}ms; retry after the hint or raise the deadline"
        ),
    );
    resp.headers_mut().insert(
        "retry-after",
        axum::http::HeaderValue::from_str(&retry.to_string())
            .unwrap_or(axum::http::HeaderValue::from_static("1")),
    );
    Some(Box::new(resp))
}

/// One bounded wait on the admission queue, bracketed by the slot-pressure
/// gauge so the adaptive reshaper sees parked demand on every reaper tick.
#[allow(clippy::too_many_arguments)]
async fn park_on_queue(
    state: &Arc<AppState>,
    model: &str,
    priority: Priority,
    class: crate::queue::WorkClass,
    deadline_ms: Option<u64>,
    body_len: usize,
    wfq: Option<(&str, u32)>,
) -> Result<(), String> {
    state.sup.note_slot_pressure(model);
    let waited = state
        .queue
        .wait(
            model,
            priority,
            class,
            deadline_ms,
            body_len,
            std::time::Duration::from_mins(2),
            wfq,
        )
        .await;
    state.sup.note_slot_pressure_release(model);
    waited
}

/// [`admission_gate_slo`] with the preemptor switch: a replayed request
/// queues like any other but never cancels for a second time.
#[allow(clippy::too_many_arguments)]
async fn admission_gate_slo_opts(
    state: &Arc<AppState>,
    model: &str,
    priority: Priority,
    class: crate::queue::WorkClass,
    deadline_ms: Option<u64>,
    body_len: usize,
    wfq: Option<(&str, u32)>,
    exclusive: bool,
    may_preempt: bool,
) -> Result<InFlightGuard, Box<Response>> {
    // `replicas x slots`: in-flight demand is summed over every child of
    // the model, so the ceiling has to count them all.
    let max_inflight: i64 = state.sup.admission_ceiling(model);
    if let Some(refusal) = predictive_deadline_refusal(state, deadline_ms) {
        return Err(refusal);
    }
    let mut preempt_armed = may_preempt;
    loop {
        // Canonical load read: live replicas + requests admitted during
        // the cold-spawn window (a ps() row cannot express the latter -
        // the instance does not exist yet, and the gate must still see
        // the request it just admitted).
        let busy = state.sup.request_load(model);
        // Reserved capacity (MT4): the last ceil(N/4) slots belong to
        // interactive/tool work. RawLong may not take one while any
        // non-raw waiter is queued for this model (borrowing keeps the
        // reservation from idling when nobody needs it). On N = 1 the
        // clamp degenerates to "no isolation possible" - a single-slot
        // child cannot separate classes (documented tradeoff).
        let ceiling = match class {
            crate::queue::WorkClass::Interactive | crate::queue::WorkClass::Tool => max_inflight,
            crate::queue::WorkClass::RawLong => {
                crate::queue::raw_ceiling(max_inflight, state.queue.has_non_raw_waiter(model))
            }
        };
        // Deterministic isolation (F4): a temp-0 seeded request takes
        // the child ALONE. Wait for quiescence (zero load AND no other
        // holder), then hold exclusivity until the guard drops; the
        // claim is never granted mid-reshape (the drain owns that
        // window) and the wait is bounded by the same 2-minute
        // admission timeout as every other park.
        if exclusive {
            if busy == 0 && !state.sup.is_reshaping(model) && state.sup.try_acquire_exclusive(model)
            {
                return Ok(begin_accounting_exclusive(state, model));
            }
        } else if busy < ceiling && !state.sup.exclusive_active(model) {
            // A reshape is draining this model: hold new admissions so
            // in-flight can only fall and the respawn lands this window.
            // Parks ride the same queue/pressure machinery as a full
            // ceiling; the SlotsReshaped event wakes every waiter.
            if state.sup.is_reshaping(model) {
                park_on_queue(state, model, priority, class, deadline_ms, body_len, wfq)
                    .await
                    .map_err(|e| Box::new(openai_error(503, &e)))?;
                continue;
            }
            return Ok(begin_accounting(state, model));
        }
        // The REAL same-model park: this request waits on the admission
        // queue for a slot (full ceiling), for the exclusive holder to
        // finish (isolation active), or for quiescence (an exclusive
        // candidate itself). Bracket the wait with the slot-pressure
        // gauge so the adaptive reshaper sees currently-parked demand
        // every reaper tick (the ensure-path AllSlotsBusy arm only
        // covers multi-model spawn contention - live-proven 2026-09-12:
        // 12 streams on one loaded model queued here for 37s with the
        // gauge reading zero the whole time).
        //
        // Cancel-and-replay preemption (opt-in): once this request has
        // waited `preempt_after_ms`, cancel a less urgent running request
        // of the same model. That request hands its in-flight lease
        // straight over, so nobody else can take the slot and the
        // cancelled request queues again behind this one. One attempt per
        // park: a request that found nothing to cancel keeps waiting in
        // FIFO order. An exclusive waiter needs every other request gone,
        // so a hand-over could never give it quiescence.
        let preemptor = preempt_armed
            .then(|| {
                crate::preempt::arm(
                    state,
                    model,
                    crate::preempt::Urgency::new(priority, class),
                    !exclusive,
                )
            })
            .flatten();
        preempt_armed = false;
        let outcome = if let Some(preemptor) = preemptor.as_ref() {
            state.sup.note_slot_pressure(model);
            let wait = state.queue.wait(
                model,
                priority,
                class,
                deadline_ms,
                body_len,
                std::time::Duration::from_mins(2),
                wfq,
            );
            let outcome = tokio::select! {
                waited = wait => ParkOutcome::Queued(waited),
                lease = std::sync::Arc::clone(preemptor).wait_grant() => ParkOutcome::Handed(lease),
            };
            state.sup.note_slot_pressure_release(model);
            outcome
        } else {
            ParkOutcome::Queued(
                park_on_queue(state, model, priority, class, deadline_ms, body_len, wfq).await,
            )
        };
        drop(preemptor);
        match outcome {
            ParkOutcome::Handed(Some(lease)) => return Ok(lease),
            ParkOutcome::Handed(None) => {}
            ParkOutcome::Queued(waited) => {
                waited.map_err(|e| Box::new(openai_error(503, &e)))?;
            }
        }
    }
}

/// Deterministic-isolation predicate (F4): the model carries the knob AND
/// the request signals reproducibility intent - `temperature <= 0` with
/// an explicit `seed` (a seedless greedy call has nothing to reproduce).
/// Surfaces without sampling options (embeddings, rerank) pass `None`s
/// and never qualify.
#[must_use]
pub fn exclusive_intent(
    state: &Arc<AppState>,
    model: &str,
    temperature: Option<f64>,
    seed: Option<i64>,
) -> bool {
    state.sup.deterministic_isolate(model)
        && temperature.is_some_and(|t| t <= 0.0)
        && seed.is_some()
}

/// [`exclusive_intent`] over a raw OpenAI-shaped body (top-level
/// `temperature`/`seed`). The knob check runs first so the JSON parse
/// only happens on models that actually enabled isolation.
#[must_use]
pub fn exclusive_intent_bytes(state: &Arc<AppState>, model: &str, body: &[u8]) -> bool {
    if !state.sup.deterministic_isolate(model) {
        return false;
    }
    let v: serde_json::Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(_) => return false,
    };
    exclusive_intent(
        state,
        model,
        v.get("temperature").and_then(serde_json::Value::as_f64),
        v.get("seed").and_then(serde_json::Value::as_i64),
    )
}

/// Ollama-compat admission: the same SLO gate as the `OpenAI` surface, with
/// the refusal translated to the ollama error shape. The compat routes
/// used to admit straight through `begin_accounting`, which live probing
/// (2026-09-29) showed defeats the adaptive reshaper twice over: requests
/// stream past the slot ceiling so in-flight never drains (an adopted
/// reshape parks forever), and the parked-waiter gauge that sizes the
/// adoption step is never fed.
pub async fn admission_gate_ollama(
    state: &Arc<AppState>,
    model: &str,
    priority: Priority,
    class: crate::queue::WorkClass,
    body_len: usize,
    exclusive: bool,
) -> Result<InFlightGuard, Box<Response>> {
    match admission_gate_slo(
        state, model, priority, class, None, body_len, None, exclusive,
    )
    .await
    {
        Ok(guard) => Ok(guard),
        Err(boxed) => {
            let status = boxed.status().as_u16();
            let msg = axum::body::to_bytes(boxed.into_body(), 64 * 1024)
                .await
                .ok()
                .and_then(|bytes| {
                    serde_json::from_slice::<serde_json::Value>(&bytes)
                        .ok()
                        .and_then(|v| {
                            v.pointer("/error/message")
                                .and_then(serde_json::Value::as_str)
                                .map(str::to_string)
                        })
                })
                .unwrap_or_else(|| "admission queue timeout".to_string());
            Err(Box::new(crate::ollama::api_error(status, &msg)))
        }
    }
}

/// Begin accounting and return the guard; the response path holds it for
/// the body's lifetime.
#[must_use]
pub fn begin_accounting(state: &Arc<AppState>, model: &str) -> InFlightGuard {
    state.sup.begin_request(model);
    InFlightGuard {
        state: state.clone(),
        model: model.to_string(),
        exclusive: false,
        kv: None,
    }
}

/// D5 note-side concurrency: the peak number of OTHER streams that
/// overlapped one request. The buffered note sites hold their in-flight
/// guard at BOTH anchors, so each live count includes the noting request
/// itself - subtract one at each anchor and take the max. The max is what
/// kills the tail-of-burst misroute: the last request of an N-deep burst
/// notes alone (note anchor sees 0 others) but entered at depth N (entry
/// anchor sees N-1), so it still lands in the loaded class instead of
/// dragging the solo rate down.
#[must_use]
pub fn others_peak(entry_live: i64, note_live: i64) -> i64 {
    // `.max(0)` guards the impossible-but-total anchor of 0 (i64
    // subtraction saturates at the type bounds, not at zero).
    (entry_live - 1).max(note_live - 1).max(0)
}

/// Begin accounting as a deterministic-isolation holder: exclusivity was
/// acquired by the gate (quiescent child verified there); the guard's
/// `Drop` returns it. Same in-flight accounting as [`begin_accounting`] -
/// an exclusive request must be visible to `request_load` so a second
/// exclusive candidate keeps parking.
#[must_use]
fn begin_accounting_exclusive(state: &Arc<AppState>, model: &str) -> InFlightGuard {
    state.sup.begin_request(model);
    InFlightGuard {
        state: state.clone(),
        model: model.to_string(),
        exclusive: true,
        kv: None,
    }
}

impl InFlightGuard {
    /// Attach a share of the shared KV pool to this guard.
    #[must_use]
    pub fn holding_kv(mut self, lease: blazar_runtime::KvLease) -> Self {
        self.kv = Some(lease);
        self
    }
}

/// How long a request waits for room in a `--kv-unified` child's shared
/// KV pool before the gateway answers busy instead. Long enough to
/// outlast a full generation on every slot; a request that still cannot
/// fit would only be queued behind work it cannot share the pool with.
const KV_POOL_WAIT: std::time::Duration = std::time::Duration::from_secs(180);

/// Promise this request its share of a `--kv-unified` resident's shared
/// KV pool before it is sent. Such a child keeps ONE pool for all its
/// sequences, and the engine cancels a task whose prompt no longer fits
/// next to the running ones (`Context size has been exceeded`); slot
/// admission alone never looked at the pool, so a few large prompts
/// started together were answered with that bare engine error. A request
/// waits here while the pool is promised to others; once promised, the
/// share rides in the guard until the response body ends. Requests the
/// pool could not hold even alone are sent unchanged - the engine stays
/// the judge of those.
pub async fn hold_kv_pool(
    guard: InFlightGuard,
    state: &Arc<AppState>,
    model: &str,
    engine: &EngineRef,
    body: Option<&serde_json::Value>,
    num_predict: Option<i64>,
) -> Result<InFlightGuard, Box<Response>> {
    if !state.sup.kv_unified(model) {
        return Ok(guard);
    }
    let Some(pool) = state.sup.prompt_ctx(model).filter(|pool| *pool > 0) else {
        return Ok(guard);
    };
    let Some(body) = body else {
        return Ok(guard);
    };
    let counted = crate::preflight::kv_pool_need(state, engine, body, num_predict).await;
    let Some(need) = crate::preflight::pool_need(pool, counted, num_predict) else {
        return Ok(guard);
    };
    let deadline = std::time::Instant::now() + KV_POOL_WAIT;
    let mut logged = false;
    loop {
        if let Some(lease) = state.sup.kv_try_lease(model, pool, need) {
            return Ok(guard.holding_kv(lease));
        }
        if std::time::Instant::now() >= deadline {
            let message = format!(
                "the shared KV pool of {model} ({pool} tokens) is fully promised to running \
                 requests and this one needs {need} tokens - retry when they finish"
            );
            return Err(Box::new(openai_error_code(
                crate::error_codes::BlazarCode::AllSlotsBusy,
                &message,
            )));
        }
        if !logged {
            tracing::info!(
                target: "blazar::gateway",
                model,
                pool,
                need,
                "waiting for room in the shared KV pool"
            );
            logged = true;
        }
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    }
}

/// Hold in-flight accounting for an already-built response BODY's
/// lifetime (F29): the guard rides inside the body stream, so clean
/// drains, buffered one-shot bodies, AND client aborts (handler future
/// dropped before the body is consumed) all end accounting exactly
/// once. Replaces the old `with_accounting` future-bracket, which
/// released at headers-ready for streams and never on aborts.
#[must_use]
pub fn hold_body(guard: InFlightGuard, resp: Response) -> Response {
    let status = resp.status();
    let headers = resp.headers().clone();
    let body = futures::StreamExt::map(Body::into_data_stream(resp.into_body()), |r| {
        r.map_err(|e| std::io::Error::other(e.to_string()))
    })
    .chain(futures::stream::unfold(guard, |g| async move {
        drop(g);
        None
    }));
    let mut builder = Response::builder().status(status);
    if let Some(h) = builder.headers_mut() {
        *h = headers;
    }
    builder
        .body(Body::from_stream(body))
        .unwrap_or_else(|e| internal(&format!("hold_body: {e}")))
}

#[must_use]
pub fn header_value(v: &str) -> axum::http::HeaderValue {
    axum::http::HeaderValue::from_str(v).unwrap_or(axum::http::HeaderValue::from_static("invalid"))
}

/// Helper for handlers that need the raw path+query from the request uri.
pub fn path_and_query(uri: &axum::http::Uri) -> String {
    let pq = uri
        .path_and_query()
        .map_or("/", axum::http::uri::PathAndQuery::as_str);
    pq.to_string()
}

pub type GatewayResult = Result<Response, Response>;
#[must_use]
pub fn internal(m: &str) -> Response {
    openai_error(500, m)
}

#[cfg(test)]
mod affinity_tests {
    #![allow(non_snake_case)]
    use super::*;

    fn chat(system: Option<&str>, user: &str) -> serde_json::Value {
        let mut messages = Vec::new();
        if let Some(s) = system {
            messages.push(serde_json::json!({"role": "system", "content": s}));
        }
        messages.push(serde_json::json!({"role": "user", "content": user}));
        serde_json::json!({"messages": messages})
    }

    /// D5 anchor math: both live counts include the noting request, so
    /// the other-stream peak subtracts 1 per anchor. The tail-of-burst
    /// case is the reason the max exists - entering at depth 3 but
    /// noting alone still classifies as loaded (2 others), never solo.
    #[test]
    fn unit__others_peak__anchors_and_tail_of_burst() {
        // Ran truly alone at both anchors: live 1 = self only.
        assert_eq!(others_peak(1, 1), 0);
        // Tail of a 3-deep burst: entered with 2 others, noted alone.
        assert_eq!(others_peak(3, 1), 2);
        // Joined mid-flight: entered alone, noted with 3 others.
        assert_eq!(others_peak(1, 4), 3);
        // Anchor agreement.
        assert_eq!(others_peak(2, 2), 1);
        // Degenerate anchors never go negative.
        assert_eq!(others_peak(0, 0), 0);
    }

    #[test]
    fn unit__requested_choices__strict_matrix() {
        let chat = "/v1/chat/completions";
        let body = |n: serde_json::Value| {
            let mut v = serde_json::json!({"model": "m1"});
            v["n"] = n;
            v
        };
        // Absent / null -> None (OpenAI default n=1).
        assert_eq!(
            requested_choices(chat, &serde_json::json!({"model": "m1"})),
            Ok(None)
        );
        assert_eq!(
            requested_choices(chat, &body(serde_json::Value::Null)),
            Ok(None)
        );
        // In-range integers pass, boundary included.
        assert_eq!(
            requested_choices(chat, &body(serde_json::json!(1))),
            Ok(Some(1))
        );
        assert_eq!(
            requested_choices(chat, &body(serde_json::json!(8))),
            Ok(Some(8))
        );
        // Out of range / wrong types teach.
        assert!(requested_choices(chat, &body(serde_json::json!(9))).is_err());
        assert!(requested_choices(chat, &body(serde_json::json!(0))).is_err());
        assert!(requested_choices(chat, &body(serde_json::json!(-2))).is_err());
        assert!(requested_choices(chat, &body(serde_json::json!(2.0))).is_err());
        assert!(requested_choices(chat, &body(serde_json::json!("2"))).is_err());
        // Non-n routes (query string included) never consult the field.
        assert_eq!(
            requested_choices("/v1/responses?x=1", &body(serde_json::json!(3))),
            Ok(None),
            "responses uses best_of, not n"
        );
        assert_eq!(
            requested_choices("/v1/embeddings", &body(serde_json::json!(3))),
            Ok(None)
        );
        // Both completions-family routes accept n, query tolerated.
        assert_eq!(
            requested_choices("/v1/completions?api-version=1", &body(serde_json::json!(4))),
            Ok(Some(4))
        );
    }

    #[test]
    fn unit__lane_max_n__llamacpp_caps_two_others_keep_plane_ceiling() {
        // Live-probed b11339 + b11344: llama-server rejects n > 2 at the
        // engine edge. Unprobed lanes keep the plane-wide 8 so the
        // gateway never under-promises what a lane might serve.
        assert_eq!(lane_max_n(EngineKind::LlamaCpp), 2);
        assert_eq!(lane_max_n(EngineKind::Sglang), MAX_N_CHOICES);
        assert_eq!(lane_max_n(EngineKind::MistralRs), MAX_N_CHOICES);
        assert_eq!(lane_max_n(EngineKind::SdCpp), MAX_N_CHOICES);
        assert_eq!(lane_max_n(EngineKind::Whisper), MAX_N_CHOICES);
    }

    #[test]
    fn unit__affinity__chat_same_prefix__stable() {
        let a = affinity_hash(&chat(Some("You are terse."), "What is 17*23?"));
        let b = affinity_hash(&chat(Some("You are terse."), "What is 17*23?"));
        assert_eq!(a, b, "identical conversations hash identically");
    }

    #[test]
    fn unit__affinity__chat_different_user__differs() {
        let a = affinity_hash(&chat(Some("sys"), "first question"));
        let b = affinity_hash(&chat(Some("sys"), "different question"));
        assert_ne!(a, b);
    }

    #[test]
    fn unit__affinity__sys_class__stable_across_users() {
        // F8: the sys half of the key identifies the shared system-prompt
        // class, so two different conversations under the same system
        // prompt coalesce onto one warm replica.
        let a = affinity_hash(&chat(Some("You are a pirate."), "question one"));
        let b = affinity_hash(&chat(Some("You are a pirate."), "question two"));
        let (a, b) = (a.expect("both hash"), b.expect("both hash"));
        assert_eq!(a.sys, b.sys, "same system prompt shares the sys class");
        assert_ne!(a.convo, b.convo, "different first-user turns differ");
    }

    #[test]
    fn unit__affinity__sys_class__differs_across_system_prompts() {
        let a = affinity_hash(&chat(Some("You are a pirate."), "question"));
        let b = affinity_hash(&chat(Some("You are a scientist."), "question"));
        let (a, b) = (a.expect("both hash"), b.expect("both hash"));
        assert_ne!(a.sys, b.sys);
    }

    #[test]
    fn unit__affinity__chat_later_turns_ignored() {
        // Affinity is the CONVERSATION prefix: extra assistant/user
        // turns after the first user turn must not change the hash,
        // so turn 2 lands on turn 1's warm replica.
        let mut turn1 = chat(Some("sys"), "hi");
        let mut turn2 = chat(Some("sys"), "hi");
        turn1["messages"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({"role": "assistant", "content": "hello"}));
        turn2["messages"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({"role": "assistant", "content": "hello"}));
        turn2["messages"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({"role": "user", "content": "next question"}));
        assert_eq!(
            affinity_hash(&turn1),
            affinity_hash(&turn2),
            "suffix turns must not break stickiness"
        );
    }

    #[test]
    fn unit__affinity__chat_beyond_1kib__truncated_equal() {
        let long_a: String = "x".repeat(2000) + "A";
        let long_b: String = "x".repeat(2000) + "B";
        // Differences past the 1 KiB head are invisible: stable pinning
        // even for giant system prompts (and cheap to compute).
        assert_eq!(
            affinity_hash(&chat(Some(&long_a), "q")),
            affinity_hash(&chat(Some(&long_b), "q"))
        );
        // But a difference INSIDE the head still matters.
        let head_a = format!("{}{}", "a".repeat(1024), "z".repeat(1000));
        let head_b = format!("{}{}", "b".repeat(1024), "z".repeat(1000));
        assert_ne!(
            affinity_hash(&chat(Some(&head_a), "q")),
            affinity_hash(&chat(Some(&head_b), "q"))
        );
    }

    #[test]
    fn unit__affinity__multimodal_content__hashed_as_string() {
        let a = serde_json::json!({"messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "describe this"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
            ]}
        ]});
        let b = serde_json::json!({"messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "describe this"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,BBBB"}}
            ]}
        ]});
        // Structured content is stringified deterministically; the image
        // difference lives past the text head only when the text part is
        // large enough - here both fit, so they differ.
        assert_ne!(affinity_hash(&a), affinity_hash(&b));
        assert_eq!(affinity_hash(&a), affinity_hash(&a));
    }

    #[test]
    fn unit__affinity__generate_prompt__hashed() {
        let a = affinity_hash(&serde_json::json!({"prompt": "once upon a time"}));
        let b = affinity_hash(&serde_json::json!({"prompt": "once upon a time"}));
        let c = affinity_hash(&serde_json::json!({"prompt": "a different story"}));
        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn unit__affinity__responses_input__string_and_array() {
        let s = affinity_hash(&serde_json::json!({"input": "summarize this"}));
        let arr = affinity_hash(&serde_json::json!({"input": [
            {"type": "message", "text": "summarize this"}
        ]}));
        assert!(s.is_some() && arr.is_some());
        // Same text via either shape sticks together only when the
        // stringified array head matches - it will not, by design;
        // what matters is each shape is stable and discriminating.
        assert_eq!(
            s,
            affinity_hash(&serde_json::json!({"input": "summarize this"}))
        );
        assert_eq!(arr, arr);
    }

    #[test]
    fn unit__affinity__no_prompt__none() {
        // Bodies with no conversation identity at all: no affinity,
        // plain load-balance. (`input` arrays ARE identity - responses
        // lane - and hash deterministically.)
        assert_eq!(affinity_hash(&serde_json::json!({"model": "m"})), None);
        assert_eq!(
            affinity_hash(&serde_json::json!({"messages": []})),
            None,
            "empty messages = no identity"
        );
        let e1 = affinity_hash(&serde_json::json!({"input": ["a", "b"]}));
        let e2 = affinity_hash(&serde_json::json!({"input": ["a", "b"]}));
        assert_eq!(e1, e2, "input arrays hash stably");
        assert_ne!(
            e1,
            affinity_hash(&serde_json::json!({"input": ["a", "c"]})),
            "input arrays discriminate"
        );
    }

    #[test]
    fn unit__affinity__bytes_wrapper__matches_value_form() {
        let body = br#"{"messages":[{"role":"user","content":"hello"}]}"#;
        let v: serde_json::Value = serde_json::from_slice(body).unwrap();
        assert_eq!(affinity_hash_bytes(body), affinity_hash(&v));
        assert_eq!(affinity_hash_bytes(b"not json"), None);
    }

    // --- predictive admission (#28) -------------------------------------

    #[test]
    fn unit__predictive_retry__fires_only_past_double_margin() {
        // est 5s vs deadline 2s: 5 > 2*2 -> reject, hint ceil(5s).
        assert_eq!(predictive_retry(2_000, Some((5_000.0, 100)), None), Some(5));
        // est exactly 2x deadline: within margin -> serve and measure.
        assert_eq!(
            predictive_retry(2_000, Some((4_000.0, 100)), None),
            None,
            "boundary est == 2x deadline must NOT reject"
        );
        // Comfortably under: admit.
        assert_eq!(predictive_retry(2_000, Some((1_500.0, 100)), None), None);
    }

    #[test]
    fn unit__predictive_retry__insufficient_samples_never_rejects() {
        // 19 samples = below the trust gate on BOTH histograms -> None.
        assert_eq!(
            predictive_retry(2_000, Some((9_000.0, 19)), Some((9_500.0, 5))),
            None,
            "no histogram has enough samples -> admit and measure"
        );
        // One histogram reaching 20 samples is enough for its p90.
        assert_eq!(predictive_retry(2_000, Some((9_000.0, 20)), None), Some(9));
    }

    #[test]
    fn unit__predictive_retry__optimistic_estimate_uses_min_p90() {
        // Warm 5s, cold 9s: optimistic est = 5s.
        assert_eq!(
            predictive_retry(2_000, Some((5_000.0, 100)), Some((9_000.0, 100))),
            Some(5)
        );
        // Cold alone (warm unsampled): under margin -> admit.
        assert_eq!(predictive_retry(2_000, None, Some((3_000.0, 100))), None);
        // No data at all: never reject.
        assert_eq!(predictive_retry(2_000, None, None), None);
    }

    #[test]
    fn unit__predictive_retry__fractional_est_ceils_to_seconds() {
        // 4.1s est -> 5s retry hint (Retry-After is whole seconds).
        assert_eq!(predictive_retry(2_000, Some((4_100.0, 100)), None), Some(5));
    }
}

#[cfg(test)]
#[cfg(test)]
fn eng(kind: EngineKind) -> blazar_runtime::EngineRef {
    use blazar_core::profile::Endpoint;
    blazar_runtime::EngineRef {
        name: "qwen2.5-0.5b-instruct-awq".to_string(),
        key: "qwen2.5-0.5b-instruct-awq".to_string(),
        kind,
        endpoint: Endpoint::Tcp {
            host: "127.0.0.1".to_string(),
            port: 1,
        },
        auth: None,
        model_path: "/models/qwen2.5-0.5b-instruct-4bit.d".to_string(),
    }
}

#[cfg(test)]
mod cache_obs_tests {
    #![allow(non_snake_case)]
    use super::*;
    use serde_json::json;
    use std::sync::atomic::Ordering;

    fn json_body(v: &serde_json::Value) -> axum::body::Bytes {
        axum::body::Bytes::from(serde_json::to_vec(v).unwrap())
    }

    fn parse(b: &axum::body::Bytes) -> serde_json::Value {
        serde_json::from_slice(b).unwrap()
    }

    // --- apply_child_request_mutations: include_usage lane ---------------

    #[test]
    fn unit__mutations__stream_true_adds_usage_flag() {
        let out = apply_child_request_mutations(
            &eng(EngineKind::LlamaCpp),
            "/v1/chat/completions",
            json_body(&json!({"model": "m", "messages": [], "stream": true})),
            None,
        );
        let v = parse(&out);
        assert_eq!(
            v.pointer("/stream_options/include_usage"),
            Some(&json!(true))
        );
        assert_eq!(v["stream"], json!(true), "existing body preserved");
    }

    #[test]
    fn unit__mutations__pre_parsed_matches_fallback_exactly() {
        // The hot lane hands the pre-parsed body in; the byte-identical
        // contract must hold against the None fallback (parse-here)
        // path for EVERY branch: mutate, already-set, non-stream - and
        // across engines (stamp + think lanes included).
        use blazar_core::engine_kind::EngineKind as K;
        let bodies = [
            json!({"model": "m", "messages": [], "stream": true}),
            json!({"stream": true, "stream_options": {"include_usage": true}}),
            json!({"model": "m", "messages": []}),
            json!({"model": "store-name", "messages": [], "stream": true}),
        ];
        let engines = [K::LlamaCpp, K::MistralRs, K::Sglang, K::Mlx];
        for body in &bodies {
            for kind in engines {
                let bytes = json_body(body);
                let pre = serde_json::from_slice::<serde_json::Value>(&bytes).ok();
                let a = apply_child_request_mutations(
                    &eng(kind),
                    "/v1/chat/completions",
                    bytes.clone(),
                    pre.as_ref(),
                );
                let b =
                    apply_child_request_mutations(&eng(kind), "/v1/chat/completions", bytes, None);
                assert_eq!(
                    a, b,
                    "pre-parsed lane must equal fallback lane: {body} / {kind:?}"
                );
            }
        }
    }

    #[test]
    fn unit__mutations__usage_already_set_passthrough() {
        let orig = json_body(&json!({"stream": true, "stream_options": {"include_usage": true}}));
        let out = apply_child_request_mutations(
            &eng(EngineKind::LlamaCpp),
            "/v1/chat/completions",
            orig.clone(),
            None,
        );
        assert_eq!(out, orig, "byte-identical: nothing to add");
    }

    #[test]
    fn unit__mutations__non_stream_passthrough() {
        let orig = json_body(&json!({"model": "m", "messages": []}));
        let out = apply_child_request_mutations(
            &eng(EngineKind::LlamaCpp),
            "/v1/chat/completions",
            orig.clone(),
            None,
        );
        assert_eq!(out, orig, "non-stream requests untouched");
    }

    #[test]
    fn unit__mutations__non_chat_route_passthrough() {
        let orig = json_body(&json!({"stream": true}));
        let out = apply_child_request_mutations(
            &eng(EngineKind::LlamaCpp),
            "/v1/completions",
            orig.clone(),
            None,
        );
        assert_eq!(
            out, orig,
            "completions lane untouched (usage shape differs)"
        );
        let out2 = apply_child_request_mutations(
            &eng(EngineKind::LlamaCpp),
            "/v1/embeddings",
            orig.clone(),
            None,
        );
        assert_eq!(out2, orig);
    }

    #[test]
    fn unit__mutations__invalid_json_passthrough() {
        let orig = axum::body::Bytes::from_static(b"{not json stream:true");
        let out = apply_child_request_mutations(
            &eng(EngineKind::MistralRs),
            "/v1/chat/completions",
            orig.clone(),
            None,
        );
        assert_eq!(out, orig, "child remains the judge of odd bodies");
    }

    // --- clone-elision contract ------------------------------------------
    // The pre-clone change predicates must fire exactly when their
    // mutators mutate: a false negative would silently drop a needed
    // mutation (behavior change), a false positive only wastes the old
    // clone. These pins hold predicate and mutator in lockstep.

    #[test]
    fn unit__mutations__no_op_bodies_byte_identical_via_predicate_skip() {
        use blazar_core::engine_kind::EngineKind as K;
        // Every body here is a no-op on its lane: conforming streams,
        // non-stream chats, system-list shapes the hoist leaves alone,
        // and stamps already matching the child's registered name.
        // (Stamped/think lanes carry their own no-op cases below - a
        // body that only settles SOME lanes would false-fail here.)
        let llama_bodies = [
            json!({"model": "m", "messages": [], "stream": false}),
            json!({"stream": true, "stream_options": {"include_usage": true}, "messages": [
                {"role": "system", "content": "a"},
                {"role": "user", "content": "hi"},
            ]}),
            json!({"stream": true, "stream_options": {"include_usage": true}, "messages": [
                {"role": "system", "content": "a"},
                {"role": "system", "content": ""},
                {"role": "user", "content": "hi"},
            ]}),
            json!({"stream": true, "stream_options": {"include_usage": true}, "messages": [
                {"role": "system", "content": [{"type": "text", "text": "structured"}]},
                {"role": "user", "content": "hi"},
            ]}),
        ];
        for body in &llama_bodies {
            let bytes = json_body(body);
            let pre = serde_json::from_slice::<serde_json::Value>(&bytes).ok();
            let out = apply_child_request_mutations(
                &eng(K::LlamaCpp),
                "/v1/chat/completions",
                bytes.clone(),
                pre.as_ref(),
            );
            assert_eq!(out, bytes, "no-op body must stay byte-identical: {body}");
        }
        // Stamps already in place: byte-identical on every stamped lane.
        let stamped = [
            (
                K::MistralRs,
                json!({"model": "default", "enable_thinking": true,
                                   "chat_template_kwargs": {"thinking": true}}),
            ),
            (K::Sglang, json!({"model": "qwen2.5-0.5b-instruct-awq"})),
            (
                K::Mlx,
                json!({"model": "/models/qwen2.5-0.5b-instruct-4bit.d"}),
            ),
        ];
        for (kind, body) in &stamped {
            let bytes = json_body(body);
            let out = apply_child_request_mutations(
                &eng(*kind),
                "/v1/chat/completions",
                bytes.clone(),
                None,
            );
            assert_eq!(out, bytes, "settled lane no-op: {body} / {kind:?}");
        }
    }

    #[test]
    fn unit__mutations__predicates_mirror_mutators_on_corpus() {
        let corpus = [
            json!({}),
            json!({"stream": true}),
            json!({"stream": false}),
            json!({"stream": true, "stream_options": {"include_usage": true}}),
            json!({"stream": true, "stream_options": {"include_usage": false}}),
            json!({"messages": []}),
            json!({"messages": [{"role": "system", "content": "a"}]}),
            json!({"messages": [{"role": "user", "content": "hi"}, {"role": "system", "content": "s"}]}),
            json!({"messages": [{"role": "user", "content": "hi"}, {"role": "system", "content": ""}]}),
            json!({"messages": [{"role": "system", "content": "a"}, {"role": "system", "content": "b"}]}),
            json!({"messages": [{"role": "system", "content": [{"type": "text"}]}, {"role": "system", "content": "b"}]}),
            json!({"messages": [{"role": "system"}]}),
            json!({"model": "default"}),
            json!({"model": "other"}),
            json!({"model": 42}),
            json!({"reasoning_effort": "minimal"}),
            json!({"reasoning_effort": "max"}),
            json!({"reasoning_effort": "high", "enable_thinking": true}),
            json!({"enable_thinking": true}),
            json!({"enable_thinking": false, "chat_template_kwargs": {"thinking": false}}),
            json!({"chat_template_kwargs": {"thinking": true}, "enable_thinking": true}),
            json!({"chat_template_kwargs": {"enable_thinking": true}, "enable_thinking": false}),
            json!("not an object"),
        ];
        for v in &corpus {
            assert_eq!(
                include_usage_needed(v),
                include_usage_in_value(&mut v.clone()),
                "include_usage predicate/mutator drift: {v}"
            );
            assert_eq!(
                normalize_system_first_needed(v),
                normalize_system_first_in_value(&mut v.clone()),
                "system_first predicate/mutator drift: {v}"
            );
            assert_eq!(
                stamp_needed(v, "default"),
                set_child_model(&mut v.clone(), "default"),
                "stamp predicate/mutator drift: {v}"
            );
            assert_eq!(
                normalize_think_needed(v),
                normalize_think_in_value(EngineKind::MistralRs, &mut v.clone()),
                "think predicate/mutator drift: {v}"
            );
        }
    }

    // --- apply_child_request_mutations: composition pins ------------------
    // Regression pins for the clobber chain this pipeline replaced:
    // per-mutator wrappers each re-serialized from the ORIGINAL parse,
    // so the model stamp was dropped whenever the think bridge fired,
    // and include_usage was dropped on every stamped lane.

    #[test]
    fn unit__mutations__mistralrs_default_chat_keeps_model_stamp_and_pins_think() {
        // The exact BUG-6 repro shape: a default chat (no think controls,
        // no stream) from a caller using the store name. The child must
        // see `default` AND `enable_thinking: false` together.
        let body = json!({"model": "store-name", "messages": [{"role": "user", "content": "hi"}]});
        let pre = body.clone();
        let out = apply_child_request_mutations(
            &eng(EngineKind::MistralRs),
            "/v1/chat/completions",
            json_body(&body),
            Some(&pre),
        );
        let v = parse(&out);
        assert_eq!(
            v["model"],
            json!("default"),
            "stamp must survive the think bridge"
        );
        assert_eq!(v["enable_thinking"], json!(false), "default-off think pin");
    }

    #[test]
    fn unit__mutations__mistralrs_stream_chat_keeps_usage_and_model_stamp() {
        // All three mutations visible in ONE body - impossible under
        // the old chain (last mutator always won).
        let body = json!({
            "model": "store-name",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true
        });
        let pre = body.clone();
        let out = apply_child_request_mutations(
            &eng(EngineKind::MistralRs),
            "/v1/chat/completions",
            json_body(&body),
            Some(&pre),
        );
        let v = parse(&out);
        assert_eq!(v["model"], json!("default"));
        assert_eq!(
            v.pointer("/stream_options/include_usage"),
            Some(&json!(true))
        );
        assert_eq!(v["enable_thinking"], json!(false));
    }

    #[test]
    fn unit__mutations__sglang_stream_chat_keeps_usage_and_model_stamp() {
        // sglang stamp is the sanitized registration name; R6 usage data
        // must survive the stamp (warm/cold classification depends on it).
        let body = json!({
            "model": "qwen3.5-9b-eoq-v3:safetensors",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true
        });
        let pre = body.clone();
        let out = apply_child_request_mutations(
            &eng(EngineKind::Sglang),
            "/v1/chat/completions",
            json_body(&body),
            Some(&pre),
        );
        let v = parse(&out);
        assert_eq!(v["model"], json!("qwen2.5-0.5b-instruct-awq"));
        assert_eq!(
            v.pointer("/stream_options/include_usage"),
            Some(&json!(true))
        );
    }

    #[test]
    fn unit__mutations__sglang_variant_stamp_overrides_registered_name() {
        // A `base+stem` request riding the base child: the child must see
        // the colon form (`base:adapter`) so sglang's native LoRA
        // resolution selects the adapter - NOT the plain registration
        // name the engine-wide stamp would emit.
        let body = json!({
            "model": "qwen3-1.7b+eternis-anonymizer",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true
        });
        let pre = body.clone();
        let out = apply_child_request_mutations_stamped(
            &eng(EngineKind::Sglang),
            "/v1/chat/completions",
            json_body(&body),
            Some(&pre),
            Some("qwen3-1.7b:eternis-anonymizer-qwen3-1"),
            None,
        );
        let v = parse(&out);
        assert_eq!(
            v["model"],
            json!("qwen3-1.7b:eternis-anonymizer-qwen3-1"),
            "variant stamp (colon form) must win over the registration-name stamp"
        );
        assert_eq!(
            v.pointer("/stream_options/include_usage"),
            Some(&json!(true)),
            "usage flag must survive the variant stamp"
        );
    }

    #[test]
    fn unit__mutations__mlx_stamp_applies_across_routes() {
        // The stamp is path-independent (mlx serves the full path id);
        // embeddings-shaped bodies keep their model field re-stamped.
        let body = json!({"model": "store-name", "input": "x"});
        let out = apply_child_request_mutations(
            &eng(EngineKind::Mlx),
            "/v1/embeddings",
            json_body(&body),
            None,
        );
        let v = parse(&out);
        assert_eq!(v["model"], json!("/models/qwen2.5-0.5b-instruct-4bit.d"));
    }

    // --- record_buffered_chat -------------------------------------------

    #[test]
    fn unit__strip_json_fence__whole_content_variants() {
        // canonical decorated shape
        assert_eq!(
            strip_json_fence("```json\n{\"city\": \"Oslo\"}\n```"),
            "{\"city\": \"Oslo\"}"
        );
        // bare fence, no info string
        assert_eq!(strip_json_fence("```\n42\n```"), "42");
        // fence with no newline after the info string
        assert_eq!(strip_json_fence("```{\"a\": 1}```"), "{\"a\": 1}");
        // surrounding whitespace tolerated
        assert_eq!(
            strip_json_fence("  ```json\n{\"a\": 1}\n```  "),
            "{\"a\": 1}"
        );
        // NOT whole-content: prose-wrapped fences stay verbatim
        let prose = "Here you go:\n```json\n{\"a\": 1}\n```";
        assert_eq!(strip_json_fence(prose), prose);
        // unterminated fence stays (broken output, client sees raw truth)
        let open = "```json\n{\"a\": 1}";
        assert_eq!(strip_json_fence(open), open);
        // fence-free content untouched
        assert_eq!(strip_json_fence("{\"a\": 1}"), "{\"a\": 1}");
        assert_eq!(strip_json_fence(""), "");
        assert_eq!(strip_json_fence("plain text"), "plain text");
    }

    #[test]
    fn unit__normalize_json_fences__trailing_commentary_extracts_span() {
        use serde_json::json;
        // The mlx-lane incident shape: fenced JSON followed by a note the
        // whole-content fast path refuses to touch - the demand licensed
        // extracting the first balanced object instead.
        let mut v = json!({"choices": [
            {"index": 0, "message": {"role": "assistant", "content":
                "```json\n{\n  \"city\": \"Oslo\",\n  \"temp_c\": 5\n}\n```\n\nNote: The temperature value of `5` is an example and not based on any real data."}}
        ]});
        assert!(normalize_json_fences(&mut v));
        let out = v["choices"][0]["message"]["content"].as_str().unwrap();
        let parsed: serde_json::Value = serde_json::from_str(out).expect("bare JSON");
        assert_eq!(parsed["city"], "Oslo");
        assert_eq!(parsed["temp_c"], 5);
        assert!(!out.contains("```"));
        assert!(!out.contains("Note:"));
    }

    #[test]
    fn unit__normalize_json_fences__prose_intro_and_array_span() {
        use serde_json::json;
        // prose introducing a fenced object, then a fenced array with a
        // trailing remark - both extract their first balanced span
        let mut v = json!({"choices": [
            {"index": 0, "message": {"role": "assistant", "content":
                "Here is the summary you asked for:\n```json\n{\"city\": \"Oslo\"}\n```\nEnjoy!"}},
            {"index": 1, "message": {"role": "assistant", "content":
                "```\n[1, 2, 3]\n``` - sorted"}}
        ]});
        assert!(normalize_json_fences(&mut v));
        assert_eq!(
            v["choices"][0]["message"]["content"],
            json!("{\"city\": \"Oslo\"}")
        );
        assert_eq!(v["choices"][1]["message"]["content"], json!("[1, 2, 3]"));
    }

    #[test]
    fn unit__normalize_json_fences__no_valid_span_ships_verbatim() {
        use serde_json::json;
        // decorated text without any complete balanced span must NOT be
        // silently rewritten - the client sees the raw truth
        let decorated = "```json\n{\"unterminated\": ";
        let mut v = json!({"choices": [
            {"index": 0, "message": {"role": "assistant", "content": decorated}}
        ]});
        assert!(!normalize_json_fences(&mut v));
        assert_eq!(v["choices"][0]["message"]["content"], json!(decorated));
        // a demand met with plain prose (no braces at all) also rides through
        let prose = "I cannot produce JSON for that request.";
        let mut v2 = json!({"choices": [
            {"index": 0, "message": {"role": "assistant", "content": prose}}
        ]});
        assert!(!normalize_json_fences(&mut v2));
        assert_eq!(v2["choices"][0]["message"]["content"], json!(prose));
    }

    #[test]
    fn unit__normalize_json_fences__strips_every_choice_under_demand() {
        use serde_json::json;
        let mut v = json!({"choices": [
            {"index": 0, "message": {"role": "assistant", "content": "```json\n{\"a\": 1}\n```"}},
            {"index": 1, "message": {"role": "assistant", "content": "{\"b\": 2}"}},
            {"index": 2, "message": {"role": "assistant", "content": null}}
        ]});
        assert!(normalize_json_fences(&mut v));
        assert_eq!(v["choices"][0]["message"]["content"], json!("{\"a\": 1}"));
        // unfenced and non-string contents ride through untouched
        assert_eq!(v["choices"][1]["message"]["content"], json!("{\"b\": 2}"));
        assert!(v["choices"][2]["message"]["content"].is_null());
        // idempotent on a second pass
        assert!(!normalize_json_fences(&mut v));
        // no choices array = no-op
        let mut bare = json!({"error": "x"});
        assert!(!normalize_json_fences(&mut bare));
    }

    #[test]
    fn unit__structured_output_kind__dialect_vocabulary() {
        use serde_json::json;
        // json_schema via response_format.type
        assert_eq!(
            structured_output_kind(Some(&json!({
                "response_format": {"type": "json_schema", "json_schema": {"name": "x"}}
            }))),
            Some("json_schema")
        );
        // json_object
        assert_eq!(
            structured_output_kind(Some(&json!({"response_format": {"type": "json_object"}}))),
            Some("json_object")
        );
        // raw grammar passthrough (R9)
        assert_eq!(
            structured_output_kind(Some(&json!({"grammar": "root ::= [0-9]+"}))),
            Some("gbnf")
        );
        // response_format wins over an (unusual) co-present grammar
        assert_eq!(
            structured_output_kind(Some(&json!({
                "response_format": {"type": "json_object"},
                "grammar": "root ::= \"a\""
            }))),
            Some("json_object")
        );
        // plain text is NOT a constraint - no receipt
        assert_eq!(
            structured_output_kind(Some(&json!({"response_format": {"type": "text"}}))),
            None
        );
        assert_eq!(structured_output_kind(Some(&json!({"messages": []}))), None);
        assert_eq!(structured_output_kind(None), None);
        // empty grammar = absent
        assert_eq!(structured_output_kind(Some(&json!({"grammar": ""}))), None);
    }

    #[test]
    fn unit__finalize_buffered_body__marker_free_body_ships_engine_bytes() {
        // Engine-original key order (deliberately NOT alphabetical) with
        // marker-free content: the zero-parse fast path must return the
        // exact input bytes - no parse, no re-serialization, no reorder.
        let raw = br#"{"id":"x","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"clean prose answer"},"finish_reason":"stop"}],"model":"m","usage":{"prompt_tokens":5,"completion_tokens":3}}"#;
        assert_eq!(
            finalize_buffered_body(raw, true, false, false, "m"),
            raw.to_vec()
        );
    }

    #[test]
    fn unit__finalize_buffered_body__think_markers_still_suppress() {
        let raw = br#"{"choices":[{"index":0,"message":{"role":"assistant","content":"<think>why</think>answer"}}],"model":"m"}"#;
        let out = finalize_buffered_body(raw, true, false, false, "m");
        let v: serde_json::Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v["choices"][0]["message"]["content"], json!("answer"));
    }

    #[test]
    fn unit__finalize_buffered_body__risk_bearing_clean_body_keeps_engine_bytes() {
        // HTML-ish content trips the risk scan (full path runs), but
        // suppression changes nothing - accurate `touched` keeps the
        // engine's original byte order instead of re-serializing.
        let raw = br#"{"zz":{"a":1},"choices":[{"index":0,"message":{"role":"assistant","content":"<div>hi</div> done"}}],"model":"m"}"#;
        assert_eq!(
            finalize_buffered_body(raw, true, false, false, "m"),
            raw.to_vec()
        );
    }

    #[test]
    fn unit__finalize_buffered_body__restamp_lane_and_fail_open_unchanged() {
        // Restamp fires: model rewritten to the caller's spelling.
        let raw = br#"{"model":"default","choices":[]}"#;
        let out = finalize_buffered_body(raw, false, true, false, "my-model");
        let v: serde_json::Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v["model"], json!("my-model"));
        // Model already correct: no mutation, original bytes ship.
        let raw = br#"{"model":"my-model","choices":[]}"#;
        assert_eq!(
            finalize_buffered_body(raw, false, true, false, "my-model"),
            raw.to_vec()
        );
        // No guarded lane: unparseable bodies pass through untouched.
        for flags in [(false, false, false), (true, false, false)] {
            assert_eq!(
                finalize_buffered_body(b"not json", flags.0, flags.1, flags.2, "m"),
                b"not json".to_vec()
            );
        }
    }

    #[test]
    fn unit__record_buffered_chat__usage_records_warm() {
        let obs = std::sync::Arc::new(crate::state::CacheObs::new());
        let body = json!({"choices": [], "usage": {
            "prompt_tokens": 120,
            "prompt_tokens_details": {"cached_tokens": 96},
            "completion_tokens": 4,
        }});
        record_buffered_chat(&obs, "m", &serde_json::to_vec(&body).unwrap(), 0.25);
        assert_eq!(obs.prompt_tokens.load(Ordering::Relaxed), 120);
        assert_eq!(obs.cached_tokens.load(Ordering::Relaxed), 96);
        assert_eq!(obs.unclassified.load(Ordering::Relaxed), 0);
        let mut warm = String::new();
        obs.ttft_warm.render(&mut warm);
        assert!(warm.contains("_count 1"), "{warm}");
    }

    #[test]
    fn unit__record_buffered_chat__no_usage_or_bad_json_is_miss() {
        let obs = std::sync::Arc::new(crate::state::CacheObs::new());
        record_buffered_chat(
            &obs,
            "m",
            &serde_json::to_vec(&json!({"choices": []})).unwrap(),
            0.1,
        );
        record_buffered_chat(&obs, "m", b"not json", 0.1);
        assert_eq!(obs.unclassified.load(Ordering::Relaxed), 2);
        assert_eq!(obs.prompt_tokens.load(Ordering::Relaxed), 0);
    }

    // --- CacheTap bounded tail ------------------------------------------

    #[test]
    fn unit__cache_tap__oversized_chunk_keeps_last_8kib() {
        let tap = CacheTap::new();
        let big: Vec<u8> = (0..16 * 1024u32).map(|i| (i % 251) as u8).collect();
        tap.push(&big);
        let t = tap.tail.lock().unwrap();
        assert_eq!(t.len(), 8 * 1024);
        assert_eq!(&t[..], &big[big.len() - 8 * 1024..], "tail = last 8KiB");
    }

    #[test]
    fn unit__cache_tap__small_pushes_drain_oldest() {
        let tap = CacheTap::new();
        for i in 0..1000u32 {
            tap.push(format!("line-{i:04} ").as_bytes());
        }
        let t = tap.tail.lock().unwrap();
        assert!(t.len() <= 8 * 1024, "{}", t.len());
        let s = String::from_utf8_lossy(&t.clone()).into_owned();
        assert!(!s.contains("line-0000"), "oldest drained: {s}");
        assert!(s.contains("line-0999"), "newest kept: {s}");
    }

    // --- CacheObsFinisher classification --------------------------------

    fn finisher_with(
        chunks: &[&[u8]],
        first_ns: u64,
        chat: bool,
    ) -> std::sync::Arc<crate::state::CacheObs> {
        let tap = std::sync::Arc::new(CacheTap::new());
        for c in chunks {
            tap.push(c);
        }
        let obs = std::sync::Arc::new(crate::state::CacheObs::new());
        let first = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(first_ns));
        drop(CacheObsFinisher {
            tap,
            obs: std::sync::Arc::clone(&obs),
            first_ns: first,
            chat,
            model: "m".to_string(),
        });
        obs
    }

    const USAGE_FINAL: &str = concat!(
        "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],",
        "\"usage\":{\"prompt_tokens\":120,",
        "\"prompt_tokens_details\":{\"cached_tokens\":96},",
        "\"completion_tokens\":4}}\n\n",
        "data: [DONE]\n\n"
    );

    #[test]
    fn unit__cache_finisher__usage_with_cached_records_warm_with_ttft() {
        let obs = finisher_with(&[USAGE_FINAL.as_bytes()], 50_000_000, true);
        assert_eq!(obs.prompt_tokens.load(Ordering::Relaxed), 120);
        assert_eq!(obs.cached_tokens.load(Ordering::Relaxed), 96);
        assert_eq!(obs.unclassified.load(Ordering::Relaxed), 0);
        let mut warm = String::new();
        obs.ttft_warm.render(&mut warm);
        assert!(warm.contains("_count 1"), "warm + measured TTFT: {warm}");
    }

    #[test]
    fn unit__cache_finisher__no_usage_is_miss() {
        let chunks = ["data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n".as_bytes()];
        let obs = finisher_with(&chunks, 0, true);
        assert_eq!(obs.unclassified.load(Ordering::Relaxed), 1);
        assert_eq!(obs.prompt_tokens.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn unit__cache_finisher__non_chat_is_no_op() {
        let obs = finisher_with(&[USAGE_FINAL.as_bytes()], 50_000_000, false);
        assert_eq!(obs.unclassified.load(Ordering::Relaxed), 0);
        assert_eq!(obs.prompt_tokens.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn unit__cache_finisher__prose_literal_earlier_loses_to_final_usage() {
        // Pin (regression contract): generated prose may contain the
        // literal `"prompt_tokens"` - classification must read the FINAL
        // usage event, never the prose occurrence.
        let prose = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":",
            "\"echo {\\\"prompt_tokens\\\": 9999, \\\"cached_tokens\\\": 9999}\"",
            "}}]}\n\n"
        );
        let obs = finisher_with(&[prose.as_bytes(), USAGE_FINAL.as_bytes()], 0, true);
        assert_eq!(obs.prompt_tokens.load(Ordering::Relaxed), 120, "usage wins");
        assert_eq!(obs.cached_tokens.load(Ordering::Relaxed), 96, "usage wins");
        assert_eq!(obs.unclassified.load(Ordering::Relaxed), 0);
    }
}

#[cfg(test)]
mod repair_lane_tests {
    use super::*;

    #[test]
    #[allow(non_snake_case)]
    fn unit__balance_close_json__unterminated_string_then_brackets() {
        // Truncated string value: close the quote only.
        assert_eq!(balance_close_json("\"Tok").as_deref(), Some("\"Tok\""));
        // Truncated object with the string still open: quote, then the
        // bracket, in that order.
        assert_eq!(
            balance_close_json("{\"city\": \"Tok").as_deref(),
            Some("{\"city\": \"Tok\"}")
        );
        // Nested truncation closes inside-out.
        assert_eq!(
            balance_close_json("{\"a\": [{\"b\": 1").as_deref(),
            Some("{\"a\": [{\"b\": 1}]}")
        );
        // An escaped quote never ends the string - the closer lands
        // after the real content.
        assert_eq!(
            balance_close_json("{\"a\": \"x\\\"").as_deref(),
            Some("{\"a\": \"x\\\"\"}")
        );
    }

    #[test]
    #[allow(non_snake_case)]
    fn unit__balance_close_json__corrupt_beyond_truncation_is_none() {
        // Mismatched closer: not a truncation, unfixable.
        assert_eq!(balance_close_json("}"), None);
        assert_eq!(balance_close_json("{\"a\": 1]"), None);
        // Already balanced: nothing to append -> no repair.
        assert_eq!(balance_close_json("{\"a\": 1}"), None);
        assert_eq!(balance_close_json(""), None);
    }

    #[test]
    #[allow(non_snake_case)]
    fn unit__repair_tool_args_history__lossless_truncation_repair() {
        let mut v = serde_json::json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "weather in Tokyo?"},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "call_1", "type": "function",
                     "function": {"name": "get_weather", "arguments": "{\"city\": \"Tok"}}
                ]},
                {"role": "tool", "tool_call_id": "call_1", "content": "tool error: truncated"}
            ]
        });
        let note = repair_tool_args_history(&mut v);
        assert_eq!(note.as_deref(), Some("repaired=1 dropped=0"));
        let args = v["messages"][1]["tool_calls"][0]["function"]["arguments"]
            .as_str()
            .expect("args");
        assert!(serde_json::from_str::<serde_json::Value>(args).is_ok());
        // The tool result is NOT orphaned - it stays for the model.
        assert_eq!(v["messages"][2]["role"], "tool");
    }

    #[test]
    #[allow(non_snake_case)]
    fn unit__repair_tool_args_history__uncorruptible_entry_dropped_with_orphan() {
        let mut v = serde_json::json!({
            "messages": [
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "call_bad", "type": "function",
                     "function": {"name": "f", "arguments": "not json at all"}},
                    {"id": "call_ok", "type": "function",
                     "function": {"name": "g", "arguments": "{\"x\": 1}"}}
                ]},
                {"role": "tool", "tool_call_id": "call_bad", "content": "err"},
                {"role": "tool", "tool_call_id": "call_ok", "content": "ok"}
            ]
        });
        let note = repair_tool_args_history(&mut v);
        assert_eq!(note.as_deref(), Some("repaired=0 dropped=1"));
        // The corrupt call is gone, its orphaned result went with it,
        // and the healthy pair survived untouched.
        let calls = v["messages"][0]["tool_calls"].as_array().expect("calls");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["id"], "call_ok");
        assert_eq!(v["messages"].as_array().expect("messages").len(), 2);
        assert_eq!(v["messages"][1]["tool_call_id"], "call_ok");
    }

    #[test]
    #[allow(non_snake_case)]
    fn unit__repair_tool_args_history__clean_history_is_untouched() {
        let mut v = serde_json::json!({
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "tool_calls": [
                    {"id": "c", "type": "function",
                     "function": {"name": "f", "arguments": "{\"a\": 2}"}}
                ]}
            ]
        });
        assert_eq!(repair_tool_args_history(&mut v), None);
        // Non-array messages shape: nothing to do.
        let mut bare = serde_json::json!({"messages": "nope"});
        assert_eq!(repair_tool_args_history(&mut bare), None);
    }

    #[test]
    #[allow(non_snake_case)]
    fn unit__is_llamacpp_parse_error_500__signature_gates() {
        // nlohmann parse_error body (live-captured shape, T10 run).
        let nlohmann = br#"{"error":{"code":500,"message":"json.exception.parse_error.101 ... \"Tok ...","type":"server_error"}}"#;
        assert!(is_llamacpp_parse_error_500(nlohmann));
        // Any other 500 body: both markers required.
        assert!(!is_llamacpp_parse_error_500(
            br#"{"error":{"message":"internal"}}"#
        ));
        assert!(!is_llamacpp_parse_error_500(
            b"parse_error without the exception prefix"
        ));
    }
}

#[cfg(test)]
#[allow(non_snake_case)]
mod body_needs_vision_tests {
    use super::body_needs_vision;

    #[test]
    fn unit__body_needs_vision__chat_image_tag__detected() {
        let body = serde_json::json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "what is this"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
                ]
            }]
        });
        assert!(body_needs_vision(&body, false));
    }

    #[test]
    fn unit__body_needs_vision__chat_bare_image_url_key__detected() {
        // Some clients omit the type tag; the bare key is the signal.
        let body = serde_json::json!({
            "messages": [{
                "role": "user",
                "content": [{"image_url": {"url": "https://example.test/cat.png"}}]
            }]
        });
        assert!(body_needs_vision(&body, false));
    }

    #[test]
    fn unit__body_needs_vision__chat_video_tag_variants__detected() {
        // b11147 #27921: chat accepts input_video/video_url aliases and
        // data:video/* URIs - every spelling needs a projector replica.
        for tag in ["input_video", "video_url"] {
            let body = serde_json::json!({
                "messages": [{
                    "role": "user",
                    "content": [{"type": tag, tag: "data:video/mp4;base64,AAAA"}]
                }]
            });
            assert!(body_needs_vision(&body, false), "type tag {tag}");
        }
    }

    #[test]
    fn unit__body_needs_vision__chat_bare_video_key__detected() {
        let body = serde_json::json!({
            "messages": [{
                "role": "user",
                "content": [{"video_url": "https://example.test/clip.mp4"}]
            }]
        });
        assert!(body_needs_vision(&body, false));
    }

    #[test]
    fn unit__body_needs_vision__chat_input_audio_tag__detected() {
        // Audit MM6: upstream server accepts input_audio items (data or
        // URL) - they ride the projector lane like images.
        let body = serde_json::json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "transcribe this"},
                    {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}
                ]
            }]
        });
        assert!(body_needs_vision(&body, false));
    }

    #[test]
    fn unit__body_needs_vision__chat_bare_input_audio_key__detected() {
        let body = serde_json::json!({
            "messages": [{
                "role": "user",
                "content": [{"input_audio": {"data": "AAAA", "format": "wav"}}]
            }]
        });
        assert!(body_needs_vision(&body, false));
    }

    #[test]
    fn unit__body_needs_vision__anthropic_audio_block__detected() {
        // Anthropic shape: {type: "audio", source: {...}}.
        let body = serde_json::json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "what does it say"},
                    {"type": "audio", "source": {"type": "base64", "media_type": "audio/wav", "data": "AAAA"}}
                ]
            }]
        });
        assert!(body_needs_vision(&body, false));
    }

    #[test]
    fn unit__body_needs_vision__embeddings_content_array_image__detected() {
        // OpenRouter multimodal-embedding shape (accepted by llama-server):
        // parts nest under input[i].content - without this scan the child
        // spawns projector-less and rejects the request itself.
        let body = serde_json::json!({
            "input": [
                {"content": [
                    {"type": "text", "text": "describe"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
                ]}
            ]
        });
        assert!(body_needs_vision(&body, false));
    }

    #[test]
    fn unit__body_needs_vision__embeddings_content_array_text_only__not_detected() {
        let body = serde_json::json!({
            "input": [{"content": [{"type": "text", "text": "plain"}]}]
        });
        assert!(!body_needs_vision(&body, false));
    }

    #[test]
    fn unit__body_needs_vision__responses_function_call_output_image__detected() {
        // b11147 #22575: a tool result may return an image - the child
        // renders it as an image part on the tool message.
        let body = serde_json::json!({
            "input": [
                {"type": "message", "role": "user", "content": "inspect the frame"},
                {"type": "function_call", "call_id": "c1", "name": "grab", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c1",
                 "output": [{"type": "input_image", "image_url": "data:image/png;base64,AAAA"}]}
            ]
        });
        assert!(body_needs_vision(&body, false));
    }

    #[test]
    fn unit__body_needs_vision__responses_function_call_output_text_only__not_detected() {
        let body = serde_json::json!({
            "input": [
                {"type": "message", "role": "user", "content": "summarize"},
                {"type": "function_call_output", "call_id": "c1", "output": [{"type": "input_text", "text": "42"}]}
            ]
        });
        assert!(!body_needs_vision(&body, false));
    }

    #[test]
    fn unit__body_needs_vision__text_only_chat__not_detected() {
        let body = serde_json::json!({
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]
        });
        assert!(!body_needs_vision(&body, false));
    }

    #[test]
    fn unit__body_needs_vision__ollama_images__detected_and_video_absent__not_detected() {
        let with_images = serde_json::json!({
            "messages": [{"role": "user", "content": "hi", "images": ["AAAA"]}]
        });
        assert!(body_needs_vision(&with_images, true));
        // The ollama wire shape has no video field (api.md): a video URL
        // riding messages[].content must NOT trip the ollama detector.
        let text_only = serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}]
        });
        assert!(!body_needs_vision(&text_only, true));
    }
}

#[cfg(test)]
#[allow(non_snake_case)]
mod resolve_model_tests {
    use super::*;
    use blazar_core::{BlazarDirs, ModelRow, Store};

    #[test]
    fn unit__weights_are_projector__matches_only_the_gguf_clip_architecture() {
        for arch in ["clip", "CLIP", "Clip"] {
            let mut r = row("ocr");
            r.arch = Some(arch.into());
            assert!(
                weights_are_projector(&r),
                "{arch} is the GGUF projector architecture"
            );
        }
        for arch in ["CLIPModel", "glm4", "llama"] {
            let mut r = row("m");
            r.arch = Some(arch.into());
            assert!(!weights_are_projector(&r), "{arch} is model weights");
        }
        assert!(!weights_are_projector(&row("m")));
    }

    fn row(name: &str) -> ModelRow {
        ModelRow {
            name: name.to_string(),
            repo: format!("registry.ollama.ai/library/{name}"),
            quant: "q4_k_m".to_string(),
            path: format!("/models/{name}"),
            bytes: 1,
            sha256: None,
            mmproj_path: None,
            components: vec![],
            shards: 1,
            arch: None,
            params: None,
            ctx_train: None,
            pulled_at: 0,
            last_used_at: 0,

            license: None,
        }
    }

    fn store_with(names: &[&str]) -> (tempfile::TempDir, Store) {
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        let store = Store::open(&dirs).unwrap();
        for n in names {
            store.upsert_model(&row(n)).unwrap();
        }
        (tmp, store)
    }

    #[test]
    fn unit__resolve_model_typed__separates_ladder_miss_from_store_failure() {
        // A healthy store that finds no unique row answers on the INNER
        // `Err` (a 404). A store whose query fails answers on the OUTER
        // `Err` (a 503). Folding the two is what made a broken store
        // report "model not found" for every request.
        let (_tmp, store) = store_with(&["m1"]);
        let miss = resolve_model_typed(&store, "nope").expect("store is healthy");
        let message = miss.expect_err("an unknown name is a ladder miss");
        assert!(message.contains("not found"), "{message}");

        store
            .conn()
            .execute_batch("DROP TABLE models;")
            .expect("drop the models table through a raw handle");
        let failed = resolve_model_typed(&store, "m1");
        let error = failed.expect_err("an unreadable models table is a store failure");
        assert!(error.to_string().contains("models"), "{error}");
    }

    #[test]
    fn unit__resolve_model__colon_tag_swaps_onto_exact_row() {
        // Regression pin (2026-09-14 validate run.colon): the live store
        // qwen2.5-0.5b + qwen2.5-0.5b-instruct + qwen2.5-1.5b-instruct
        // made `qwen2.5:0.5b` 404 as "ambiguous" - the tag was discarded
        // and the bare prefix matched three rows. The colon form must
        // resolve through the shared exact/swap rule like the CLI does.
        let (_tmp, store) = store_with(&[
            "qwen2.5-0.5b",
            "qwen2.5-0.5b-instruct",
            "qwen2.5-1.5b-instruct",
        ]);
        let m = resolve_model(&store, "qwen2.5:0.5b").expect("colon tag resolves");
        assert_eq!(m.name, "qwen2.5-0.5b");
    }

    #[test]
    fn unit__resolve_model__lora_variant_resolves_base_row() {
        let (_tmp, store) = store_with(&["qwen2.5-0.5b", "qwen2.5-1.5b-instruct"]);
        // The stem is not part of model resolution: every spelling of
        // the base keeps working with the suffix attached.
        let m = resolve_model(&store, "qwen2.5-0.5b+rsmma").expect("variant resolves base");
        assert_eq!(m.name, "qwen2.5-0.5b");
        let m = resolve_model(&store, "qwen2.5:0.5b+rsmma").expect("colon+stem resolves base");
        assert_eq!(m.name, "qwen2.5-0.5b");
        let m = resolve_model(&store, "qwen2.5-0.5+rsmma").expect("prefix+stem resolves base");
        assert_eq!(m.name, "qwen2.5-0.5b");
        // Degenerate suffixes pass through and fail with the user's own
        // spelling (never a silent wrong-model match).
        let err = resolve_model(&store, "qwen2.5-0.5b+").unwrap_err();
        assert!(err.contains("qwen2.5-0.5b+"), "{err}");
    }

    #[test]
    fn unit__resolve_model__wrong_tag_stays_ambiguous_teaching() {
        // A tag that swaps onto no row must fail loud with the candidate
        // rows - never silently resolve a sibling.
        let (_tmp, store) = store_with(&[
            "qwen2.5-0.5b",
            "qwen2.5-0.5b-instruct",
            "qwen2.5-1.5b-instruct",
        ]);
        let err = resolve_model(&store, "qwen2.5:7b").unwrap_err();
        assert!(err.contains("ambiguous"), "err: {err}");
        assert!(err.contains("qwen2.5-0.5b-instruct"), "err: {err}");
        assert!(err.contains("qwen2.5-1.5b-instruct"), "err: {err}");
    }

    #[test]
    fn unit__resolve_model__colonless_exact_case_insensitive() {
        let (_tmp, store) = store_with(&["qwen2.5-0.5b", "qwen2.5-0.5b-instruct"]);
        let m = resolve_model(&store, "Qwen2.5-0.5b").expect("case-insensitive exact");
        assert_eq!(m.name, "qwen2.5-0.5b");
    }

    #[test]
    fn unit__resolve_model__unique_prefix_still_resolves() {
        let (_tmp, store) =
            store_with(&["qwen2.5-0.5b", "qwen2.5-0.5b-instruct", "nanbeige4.2-3b"]);
        let m = resolve_model(&store, "nanbeige").expect("unique prefix");
        assert_eq!(m.name, "nanbeige4.2-3b");
    }

    #[test]
    fn unit__resolve_model__typo_keeps_levenshtein_suggestion() {
        let (_tmp, store) = store_with(&["qwen2.5-0.5b"]);
        let err = resolve_model(&store, "qwen2.5-0.5c").unwrap_err();
        assert!(err.contains("did you mean"), "err: {err}");
        assert!(err.contains("qwen2.5-0.5b"), "err: {err}");
    }

    #[test]
    fn unit__child_model_stamp__per_engine_contract() {
        use blazar_core::engine_kind::EngineKind;
        use blazar_core::profile::Endpoint;
        let ref_for = |kind: EngineKind| blazar_runtime::EngineRef {
            name: "qwen2.5-0.5b-instruct-awq".to_string(),
            key: "qwen2.5-0.5b-instruct-awq".to_string(),
            kind,
            endpoint: Endpoint::Tcp {
                host: "127.0.0.1".to_string(),
                port: 1,
            },
            auth: None,
            model_path: "/models/qwen2.5-0.5b-instruct-4bit.d".to_string(),
        };
        let ref_named = |kind: EngineKind, name: &str| blazar_runtime::EngineRef {
            name: name.to_string(),
            key: name.to_string(),
            kind,
            endpoint: Endpoint::Tcp {
                host: "127.0.0.1".to_string(),
                port: 1,
            },
            auth: None,
            model_path: "/models/qwen2.5-0.5b-instruct-4bit.d".to_string(),
        };
        // mistral.rs: stable per-child id, never the row name.
        assert_eq!(
            child_model_stamp(&ref_for(EngineKind::MistralRs)),
            Some("default".to_string())
        );
        // sglang: the sanitized --served-model-name - its `model:tail`
        // parsing turns a forwarded quant tag into a phantom LoRA ask,
        // and its startup assert rejects any colon in the registration.
        assert_eq!(
            child_model_stamp(&ref_for(EngineKind::Sglang)),
            Some("qwen2.5-0.5b-instruct-awq".to_string())
        );
        // mlx: the child registers the FULL dir path as its served id.
        assert_eq!(
            child_model_stamp(&ref_for(EngineKind::Mlx)),
            Some("/models/qwen2.5-0.5b-instruct-4bit.d".to_string())
        );
        // ...so a quant-tagged row name is mapped colon-free, and the
        // stamp must stay byte-identical to what sglang_argv registers
        // (both derive from sglang_child_model_name).
        assert_eq!(
            child_model_stamp(&ref_named(
                EngineKind::Sglang,
                "qwen3.5-9b-eoq-v3:safetensors"
            )),
            Some("qwen3.5-9b-eoq-v3--safetensors".to_string())
        );
        // llamacpp (and anything else): indifferent single-model server,
        // the caller's spelling survives for response-echo fidelity.
        assert_eq!(child_model_stamp(&ref_for(EngineKind::LlamaCpp)), None);

        // The setter never invents a model field (absent stays absent)
        // and reports whether it actually changed the body.
        let mut v = serde_json::json!({"input": "x"});
        assert!(!set_child_model(&mut v, "default"));
        assert!(v.get("model").is_none());
        let mut v = serde_json::json!({"model": "caller-spelling"});
        assert!(set_child_model(&mut v, "default"));
        assert_eq!(v["model"], "default");
        // Re-stamping the same value is a no-op (byte-identical bodies).
        assert!(!set_child_model(&mut v, "default"));
    }

    // --- Think-dialect bridge (mistral.rs children) ----------------------

    #[test]
    fn unit__mutations__mistralrs_think_matrix() {
        use serde_json::json;
        let chat = "/v1/chat/completions";
        let bytes = |v: &serde_json::Value| axum::body::Bytes::from(v.to_string());

        // No think controls: mistral.rs defaults thinking ON - pin OFF.
        let out = apply_child_request_mutations(
            &eng(EngineKind::MistralRs),
            chat,
            bytes(&json!({"model": "default"})),
            None,
        );
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&out).unwrap(),
            json!({"model": "default", "enable_thinking": false})
        );

        // Kwargs on -> mirrored top-level (kwargs preserved, add-only).
        let out = apply_child_request_mutations(
            &eng(EngineKind::MistralRs),
            chat,
            bytes(&json!({
                "model": "default",
                "chat_template_kwargs": {"thinking": true}
            })),
            None,
        );
        let v = serde_json::from_slice::<serde_json::Value>(&out).unwrap();
        assert_eq!(v["enable_thinking"], json!(true));
        assert_eq!(v["chat_template_kwargs"]["thinking"], json!(true));

        // Kwargs off: already-off top-level stays untouched (no change ->
        // byte-identical body; the model stamp is a no-op on "default").
        let src = json!({
            "model": "default",
            "enable_thinking": false,
            "chat_template_kwargs": {"thinking": false}
        });
        let out =
            apply_child_request_mutations(&eng(EngineKind::MistralRs), chat, bytes(&src), None);
        assert_eq!(&out[..], src.to_string().as_bytes());

        // Effort vocabulary bridge: minimal -> off, max -> xhigh; an
        // effort request implies thinking on unless explicitly off.
        let out = apply_child_request_mutations(
            &eng(EngineKind::MistralRs),
            chat,
            bytes(&json!({"model": "default", "reasoning_effort": "minimal"})),
            None,
        );
        let v = serde_json::from_slice::<serde_json::Value>(&out).unwrap();
        assert_eq!(v["reasoning_effort"], json!("off"));
        assert_eq!(v["enable_thinking"], json!(true));

        let out = apply_child_request_mutations(
            &eng(EngineKind::MistralRs),
            chat,
            bytes(&json!({"model": "default", "reasoning_effort": "max"})),
            None,
        );
        let v = serde_json::from_slice::<serde_json::Value>(&out).unwrap();
        assert_eq!(v["reasoning_effort"], json!("xhigh"));

        // Explicit top-level true survives (kwargs absent -> none added).
        let out = apply_child_request_mutations(
            &eng(EngineKind::MistralRs),
            chat,
            bytes(&json!({"model": "default", "enable_thinking": true})),
            None,
        );
        let v = serde_json::from_slice::<serde_json::Value>(&out).unwrap();
        assert_eq!(v["enable_thinking"], json!(true));
        assert!(v.get("chat_template_kwargs").is_none());

        // Explicit top-level false survives too.
        let out = apply_child_request_mutations(
            &eng(EngineKind::MistralRs),
            chat,
            bytes(&json!({"model": "default", "enable_thinking": false})),
            None,
        );
        let v = serde_json::from_slice::<serde_json::Value>(&out).unwrap();
        assert_eq!(v["enable_thinking"], json!(false));
    }

    #[test]
    fn unit__mutations__think_scope_guards() {
        use serde_json::json;
        let chat = "/v1/chat/completions";
        let bytes = |v: &serde_json::Value| axum::body::Bytes::from(v.to_string());
        let no_controls = json!({"model": "default"});

        // Non-mistral.rs kinds: byte-identical (llamacpp defaults are the
        // template-sniffing lane's job, not this bridge's).
        let out = apply_child_request_mutations(
            &eng(EngineKind::LlamaCpp),
            chat,
            bytes(&no_controls),
            None,
        );
        assert_eq!(&out[..], no_controls.to_string().as_bytes());
        // sglang always re-stamps (its registration name derives from
        // the engine row, never the caller's spelling).
        let out = apply_child_request_mutations(
            &eng(EngineKind::Sglang),
            chat,
            bytes(&no_controls),
            None,
        );
        assert_eq!(
            &out[..],
            json!({"model": "qwen2.5-0.5b-instruct-awq"})
                .to_string()
                .as_bytes()
        );

        // Non-chat paths (embeddings, tokenize) never gain think pins
        // (the model stamp still applies - path-independent contract).
        let out = apply_child_request_mutations(
            &eng(EngineKind::MistralRs),
            "/v1/embeddings",
            bytes(&no_controls),
            None,
        );
        assert_eq!(&out[..], no_controls.to_string().as_bytes());

        // Query-string suffix still counts as the chat path.
        let out = apply_child_request_mutations(
            &eng(EngineKind::MistralRs),
            "/v1/chat/completions?api-key=x",
            bytes(&no_controls),
            None,
        );
        assert_ne!(&out[..], no_controls.to_string().as_bytes());

        // Unparseable body passes through for the child to reject.
        let junk = axum::body::Bytes::from_static(b"not json");
        let out =
            apply_child_request_mutations(&eng(EngineKind::MistralRs), chat, junk.clone(), None);
        assert_eq!(out, junk);

        // Value-level core is the same contract for lane-held bodies.
        let mut v = json!({"model": "default"});
        assert!(normalize_think_in_value(EngineKind::MistralRs, &mut v));
        assert_eq!(v["enable_thinking"], json!(false));
        // Second pass on the normalized body: no change (idempotent).
        assert!(!normalize_think_in_value(EngineKind::MistralRs, &mut v));
        // Non-mistral.rs kinds never touch the value.
        let mut other = json!({"model": "default"});
        assert!(!normalize_think_in_value(EngineKind::LlamaCpp, &mut other));
        assert!(other.get("enable_thinking").is_none());
    }

    #[test]
    fn unit__normalize_system_first__mid_list_blocks_hoist_and_merge() {
        use serde_json::json;
        // The opencode repro shape: a system block after user turns -
        // Qwen3-class templates raise on it verbatim.
        let mut v = json!({"messages": [
            {"role": "user", "content": "hi"},
            {"role": "system", "content": "be brief"},
            {"role": "assistant", "content": "hello"},
            {"role": "system", "content": "stay terse"},
            {"role": "user", "content": "bye"},
        ]});
        assert!(normalize_system_first_in_value(&mut v));
        let msgs = v["messages"].as_array().expect("still an array");
        assert_eq!(msgs.len(), 4, "two systems collapse into one: {msgs:?}");
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(msgs[0]["content"], "be brief\n\nstay terse");
        assert_eq!(msgs[1]["content"], "hi");
        assert_eq!(msgs[2]["content"], "hello");
        assert_eq!(msgs[3]["content"], "bye");
        // Idempotent: a second pass is a no-op.
        assert!(!normalize_system_first_in_value(&mut v));
    }

    #[test]
    fn unit__normalize_system_first__leading_single_system_untouched() {
        use serde_json::json;
        let mut v = json!({"messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u"},
        ]});
        assert!(!normalize_system_first_in_value(&mut v));
        // Two leading system blocks DO merge: the second sits at a
        // non-first template position even though it precedes every turn.
        let mut v = json!({"messages": [
            {"role": "system", "content": "a"},
            {"role": "system", "content": "b"},
            {"role": "user", "content": "u"},
        ]});
        assert!(normalize_system_first_in_value(&mut v));
        assert_eq!(v["messages"][0]["content"], "a\n\nb");
        assert_eq!(v["messages"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn unit__normalize_system_first__structured_content_fail_open() {
        use serde_json::json;
        // Multi-part system content (vision blocks) is left alone: the
        // child reports its own error rather than losing parts.
        let mut v = json!({"messages": [
            {"role": "user", "content": "hi"},
            {"role": "system", "content": [
                {"type": "text", "text": "be brief"},
            ]},
        ]});
        assert!(!normalize_system_first_in_value(&mut v));
        // No messages array at all (completions lane): untouched.
        let mut v = json!({"prompt": "hi"});
        assert!(!normalize_system_first_in_value(&mut v));
    }
}

#[cfg(test)]
mod header_probe_tests {
    #![allow(non_snake_case)]
    use super::{HeaderStall, SlotActivity, header_stall, slots_activity};

    /// `GET /slots` body -> is any slot mid-generation? `None` when the shape
    /// is not a bare array of slot objects (unknown is not guessed as idle).
    fn slots_any_processing(body: &serde_json::Value) -> Option<bool> {
        slots_activity(body).map(|activity| activity.generating)
    }

    #[test]
    fn unit__slots_any_processing__busy_idle_and_unknown_shapes() {
        let busy = serde_json::json!([
            {"id": 0, "is_processing": true, "prompt": "", "n_ctx": 4096},
        ]);
        assert_eq!(slots_any_processing(&busy), Some(true));

        // Multiple slots: any one generating counts (the probe asks "is
        // the child alive mid-work", not "is every slot busy").
        let mixed = serde_json::json!([
            {"id": 0, "is_processing": false, "prompt": "", "n_ctx": 4096},
            {"id": 1, "is_processing": true, "prompt": "", "n_ctx": 4096},
        ]);
        assert_eq!(slots_any_processing(&mixed), Some(true));

        let idle = serde_json::json!([
            {"id": 0, "is_processing": false, "prompt": "", "n_ctx": 4096},
        ]);
        assert_eq!(slots_any_processing(&idle), Some(false));

        // Unknown shapes are None, never guessed as idle: an engine that
        // wraps or renames the slot array must fall back to the legacy
        // wedged-child semantics rather than a false "healthy" verdict.
        assert_eq!(slots_any_processing(&serde_json::json!({})), None);
        assert_eq!(slots_any_processing(&serde_json::json!("ok")), None);
        assert_eq!(
            slots_any_processing(&serde_json::json!([{"id": 0}])),
            Some(false) // slot object without is_processing reads as not busy
        );
    }

    #[test]
    fn unit__slots_activity__collects_the_counters_that_must_move() {
        let live = serde_json::json!([
            {
                "id": 0,
                "is_processing": true,
                "id_task": 3,
                "n_prompt_tokens_processed": 30,
                "next_token": [{"has_next_token": true, "n_decoded": 28}],
            },
            {
                "id": 1,
                "is_processing": false,
                "id_task": 9,
                "n_prompt_tokens_processed": 5,
                "next_token": [{"n_decoded": 400}],
            },
        ]);
        assert_eq!(
            slots_activity(&live),
            Some(SlotActivity {
                generating: true,
                progress: vec![(Some(3), Some(30), Some(28))],
            })
        );

        // An engine that reports no counters is busy with unknown progress:
        // nothing to compare, so it can never read as a stall.
        let bare = serde_json::json!([{"id": 0, "is_processing": true, "prompt": ""}]);
        assert_eq!(
            slots_activity(&bare),
            Some(SlotActivity {
                generating: true,
                progress: Vec::new(),
            })
        );

        // An empty next_token array yields no decoded count, not an error.
        let evaluating = serde_json::json!([
            {
                "id": 0,
                "is_processing": true,
                "id_task": 7,
                "n_prompt_tokens_processed": 12,
                "next_token": [],
            },
        ]);
        assert_eq!(
            slots_activity(&evaluating).map(|activity| activity.progress),
            Some(vec![(Some(7), Some(12), None)])
        );

        assert_eq!(slots_activity(&serde_json::json!({})), None);
        assert_eq!(
            slots_activity(&serde_json::json!([{"id": 0, "is_processing": false}])),
            Some(SlotActivity {
                generating: false,
                progress: Vec::new(),
            })
        );
    }

    #[test]
    fn unit__header_stall__only_counters_frozen_for_a_whole_window_stall() {
        let before = SlotActivity {
            generating: true,
            progress: vec![(Some(3), Some(30), Some(28))],
        };
        let mut moved = before.clone();
        moved.progress[0].2 = Some(156);

        // First look: baseline only.
        assert_eq!(header_stall(None, &before), HeaderStall::Generating);
        // Counters moved: healthy, keep waiting.
        assert_eq!(header_stall(Some(&before), &moved), HeaderStall::Generating);
        // Same task, same counts, a whole window later: wedged.
        assert_eq!(header_stall(Some(&before), &before), HeaderStall::Stalled);
        // Unknown progress is never judged.
        let unknown = SlotActivity {
            generating: true,
            progress: Vec::new(),
        };
        assert_eq!(
            header_stall(Some(&unknown), &unknown),
            HeaderStall::Generating
        );
    }
}

#[cfg(test)]
mod child_retry_failure_tests {
    #![allow(non_snake_case)] // scenario-style test names
    use super::*;

    async fn body_string(resp: Response) -> String {
        let bytes = axum::body::to_bytes(resp.into_body(), 64 * 1024)
            .await
            .expect("rendered error body");
        String::from_utf8(bytes.to_vec()).expect("utf-8 error body")
    }

    #[tokio::test]
    async fn unit__child_retry_failure__revive_carries_the_typed_code_and_retry_after() {
        let fault = ChildRetryFailure::Revive(ReviveFailure {
            code: crate::error_codes::BlazarCode::EngineCircuitOpen,
            message: "engine request failed: boom; the lane could not be revived".to_string(),
            retry_after: Some(std::time::Duration::from_millis(2500)),
        });
        let resp = fault.openai_response();
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        let retry = resp
            .headers()
            .get(axum::http::header::RETRY_AFTER)
            .expect("retry-after while the circuit is open");
        // 2.5 s rounded up: never shorter than the window.
        assert_eq!(retry, "3");
        let body = body_string(resp).await;
        assert!(body.contains("ENGINE_CIRCUIT_OPEN"));
        assert!(body.contains("could not be revived"));
        assert_eq!(
            fault.message(),
            "engine request failed: boom; the lane could not be revived"
        );
    }

    /// A media-lane fault body names its class and its fix: the typed
    /// code decides the status, the hint rides in `details`, and a lane
    /// that passes no hint still shows the code's own remediation
    /// instead of an empty field.
    #[tokio::test]
    async fn unit__lane_fault_with_hint__typed_code_status_and_hint_in_details() {
        let resp = lane_fault_with_hint(
            crate::error_codes::BlazarCode::EngineCrashed,
            "whisper-server: exited before serving",
            "run it by hand from the engine dir",
        );
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
        let v: serde_json::Value =
            serde_json::from_str(&body_string(resp).await).expect("json body");
        assert_eq!(v["error"]["blazar_code"], "ENGINE_CRASHED");
        assert_eq!(v["error"]["code"], 502);
        assert_eq!(v["error"]["type"], "blazar_error");
        assert_eq!(
            v["error"]["message"],
            "whisper-server: exited before serving"
        );
        assert_eq!(v["error"]["details"], "run it by hand from the engine dir");

        let resp = lane_fault_with_hint(
            crate::error_codes::BlazarCode::NotFound,
            "voice not pulled",
            "",
        );
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
        let v: serde_json::Value =
            serde_json::from_str(&body_string(resp).await).expect("json body");
        assert_eq!(v["error"]["blazar_code"], "NOT_FOUND");
        assert_eq!(
            v["error"]["details"],
            crate::error_codes::BlazarCode::NotFound.remediation()
        );
        assert_ne!(v["error"]["details"].as_str().unwrap_or_default(), "");
    }

    #[tokio::test]
    async fn unit__child_retry_failure__retry_is_the_502_with_both_causes() {
        let resp = ChildRetryFailure::Retry(
            "engine request failed: first cause; retry on respawned child: second cause"
                .to_string(),
        )
        .openai_response();
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
        let body = body_string(resp).await;
        assert!(body.contains("first cause"));
        assert!(body.contains("second cause"));
    }
}
