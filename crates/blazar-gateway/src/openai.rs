//! OpenAI-compatible surface: byte-faithful proxy to the child engine.
//! Blazar never parses or rewrites these bodies - tool calls, structured
//! output, logprobs, `stream_options` ride through untouched (complaint #1
//! fidelity argument). Two deliberate exceptions, both additive and
//! user-explicit-wins: top-level `reasoning_effort` is bridged into
//! `chat_template_kwargs` on /chat/completions (llama-server reads the
//! kwarg, not the `OpenAI` field), and `stream_options.include_usage` is
//! injected on streams so token accounting survives translation.
//! `keep_alive` (the ollama API's model-lifetime control) is read on
//! /chat/completions and /completions with the same spellings and
//! dropped before the forward: it is Blazar's field, not the child's.

use std::sync::Arc;

use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{HeaderMap, Method, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use serde_json::json;

use crate::TraceId;
use crate::proxy::{
    admission_gate_slo, affinity_hash_bytes, ensure_with_admission, exclusive_intent_bytes,
    openai_error, openai_error_code, path_and_query, proxy_request,
};
use crate::queue::Priority;
use crate::state::AppState;

use axum::Extension;

/// GET /v1/models - synthesized from the local store (any pulled model is
/// servable; the engine is hot-swapped underneath).
/// Admission classification from the RAW request bytes: tool-bearing
/// bodies carry a `"tools"` member. A substring scan (no re-parse of an
/// already-validated body - the hot path parsed it once inside the
/// preflight block); a prompt that merely MENTIONS `"tools"` only
/// tightens its own admission class, never correctness.
pub(crate) fn body_has_tools(bytes: &[u8]) -> bool {
    bytes.windows(7).any(|w| w == b"\"tools\"")
}

/// Engine-advertised output modalities (llama-server b11572+
/// `architecture` object - e.g. native decision models). Read the
/// cache first; for a RUNNING llamacpp child with no cached row,
/// ask the child once and persist (bounded probe, same posture as
/// the `ps()` `/props` sleep check - listing waits at most the child's
/// own answer, and a miss changes nothing).
async fn model_modality_cache(
    state: &Arc<AppState>,
) -> std::collections::HashMap<String, Vec<String>> {
    let mut modality_cache: std::collections::HashMap<String, Vec<String>> = state
        .read_store_list_or_empty(
            "models.modalities_all",
            blazar_core::Store::all_model_modalities,
        )
        .into_iter()
        .collect();
    let uncached: Vec<_> = state
        .sup
        .live_http_endpoints()
        .into_iter()
        .filter(|e| e.kind == blazar_core::engine_kind::EngineKind::LlamaCpp)
        .filter(|e| !modality_cache.contains_key(&e.name))
        .collect();
    if !uncached.is_empty() {
        let probe_futs: Vec<_> = uncached
            .iter()
            .map(|e| {
                let base = crate::proxy::child_base(&e.endpoint);
                let url = format!("{base}/v1/models");
                let req = crate::proxy::child_auth(
                    crate::state::child_client(state, &e.endpoint).get(&url),
                    e,
                );
                let name = e.name.clone();
                async move {
                    match tokio::time::timeout(std::time::Duration::from_millis(1200), req.send())
                        .await
                    {
                        Ok(Ok(resp)) if resp.status().is_success() => {
                            let body = resp.json::<serde_json::Value>().await.ok()?;
                            // The child serves exactly one model; its
                            // first data entry is that model's card. A
                            // 200 without output_modalities caches an
                            // empty list - "none advertised" is a
                            // valid, final answer (no re-probe).
                            let card = body["data"].as_array()?.first()?;
                            let modalities: Vec<String> = card["architecture"]["output_modalities"]
                                .as_array()
                                .map(|a| {
                                    a.iter()
                                        .filter_map(|m| m.as_str().map(str::to_string))
                                        .collect()
                                })
                                .unwrap_or_default();
                            Some((name, modalities))
                        }
                        _ => None,
                    }
                }
            })
            .collect();
        for (name, modalities) in futures::future::join_all(probe_futs)
            .await
            .into_iter()
            .flatten()
        {
            if let Some(Err(e)) = state.with_store(|s| s.set_model_modalities(&name, &modalities)) {
                tracing::warn!("modalities cache write failed for {name}: {e}");
            }
            modality_cache.insert(name, modalities);
        }
    }
    modality_cache
}

pub async fn models(State(state): State<Arc<AppState>>) -> Response {
    let list = match state.read_store_list("models.list", blazar_core::Store::list_models) {
        Ok(list) => list,
        Err(message) => {
            return openai_error(
                503,
                &format!("store unavailable ({message}) - retry once the store recovers"),
            );
        }
    };
    let modality_cache = model_modality_cache(&state).await;
    // One decode of the installed engine rows for the whole listing:
    // every row below resolves against the same view.
    let engine_view = state.engine_view();
    let data: Vec<serde_json::Value> = list
        .iter()
        .map(|m| {
            // Which engine row WOULD serve this model right now (routed
            // lane, or the global active row in manual mode). null =
            // nothing can serve it - the spawn path teaches on use.
            let engine = engine_view
                .as_ref()
                .and_then(|view| crate::proxy::resolve_serving_with(&state, view, &m.name, &m.path))
                .and_then(|lane| lane.tag);
            // Blazar-native capability surface (audit MM13): vision from
            // the row's mmproj sidecar, engine-advertised output
            // modalities from the cache - union, deduped, sorted so the
            // card is stable across calls.
            let mut capabilities: Vec<String> = Vec::new();
            if m.mmproj_path.is_some() {
                capabilities.push("vision".to_string());
            }
            if let Some(mods) = modality_cache.get(&m.name) {
                for c in mods {
                    if !capabilities.contains(c) {
                        capabilities.push(c.clone());
                    }
                }
            }
            capabilities.sort();
            json!({
                "id": format!("{}:{}", m.name, m.quant.to_lowercase()),
                "object": "model",
                "owned_by": "blazar",
                "created": m.pulled_at,
                "engine": engine,
                "capabilities": capabilities,
            })
        })
        .collect();
    // Federation presence merge: peer listings ride along when the
    // fallback is armed. SNAPSHOT semantics - whatever the presence
    // cache holds right now (a peer not yet probed shows nothing until
    // the first fallback request warms it; listing must never block on
    // a network probe).
    let mut data = data;
    if crate::remotes::fallback_enabled(&state.cfg()) {
        // (owner, id) pairs from the presence cache in ONE lock pass;
        // an id two peers both list appears twice - each row names its
        // owner, clients disambiguate by picking one.
        let peer_rows = state
            .remote_presence
            .lock()
            .ok()
            .map(|m| {
                m.iter()
                    .flat_map(|(k, p)| {
                        let owner = k.split('|').next().unwrap_or("remote");
                        p.entries
                            .iter()
                            .map(move |id| (owner.to_string(), id.clone()))
                    })
                    .collect::<Vec<(String, String)>>()
            })
            .unwrap_or_default();
        let seen: std::collections::HashSet<String> = data
            .iter()
            .filter_map(|v| v["id"].as_str().map(str::to_string))
            .collect();
        for (owner, id) in peer_rows {
            if seen.contains(&id) {
                continue;
            }
            data.push(json!({
                "id": id,
                "object": "model",
                "owned_by": "blazar-remote",
                "engine": owner,
                "capabilities": [],
            }));
        }
    }
    axum::Json(json!({"object": "list", "data": data})).into_response()
}

/// POST /v1/embeddings - byte-proxied for normal models; gateway-
/// terminated (R1 late chunking) for models opted in via
/// `[model_overrides.<name>] late_chunking = true` (their child runs
/// `--pooling none`, which the OAI-compatible child route rejects, so the
/// gateway must pool). Input may be a string, an array of strings, or an
/// array of pre-tokenized int arrays.
// input lanes (string / string-array / pre-tokenized) + pooling dispatch
#[allow(clippy::too_many_lines)]
pub async fn embeddings(
    state: State<Arc<AppState>>,
    trace_ext: Option<Extension<TraceId>>,
    key_ext: Option<Extension<crate::keys::KeyCtx>>,
    uri: Uri,
    method: Method,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    // Resolve the model's registry row for the override lookup; on any
    // resolve miss fall through to the proxy path (it owns 404 shaping).
    let requested = extract_model(&body);
    // CLIP image-embedding rows terminate here: no chat child serves
    // them (the spawn-time arch gate refuses), so this is their only
    // surface. Model-aware: the candle lane serves CLIPModel-arch rows
    // ONLY - every other row (VLM with mmproj, unresolvable names,
    // remote intent) falls to the proxy path, where vision admission
    // and the child's own multimodal /v1/embeddings (image/audio/video
    // parts, llama-server with a projector) take over. No model field
    // keeps the candle lane: shape-only dispatch historically meant
    // CLIP, and clip::resolve owns the sole-row/pull teaching then.
    if req_has_image_input(&body)
        && requested.as_deref().is_none_or(|m| {
            state
                .read_store_or_absent("models.resolve", |s| {
                    crate::proxy::resolve_model_checked(s, m)
                        .map(crate::proxy::ModelResolution::found)
                })
                .is_some_and(|row| candle_lane_serves(row.arch.as_deref()))
        })
    {
        return clip_embeddings(state, key_ext, requested.as_deref(), body).await;
    }
    let late = requested.as_deref().is_some_and(|m| {
        state
            .read_store_or_absent("models.resolve", |s| {
                crate::proxy::resolve_model_checked(s, m).map(crate::proxy::ModelResolution::found)
            })
            .is_some_and(|row| state.cfg().effective_late_chunking(&row.name))
    });
    if !late {
        return openai_proxy(state, trace_ext, key_ext, uri, method, headers, body).await;
    }
    let model = requested.unwrap_or_default();
    // Per-key admission mirrors the proxy path (scope + rpm + count).
    if let Some(Extension(k)) = &key_ext
        && let Some(entry) = state.keys.entry(&k.name)
        && let Err(rej) = state.keys.admit(&entry, &model)
    {
        return rej.to_response();
    }
    let req: serde_json::Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return openai_error(400, &format!("invalid JSON: {e}")),
    };
    // Shape-check before admission so malformed input never loads a model.
    if !matches!(&req["input"], serde_json::Value::String(_))
        && !matches!(&req["input"], serde_json::Value::Array(a) if !a.is_empty())
    {
        return openai_error(400, "\"input\" must be a string or a non-empty array");
    }
    // Admission is shape-independent: one call serves all three input lanes.
    let (engine, _) = match crate::proxy::ensure_with_admission(
        &state,
        &model,
        crate::queue::Priority::Normal,
        crate::workload::classify_for(
            &state,
            &model,
            crate::workload::WorkloadSurface::Embeddings,
            false,
            false,
        ),
        None,
        false, // embeddings: text-only
        false, // text surface: diffusion rows teach the images lane
        false,
        false, // embeddings: dedicated child, not a generation lane
    )
    .await
    {
        Ok(ok) => ok,
        Err(resp) => return *resp,
    };
    let outcome = match &req["input"] {
        serde_json::Value::String(s) => {
            crate::latechunk::late_embed(&state, &engine, &model, std::slice::from_ref(s)).await
        }
        serde_json::Value::Array(items) => {
            let all_strings: Option<Vec<String>> = items
                .iter()
                .map(|v| v.as_str().map(str::to_string))
                .collect();
            if let Some(strings) = all_strings {
                crate::latechunk::late_embed(&state, &engine, &model, &strings).await
            } else {
                let all_int_arrays: Option<Vec<Vec<u64>>> = items
                    .iter()
                    .map(|v| {
                        v.as_array().map(|a| {
                            a.iter()
                                .filter_map(serde_json::Value::as_u64)
                                .collect::<Vec<u64>>()
                        })
                    })
                    .collect();
                match all_int_arrays {
                    Some(chunk_ids) => {
                        crate::latechunk::late_embed_pretokenized(
                            &state, &engine, &model, &chunk_ids,
                        )
                        .await
                    }
                    None => {
                        return openai_error(
                            400,
                            "late chunking: \"input\" must be a string, an array of strings, or an array of token-id arrays",
                        );
                    }
                }
            }
        }
        _ => unreachable!("shape checked above"),
    };
    match outcome {
        Ok(out) => {
            if let Some(Extension(k)) = &key_ext {
                state.keys.charge_tokens(&k.name, out.total_tokens);
            }
            late_openai_response(&model, out)
        }
        Err((code, msg)) => openai_error(code, &msg),
    }
}

/// True when the /v1/embeddings input array carries at least one
/// `image_url` part - the multimodal-embedding routing signal. Parts sit
/// directly on the element or nested in a content array (the `OpenRouter`
/// shape llama-server accepts).
fn req_has_image_input(body: &[u8]) -> bool {
    fn image_part(v: &serde_json::Value) -> bool {
        v.get("type").and_then(|t| t.as_str()) == Some("image_url") || v.get("image_url").is_some()
    }
    let Ok(req) = serde_json::from_slice::<serde_json::Value>(body) else {
        return false;
    };
    match &req["input"] {
        serde_json::Value::Array(items) => items.iter().any(|v| {
            image_part(v)
                || v.get("content")
                    .and_then(|c| c.as_array())
                    .is_some_and(|parts| parts.iter().any(image_part))
        }),
        _ => false,
    }
}

/// True when a resolved row belongs to the candle CLIP lane. The one
/// architecture an in-process candle lane can load (`CLIPModel` via the
/// clip module, `SiglipModel` via the siglip module); every other arch
/// (VLM towers, bert, speech) must ride the child proxy, whose
/// mmproj-equipped children serve multimodal embeddings natively.
fn candle_lane_serves(arch: Option<&str>) -> bool {
    matches!(arch, Some("CLIPModel" | "SiglipModel"))
}

/// CLIP image-embedding lane: accepts `input` as an array of
/// `{ "type": "image_url", "image_url": { "url": "data:image/...;base64,..." } }`
/// parts and returns one L2-normalized 512-d vector per image. Data-URLs
/// only - fetching remote images would be network egress this local-first
/// lane does not do. Text parts are refused with teaching (the CLIP text
/// tower is a deliberate follow-up, not a silent degradation).
// one endpoint owns data-url decode, lane split, and normalization together
#[allow(clippy::too_many_lines)]
async fn clip_embeddings(
    state: State<Arc<AppState>>,
    key_ext: Option<Extension<crate::keys::KeyCtx>>,
    requested: Option<&str>,
    body: Bytes,
) -> Response {
    let req: serde_json::Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return openai_error(400, &format!("invalid JSON: {e}")),
    };
    // Lane selection rides the resolved row's architecture: a named
    // SiglipModel row embeds via the siglip candle lane, everything
    // else via the clip lane. A model-less request (the historical
    // sole-row shape) tries the clip lane first and falls back to a
    // sole SigLIP row; when neither lane has anything, both pull
    // teachings are shown so the remedy names a real candidate.
    let lane_siglip = requested.is_some_and(|name| {
        state
            .read_store_or_absent("models.resolve", |s| {
                crate::proxy::resolve_model_checked(s, name)
                    .map(crate::proxy::ModelResolution::found)
            })
            .is_some_and(|row| row.arch.as_deref() == Some("SiglipModel"))
    });
    let resolved: Result<(String, std::path::PathBuf), String> = if lane_siglip {
        blazar_runtime::siglip::resolve(&state.dirs, requested)
    } else {
        match blazar_runtime::clip::resolve(&state.dirs, requested) {
            Ok(ok) => Ok(ok),
            Err(clip_err) => match blazar_runtime::siglip::resolve(&state.dirs, requested) {
                Ok(ok) => Ok(ok),
                Err(siglip_err) => Err(if requested.is_none() {
                    format!("{clip_err}; {siglip_err}")
                } else {
                    clip_err
                }),
            },
        }
    };
    let (model, weights) = match resolved {
        Ok(ok) => ok,
        Err(msg) => return openai_error(400, &msg),
    };
    // Per-key admission mirrors the late-chunking lane.
    if let Some(Extension(k)) = &key_ext
        && let Some(entry) = state.keys.entry(&k.name)
        && let Err(rej) = state.keys.admit(&entry, &model)
    {
        return rej.to_response();
    }
    let items = match &req["input"] {
        serde_json::Value::Array(items) if !items.is_empty() => items.clone(),
        _ => {
            return openai_error(
                400,
                "image embeddings: \"input\" must be a non-empty array of image_url parts",
            );
        }
    };
    // Elements may wrap their parts in a content array (the OpenRouter
    // multimodal-embedding shape llama-server accepts) - flatten them so
    // the candle lane serves the same request shape the child lane would.
    // Each part keeps the index of the ORIGINAL input element it came
    // from: teaching errors below must name the element the client sent,
    // not the flattened position.
    let mut parts: Vec<(usize, &serde_json::Value)> = Vec::with_capacity(items.len());
    for (orig_idx, item) in items.iter().enumerate() {
        match item.get("content").and_then(|c| c.as_array()) {
            Some(inner) => parts.extend(inner.iter().map(|p| (orig_idx, p))),
            None => parts.push((orig_idx, item)),
        }
    }
    let mut images = Vec::with_capacity(parts.len());
    for (idx, item) in &parts {
        if item.as_str().is_some() {
            return openai_error(
                400,
                &format!(
                    "image embeddings: input[{idx}] is a string - the CLIP lane embeds images only \
                     (the text tower is a deliberate follow-up); embed text with a text-embedding model"
                ),
            );
        }
        if item.get("type").and_then(|t| t.as_str()) == Some("text") {
            return openai_error(
                400,
                &format!(
                    "image embeddings: input[{idx}] is a text part - the CLIP lane embeds images only \
                     (the text tower is a deliberate follow-up); embed text with a text-embedding model"
                ),
            );
        }
        let url = item
            .get("image_url")
            .and_then(|u| u.get("url"))
            .and_then(|u| u.as_str())
            .unwrap_or("");
        let Some(payload) = url.strip_prefix("data:") else {
            return openai_error(
                400,
                &format!(
                    "image embeddings: input[{idx}] must be a data-URL (data:image/png;base64,...) \
                     - remote image URLs are network egress this local lane does not perform"
                ),
            );
        };
        let Some((mime, b64)) = payload.split_once(";base64,") else {
            return openai_error(
                400,
                &format!(
                    "image embeddings: input[{idx}] must be a data-URL (data:image/png;base64,...) \
                     - remote image URLs are network egress this local lane does not perform"
                ),
            );
        };
        if !matches!(mime, "image/png" | "image/jpeg") {
            return openai_error(
                400,
                &format!(
                    "image embeddings: input[{idx}] is {mime:?} - the CLIP lane decodes png and jpeg"
                ),
            );
        }
        match crate::realtime::base64_decode(b64) {
            Ok(bytes) => images.push(bytes),
            Err(e) => {
                return openai_error(400, &format!("image embeddings: input[{idx}] base64: {e}"));
            }
        }
    }
    let embedded = if lane_siglip {
        blazar_runtime::siglip::embed_images(weights, &images).await
    } else {
        blazar_runtime::clip::embed_images(weights, &images).await
    };
    match embedded {
        Ok(vectors) => {
            let data: Vec<serde_json::Value> = vectors
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    serde_json::json!({
                        "object": "embedding",
                        "embedding": v,
                        "index": i,
                    })
                })
                .collect();
            // Token accounting does not apply to image pixels; usage is
            // zeroed and the note says so rather than inventing numbers.
            // axum::Json sets application/json - a bare String body would
            // ship the same bytes as text/plain and break strict SDKs.
            axum::Json(serde_json::json!({
                "object": "list",
                "model": model,
                "data": data,
                "usage": { "prompt_tokens": 0, "total_tokens": 0 },
                "blazar_note": if lane_siglip {
                    "SigLIP image embeddings - token usage is not applicable"
                } else {
                    "CLIP image embeddings - token usage is not applicable"
                },
            }))
            .into_response()
        }
        Err(msg) => openai_error(500, &msg),
    }
}

/// Shape a late-chunking result into the `OpenAI` embeddings response body.
fn late_openai_response(model: &str, out: crate::latechunk::LateChunkOutput) -> Response {
    let data: Vec<serde_json::Value> = out
        .embeddings
        .into_iter()
        .enumerate()
        .map(|(i, e)| {
            json!({
                "object": "embedding",
                "index": i,
                "embedding": e,
            })
        })
        .collect();
    axum::Json(json!({
        "object": "list",
        "data": data,
        "model": model,
        "usage": {
            "prompt_tokens": out.total_tokens,
            "total_tokens": out.total_tokens,
        },
    }))
    .into_response()
}

/// Bridge 's top-level `reasoning_effort` into llama-server's
/// template dialect (`chat_template_kwargs.reasoning_effort`) - the child
/// ignores the `OpenAI` field, templates that expose an effort knob read it
/// from the kwargs. Returns true when the kwarg was injected. Explicit
/// user kwargs always win; non-string/empty values ride verbatim.
fn inject_reasoning_effort_kwarg(body: &mut serde_json::Value) -> bool {
    let Some(effort) = body
        .get("reasoning_effort")
        .and_then(|v| v.as_str())
        .filter(|e| !e.is_empty())
        .map(str::to_string)
    else {
        return false;
    };
    if let Some(map) = body
        .get_mut("chat_template_kwargs")
        .and_then(|v| v.as_object_mut())
    {
        if map.contains_key("reasoning_effort") {
            return false;
        }
        map.insert(
            "reasoning_effort".to_string(),
            serde_json::Value::String(effort.clone()),
        );
        return true;
    }
    body["chat_template_kwargs"] = json!({"reasoning_effort": effort});
    true
}

/// Think-default-off parity on the `OpenAI` chat lane: templates that
/// render thinking when the toggle is absent (qwen3 dialects) get the
/// explicit OFF kwargs injected - both family keys, matching the
/// translate layer's dual-key rule, so llama-server and sglang
/// children both honor it. Explicit caller kwargs always win; an
/// explicit `reasoning_effort` means the caller is steering reasoning
/// deliberately and the default stays out of the way. Fail-open when
/// the row or template cannot be read. Gated by the lane-aware
/// `reasoning` knob (`lane_aware_think_off`): full-resident lanes keep
/// model-native thinking - the hardware serves a think trace at native
/// decode speed there, and the think-off default measurably costs
/// correctness on reasoning probes.
fn inject_default_think_off(state: &AppState, body: &mut serde_json::Value) -> bool {
    let Some(model) = body.get("model").and_then(|v| v.as_str()) else {
        return false;
    };
    if !crate::ollama::think_default_off_for_lane(state, model) {
        return false;
    }
    let row = state.read_store_or_absent("models.resolve", |s| {
        crate::proxy::resolve_model_checked(s, model).map(crate::proxy::ModelResolution::found)
    });
    inject_default_think_off_row(row.as_ref(), body)
}

/// Row-resolved core of the think-default-off bridge (unit-testable
/// without an `AppState`).
fn inject_default_think_off_row(
    row: Option<&blazar_core::ModelRow>,
    body: &mut serde_json::Value,
) -> bool {
    let Some(row) = row else {
        return false;
    };
    if body.get("reasoning_effort").is_some() {
        return false;
    }
    if !crate::ollama::template_supports_thinking_cached(row) {
        return false;
    }
    if let Some(map) = body
        .get_mut("chat_template_kwargs")
        .and_then(|v| v.as_object_mut())
    {
        let mut changed = false;
        for key in ["thinking", "enable_thinking"] {
            if !map.contains_key(key) {
                map.insert(key.to_string(), serde_json::Value::Bool(false));
                changed = true;
            }
        }
        return changed;
    }
    body["chat_template_kwargs"] = json!({"thinking": false, "enable_thinking": false});
    true
}

/// All POST /v1/* traffic: one handler, one proxy path, zero body
/// rewriting. `X-Blazar-Priority` orders admission under load.
#[allow(clippy::too_many_lines)] // one cohesive admission + forwarding path
pub async fn openai_proxy(
    State(state): State<Arc<AppState>>,
    trace_ext: Option<Extension<TraceId>>,
    key_ext: Option<Extension<crate::keys::KeyCtx>>,
    uri: Uri,
    method: Method,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    // ONE parse of the JSON body serves every downstream consumer on
    // this lane (model extraction, usage-flag injection, model-id
    // rewrite, single-flight stream detection); previously each
    // re-parsed the same bytes. Multipart bodies skip JSON entirely.
    let parsed_body: Option<serde_json::Value> = if headers
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.starts_with("multipart/form-data"))
    {
        None
    } else {
        serde_json::from_slice(&body).ok()
    };
    let model = parsed_body
        .as_ref()
        .and_then(|v| v.get("model")?.as_str().map(str::to_string))
        .or_else(|| {
            let ct = headers
                .get("content-type")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("");
            if ct.starts_with("multipart/form-data") {
                extract_model_multipart(&body, ct)
            } else {
                None
            }
        });
    // Native llama-server surfaces whose upstream bodies carry no
    // `model` field (a router-mode-only field there - direct clients
    // post them bare): resolve the target with the `scoped_proxy` chain
    // instead of falling through to the OpenAI-dialect hard 400.
    let model = model.or_else(|| native_modelless_target(&state, &uri, &headers));
    // Model pools: a pool name resolves to the strategy-picked member
    // BEFORE any lane decision - body, parse and model string all
    // carry the member so gates, reserve, singleflight, remote forward
    // and usage attribution key off one string. JSON bodies only: a
    // multipart body cannot carry the rewrite, so multipart asks keep
    // the legacy not-found teaching instead of a half-rewritten ask.
    let pool_expansion = parsed_body
        .is_some()
        .then(|| {
            let wf = crate::pools::workflow_hint(&headers).map(|h| h.id);
            model
                .as_deref()
                .and_then(|m| crate::pools::expand_request(&state, m, &body, wf.as_deref()))
        })
        .flatten()
        .filter(|(effective, _)| Some(effective.as_str()) != model.as_deref());
    let (model, body, mut parsed_body, pool_member) = match pool_expansion {
        Some((effective, rewritten)) => {
            tracing::info!(target: "blazar::pools", member = %effective, "openai proxy: pool routed to member");
            let reparsed = serde_json::from_slice(&rewritten).ok();
            let member = effective.clone();
            (Some(effective), rewritten, reparsed, Some(member))
        }
        None => (model, body, parsed_body, None),
    };
    // Routed-lane surface gate: needs the model to know which engine
    // will serve it (GGUF routes llamacpp regardless of the active row).
    if let Some(resp) = llamacpp_only_gate(&state, &uri, model.as_deref()) {
        return resp;
    }
    // Forced tool_choice on the mlx lane: mlx-lm has no tool_choice
    // handling at all - a forced call would stream back HTTP 200 prose
    // with the constraint silently dropped.
    if let Some(resp) =
        mlx_forced_tool_choice_gate(&state, &uri, model.as_deref(), parsed_body.as_ref())
    {
        return resp;
    }
    // F7: strict `n` validation at the plane edge - an invalid choice
    // count fails fast, BEFORE admission bills the request.
    if let Some(body) = parsed_body.as_ref()
        && let Err(msg) = crate::proxy::requested_choices(uri.path(), body)
    {
        return openai_error(400, &msg);
    }
    // Metadata cards (chat lane): validate at create so a bad shape
    // fails BEFORE tokens are spent - the update endpoint and the card
    // writer both enforce the same OpenAI limits.
    if uri.path().ends_with("/chat/completions")
        && let Some(meta) = parsed_body.as_ref().and_then(|v| v.get("metadata"))
        && let Err(e) = crate::metadata_card::validate_metadata(meta)
    {
        return openai_error(400, &e);
    }
    let Some(model) = model else {
        return openai_error(400, "missing `model` field in request body");
    };
    // Failover chains: a virtual alias resolves to a concrete target
    // (local model or `remote:<name>:<model>`); a failing target is
    // benched (anti-flap) and the request escalates - bounded by the
    // target count. The recursion marker prevents re-entering chain
    // resolution for the rewritten model string.
    if !state.failover.is_empty()
        && !headers.contains_key(crate::failover::ATTEMPT_HEADER)
        && let Some(mut attempt) = state.failover.plan(&model)
    {
        loop {
            let mut chain_headers = headers.clone();
            if let Ok(v) =
                axum::http::HeaderValue::from_str(&format!("{}:{}", attempt.chain, attempt.index))
            {
                chain_headers.insert(crate::failover::ATTEMPT_HEADER, v);
            }
            let chain_body = crate::remotes::rewrite_model(body.clone(), &attempt.serve_model);
            let mut resp = Box::pin(openai_proxy(
                State(state.clone()),
                trace_ext.clone(),
                key_ext.clone(),
                uri.clone(),
                method.clone(),
                chain_headers,
                chain_body,
            ))
            .await;
            if crate::failover::escalate_response(&mut resp).await {
                if let Some(sw) = state.failover.record_failure(&model, attempt.index) {
                    state
                        .bus
                        .publish(blazar_runtime::BlazarEvent::FailoverSwitched {
                            chain: sw.attempt.chain.clone(),
                            from: sw.benched_index,
                            to: sw.attempt.index,
                            reason: format!(
                                "target {} failed with HTTP {} - benched, escalating",
                                attempt.label,
                                resp.status().as_u16()
                            ),
                        });
                    attempt = sw.attempt;
                    continue;
                }
            } else if let Some((from, to)) = state.failover.record_success(&model, attempt.index) {
                state
                    .bus
                    .publish(blazar_runtime::BlazarEvent::FailoverSwitched {
                        chain: attempt.chain.clone(),
                        from,
                        to,
                        reason: format!("served by target {} ({})", attempt.index, attempt.label),
                    });
            }
            crate::failover::stamp(&mut resp, &attempt);
            return resp;
        }
    }
    // Lane-aware `n` ceiling: the plane-wide bound is the promise, but the
    // serving engine may cap lower (llama-server: 2). Reject in our voice,
    // before admission bills a request the engine would refuse anyway.
    // Only runs when the caller actually asked for extra choices.
    if let Some(body) = parsed_body.as_ref()
        && let Ok(Some(n)) = crate::proxy::requested_choices(uri.path(), body)
        && n > 1
        && let Some(kind) = crate::proxy::routed_kind_for(&state, &model)
    {
        let cap = crate::proxy::lane_max_n(kind);
        if n > cap {
            return openai_error(
                400,
                &format!(
                    "n = {n} exceeds this lane's ceiling: {kind} serves at most \
                                 {cap} choices per request (plane-wide limit is {})",
                    crate::proxy::MAX_N_CHOICES
                ),
            );
        }
    }
    // Per-key admission: model scope + rate limits + request accounting.
    if let Some(key) = key_ext.as_ref().map(|Extension(k)| k)
        && let Some(entry) = state.keys.entry(&key.name)
        && let Err(rej) = state.keys.admit(&entry, &model)
    {
        return rej.to_response();
    }
    // Gateway-wide adaptive inference (v3 §1): the request header wins
    // over the `[adaptive]` switch, and `off` from either source keeps
    // the legacy path byte-for-byte - one header lookup and one config
    // read, nothing else. The switch governs chat completions; every
    // other surface stays header-gated until its own pass wires it.
    let chat_path = uri.path().ends_with("/chat/completions");
    let header_mode = match crate::adaptive::mode_from_headers(&headers) {
        Ok(mode) => mode,
        Err(msg) => return openai_error(400, &msg),
    };
    if header_mode.is_some_and(|mode| mode != blazar_core::AdaptiveMode::Off) && !chat_path {
        return openai_error(
            400,
            "X-Blazar-Adaptive is supported on /v1/chat/completions only",
        );
    }
    if header_mode.is_some_and(|mode| mode != blazar_core::AdaptiveMode::Off)
        && parsed_body.is_none()
    {
        return openai_error(400, "adaptive request body must be JSON");
    }
    let effective_mode = if chat_path {
        // An unset `[adaptive]` switch follows the lane: local chat runs
        // `auto`, the remote lane stays off (its extra calls are paid
        // tokens). The header still wins over whichever default this
        // resolved to.
        let remote_model = crate::remotes::split_remote(&model, &state.cfg()).is_some();
        let resolved = crate::adaptive::router::effective_mode(
            header_mode,
            crate::adaptive::configured_mode(state.cfg().adaptive.mode, remote_model),
        );
        // The unset default never arms the recipe-rendered completion
        // lane (ollama-compat spellings render a single child completion
        // the runtime cannot re-enter); demote before the routable and
        // budget stages so the whole path stays legacy. An explicit ask
        // keeps the honest 400 at the execution gate. The recipe lookup
        // keys on the request spelling - the same fact the pre-admission
        // fit check below keys on; a pinned alias resolves to the
        // legacy fit refusal instead, and the execution gate still
        // demotes it. A local `model+adapter` variant spelling stays
        // armed: the runtime's child rounds carry the spelling to the
        // proxy's LoRA stamp, so every round rides the adapters.
        if resolved != blazar_core::AdaptiveMode::Off
            && state.cfg().effective_prompt_recipe(&model) == crate::prompt_recipe::OLLAMA_COMPAT
            && crate::adaptive::default_armed(header_mode, state.cfg().adaptive.mode)
        {
            blazar_core::AdaptiveMode::Off
        } else {
            resolved
        }
    } else {
        blazar_core::AdaptiveMode::Off
    };
    // The router keeps tool-carrying and multi-completion requests on
    // their legacy path (v3 §2 rule 1). A streaming request is routable
    // too (v3 §3): a plan that may leave the first attempt enters the
    // controller and is answered as a synthesized SSE stream, while a
    // Direct-only plan keeps the legacy streaming path untouched.
    let routable = effective_mode != blazar_core::AdaptiveMode::Off
        && parsed_body.as_ref().is_some_and(|body| {
            let features = crate::adaptive::router::features::inspect(body);
            // Tool-bearing requests arm the router's validation-only
            // ladder (the request's own tool schemas judge the emitted
            // calls); the choice fan stays legacy. A streamed tool
            // request keeps the legacy stream: enforcement never
            // hard-fails a stream, and tool-call deltas ride the body,
            // not the tail.
            features.n == 1 && !(features.stream && features.caller_tools)
        });
    let budget_ceilings = if routable {
        match headers
            .get(crate::adaptive::BUDGET_HEADER)
            .and_then(|value| value.to_str().ok())
        {
            None => None,
            Some(raw) => match crate::adaptive::budget::parse_budget_header(raw) {
                Ok(ceilings) => Some(ceilings),
                Err(msg) => return openai_error(400, &msg),
            },
        }
    } else {
        None
    };
    let adaptive_mode = match (routable, crate::adaptive::lane_mode_of(effective_mode)) {
        (true, mode) => mode,
        (false, _) => None,
    };

    // Remote routing: `<remote-name>:<model>` never loads locally.
    // Strict-lane reservation runs BEFORE the forward (same contract
    // as the ollama remote lane), and the response body carries the
    // key's token accounting - usage payload when the stream sends
    // one, observed token frames when it does not.
    if crate::remotes::split_remote(&model, &state.cfg()).is_some() {
        let mut budget_lease = None;
        if state.cfg().reserve_budgets
            && let Some(Extension(k)) = key_ext.as_ref()
            && let Some(entry) = state.keys.entry(&k.name)
        {
            let default_tokens = state.cfg().reserve_default_tokens;
            let estimate = parsed_body.as_ref().map_or(default_tokens, |v| {
                let per_call = crate::keys::completion_ceiling(v, default_tokens);
                // An adaptive request may spend its whole call budget:
                // the reserve holds that ceiling up front.
                let call_multiplier = adaptive_mode.map_or(1_u64, |_| {
                    let ceilings =
                        crate::adaptive::budget::BudgetCeilings::from_config(&state.cfg().adaptive);
                    let effective =
                        budget_ceilings.map_or(ceilings, |caller| ceilings.tightened_by(caller));
                    u64::from(effective.max_calls)
                });
                per_call.saturating_mul(call_multiplier)
            });
            match state.keys.reserve(&entry, estimate) {
                Ok(l) => budget_lease = l,
                Err(rej) => return rej.to_response(),
            }
        }
        let mut out = if let Some(mode) = adaptive_mode {
            let Some(request) = parsed_body.as_ref() else {
                return openai_error(400, "adaptive remote request body must be JSON");
            };
            let mut selector_body = request.clone();
            match state.mcp.resolve(crate::mcp::selector_from(
                &headers,
                Some(&mut selector_body),
            )) {
                Err(msg) => return openai_error(400, &msg),
                Ok(Some(_)) => {
                    return openai_error(
                        400,
                        "gateway MCP execution is currently supported on local engine lanes; adaptive inference itself supports OpenAI-compatible remotes",
                    );
                }
                Ok(None) => {}
            }
            // v3 §3 on the remote lane: a streaming request enters the
            // controller only when its plan may leave the first
            // attempt; a Direct-only plan keeps the byte-faithful
            // forward - the upstream's own stream, no receipt - except
            // that the tail watcher below repairs an objective
            // non-answer.
            let wants_stream = request
                .get("stream")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false);
            // The optimistic tail-check lane applies here exactly as on
            // the local lane: the byte-faithful forward stays, the
            // answer is held from its first content token, and the
            // tail watcher runs the trusted checks on it.
            let optimistic = wants_stream
                && crate::adaptive::controller::optimistic_stream_applies(
                    &state,
                    mode,
                    &model,
                    request,
                    budget_ceilings,
                );
            if wants_stream
                && (optimistic
                    || !crate::adaptive::controller::streaming_enters_controller(
                        &state,
                        mode,
                        &model,
                        request,
                        budget_ceilings,
                    ))
            {
                // F1: arm the tail watcher before the forward moves the
                // body, then wrap the upstream stream with it.
                let mut recover_request = request.clone();
                recover_request["stream"] = serde_json::Value::Bool(false);
                let plan = crate::adaptive::controller::direct_only_plan(
                    &state,
                    mode,
                    &model,
                    request,
                    budget_ceilings,
                );
                let can_repair = state.cfg().adaptive.repair && plan.budget.max_calls >= 2;
                let family = crate::adaptive::controller::family_for(
                    &state,
                    &model,
                    mode,
                    crate::adaptive::controller::CheckFamily::None,
                    &crate::adaptive::router::features::inspect(request),
                );
                let arm = crate::adaptive::stream_recover::RecoverArm {
                    state: state.clone(),
                    lane: crate::adaptive::stream_recover::Lane::Remote {
                        method: method.clone(),
                        path_query: path_and_query(&uri),
                    },
                    key: None,
                    headers: headers.clone(),
                    mode,
                    model: model.clone(),
                    request: recover_request,
                    include_usage: request
                        .pointer("/stream_options/include_usage")
                        .and_then(serde_json::Value::as_bool)
                        .unwrap_or(false),
                    plan,
                    family,
                    // chat_template_kwargs is not an OpenAI field: a remote
                    // retry is a plain re-ask.
                    toggles: &[],
                    // A remote engine takes no reasoning control: a cut
                    // can only be answered by a repair round.
                    reasoning: crate::adaptive::stream_recover::RecoverArm::reasoning_budget(
                        &state, &model, family, can_repair, false,
                    ),
                    control: None,
                    optimistic: if optimistic {
                        crate::adaptive::stream_recover::RecoverArm::optimistic_checks(
                            &state, request,
                        )
                    } else {
                        None
                    },
                };
                let forwarded = crate::remotes::forward_with_health(
                    &state,
                    &model,
                    &method,
                    &path_and_query(&uri),
                    &headers,
                    body,
                )
                .await;
                crate::adaptive::stream_recover::wrap(arm, forwarded)
            } else if wants_stream {
                // The controller mediates buffered rounds, so the child
                // never sees stream:true; the finished answer is then
                // re-rendered as the SSE stream the caller asked for.
                let include_usage = request
                    .pointer("/stream_options/include_usage")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false);
                let mut buffered = request.clone();
                buffered["stream"] = serde_json::Value::Bool(false);
                let out = crate::adaptive::run_remote_chat(
                    &state,
                    &model,
                    &method,
                    &path_and_query(&uri),
                    &headers,
                    &buffered,
                    mode,
                    budget_ceilings,
                    "openai-chat",
                )
                .await;
                // Swap BEFORE charging so the usage sniffer reads the
                // synthesized stream: exact through the usage chunk
                // when the caller asked for one, frame-counted without
                // one - the same terms a native stream charges under.
                crate::adaptive::sse::as_stream(out, include_usage).await
            } else {
                crate::adaptive::run_remote_chat(
                    &state,
                    &model,
                    &method,
                    &path_and_query(&uri),
                    &headers,
                    request,
                    mode,
                    budget_ceilings,
                    "openai-chat",
                )
                .await
            }
        } else {
            crate::remotes::forward_with_health(
                &state,
                &model,
                &method,
                &path_and_query(&uri),
                &headers,
                body,
            )
            .await
        };
        if let Some(Extension(k)) = key_ext.as_ref() {
            out = maybe_charge_remote(out, &state, &k.name, budget_lease);
        }
        // Pool attribution on the remote lane: a pool expand rewrote
        // the model to `remote:model` before this branch, so the member
        // rides the response exactly like the local paths stamp it.
        if let Some(member) = &pool_member
            && let Ok(v) = axum::http::HeaderValue::from_str(member)
        {
            out.headers_mut()
                .insert(crate::pools::EFFECTIVE_MODEL_HEADER, v);
        }
        return out;
    }
    // Federation fallback: a bare name the local store does not know
    // routes to a peer that lists it (presence-cached, TTL-bound, with
    // one throttled re-probe when no cached catalog claims it).
    // Ambiguous local matches stay LOCAL - that is a naming problem,
    // not a routing one; the 404 below keeps its teaching text when no
    // peer serves the model either. Billing already ran above.
    if let Some(resp) = crate::remotes::try_fallback_forward(
        &state,
        &model,
        crate::remotes::FallbackLane::OpenAi {
            method: &method,
            path: &path_and_query(&uri),
            headers: &headers,
            body: body.clone(),
        },
    )
    .await
    {
        return resp;
    }
    // Reasoning-effort bridge (chat lane only - /completions and
    // /responses are unverified child surfaces for the kwarg): rewrite
    // the parsed body BEFORE every downstream consumer so lint, affinity
    // hashing, and the forwarded bytes all see the same final body.
    let mut body = body;
    // Voice reply (blazar extension), buffered chat only: validated and
    // STRIPPED here - this lane forwards byte-faithful, so the child
    // must never see the field; the response seam below synthesizes the
    // audio. Stream + voice is refused with the working lanes (the
    // byte-faithful relay cannot interleave audio into SSE).
    let mut openai_voice = None;
    let mut openai_voice_key = None;
    // keep_alive: the ollama API's model-lifetime control, honored here
    // (chat and legacy text completion) in its own spellings - seconds,
    // a Go duration string, -1 forever, 0 unload after this response.
    // Read once and stripped below for the same reason as `voice`: this
    // lane forwards byte-faithful, and the field is Blazar's, not the
    // child's. Applied at admission, once the serving instance is known.
    let (keep_alive, mut rewritten) = if uri.path().ends_with("/completions")
        && let Some(v) = parsed_body.as_mut()
    {
        let present = v.get("keep_alive").is_some();
        (take_keep_alive(v), present)
    } else {
        (None, false)
    };
    let mut injected = false;
    if uri.path().ends_with("/chat/completions")
        && let Some(v) = parsed_body.as_mut()
    {
        if v.get("voice").is_some() {
            let voice = v
                .get("voice")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default()
                .to_string();
            if !voice.is_empty() {
                if v.get("stream")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false)
                {
                    return openai_error(
                        400,
                        "voice + stream is not available on /v1/chat/completions (byte-faithful \
                         relay) - /api/chat interleaves audio lines, /v1/realtime speaks it \
                         natively",
                    );
                }
                let installed = blazar_runtime::piper::list_voices(&state.dirs);
                if installed.is_empty() {
                    return openai_error(
                        400,
                        "no voices installed - pull one with `blazar voice pull <id>` (see \
                         `blazar voice search`) and retry",
                    );
                }
                if !installed.iter().any(|id| id == &voice) {
                    return openai_error(
                        400,
                        &format!(
                            "unknown voice \"{voice}\" - installed: {} (more: `blazar voice \
                             search`)",
                            installed.join(", ")
                        ),
                    );
                }
                openai_voice_key = key_ext.as_ref().map(|Extension(k)| k.clone());
                openai_voice = Some(voice);
            }
            v.as_object_mut().map(|o| o.remove("voice"));
            rewritten = true;
        }
        injected = inject_reasoning_effort_kwarg(v);
        // Think-default-off parity (chat lane): a thinking-capable
        // template with no caller toggle renders reasoning ON and
        // eats the token budget before the answer.
        injected |= inject_default_think_off(&state, v);
    }
    // Every strip and injection lands on the forwarded bytes together:
    // the child sees exactly the final parsed body.
    if (rewritten || injected)
        && let Some(v) = parsed_body.as_ref()
    {
        body = Bytes::from(serde_json::to_vec(v).unwrap_or_default());
    }
    // Best-of-N: this lane forwards byte-faithful (both stream and
    // non-stream ride the passthrough proxy), so it cannot judge
    // candidates. Fail loud with the working lanes instead of silently
    // ignoring the knob - the buffered OpenAI lane is /v1/responses.
    if uri.path().ends_with("/chat/completions") {
        match crate::bestof::resolve_best_of(
            &headers,
            parsed_body.as_ref().and_then(|v| v.get("best_of")),
        ) {
            Err(msg) => return openai_error(400, &msg),
            Ok(Some(_)) => {
                return openai_error(
                    400,
                    "best_of is not available on /v1/chat/completions (byte-faithful \
                     passthrough lane) - use /v1/responses, /api/chat, or /v1/messages",
                );
            }
            Ok(None) => {}
        }
    }
    // Strict tool-def lint: catch broken definitions before the model
    // burns a turn (chat/responses lanes only). Prompt-fit preflight:
    // refuse what the engine cannot serve as sent. FIX8: the LIVE
    // instance ctx wins over config (tuned/overridden instances).
    let chat_family = uri.path().ends_with("/chat/completions")
        || uri.path().ends_with("/completions")
        || uri.path().ends_with("/responses");
    let mut recheck_prompt = false;
    let mut absorbed_overflow = false;
    if chat_family && let Ok(v) = serde_json::from_slice::<serde_json::Value>(&body) {
        if let Some(err) = state.sentinel.strict_tool_def_error_cached(&v) {
            return openai_error(400, &format!("invalid tools: {err}"));
        }
        // Capability-certificate gate: refuse what the model's own
        // VERIFIED probe says it cannot do - a fresh matching FAIL only;
        // absent or stale certificates fail open (the sentinel still
        // watches every response live).
        let cap_needs = crate::preflight::capability_needs(&v, false);
        if cap_needs.any()
            && !crate::preflight::is_capability_probe(&headers)
            && let Some(msg) = crate::preflight::capability_cert_refusal(&state, &model, cap_needs)
        {
            return openai_error_code(
                crate::error_codes::BlazarCode::CapabilityVerifiedFailed,
                &msg,
            );
        }
        let eff = crate::preflight::admission_ctx(&state, &model);
        // The request's own X-Blazar-Num-Ctx pin, for the refusal's
        // "which knob binds" note: parsed here (best-effort - malformed
        // headers fail with their own 400 below), applied at the
        // restart step under the same name.
        let request_pin = headers
            .get("x-blazar-num-ctx")
            .and_then(|raw| raw.to_str().ok())
            .and_then(|raw| raw.parse::<u64>().ok())
            .map(|v| (v, "X-Blazar-Num-Ctx"));
        // An absorbed overflow falls through into the adaptive
        // controller, which decomposes before any model call. Only
        // the chat-completions path can absorb: the adaptive lane
        // never enters on completions or responses, so their
        // refusals stay byte-identical.
        let absorbed = uri.path().ends_with("/chat/completions")
            && crate::adaptive::decompose_absorbs_refusal(
                adaptive_mode,
                state.cfg().adaptive.decompose,
                &v,
            );
        absorbed_overflow = absorbed;
        recheck_prompt = if absorbed {
            false
        } else {
            match crate::preflight::enforce_prompt_fits(&state, &model, &v, eff, request_pin).await
            {
                Ok(needed) => needed,
                Err(resp) => return *resp,
            }
        };
    }
    let priority = Priority::from_header(
        headers
            .get("x-blazar-priority")
            .and_then(|v| v.to_str().ok()),
    );

    // X-Blazar-Num-Ctx: per-request ctx on the OpenAI path - the
    // protocol has no such field, the extension header fills the gap
    // (same restart-once semantics as options.num_ctx on the ollama API).
    if let Some(raw) = headers
        .get("x-blazar-num-ctx")
        .and_then(|v| v.to_str().ok())
    {
        let want: i64 = match raw.parse() {
            Ok(w) => w,
            Err(_) => {
                return openai_error(400, &format!("X-Blazar-Num-Ctx: not a number: {raw:?}"));
            }
        };
        if want <= 0 {
            return openai_error(400, "X-Blazar-Num-Ctx must be positive");
        }
        let below_pin = match crate::ollama::apply_num_ctx(&state, &model, want).await {
            Ok(below_pin) => below_pin,
            Err(resp) => return *resp,
        };
        // Same reason as on the ollama dialect: a pin the resident could not
        // take leaves the request on its narrower window, so the exact fit
        // recheck must run - unless the adaptive decomposition absorbs it.
        recheck_prompt |= below_pin && !absorbed_overflow;
    }

    // X-Blazar-Spec: per-request spec mode on the OpenAI path -
    // protocol has no such field, the extension header fills the gap
    // (same semantics as options.spec on the ollama API).
    if let Some(raw) = headers.get("x-blazar-spec").and_then(|v| v.to_str().ok())
        && let Err(resp) = crate::ollama::apply_spec(&state, &model, raw).await
    {
        return *resp;
    }

    // PD disaggregation pair: chat traffic for models that asked for
    // sglang.disagg_pair routes through the two role children (prefill
    // warmup + decode forward) instead of the single-lane path. All
    // body rewrites and per-key admission above already ran; the pair
    // lane bypasses queue/single-flight in v1 (documented boundary).
    if uri.path().ends_with("/chat/completions") && crate::pd::pd_pair_requested(&state, &model) {
        // The unset default never arms the PD lane either (pd_two_phase
        // runs no adaptive runtime); demote and let the pair path run
        // legacy. An explicit ask keeps the honest 400.
        if adaptive_mode.is_some()
            && !crate::adaptive::default_armed(header_mode, state.cfg().adaptive.mode)
        {
            return openai_error(
                400,
                "X-Blazar-Adaptive is not available on the PD disaggregation lane; clear the header or disable disagg_pair",
            );
        }
        // Boxed: handlers are inlined into their callers' futures (the
        // realtime voice lane reuses this proxy fn), and the two-phase
        // dispatch carries enough state to push those past the size lint.
        return Box::pin(crate::pd::pd_two_phase(&state, &model, &body)).await;
    }
    // One workload classification per request. The surface derives
    // from the URI (the embeddings and rerank/score/decisions family
    // ride this proxy too), and both admission points below reuse the
    // descriptor so the request is counted exactly once.
    let workload_surface = if uri.path().ends_with("/embeddings") {
        crate::workload::WorkloadSurface::Embeddings
    } else if uri.path().contains("rerank")
        || uri.path().ends_with("/score")
        || uri.path().ends_with("/decisions")
    {
        crate::workload::WorkloadSurface::Rerank
    } else {
        crate::workload::WorkloadSurface::Chat
    };
    let workload_class = crate::workload::classify_for(
        &state,
        &model,
        workload_surface,
        body_has_tools(&body),
        false,
    );
    let prefix = if chat_family {
        affinity_hash_bytes(&body)
    } else {
        None
    };
    let (engine, load_ms) = match ensure_with_admission(
        &state,
        &model,
        priority,
        workload_class,
        prefix,
        parsed_body
            .as_ref()
            .is_some_and(|b| crate::proxy::body_needs_vision(b, false)),
        false, // text surface: diffusion rows teach the images lane
        false,
        true, // chat: generation surface (llama.cpp variant ride)
    )
    .await
    {
        Ok(ok) => ok,
        Err(resp) => return *resp,
    };
    if recheck_prompt
        && let Some(v) = parsed_body.as_ref()
        && let Err(resp) = crate::preflight::recheck_prompt_fits(
            &state,
            &model,
            v,
            &engine,
            headers
                .get("x-blazar-num-ctx")
                .and_then(|raw| raw.to_str().ok())
                .and_then(|raw| raw.parse::<u64>().ok())
                .map(|pin| (pin, "X-Blazar-Num-Ctx")),
        )
        .await
    {
        return *resp;
    }
    let model_name = engine.name.clone();
    // keep_alive parity with the ollama lane (F12): >0 pins the instance
    // for N s, -1 pins "forever", 0 clears any prior pin (the unload
    // below then owns teardown). Applied at admission so the pin covers
    // the generation itself.
    if let Some(secs) = keep_alive {
        state.sup.set_keep_alive(&model_name, secs);
    }
    // keep_alive 0: the instance goes once this response has been
    // delivered (complaint #12). `None` for every other request.
    let unload = UnloadAfterResponse::for_keep_alive(keep_alive, &state, &engine.key);
    // Prefix heat (FIX3): chat-family traffic warms the RESOLVED name -
    // aliases would never match the instance key and the eviction bias
    // would silently no-op.
    if chat_family {
        state.sup.note_prefix_hit(&model_name);
    }
    // Cache-bust telemetry (chat completions only: the messages+tools
    // shape the detector fingerprints). Strictly advisory - never
    // mutates parsed_body, never blocks the forward.
    if uri.path().ends_with("/chat/completions")
        && let Some(req) = parsed_body.as_ref()
    {
        crate::cache_bust::note_request(
            &state.sentinel,
            &state.cache_bust,
            &model_name,
            req,
            "v1/chat/completions",
            &trace_ext
                .as_ref()
                .map(|Extension(t)| t.0.clone())
                .unwrap_or_default(),
        );
    }

    // Pinned-recipe lane (chat completions): the caller's chat body is
    // rendered gateway-side (neutralized chatml - message text can
    // never forge turn boundaries) and spoken to the child's raw
    // completion surface. Fires when the model pins
    // prompt_recipe=ollama_compat, or for mlx engines whose own chat
    // template drops tool calls (the recipe grammar carries them).
    // Mirrors the ollama lane's gate; image-bearing bodies stay on the
    // native lane (vision content has no completion-dialect contract).
    let recipe_lane = if uri.path().ends_with("/chat/completions") {
        parsed_body
            .as_ref()
            .filter(|v| !crate::prompt_recipe::has_images(v))
            .and_then(|v| {
                let pinned = state.cfg().effective_prompt_recipe(&model_name)
                    == crate::prompt_recipe::OLLAMA_COMPAT;
                let mlx_tools = engine.kind == blazar_core::engine_kind::EngineKind::Mlx
                    && v.get("tools")
                        .and_then(serde_json::Value::as_array)
                        .is_some_and(|a| !a.is_empty());
                (pinned || mlx_tools).then(|| crate::prompt_recipe::RecipeLane {
                    tool_names: crate::prompt_recipe::extract_tool_names(v).unwrap_or_default(),
                    stamp: crate::prompt_recipe::ChatStamp::new(&model_name),
                })
            })
    } else {
        None
    };
    // The adapter maps one raw completion to one chat choice - an n>1
    // fan would silently drop choices the caller paid for.
    if recipe_lane.is_some()
        && parsed_body
            .as_ref()
            .and_then(|v| v.get("n"))
            .and_then(serde_json::Value::as_u64)
            .is_some_and(|n| n > 1)
    {
        return openai_error(
            400,
            "recipe lane serves one choice per request - n>1 is unsupported with a pinned prompt_recipe",
        );
    }

    // Second-stage demotion: the recipe lane detection above can differ
    // from the request-spelling lookup at mode resolution (a pinned
    // alias, or an mlx-tools body whose recipe the spelling alone does
    // not reveal). An unset default stays off the recipe lane; an
    // explicit ask keeps the honest 400 at the execution gate.
    let adaptive_mode = if recipe_lane.is_some()
        && adaptive_mode.is_some()
        && crate::adaptive::default_armed(header_mode, state.cfg().adaptive.mode)
    {
        None
    } else {
        adaptive_mode
    };

    // MCP is optional: the adaptive controller also runs for ordinary
    // chat requests with no gateway-side tool catalog.
    // F1 tail recovery: armed for a streaming Direct-only plan so an
    // objective non-answer (an empty ramble cut off by the token limit)
    // can still be repaired after the stream ends; applied to the
    // response once the proxy round returns below.
    let mut stream_recover_arm: Option<Box<crate::adaptive::stream_recover::RecoverArm>> = None;
    // Set when the child request gained a field the caller never wrote
    // (`reasoning_control`): the forwarded bytes are then the parsed
    // body again, not the caller's raw bytes.
    let mut reasoning_armed = false;
    // Stream-fault fallback: captured for an armed Direct-only stream.
    // A raw child 500 on the live first attempt (a transient engine
    // fault - a cancelled queued request, a spec-decode crash - not a
    // typed gateway error) falls back into the buffered controller
    // ladder, which re-renders the finished answer as the SSE stream
    // the caller asked for; the receipt records the rescue. Unarmed
    // (legacy) requests capture nothing and relay the fault verbatim.
    let mut stream_fault_fallback: Option<StreamFaultFallback> = None;
    if uri.path().ends_with("/chat/completions")
        && let Some(v) = parsed_body.as_mut()
    {
        let sel = match state
            .mcp
            .resolve(crate::mcp::selector_from(&headers, Some(v)))
        {
            Ok(sel) => sel,
            Err(msg) => return openai_error(400, &msg),
        };
        // v3 §3: a streaming request enters the controller only when
        // its plan may leave the first attempt; a Direct-only plan
        // keeps the legacy streaming path untouched - same chunks,
        // same timing, no receipt, byte-identical - except that the
        // tail watcher below repairs an objective non-answer.
        let wants_stream = v["stream"].as_bool().unwrap_or(false);
        // v3 §3, the opt-in optimistic lane: a streamed request under a
        // trusted check alone may keep the legacy stream - role and
        // reasoning frames live, the answer's first content token
        // held - and let the tail watcher judge and repair it, instead
        // of answering buffered and synthesizing the whole stream.
        let optimistic = adaptive_mode.is_some_and(|mode| {
            wants_stream
                && crate::adaptive::controller::optimistic_stream_applies(
                    &state,
                    mode,
                    &model_name,
                    v,
                    budget_ceilings,
                )
        });
        let adaptive_enters = adaptive_mode.is_some_and(|mode| {
            !wants_stream
                || (!optimistic
                    && crate::adaptive::controller::streaming_enters_controller(
                        &state,
                        mode,
                        &model_name,
                        v,
                        budget_ceilings,
                    ))
        });
        if let (true, false, None, None, Some(mode)) = (
            wants_stream,
            adaptive_enters,
            sel.as_ref(),
            recipe_lane.as_ref(),
            adaptive_mode,
        ) {
            // The pre-answer plan is Direct-only, so the stream keeps
            // the legacy path; the arm carries a non-streaming copy of
            // the request for one repair round and the plan's budget
            // to bound it. Recipe lanes are a pinned legacy dialect
            // and stay out of scope.
            let (mut arm, armed) = crate::adaptive::stream_recover::RecoverArm::local_stream(
                &state,
                &engine,
                v,
                mode,
                &model_name,
                &headers,
                key_ext.as_deref(),
                budget_ceilings,
            );
            if optimistic && let Some(arm) = &mut arm {
                arm.optimistic =
                    crate::adaptive::stream_recover::RecoverArm::optimistic_checks(&state, v);
            }
            stream_recover_arm = arm;
            reasoning_armed = armed;
            // The same ask as a buffered copy with its stream flag
            // dropped: the fallback below re-enters the controller with
            // exactly these facts if the live first attempt faults.
            let mut fallback = v.clone();
            fallback["stream"] = serde_json::Value::Bool(false);
            let include_usage = v
                .pointer("/stream_options/include_usage")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false);
            stream_fault_fallback = Some((
                mode,
                fallback,
                include_usage,
                key_ext.clone(),
                budget_ceilings,
            ));
        }
        if adaptive_enters || sel.is_some() {
            if recipe_lane.is_some() {
                return openai_error(
                    400,
                    "adaptive/MCP execution is unavailable on the recipe-rendered completion lane; clear the prompt_recipe pin or use a native chat lane",
                );
            }
            if wants_stream && sel.is_some() {
                return openai_error(
                    400,
                    "MCP execution requires stream:false; the gateway mediates buffered rounds",
                );
            }
            // The controller mediates buffered rounds, so the child
            // never sees stream:true; the finished answer is then
            // re-rendered as the SSE stream the caller asked for.
            let include_usage = v
                .pointer("/stream_options/include_usage")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false);
            v["stream"] = serde_json::Value::Bool(false);
            let child = if let Some(mode) = adaptive_mode {
                crate::adaptive::execute_chat(
                    &state,
                    &engine,
                    v,
                    mode,
                    crate::adaptive::ChatExecutionContext {
                        mcp_selector: sel.as_deref(),
                        key: key_ext.as_deref(),
                        headers: &headers,
                        acquire_slo_guard: true,
                        budget_ceilings,
                        sentinel_route: "openai-chat",
                    },
                )
                .await
            } else if let Some(selector) = sel.as_deref() {
                crate::mcp::chat_via_mcp(&state, &engine, v, selector, key_ext.as_deref(), None)
                    .await
            } else {
                // Unreachable in practice: the branch above only opens
                // for an adaptive mode or an MCP selector. Fail loud
                // instead of panicking the worker if a future refactor
                // breaks that invariant.
                return openai_error(
                    500,
                    "adaptive dispatch reached without a mode or MCP selector",
                );
            };
            return unload_after_response(
                render_buffered_child(child, wants_stream, include_usage).await,
                unload.as_ref(),
            );
        }
    }

    // Single-flight BEFORE slot admission (chat lane): the bounded
    // coalescing wait runs with NO InFlightGuard held, so identical
    // duplicates don't occupy in_flight capacity while merely waiting
    // for the leader. Followers take their slot after the leader
    // finishes and ride the warm prefix.
    let sf_gate = crate::proxy::sf_gate_before_admission(
        &state,
        &model_name,
        &path_and_query(&uri),
        &body,
        parsed_body.as_ref(),
    )
    .await;
    // SLO: explicit deadline header + prefill-heavy body demotion feed
    // the EDF queue (same-priority shorts beat giant prefills).
    let deadline_ms = headers
        .get("x-blazar-deadline-ms")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok());
    let guard = match admission_gate_slo(
        &state,
        &model_name,
        priority,
        workload_class,
        deadline_ms,
        body.len(),
        wfq_of(key_ext.as_ref()),
        exclusive_intent_bytes(&state, &model_name, &body),
    )
    .await
    {
        Ok(g) => g,
        Err(resp) => return *resp,
    };
    // Recipe lane swap: the chat body becomes the neutralized gateway
    // render bound for the child's raw completion surface. The
    // pre-admission single-flight, admission classification, and every
    // response-side concern keep operating on the ORIGINAL chat body -
    // only the child-bound bytes change dialect. OpenAI SDK
    // compatibility: max_completion_tokens normalizes into the
    // max_tokens slot the renderer reads (when the caller did not set
    // both).
    let (body, recipe) = match recipe_lane {
        Some(lane) => {
            let mut render_src = parsed_body.clone().unwrap_or(serde_json::Value::Null);
            if render_src
                .get("max_tokens")
                .is_none_or(serde_json::Value::is_null)
                && let Some(mct) = render_src.get("max_completion_tokens").cloned()
            {
                render_src["max_tokens"] = mct;
            }
            let stream = render_src
                .get("stream")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false);
            let strict = state.cfg().effective_decode_policy(&model_name) == "strict";
            let rendered = crate::prompt_recipe::to_completion_request(
                &render_src,
                stream,
                state.cfg().effective_raw_lane_max_tokens(&model_name),
                strict,
            );
            let bytes = serde_json::to_vec(&rendered).unwrap_or_default();
            (axum::body::Bytes::from(bytes), Some(lane))
        }
        None if reasoning_armed => {
            // The armed request exists only as the parsed body.
            let armed = parsed_body.clone().unwrap_or(serde_json::Value::Null);
            let bytes = serde_json::to_vec(&armed).unwrap_or_default();
            (axum::body::Bytes::from(bytes), None)
        }
        None => (body, None),
    };
    // Forced tool_choice teaching: the llamacpp lane binds forcing only
    // when the model's chat template emits the directives, so the call
    // is served best-effort and the response carries an observable
    // note. Resolved here - `parsed_body` moves into the forward call.
    let llamacpp_tool_choice_note = if uri.path().ends_with("/chat/completions") {
        crate::proxy::routed_kind_for(&state, &model_name)
            .and_then(|k| llamacpp_forced_tool_choice_note(k, parsed_body.as_ref()))
    } else {
        None
    };
    let mut resp = proxy_request(
        &state,
        &engine,
        &model_name,
        &method,
        &path_and_query(&uri),
        &headers,
        body,
        load_ms,
        trace_ext.map(|Extension(t)| t.0),
        Some(guard),
        key_ext.map(|Extension(k)| k),
        parsed_body,
        sf_gate,
        recipe,
        None,
    )
    .await;
    // A raw child 500 on an armed Direct-only stream is a transient
    // engine fault, not a typed gateway error (those are the
    // 502/503/504 family) - relaying it verbatim would waste the ladder
    // the ask armed. Re-enter the buffered controller path with the
    // captured copy and render the finished answer as the stream; if
    // the ladder fails too, its own typed error and receipt return.
    // Legacy (unarmed) requests never capture the tuple and keep the
    // verbatim relay.
    if resp.status() == axum::http::StatusCode::INTERNAL_SERVER_ERROR
        && let Some((mode, mut fallback, include_usage, key, ceilings)) =
            stream_fault_fallback.take()
    {
        tracing::warn!(
            model = %model_name,
            "adaptive stream first attempt answered a child 500; re-entering the buffered ladder"
        );
        let repaired = render_buffered_child(
            crate::adaptive::execute_chat(
                &state,
                &engine,
                &mut fallback,
                mode,
                crate::adaptive::ChatExecutionContext {
                    mcp_selector: None,
                    key: key.as_deref(),
                    headers: &headers,
                    // The live stream's own admission guard may still
                    // hold the slot (its faulted body was never read):
                    // re-acquiring here can deadlock the lane against
                    // itself. The buffered branch takes its guard before
                    // any forward exists; this fallback re-enters after
                    // one, so it rides guard-free like the ollama lane's
                    // re-entry.
                    acquire_slo_guard: false,
                    budget_ceilings: ceilings,
                    sentinel_route: "openai-chat",
                },
            )
            .await,
            true,
            include_usage,
        )
        .await;
        return unload_after_response(repaired, unload.as_ref());
    }
    // F1: swap the engine's streaming body for the tail-recovery body.
    // Byte-faithful until the terminal frame; the held tail decides
    // between release and repair after the stream ends.
    if let Some(arm) = stream_recover_arm {
        resp = crate::adaptive::stream_recover::wrap(*arm, resp);
    }
    // Outermost body wrap: a tail-recovery repair round still needs the
    // child, so the unload waits for the whole wrapped body.
    resp = unload_after_response(resp, unload.as_ref());
    // Pool attribution: the member that actually serves this request
    // rides the response so the usage meter (and clients) can see
    // past the requested alias.
    if let Some(member) = &pool_member
        && let Ok(v) = axum::http::HeaderValue::from_str(member)
    {
        resp.headers_mut()
            .insert(crate::pools::EFFECTIVE_MODEL_HEADER, v);
    }
    // Teaching stamp rides the same seam the voice path rebuilds from,
    // so buffered 200s keep the header through the audio re-encode.
    if let Some(note) = llamacpp_tool_choice_note {
        if let Ok(v) = axum::http::HeaderValue::from_str(note) {
            resp.headers_mut().insert(TOOL_CHOICE_NOTE_HEADER, v);
        }
        tracing::warn!(target: "blazar::proxy", model = %model_name, "{note}");
    }
    // Voice response seam (buffered chat): synthesize the winning reply
    // and attach it as choices[0].message.audio. TTS failure degrades to
    // a visible note on the body, never a dropped response.
    if openai_voice.is_some()
        && resp.status().as_u16() == 200
        && let Some(voice) = openai_voice
    {
        let (mut parts, body) = resp.into_parts();
        if let Ok(bytes) = axum::body::to_bytes(body, 64 * 1024 * 1024).await {
            let mut v: serde_json::Value = if let Ok(v) = serde_json::from_slice(&bytes) {
                v
            } else {
                // Non-JSON body: rebuild verbatim, nothing to attach.
                let rebuilt =
                    axum::response::Response::from_parts(parts, axum::body::Body::from(bytes));
                return rebuilt;
            };
            let text = v
                .pointer("/choices/0/message/content")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default()
                .to_string();
            if !text.trim().is_empty() {
                match crate::voice_tee::synthesize_wav(
                    &state,
                    openai_voice_key.as_ref(),
                    &voice,
                    &text,
                )
                .await
                {
                    Ok(wav) => {
                        if let Some(msg) = v.pointer_mut("/choices/0/message").map(std::mem::take)
                            && let serde_json::Value::Object(mut map) = msg
                        {
                            map.insert("audio".into(), crate::voice_tee::audio_field(&wav));
                            v["choices"][0]["message"] = serde_json::Value::Object(map);
                        }
                    }
                    Err(e) => v["blazar_audio_error"] = serde_json::json!(e),
                }
            }
            let out = Bytes::from(serde_json::to_vec(&v).unwrap_or_default());
            parts.headers.remove(axum::http::header::CONTENT_LENGTH);
            return axum::response::Response::from_parts(parts, axum::body::Body::from(out));
        }
        // Body unreadable: return the parts with an empty body
        // is wrong - rebuild what we can. This path is
        // practically unreachable for buffered 200s.
        parts.headers.remove(axum::http::header::CONTENT_LENGTH);
        return axum::response::Response::from_parts(parts, axum::body::Body::empty());
    }
    resp
}

/// `keep_alive` from an `OpenAI`-dialect body, parsed with the ollama
/// rules ([`crate::ollama::parse_keep_alive`]) and removed from the body
/// so the child never sees it. `None` = absent, `null`, or unparseable:
/// the ollama lane's own fallback, the daemon's default idle policy.
fn take_keep_alive(body: &mut serde_json::Value) -> Option<i64> {
    let secs = crate::ollama::parse_keep_alive(body.get("keep_alive"));
    body.as_object_mut().map(|o| o.remove("keep_alive"));
    secs
}

/// `keep_alive: 0`: the model unloaded once this response is over.
struct UnloadAfterResponse {
    state: Arc<AppState>,
    /// Store model behind the serving instance: the evict takes down
    /// every instance key of that model (replicas, projector lane) -
    /// the model-level stop, as on the ollama lane.
    model: String,
}

impl UnloadAfterResponse {
    /// `Some` only for `keep_alive: 0`; `None` for every other request.
    fn for_keep_alive(secs: Option<i64>, state: &Arc<AppState>, engine_key: &str) -> Option<Self> {
        (secs == Some(0)).then(|| Self {
            state: Arc::clone(state),
            model: blazar_runtime::supervisor::model_of_key(engine_key).to_string(),
        })
    }
}

/// Hands `resp` to `unload`: under `keep_alive: 0` the instance is
/// unloaded once the body is over. This lane relays the child's bytes
/// lazily - streaming and buffered alike - so the unload cannot run when
/// the handler returns: it would cut the body the client is still
/// reading. The hook rides the body and fires when the body is done, on
/// a clean drain or a client abort; the teardown runs as its own task so
/// it outlives the connection (the same reason `/api/evict` spawns
/// its own). A live session pin still wins (R3), as on the ollama lane.
fn unload_after_response(resp: Response, unload: Option<&UnloadAfterResponse>) -> Response {
    use futures::StreamExt as _;
    let Some(unload) = unload else {
        return resp;
    };
    let hook = Arc::new(UnloadWhenDropped {
        state: Arc::clone(&unload.state),
        model: unload.model.clone(),
    });
    let (parts, body) = resp.into_parts();
    let stream = body.into_data_stream().map(move |chunk| {
        // Naming the hook keeps it inside the stream: it drops when the
        // stream does.
        let _hold = Arc::clone(&hook);
        chunk.map_err(|e| std::io::Error::other(e.to_string()))
    });
    axum::http::Response::from_parts(parts, Body::from_stream(stream))
}

/// Body-ridden half of [`UnloadAfterResponse`]: its drop - the body
/// ended, or the client went away - starts the teardown.
struct UnloadWhenDropped {
    state: Arc<AppState>,
    model: String,
}

impl Drop for UnloadWhenDropped {
    fn drop(&mut self) {
        // A body can be dropped while the runtime itself goes away; the
        // daemon's shutdown then evicts the instance anyway, so the miss
        // is said, not panicked over.
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            tracing::warn!(
                model = %self.model,
                "keep_alive 0: no runtime left to unload the model; the idle ladder applies"
            );
            return;
        };
        let state = Arc::clone(&self.state);
        let model = self.model.clone();
        runtime.spawn(async move {
            // Same rule as the ollama lanes, so the three unload sites
            // cannot drift apart.
            crate::ollama::evict_unless_session_pinned(&state, &model).await;
        });
    }
}

/// Tool types that need a cloud-side catalog or sandbox this local
/// gateway cannot honor. Named here so the request fails fast with the
/// fix in the message instead of drifting downstream into a child 500.
const CLOUD_BUILTIN_TOOL_TYPES: &[&str] = &[
    "web_search",
    "web_search_preview",
    "file_search",
    "computer_use",
    "computer_use_preview",
    "code_interpreter",
    "image_generation",
    "mcp",
    "tool_search",
];

/// Rebuild a buffered controller/MCP child answer as the chat response
/// the caller asked for: the child's status and headers ride through
/// (minus the stale content length), and a streaming ask is re-rendered
/// as an SSE stream from the finished answer. A typed controller error
/// returns verbatim.
async fn render_buffered_child(
    child: Result<reqwest::Response, axum::response::Response>,
    wants_stream: bool,
    include_usage: bool,
) -> axum::response::Response {
    match child {
        Ok(child) => {
            let status = axum::http::StatusCode::from_u16(child.status().as_u16())
                .unwrap_or(axum::http::StatusCode::BAD_GATEWAY);
            let headers = child.headers().clone();
            let bytes = match child.bytes().await {
                Ok(bytes) => bytes,
                Err(error) => {
                    return openai_error(
                        502,
                        &format!("adaptive/MCP response body read failed: {error}"),
                    );
                }
            };
            let mut builder = axum::response::Response::builder().status(status);
            for (name, value) in &headers {
                if name != axum::http::header::CONTENT_LENGTH {
                    builder = builder.header(name, value);
                }
            }
            let response = builder
                .body(axum::body::Body::from(bytes))
                .unwrap_or_else(|error| {
                    openai_error(
                        502,
                        &format!("adaptive/MCP response rebuild failed: {error}"),
                    )
                });
            if wants_stream {
                crate::adaptive::sse::as_stream(response, include_usage).await
            } else {
                response
            }
        }
        Err(response) => response,
    }
}

/// Teaching gate for cloud builtin tool entries: a local gateway has no
/// tool catalog to search and no cloud sandbox to drive. `None` = the
/// request's tools (if any) are all locally servable `function` entries.
pub(crate) fn cloud_tool_gate(parsed: &serde_json::Value) -> Option<String> {
    let tools = parsed.get("tools")?.as_array()?;
    for t in tools {
        let Some(ty) = t.get("type").and_then(serde_json::Value::as_str) else {
            continue;
        };
        if CLOUD_BUILTIN_TOOL_TYPES.contains(&ty) {
            return Some(format!(
                "tool type {ty:?} is a cloud-side mechanism a local gateway cannot honor - list the tools you control as {{\"type\":\"function\"}} entries (client-side MCP discovery should materialize its tools as function definitions on the next turn)"
            ));
        }
    }
    None
}

/// `GET /v1/conversations/{id}` - list the stored responses grouped
/// under one conversation handle (ledger-backed, survives restarts).
/// BLZ-1: scoped to the calling key; rows the key cannot see are
/// filtered at the data layer (`owner IS NULL` stays visible to all).
pub async fn conversations_get(
    State(state): State<Arc<AppState>>,
    key_ext: Option<Extension<crate::keys::KeyCtx>>,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> Response {
    if id.is_empty() || id.len() > 128 {
        return openai_error(400, "invalid conversation id");
    }
    let owner = key_ext.as_deref().map(|k| k.name.clone());
    let rows = match state.read_store_list("conversations.get", |s| {
        s.list_conversation(&id, owner.as_deref())
    }) {
        Ok(rows) => rows,
        Err(message) => {
            return openai_error(
                503,
                &format!(
                    "store could not read conversation {id} ({message}) - retry once the store recovers"
                ),
            );
        }
    };
    if rows.is_empty() {
        return openai_error(
            404,
            "conversation not found - conversations exist once a stored response names one (pass \"conversation\": \"...\" on POST /v1/responses)",
        );
    }
    let responses: Vec<serde_json::Value> = rows
        .iter()
        .map(|r| {
            serde_json::json!({
                "id": r.id,
                "model": r.model,
                "status": "completed",
                "created_at": r.ts,
            })
        })
        .collect();
    let count = responses.len();
    (
        StatusCode::OK,
        axum::Json(serde_json::json!({
            "object": "conversation",
            "id": id,
            "count": count,
            "responses": responses,
        })),
    )
        .into_response()
}

/// `DELETE /v1/conversations/{id}` - prune every response in the
/// conversation (the in-memory registry re-populates on demand from
/// remaining ledger rows; here there are none, so chains into this
/// conversation now 404 with the standard teaching message).
/// BLZ-1: only rows the calling key can see are deleted; rows owned
/// by other keys survive in place.
pub async fn conversations_delete(
    State(state): State<Arc<AppState>>,
    key_ext: Option<Extension<crate::keys::KeyCtx>>,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> Response {
    if id.is_empty() || id.len() > 128 {
        return openai_error(400, "invalid conversation id");
    }
    let owner = key_ext.as_deref().map(|k| k.name.clone());
    match state.with_store(|s| s.delete_conversation(&id, owner.as_deref())) {
        Some(Ok(n)) => (
            StatusCode::OK,
            axum::Json(serde_json::json!({
                "object": "conversation",
                "id": id,
                "deleted": n,
            })),
        )
            .into_response(),
        Some(Err(e)) => openai_error(500, &format!("conversation delete failed: {e}")),
        None => openai_error(
            503,
            "store unavailable - the conversation list lives in the ledger; retry shortly",
        ),
    }
}

/// `POST /v1/chat/completions/{id}` - update a completion's `metadata`
/// after the fact (`OpenAI` spec v2.3.0 parity). Only completions created
/// WITH a `metadata` field (non-stream) hold a card; everything else
/// 404s with teaching instead of pretending the id never existed.
pub async fn chat_completion_update(
    State(state): State<Arc<AppState>>,
    axum::extract::Path(id): axum::extract::Path<String>,
    body: axum::body::Bytes,
) -> Response {
    let v: serde_json::Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return openai_error(400, &format!("invalid JSON body: {e}")),
    };
    let Some(meta) = v.get("metadata") else {
        return openai_error(400, "body must carry a `metadata` object to update");
    };
    if let Err(e) = crate::metadata_card::validate_metadata(meta) {
        return openai_error(400, &e);
    }
    let metadata_json = meta.to_string();
    let updated_at = crate::responses::unix_now().cast_signed();
    match state.with_store(|s| s.update_completion_card(&id, &metadata_json, updated_at)) {
        Some(Ok(Some(card))) => (
            StatusCode::OK,
            axum::Json(crate::metadata_card::card_to_json(&card)),
        )
            .into_response(),
        Some(Ok(None)) => openai_error(
            404,
            &format!(
                "completion {id:?} has no metadata card - it was created without a `metadata` \
                 field, streamed (bytes were already on the wire when the id appeared), or its \
                 card aged out of the bounded ledger"
            ),
        ),
        Some(Err(e)) => openai_error(500, &format!("metadata update failed: {e}")),
        None => openai_error(
            503,
            "store unavailable - metadata cards live in the ledger; retry shortly",
        ),
    }
}

/// Background-mode retrieval: the job row (same id namespace by
/// construction) says where the run is while no body is stored yet.
fn background_job_response(id: &str, job: &blazar_core::store::JobRow) -> Response {
    match job.state.as_str() {
        "queued" | "running" => (
            StatusCode::OK,
            axum::Json(serde_json::json!({
                "id": id,
                "object": "response",
                "status": "in_progress",
                "background": true,
            })),
        )
            .into_response(),
        "failed" => (
            StatusCode::OK,
            axum::Json(serde_json::json!({
                "id": id,
                "object": "response",
                "status": "failed",
                "background": true,
                "error": job.error,
            })),
        )
            .into_response(),
        _ => (
            StatusCode::OK,
            axum::Json(serde_json::json!({
                "id": id,
                "object": "response",
                "status": job.state,
                "background": true,
            })),
        )
            .into_response(),
    }
}

/// `GET /v1/responses/{id}` - retrieve a stored (chained) response:
/// `OpenAI` retrieval surface over the gateway registry (memory-first,
/// SQLite ledger fallback - stored responses survive restarts). Expired
/// or streamed (never stored) ids 404 with the same teaching message as
/// the chaining path. v10 rows carry the exact completed body
/// (`body_json`) - returned verbatim; background-mode ids still running
/// answer through the job plane's state machine instead.
pub async fn responses_get(
    State(state): State<Arc<AppState>>,
    key_ext: Option<Extension<crate::keys::KeyCtx>>,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> Response {
    // Exact-body fidelity first (background always, foreground since v10).
    let row = match state.read_store("responses.get", |s| s.get_response(&id)) {
        Ok(row) => row,
        Err(message) => {
            return openai_error(
                503,
                &format!(
                    "store could not read response {id} ({message}) - retry once the store recovers"
                ),
            );
        }
    };
    // BLZ-1: every read path below (ledger body, job plane, memory) is
    // scoped to the calling key; a foreign id reads exactly like an
    // expired one - the shared 404 leaks no existence.
    if let Some(r) = &row
        && !crate::keys::owner_allows(
            r.owner.as_deref(),
            key_ext.as_deref(),
            state.cfg().legacy_open_records,
        )
    {
        return openai_error(
            404,
            "response not found - expired (24h TTL), pruned (ledger cap), streamed, or store:false",
        );
    }
    if let Some(r) = &row
        && let Some(bj) = &r.body_json
        && let Ok(v) = serde_json::from_str::<serde_json::Value>(bj)
    {
        return (StatusCode::OK, axum::Json(v)).into_response();
    }
    // Background lifecycle: no stored body yet - the job row says where
    // the run is (same id namespace by construction).
    let background_job = if row.is_none() {
        match crate::jobs::job_row_or_503(&state, &id) {
            Ok(job) => job,
            Err(response) => return response,
        }
    } else {
        None
    };
    if let Some(job) = background_job
        && crate::keys::owner_allows(
            job.owner.as_deref(),
            key_ext.as_deref(),
            state.cfg().legacy_open_records,
        )
    {
        return background_job_response(&id, &job);
    }
    let found = state
        .stored_response(&id)
        .filter(|s| {
            crate::keys::owner_allows(
                s.owner.as_deref(),
                key_ext.as_deref(),
                state.cfg().legacy_open_records,
            )
        })
        .map(|s| {
            serde_json::json!({
                "id": id,
                "model": s.model,
                "input": s.input_items,
                "output": s.output_items,
                "usage": {
                    "input_tokens": s.input_tokens,
                    "output_tokens": s.output_tokens,
                },
                "stored_at": s.ts,
            })
        });
    match found {
        Some(v) => (StatusCode::OK, axum::Json(v)).into_response(),
        None => openai_error(
            404,
            "response not found - expired (24h TTL), pruned (ledger cap), streamed, or store:false",
        ),
    }
}

fn extract_model(body: &[u8]) -> Option<String> {
    let v: serde_json::Value = serde_json::from_slice(body).ok()?;
    v.get("model")?.as_str().map(str::to_string)
}

/// Wrap a remote-forwarded response with the key's token accounting
/// when the key carries budgets (tpm/daily) or a strict-lane
/// reservation to settle. Unlimited keys pass through untouched - the
/// zero-tax contract. Shared by every remote lane on the `OpenAI` plane.
fn maybe_charge_remote(
    resp: Response,
    state: &std::sync::Arc<crate::state::AppState>,
    key_name: &str,
    lease: Option<crate::keys::BudgetLease>,
) -> Response {
    let budgeted = lease.is_some()
        || state
            .keys
            .entry(key_name)
            .is_some_and(|e| e.tpm > 0 || e.daily_tokens > 0);
    if !budgeted {
        return resp;
    }
    crate::keys::charge_outgoing(
        resp,
        key_name,
        std::sync::Arc::clone(&state.keys),
        lease,
        None,
    )
}

/// Child surfaces only llama-server implements. A non-llamacpp child
/// (mistralrs, mlx, sdcpp) would answer these with a bare 404/HTML
/// error; Blazar teaches instead (fail fast, name the limitation, name
/// the switch).
const LLAMACPP_ONLY_PATHS: &[&str] = &[
    "/tokenize",
    "/detokenize",
    "/apply-template",
    "/infill",
    "/completion",
    "/embeddings",
    "/v1/chat/completions/control",
    "/v1/chat/completions/input_tokens",
    "/v1/systemone",
    "/v1/responses/input_tokens",
    "/responses/input_tokens",
    "/v1/rerank",
    "/v1/reranking",
    "/rerank",
    "/reranking",
    "/v1/score",
    "/v1/decisions",
    "/props",
    "/slots",
    "/v1/stream",
    "/v1/streams/lookup",
];

/// Surfaces a live sglang 0.5.21 child also serves: tokenize/detokenize,
/// its own `/v1/systemone` dialect, native cross-encoder `/v1/rerank`
/// (probe receipt 2026-10-12, booted qwen3-1.7b child), and the
/// scoring/decisions pair (source receipt 2026-10-13, installed 0.5.21
/// `http_server.py`: `ScoringRequest`/`DecisionRequest` handlers).
/// Everything else in the list above stays gated for the sglang lane
/// (404 on the probed child). Only release-verified surfaces ride here
/// - nightly-only endpoints wait for a release.
const SGLANG_SERVES_PATHS: &[&str] = &[
    "/tokenize",
    "/detokenize",
    "/v1/systemone",
    "/v1/rerank",
    "/v1/score",
    "/v1/decisions",
];

/// True when the path is a llama-server child surface the given lane
/// cannot serve: llamacpp serves everything; sglang serves the verified
/// [`SGLANG_SERVES_PATHS`] subset; every other engine serves none of
/// the list.
fn path_gated_for(kind: blazar_core::engine_kind::EngineKind, path: &str) -> bool {
    use blazar_core::engine_kind::EngineKind;
    if kind == EngineKind::LlamaCpp {
        return false;
    }
    if kind == EngineKind::Sglang
        && SGLANG_SERVES_PATHS
            .iter()
            .any(|p| path == *p || path.starts_with(&format!("{p}/")))
    {
        return false;
    }
    LLAMACPP_ONLY_PATHS
        .iter()
        .any(|p| path == *p || path.starts_with(&format!("{p}/")))
}

/// `Some(teaching 400)` when the path is llama-server-only AND the engine
/// the router will use for `model` is not llamacpp (mistralrs and sglang
/// children both lack these surfaces). Keys on the ROUTED lane, not the
/// global active row - auto-routing serves GGUF models on a llamacpp
/// child regardless of which engine is globally active. Path matching
/// covers sub-paths (`/slots/{id}`). `model: None` (no resolvable
/// target) falls back to the global active kind, matching the
/// pre-routing estimate.
/// mlx-lm (0.32) parses `tools` and emits voluntary `tool_calls` but has no
/// `tool_choice` handling anywhere in the package (verified against the
/// installed venv source) - a forced choice (`"required"` or a named
/// function) is silently dropped and the model answers prose: HTTP 200,
/// zero `tool_calls`, the client never learns the constraint was ignored.
/// Refuse loudly at the plane edge instead, before tokens are spent
/// (live receipt: forced-choice battery T2/T3/T4 on the mlx lane -
/// 200 + zero calls while voluntary calling passes).
fn mlx_forced_tool_choice_gate(
    state: &Arc<AppState>,
    uri: &Uri,
    model: Option<&str>,
    body: Option<&serde_json::Value>,
) -> Option<Response> {
    if !uri.path().ends_with("/chat/completions") {
        return None;
    }
    let tc = body?.get("tool_choice")?;
    if !forced_tool_choice_shape(tc) {
        return None;
    }
    let kind = model
        .and_then(|m| crate::proxy::routed_kind_for(state, m))
        .or_else(|| {
            state
                .read_store_or_absent("engines.active", blazar_core::Store::active_engine)
                .map(|r| r.kind)
        })?;
    if kind != blazar_core::engine_kind::EngineKind::Mlx {
        return None;
    }
    Some(openai_error(
        400,
        "tool_choice is forced but the mlx lane's upstream (mlx-lm) ignores tool_choice \
         entirely - the request would return HTTP 200 with zero tool_calls. Drop \
         tool_choice (voluntary tool calling works on this lane) or serve the model \
         on a lane that enforces forcing via model_overrides (see `blazar engine list`)",
    ))
}

/// Shared forced-tool_choice detector: `"required"` or a
/// `{"type": "function", ...}` object (the two shapes the `OpenAI` spec
/// lets a client force a call with). `auto`/`none`/absent are advisory
/// or opt-out shapes and never force.
fn forced_tool_choice_shape(tc: &serde_json::Value) -> bool {
    match tc {
        serde_json::Value::String(s) => s == "required",
        serde_json::Value::Object(o) => o
            .get("type")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|t| t == "function"),
        _ => false,
    }
}

/// Transparency header for the llamacpp forced-tool_choice teaching
/// (mirrors `x-blazar-best-of`): present only when the request forced a
/// tool call AND the routed lane is llamacpp.
const TOOL_CHOICE_NOTE_HEADER: axum::http::HeaderName =
    axum::http::HeaderName::from_static("x-blazar-tool-choice");

/// Teaching stamped on llamacpp responses to forced `tool_choice`
/// requests. ASCII-only so it survives any header transport verbatim.
const FORCED_TOOL_CHOICE_NOTE: &str = "forced tool_choice is advisory on the llamacpp lane: llama-server binds it only when the model's chat template emits the forcing directives - the reply may be prose with zero tool_calls. Prompt imperatively (state the tool call explicitly), pin a template that binds, or serve on a lane that enforces forcing";

/// `Some(teaching)` when this request forces a tool call (see
/// [`forced_tool_choice_shape`]) and the routed lane is llamacpp, where
/// forcing is template-dependent - unlike mlx (never honored upstream,
/// hard-refused via [`mlx_forced_tool_choice_gate`]) and sglang
/// (upstream enforces), llama-server MAY bind it, so the call goes
/// through and the response carries this observable note instead of a
/// refusal.
fn llamacpp_forced_tool_choice_note(
    kind: blazar_core::engine_kind::EngineKind,
    body: Option<&serde_json::Value>,
) -> Option<&'static str> {
    if kind != blazar_core::engine_kind::EngineKind::LlamaCpp {
        return None;
    }
    let tc = body?.get("tool_choice")?;
    forced_tool_choice_shape(tc).then_some(FORCED_TOOL_CHOICE_NOTE)
}

/// `Some(teaching 400)` when the path is a llama-server-only surface AND
/// the engine the router will use for `model` does not serve it (see
/// [`path_gated_for`] - the sglang release provably serves a subset).
/// Keys on the ROUTED lane, not the global active row - auto-routing
/// serves GGUF models on a llamacpp child regardless of which engine is
/// globally active. Path matching covers sub-paths (`/slots/{id}`).
/// `model: None` (no resolvable target) falls back to the global active
/// kind, matching the pre-routing estimate.
fn llamacpp_only_gate(state: &Arc<AppState>, uri: &Uri, model: Option<&str>) -> Option<Response> {
    let path = uri.path();
    let kind = model
        .and_then(|m| crate::proxy::routed_kind_for(state, m))
        .or_else(|| {
            state
                .read_store_or_absent("engines.active", blazar_core::Store::active_engine)
                .map(|r| r.kind)
        })?;
    if !path_gated_for(kind, path) {
        return None;
    }
    Some(openai_error(
        400,
        &format!(
            "this endpoint is llama-server-only; the {kind} lane that serves this \
             request does not implement it - switch with `blazar engine use <tag>` \
             or a model_overrides engine pin (see `blazar engine list`)",
        ),
    ))
}

/// `X-Blazar-Model` header hint (engine-scoped surface targeting).
fn header_model(headers: &HeaderMap) -> Option<String> {
    headers
        .get("x-blazar-model")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string)
}

/// `?model=` query hint - first matching pair wins.
fn query_model(uri: &Uri) -> Option<String> {
    uri.query().and_then(|q| {
        q.split('&').find_map(|kv| {
            let (k, v) = kv.split_once('=')?;
            (k == "model").then(|| v.to_string())
        })
    })
}

/// The single hot child, when exactly one model is loaded - the only
/// unambiguous model-less default. Zero or many loaded: None (the
/// caller turns that into a teaching 400, never a silent guess).
fn single_hot_child(state: &Arc<AppState>) -> Option<String> {
    let hot = state.sup.ps();
    if hot.len() == 1 {
        hot.first().map(|p| p.name.clone())
    } else {
        None
    }
}

/// Native llama-server request surfaces whose upstream bodies carry no
/// `model` field - it is a router-mode-only field upstream, so direct
/// llama-server clients post them bare. Blazar still needs a target to
/// route, admission-check, and forward, so mirror the `scoped_proxy`
/// resolution order: `X-Blazar-Model` header > `?model=` query > the
/// single hot child. Exact-path match only; OpenAI-dialect paths keep
/// the hard 400 - their clients always name the model, and silence
/// there would route a typo to the wrong lane.
const NATIVE_MODELLESS_PATHS: [&str; 4] =
    ["/infill", "/v1/systemone", "/completion", "/embeddings"];

fn native_modelless_target(
    state: &Arc<AppState>,
    uri: &Uri,
    headers: &HeaderMap,
) -> Option<String> {
    if !NATIVE_MODELLESS_PATHS.contains(&uri.path()) {
        return None;
    }
    header_model(headers)
        .or_else(|| query_model(uri))
        .or_else(|| single_hot_child(state))
}

/// Engine-scoped upstream surfaces whose body carries no `model` field:
/// `/props`, `/slots`, `/slots/{id}`, `/v1/stream`, `/v1/streams/lookup`.
/// Model resolution order: `X-Blazar-Model` header > `?model=` query >
/// the single hot child (only when exactly one is loaded). Ambiguity is
/// a teaching 400 - never a silent guess across children. POST bodies on
/// `/v1/streams/lookup` may carry `model` themselves (chat-shaped) and
/// are honored first. Everything else mirrors `openai_proxy`: same key
/// admission, remote forwarding, queue admission, byte-faithful proxy.
#[allow(clippy::too_many_lines)] // one cohesive resolution + forwarding path
pub async fn scoped_proxy(
    State(state): State<Arc<AppState>>,
    trace_ext: Option<Extension<TraceId>>,
    key_ext: Option<Extension<crate::keys::KeyCtx>>,
    uri: Uri,
    method: Method,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    // Model-carrying bodies: /v1/streams/lookup (chat-shaped) plus the
    // llama-only surfaces whose POST bodies name their model
    // (/tokenize, /detokenize, /apply-template) - the gate needs the
    // target to know which lane will serve it.
    let body_model = if matches!(uri.path(), "/tokenize" | "/detokenize" | "/apply-template")
        || uri.path() == "/v1/streams/lookup"
    {
        extract_model(&body)
    } else {
        None
    };
    if let Some(resp) = llamacpp_only_gate(&state, &uri, body_model.as_deref()) {
        return resp;
    }
    let model = body_model
        .or_else(|| header_model(&headers))
        .or_else(|| query_model(&uri))
        .or_else(|| single_hot_child(&state));
    let Some(model) = model else {
        return openai_error(
            400,
            "model-scoped surface needs a target: set X-Blazar-Model, ?model=, or have exactly one loaded model (GET /api/ps lists candidates)",
        );
    };
    // Per-key admission (same contract as openai_proxy).
    if let Some(key) = key_ext.as_ref().map(|Extension(k)| k)
        && let Some(entry) = state.keys.entry(&key.name)
        && let Err(rej) = state.keys.admit(&entry, &model)
    {
        return rej.to_response();
    }
    if crate::remotes::split_remote(&model, &state.cfg()).is_some() {
        let mut out = crate::remotes::forward_with_health(
            &state,
            &model,
            &method,
            &path_and_query(&uri),
            &headers,
            body,
        )
        .await;
        // Scoped surfaces have no parsed body before the forward, so
        // they charge on measure (usage payload or token frames); the
        // strict reservation lane lives on the primary chat lane.
        if let Some(Extension(k)) = key_ext.as_ref() {
            out = maybe_charge_remote(out, &state, &k.name, None);
        }
        return out;
    }
    let priority = Priority::from_header(
        headers
            .get("x-blazar-priority")
            .and_then(|v| v.to_str().ok()),
    );
    let class = crate::workload::classify_for(
        &state,
        &model,
        crate::workload::WorkloadSurface::Chat,
        body_has_tools(&body),
        false,
    );
    let (engine, load_ms) = match ensure_with_admission(
        &state, &model, priority, class, None, false, false, false, true,
    )
    .await
    {
        Ok(ok) => ok,
        Err(resp) => return *resp,
    };
    let model_name = engine.name.clone();
    let deadline_ms = headers
        .get("x-blazar-deadline-ms")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok());
    let guard = match admission_gate_slo(
        &state,
        &model_name,
        priority,
        class,
        deadline_ms,
        body.len(),
        wfq_of(key_ext.as_ref()),
        exclusive_intent_bytes(&state, &model_name, &body),
    )
    .await
    {
        Ok(g) => g,
        Err(resp) => return *resp,
    };
    proxy_request(
        &state,
        &engine,
        &model_name,
        &method,
        &path_and_query(&uri),
        &headers,
        body,
        load_ms,
        trace_ext.map(|Extension(t)| t.0),
        Some(guard),
        key_ext.map(|Extension(k)| k),
        None,
        crate::proxy::SfGate::Ineligible,
        None,
        None,
    )
    .await
}

/// POST /v1/responses - proxied WITH gateway conversation state:
/// `previous_response_id` chaining and `store` semantics the rest of
/// the engine fleet does not implement (sglang/mistralrs/mlx have no
/// server-side storage; llama-server grew a native /v1/responses at
/// b11785 but its storage story stays child-local and
/// restart-transient - the gateway layer remains the uniform
/// cross-engine contract). Non-streaming responses are stored (bounded
/// LRU) and re-id'd so clients can chain; streaming responses consume
/// stored context but are not themselves stored (warned via
/// `x-blazar-warnings`).
#[allow(clippy::too_many_lines)]
pub async fn responses_api(
    State(state): State<Arc<AppState>>,
    trace_ext: Option<Extension<TraceId>>,
    key_ext: Option<Extension<crate::keys::KeyCtx>>,
    uri: Uri,
    method: Method,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let model = extract_model(&body)
        .or_else(|| extract_model_multipart(&body, "multipart/form-data"))
        .unwrap_or_default();
    // Model pools before admission + the remote split, mirroring the
    // chat lane: the member string is what admission, reserve and the
    // forward below key off. Multipart asks skip pools (same edge
    // contract as the chat lane - the body cannot carry the rewrite).
    let (model, body, pool_member) = if !model.is_empty()
        && !headers
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|ct| ct.starts_with("multipart/form-data"))
    {
        let wf = crate::pools::workflow_hint(&headers).map(|h| h.id);
        match crate::pools::expand_request(&state, &model, &body, wf.as_deref()) {
            Some((effective, rewritten)) if effective != model => {
                tracing::info!(target: "blazar::pools", member = %effective, "responses: pool routed to member");
                let member = effective.clone();
                (effective, rewritten, Some(member))
            }
            _ => (model, body, None),
        }
    } else {
        (model, body, None)
    };
    if let Some(key) = key_ext.as_ref().map(|Extension(k)| k)
        && let Some(entry) = state.keys.entry(&key.name)
        && let Err(rej) = state.keys.admit(&entry, &model)
    {
        return rej.to_response();
    }
    // Remote routing first (registry chaining is local-only today).
    if crate::remotes::split_remote(&model, &state.cfg()).is_some() {
        let mut out = crate::remotes::forward_with_health(
            &state,
            &model,
            &method,
            &path_and_query(&uri),
            &headers,
            body,
        )
        .await;
        if let Some(Extension(k)) = key_ext.as_ref() {
            out = maybe_charge_remote(out, &state, &k.name, None);
        }
        // Pool attribution on the remote lane: a pool expand rewrote
        // the model to `remote:model` before this branch, so the member
        // rides the response like every other lane stamps it.
        if let Some(member) = &pool_member
            && let Ok(v) = axum::http::HeaderValue::from_str(member)
        {
            out.headers_mut()
                .insert(crate::pools::EFFECTIVE_MODEL_HEADER, v);
        }
        return out;
    }
    // Parse-failure passthrough: an unparseable body still deserves the
    // engine's own error, byte-faithful.
    let mut parsed: serde_json::Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(_) => {
            return openai_proxy(State(state), trace_ext, key_ext, uri, method, headers, body)
                .await;
        }
    };
    let stream = parsed
        .get("stream")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    // Best-of-N fan-out knob (blazar extension): header is the
    // dialect-universal spelling, body field tolerated. Non-streaming
    // only: a winner cannot be judged before completion.
    let best_of = match crate::bestof::resolve_best_of(&headers, parsed.get("best_of")) {
        Ok(n) => n,
        Err(msg) => return openai_error(400, &msg),
    };
    if best_of.is_some() && stream {
        return openai_error(
            400,
            "best_of requires stream=false - a winner cannot be judged before completion",
        );
    }
    let store = parsed
        .get("store")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(true);
    // v0.18 depth: background mode (polled, job-backed), conversation
    // grouping, and the cloud-tool honesty gate.
    let background = parsed
        .get("background")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    if background && (stream || !store) {
        return openai_error(
            400,
            "background requires store=true and stream=false - a background response is polled via GET /v1/responses/{id}, never streamed",
        );
    }
    if let Some(msg) = cloud_tool_gate(&parsed) {
        return openai_error(400, &msg);
    }
    let conversation_named = parsed
        .get("conversation")
        .and_then(|c| c.as_str())
        .map(str::to_string);
    // The child never sees the conversation handle (unknown fields are
    // how stale upstreams 500): strip it the same way the chain id is
    // stripped, after inheritance is resolved below.
    let previous = parsed
        .get("previous_response_id")
        .and_then(|p| p.as_str())
        .map(str::to_string);

    // Chaining: resolve the stored prefix, rebuild `input`, drop the
    // field (upstream rejects unknown fields less gracefully than we
    // reject stale ids). The lookup is memory-first with the SQLite
    // ledger as restart fallback - a chain survives a gateway restart.
    let mut inherited_model = None;
    let mut inherited_conversation = None;
    if let Some(pid) = previous {
        let found = state
            .stored_response(&pid)
            // BLZ-1: another key's thread id is indistinguishable from an
            // expired one - same 404 below, no existence leak.
            .filter(|s| {
                crate::keys::owner_allows(
                    s.owner.as_deref(),
                    key_ext.as_deref(),
                    state.cfg().legacy_open_records,
                )
            })
            .map(|s| {
                (
                    crate::responses::ResponsesRegistry::chain_input(&s, &parsed["input"]),
                    s.model.clone(),
                    s.conversation.clone(),
                )
            });
        let Some((chained, prev_model, prev_conversation)) = found else {
            return openai_error(
                404,
                &format!(
                    "previous_response_id {pid:?} not found - expired (24h TTL), pruned (ledger cap), or the response streamed (streamed responses are not stored)"
                ),
            );
        };
        parsed["input"] = chained;
        inherited_model = Some(prev_model);
        inherited_conversation = Some(prev_conversation);
        parsed
            .as_object_mut()
            .map(|o| o.remove("previous_response_id"));
    }
    // Conversation: named > inherited-from-chain > none. A chained turn
    // without its own handle stays in the thread it replies to.
    let conversation = conversation_named
        .or(inherited_conversation)
        .unwrap_or_default();
    parsed.as_object_mut().map(|o| o.remove("conversation"));
    // Model: explicit > inherited-from-chain > named-400 (every OpenAI
    // route's contract on a missing model).
    let model = parsed
        .get("model")
        .and_then(serde_json::Value::as_str)
        .map(str::to_string)
        .or(inherited_model)
        .unwrap_or_default();
    if model.is_empty() {
        return openai_error(400, "missing `model` field in request body");
    }
    parsed
        .as_object_mut()
        .map(|o| o.insert("model".into(), serde_json::json!(model)));
    let new_body = serde_json::to_vec(&parsed).unwrap_or_else(|_| body.to_vec());
    let priority = Priority::from_header(
        headers
            .get("x-blazar-priority")
            .and_then(|v| v.to_str().ok()),
    );
    let class = crate::workload::classify_for(
        &state,
        &model,
        crate::workload::WorkloadSurface::Chat,
        body_has_tools(&body),
        false,
    );
    let (engine, load_ms) = match ensure_with_admission(
        &state,
        &model,
        priority,
        class,
        affinity_hash_bytes(&body),
        serde_json::from_slice::<serde_json::Value>(&body)
            .is_ok_and(|b| crate::proxy::body_needs_vision(&b, false)),
        false, // text surface: diffusion rows teach the images lane
        false,
        true, // responses: generation surface (llama.cpp variant ride)
    )
    .await
    {
        Ok(ok) => ok,
        Err(resp) => return *resp,
    };
    let model_name = engine.name.clone();
    let guard = match admission_gate_slo(
        &state,
        &model_name,
        priority,
        class,
        None,
        0,
        wfq_of(key_ext.as_ref()),
        false, // embeddings carry no sampling: exclusivity never applies
    )
    .await
    {
        Ok(g) => g,
        Err(resp) => return *resp,
    };

    if stream || !store {
        // Streaming + unstored: pure passthrough. A streaming response
        // asked to be stored gets a named warning header instead of
        // silent loss (bytes are already on the wire - storage is
        // physically impossible after the first token). Response headers
        // are still mutable here: nothing has shipped yet.
        let mut r = proxy_request(
            &state,
            &engine,
            &model_name,
            &method,
            &path_and_query(&uri),
            &headers,
            Bytes::from(new_body),
            load_ms,
            trace_ext.map(|Extension(t)| t.0),
            Some(guard),
            key_ext.map(|Extension(k)| k),
            None,
            crate::proxy::SfGate::Ineligible,
            None,
            None,
        )
        .await;
        if stream && store {
            r.headers_mut().insert(
                "x-blazar-warnings",
                "responses_stream_not_stored".parse().unwrap_or(
                    axum::http::HeaderValue::from_static("responses_stream_not_stored"),
                ),
            );
        }
        // Pool attribution rides stored responses too (see chat lane).
        if let Some(member) = &pool_member
            && let Ok(v) = axum::http::HeaderValue::from_str(member)
        {
            r.headers_mut()
                .insert(crate::pools::EFFECTIVE_MODEL_HEADER, v);
        }
        return r;
    }

    // Non-stream + store: buffered forward, store, re-id, return. Same
    // crash-recovery contract as every other child lane: bounded send
    // (child_send owns the header-timeout evict), then exactly one
    // in-band retry on a respawned child so single-shot clients don't
    // eat a 502/504 for a child that died mid-request.
    let id = crate::responses::new_response_id();
    let input_items = parsed
        .get("input")
        .cloned()
        .unwrap_or(serde_json::Value::Array(vec![]));
    // Background mode: same buffered roundtrip, polled instead of held.
    // The response id doubles as the job id - one namespace, both planes
    // (/v1/jobs/{id} shows the run, /v1/responses/{id} shows the result).
    if background {
        let id = crate::responses::new_response_id();
        state.jobs.record_created(
            &state,
            &id,
            "responses",
            Some(model_name.as_str()),
            serde_json::json!({
                "model": model_name,
                "conversation": conversation,
                "background": true,
            }),
            key_ext.as_deref().map(|k| k.name.as_str()),
        );
        let st = Arc::clone(&state);
        let eng = engine.clone();
        let model_owned = model_name.clone();
        let body_owned = new_body.clone();
        let keys = key_ext.clone();
        let trace = trace_ext.clone();
        let rid = id.clone();
        let conv = conversation.clone();
        tokio::spawn(async move {
            st.jobs.record_running(&st, &rid);
            match buffered_response_roundtrip(
                &st,
                &eng,
                &model_owned,
                &body_owned,
                best_of,
                keys,
                trace,
                &rid,
                &conv,
                input_items.clone(),
            )
            .await
            {
                Ok((out, _, _)) => {
                    let bytes = serde_json::to_vec(&out).unwrap_or_default();
                    st.jobs
                        .record_completed(&st, &rid, &bytes, "application/json");
                }
                Err(resp) => {
                    let status = resp.status().as_u16();
                    let msg = match axum::body::to_bytes(resp.into_body(), 64 * 1024).await {
                        Ok(b) => String::from_utf8_lossy(&b).into_owned(),
                        Err(_) => format!("background response failed (HTTP {status})"),
                    };
                    st.jobs.record_failed(&st, &rid, &msg);
                }
            }
        });
        drop(guard);
        let queued = serde_json::json!({
            "id": id,
            "object": "response",
            "status": "queued",
            "model": model_name,
            "conversation": conversation,
            "created_at": crate::responses::unix_now(),
            "background": true,
        });
        return (
            StatusCode::ACCEPTED,
            [(axum::http::header::CONTENT_TYPE, "application/json")],
            serde_json::to_vec(&queued).unwrap_or_default(),
        )
            .into_response();
    }

    let (out, bestof_hdr, status) = match buffered_response_roundtrip(
        &state,
        &engine,
        &model_name,
        &new_body,
        best_of,
        key_ext.clone(),
        trace_ext.clone(),
        &id,
        &conversation,
        input_items,
    )
    .await
    {
        Ok(v) => v,
        Err(r) => return r,
    };
    drop(guard);
    let mut builder = Response::builder().status(status);
    if load_ms > 100 {
        builder = builder.header("x-blazar-status", "loading");
    }
    if let Some(h) = &bestof_hdr
        && let Ok(v) = axum::http::HeaderValue::from_str(h)
    {
        builder = builder.header(crate::bestof::HEADER, v);
    }
    if let Some(member) = &pool_member
        && let Ok(v) = axum::http::HeaderValue::from_str(member)
    {
        builder = builder.header(crate::pools::EFFECTIVE_MODEL_HEADER, v);
    }
    builder
        .body(axum::body::Body::from(
            serde_json::to_vec(&out).unwrap_or_default(),
        ))
        .map_or_else(
            |e| openai_error(500, &format!("response build: {e}")).into_response(),
            |mut r| {
                r.headers_mut().insert(
                    axum::http::header::CONTENT_TYPE,
                    axum::http::HeaderValue::from_static("application/json"),
                );
                r
            },
        )
}

/// Buffered (non-stream, stored) responses roundtrip shared by the
/// foreground call and background mode: forward to the child (best-of-N
/// or single send with the respawn-retry contract), observe, store under
/// OUR id, rewrite the body id, and hand back the finished value. The
/// admission guard stays with the caller - background holds it for the
/// whole run, the foreground drops it after this returns.
#[allow(clippy::too_many_lines)]
#[allow(clippy::too_many_arguments)]
#[allow(clippy::result_large_err)]
async fn buffered_response_roundtrip(
    state: &Arc<AppState>,
    engine: &blazar_runtime::EngineRef,
    model_name: &str,
    new_body: &[u8],
    best_of: Option<u64>,
    key_ext: Option<Extension<crate::keys::KeyCtx>>,
    trace_ext: Option<Extension<TraceId>>,
    id: &str,
    conversation: &str,
    input_items: serde_json::Value,
) -> Result<(serde_json::Value, Option<String>, u16), Response> {
    #[allow(clippy::result_large_err)]
    fn fail(status: u16, msg: &str) -> Result<(serde_json::Value, Option<String>, u16), Response> {
        Err(openai_error(status, msg))
    }
    let t0 = std::time::Instant::now();
    // D5 class-routing anchor: guard is held from here through the note,
    // so both live counts include this request (see `others_peak`).
    let entry_live = state.sup.model_live_streams(model_name);
    // Strict token-budget lane (`reserve_budgets`): the buffered branch
    // bypasses proxy_request's reservation, so hold the completion
    // ceiling (max_output_tokens, else the configured default) here and
    // settle it from the parsed usage below. Early exits drop the lease
    // -> full release. Best-of-N fans N generations, so the fan path
    // scales the estimate by the candidate count.
    let mut budget_lease = None;
    if state.cfg().reserve_budgets
        && let Some(Extension(k)) = key_ext.as_ref()
        && let Some(entry) = state.keys.entry(&k.name)
    {
        let base_estimate = serde_json::from_slice::<serde_json::Value>(new_body).map_or_else(
            |_| state.cfg().reserve_default_tokens,
            |v| crate::keys::completion_ceiling(&v, state.cfg().reserve_default_tokens),
        );
        let estimate = base_estimate.saturating_mul(best_of.filter(|n| *n >= 2).unwrap_or(1));
        match state.keys.reserve(&entry, estimate) {
            Ok(l) => budget_lease = l,
            Err(rej) => return Err(rej.to_response()),
        }
    }
    let url = format!(
        "{}/v1/responses",
        crate::proxy::child_base(&engine.endpoint)
    );
    let req = crate::proxy::child_auth(
        crate::state::child_client(state, &engine.endpoint)
            .post(&url)
            .header("content-type", "application/json"),
        engine,
    )
    .body(new_body.to_vec());
    // Best-of-N: judge N candidates, return the winner as a normal child
    // response (usage summed across candidates). Skip/Degraded (knob
    // off, guard collapse, first-copy transport failure) takes the
    // single-send path below with its respawn-retry contract intact; a
    // guard degrade still stamps the reason header.
    let mut bestof_hdr: Option<String> = None;
    let fan = if let Some(want) = best_of.filter(|n| *n >= 2) {
        crate::bestof::fan_out(state, engine, &url, new_body, want).await
    } else {
        crate::bestof::FanOut::Skip
    };
    if let crate::bestof::FanOut::Degraded(h) = &fan {
        bestof_hdr = Some(h.clone());
    }
    let resp = match fan {
        crate::bestof::FanOut::Ran(outcome) => {
            state.ttft.observe_secs(outcome.elapsed.as_secs_f64());
            bestof_hdr = Some(outcome.hdr);
            outcome.resp
        }
        _ => match crate::proxy::child_send(state, engine, req.send()).await {
            Ok(r) => {
                state.ttft.observe_secs(t0.elapsed().as_secs_f64());
                r
            }
            Err(e) => {
                tracing::warn!(
                    model = %model_name,
                    "responses buffered upstream failed: {e} - respawning lane, retrying once in-band"
                );
                match crate::proxy::respawn_lane(state, &engine.key, &engine.endpoint).await {
                    Ok(fresh) => {
                        let fresh_url =
                            format!("{}/v1/responses", crate::proxy::child_base(&fresh.endpoint));
                        let fresh_req = crate::proxy::child_auth(
                            crate::state::child_client(state, &fresh.endpoint)
                                .post(&fresh_url)
                                .header("content-type", "application/json"),
                            &fresh,
                        )
                        .body(new_body.to_vec());
                        match crate::proxy::child_send(state, &fresh, fresh_req.send()).await {
                            Ok(r) => {
                                state.ttft.observe_secs(t0.elapsed().as_secs_f64());
                                r
                            }
                            Err(e2) => {
                                return fail(
                                    e2.status_u16(),
                                    &format!(
                                        "engine request failed: {e}; retry on respawned child: {e2}"
                                    ),
                                );
                            }
                        }
                    }
                    Err(re) => {
                        return Err(crate::proxy::revive_failure(state, &engine.key, &e, &re)
                            .openai_response());
                    }
                }
            }
        },
    };
    let status = resp.status().as_u16();
    if !resp.status().is_success() {
        let text = resp.text().await.unwrap_or_default();
        // Constraint-pinned chat failure: append the pin + workaround
        // teaching (signature-gated; see proxy::constraint_chat_failure_text).
        let text = crate::proxy::constraint_chat_failure_teaching(state, model_name, &text)
            .map(|teach| format!("{text} - {teach}"))
            .unwrap_or(text);
        let mut r = openai_error(status, &format!("engine error: {text}"));
        crate::bestof::stamp(&mut r, bestof_hdr.as_deref());
        return Err(r);
    }
    let mut out: serde_json::Value = match resp.json().await {
        Ok(v) => v,
        Err(e) => return fail(502, &format!("bad engine response: {e}")),
    };
    // Sentinel observation: the buffered branch bypasses proxy_request,
    // so the feed is driven here (same as the ollama translate path).
    {
        let (feed, _) = crate::sentinel::begin_chat_observation(
            state,
            "openai-responses",
            model_name,
            new_body,
            trace_ext.clone().map(|Extension(t)| t.0),
            status,
            false,
        );
        feed.value(out.clone());
        drop(feed); // Drop fires End: analyzer finalizes off the path
    }
    // Store under OUR id and rewrite the body's id so the client chains
    // through the gateway (the engine's own id carries no storage). The id
    // comes from the caller so background mode's job row and stored response
    // share it - polling the 202'd id serves this body once completed.
    let usage = out.get("usage").cloned().unwrap_or(serde_json::Value::Null);
    let in_tok = usage["input_tokens"].as_u64();
    let out_tok = usage["output_tokens"].as_u64();
    // A2: blend the completion's decode rate into the model's EWMA
    // (t0 predates the fan/single send on this branch).
    if let Some(n) = out_tok {
        state.sup.note_model_throughput(
            model_name,
            n,
            t0.elapsed().as_secs_f64(),
            crate::proxy::others_peak(entry_live, state.sup.model_live_streams(model_name)),
        );
    }
    // Local service-time probe (Responses buffered lane): stamps the
    // full round trip from t0 into the per-model EWMA on scope drop.
    let _service = crate::keys::LocalServiceStamp::from_started(
        std::sync::Arc::clone(&state.service_ewma_local),
        model_name,
        t0,
    );
    // FIX6: this buffered branch bypasses proxy_request's sniffer -
    // charge token budgets directly from the parsed usage. The strict
    // lane settles its reservation through the same numbers.
    if let Some(Extension(k)) = key_ext.as_ref() {
        let total = in_tok.unwrap_or(0).saturating_add(out_tok.unwrap_or(0));
        match budget_lease.take() {
            Some(l) => l.settle(total),
            None => state.keys.charge_tokens(&k.name, total),
        }
    }
    let output_items = out
        .get("output")
        .cloned()
        .unwrap_or(serde_json::Value::Array(vec![]));
    if let Some(obj) = out.as_object_mut() {
        obj.insert("id".into(), serde_json::json!(id));
    }
    state.store_response(
        id,
        &crate::responses::StoredResponse {
            model: model_name.to_string(),
            input_items,
            output_items,
            input_tokens: in_tok,
            output_tokens: out_tok,
            ts: crate::responses::unix_now(),
            conversation: conversation.to_string(),
            owner: key_ext.as_deref().map(|k| k.name.clone()),
            body_json: serde_json::to_string(&out).ok(),
        },
    );
    Ok((out, bestof_hdr, status))
}

/// Extract the `model` field from a multipart/form-data body (audio
/// transcriptions upload audio bytes; the JSON path cannot apply).
/// Boundary-aware: only scans part HEADERS (bounded window after each
/// boundary), never audio payload bytes.
pub(crate) fn extract_model_multipart(body: &[u8], content_type: &str) -> Option<String> {
    let boundary = content_type
        .split(';')
        .map(str::trim)
        .find_map(|p| p.strip_prefix("boundary="))?
        .trim_matches('"');
    let delim = format!("--{boundary}");
    let mut pos = 0;
    while let Some(rel) = find_sub(&body[pos..], delim.as_bytes()) {
        let start = pos + rel + delim.len();
        // Part header ends at CRLFCRLF; scan only within it.
        let header_end = find_sub(&body[start..], b"\r\n\r\n")? + start;
        let headers = &body[start..header_end];
        let is_field = !headers.windows(9).any(|w| w == b"filename=");
        if is_field && find_sub(headers, b"name=\"model\"").is_some() {
            // value starts after the blank line, ends at next CRLF
            let vstart = header_end + 4;
            let vend = find_sub(&body[vstart..], b"\r\n")? + vstart;
            if vend > vstart {
                return Some(String::from_utf8_lossy(&body[vstart..vend]).into_owned());
            }
        }
        pos = header_end;
    }
    None
}

/// WFQ identity for the admission queue: (key name, weight). Absent for
/// unauthenticated (open) gateways - those waiters share one bucket.
fn wfq_of(key_ext: Option<&Extension<crate::keys::KeyCtx>>) -> Option<(&str, u32)> {
    key_ext.map(|Extension(k)| (k.name.as_str(), k.weight))
}

fn find_sub(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || hay.len() < needle.len() {
        return None;
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

/// Model-less /v1/adapters target resolution: (name, state, `idle_secs`) of
/// the live engines + the first pulled store row as cold fallback.
/// Rank 1 = most-recently-used READY engine (a model-less "list my
/// adapters" means the engine I am using); rank 2 = first store row.
/// Without the live preference, an arbitrary store-first model hijacks
/// the request - on boxes with a draft-only model sorted first that
/// spawns a doomed child and 502s instead of listing the running
/// engine's adapters. Pure so the ranking is unit-testable.
fn adapters_target<'a>(
    live: &'a [(String, String, u64)],
    store_first: Option<&'a str>,
) -> Option<&'a str> {
    live.iter()
        .filter(|(_, state, _)| state == "ready")
        .min_by_key(|(name, _, idle)| (*idle, name.clone()))
        .map(|(name, _, _)| name.as_str())
        .or(store_first)
}

/// GET|POST /v1/adapters -> child /lora-adapters (route verified in
/// upstream server.cpp).
pub async fn lora_adapters(
    State(state): State<Arc<AppState>>,
    key_ext: Option<Extension<crate::keys::KeyCtx>>,
    uri: Uri,
    method: Method,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    // BLZ-2: the adapter surface mutates (POST) or inspects (GET) an
    // arbitrarily chosen live child - control-plane standing required
    // for both; the target picker is not scope-aware.
    if let Err((code, msg)) = crate::keys::control_plane_authorized(&state.keys, key_ext.as_deref())
    {
        return openai_error(code, &msg);
    }
    let store_first = match state.read_store_list("models.list", blazar_core::Store::list_models) {
        Ok(models) => models.into_iter().next().map(|m| m.name),
        Err(message) => {
            return openai_error(
                503,
                &format!("store unavailable ({message}) - retry once the store recovers"),
            );
        }
    };
    let live: Vec<(String, String, u64)> = state
        .sup
        .ps()
        .iter()
        .map(|p| (p.name.clone(), p.state.to_string(), p.idle_secs))
        .collect();
    let Some(m) = adapters_target(&live, store_first.as_deref()) else {
        return openai_error(404, "no models pulled; adapters apply to a running engine");
    };
    let (engine, load_ms) = match ensure_with_admission(
        &state,
        m,
        Priority::Normal,
        crate::queue::WorkClass::Interactive,
        None,
        false,
        false, // text surface: diffusion rows teach the images lane
        false,
        false, // adapter control plane: dedicated child
    )
    .await
    {
        Ok(ok) => ok,
        Err(resp) => return *resp,
    };
    let url = format!(
        "/lora-adapters{}",
        path_and_query(&uri).trim_start_matches("/v1/adapters")
    );
    let name = engine.name.clone();
    let guard = admission_gate_slo(
        &state,
        &name,
        Priority::Normal,
        crate::queue::WorkClass::Interactive,
        None,
        0,
        None,
        false, // adapters admin op: exclusivity never applies
    )
    .await;
    match guard {
        Ok(g) => {
            proxy_request(
                &state,
                &engine,
                &name,
                &method,
                &url,
                &headers,
                body,
                load_ms,
                None,
                Some(g),
                None,
                None,
                crate::proxy::SfGate::Ineligible,
                None,
                None,
            )
            .await
        }
        Err(resp) => *resp,
    }
}

/// GET /healthz - liveness of the gateway itself (children not required).
pub async fn healthz() -> impl IntoResponse {
    (StatusCode::OK, "ok")
}

/// Type alias to satisfy the router signature expectations.
pub type BodyBytes = Bytes;
pub type StreamBody = Body;

/// What a stream's live first attempt leaves for the buffered ladder when the
/// child answers it with a 500: the adaptive mode, the same ask with its
/// stream flag dropped, whether the caller wants usage frames, the caller's
/// key, and the ceilings the budget header set.
type StreamFaultFallback = (
    crate::adaptive::Mode,
    serde_json::Value,
    bool,
    Option<Extension<crate::keys::KeyCtx>>,
    Option<crate::adaptive::budget::BudgetCeilings>,
);

#[cfg(test)]
#[allow(non_snake_case)]
mod tests {
    use super::*;

    const CT: &str = "multipart/form-data; boundary=blazar-b";

    #[test]
    fn unit__forced_tool_choice_shape__required_function_object_vs_advisory() {
        let forced = serde_json::json!("required");
        assert!(forced_tool_choice_shape(&forced), "\"required\" forces");
        let function_object =
            serde_json::json!({"type": "function", "function": {"name": "get_weather"}});
        assert!(
            forced_tool_choice_shape(&function_object),
            "function object forces"
        );
        assert!(
            !forced_tool_choice_shape(&serde_json::json!("auto")),
            "auto is advisory"
        );
        assert!(
            !forced_tool_choice_shape(&serde_json::json!("none")),
            "none opts out"
        );
        assert!(
            !forced_tool_choice_shape(&serde_json::Value::Null),
            "absent/null never forces"
        );
    }

    #[test]
    fn unit__llamacpp_forced_tool_choice_note__lane_and_shape_matrix() {
        use blazar_core::engine_kind::EngineKind;
        let string_forced = serde_json::json!({"tool_choice": "required"});
        let object_forced =
            serde_json::json!({"tool_choice": {"type": "function", "function": {"name": "f"}}});
        // llamacpp serves forced calls best-effort: the note teaches the
        // template dependency for both forced shapes.
        for body in [&string_forced, &object_forced] {
            let note = llamacpp_forced_tool_choice_note(EngineKind::LlamaCpp, Some(body))
                .expect("llamacpp + forced shape notes");
            assert!(
                note.contains("template"),
                "teaching names the template dependency"
            );
            assert!(
                note.contains("advisory"),
                "teaching says forcing is advisory"
            );
        }
        // mlx: never honored - the hard 400 gate owns forced shapes.
        assert!(llamacpp_forced_tool_choice_note(EngineKind::Mlx, Some(&string_forced)).is_none());
        // sglang: upstream enforces tool_choice - nothing to teach.
        assert!(
            llamacpp_forced_tool_choice_note(EngineKind::Sglang, Some(&string_forced)).is_none()
        );
        // Advisory / opted-out / absent shapes never note.
        assert!(
            llamacpp_forced_tool_choice_note(
                EngineKind::LlamaCpp,
                Some(&serde_json::json!({"tool_choice": "auto"}))
            )
            .is_none()
        );
        assert!(
            llamacpp_forced_tool_choice_note(
                EngineKind::LlamaCpp,
                Some(&serde_json::json!({"model": "m"}))
            )
            .is_none()
        );
        assert!(llamacpp_forced_tool_choice_note(EngineKind::LlamaCpp, None).is_none());
    }

    #[test]
    fn unit__req_has_image_input__truth_table() {
        let img = br#"{"model":"clip","input":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AAA"}}]}"#;
        assert!(req_has_image_input(img), "image_url part routes to clip");
        let img_no_type = br#"{"input":[{"image_url":{"url":"data:image/png;base64,AAA"}}]}"#;
        assert!(
            req_has_image_input(img_no_type),
            "bare image_url key routes too"
        );
        let text = br#"{"model":"m","input":["a","b"]}"#;
        assert!(
            !req_has_image_input(text),
            "string array stays on the proxy path"
        );
        let single = br#"{"model":"m","input":"plain text"}"#;
        assert!(
            !req_has_image_input(single),
            "string input stays on the proxy path"
        );
        let garbage = b"not json";
        assert!(
            !req_has_image_input(garbage),
            "garbage body falls through to the proxy 400"
        );
        // OpenRouter content-array shape (the one llama-server accepts on
        // /v1/embeddings) must route like a direct image part.
        let wrapped = br#"{"model":"qwen3vl","input":[{"content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AAA"}}]}]}"#;
        assert!(
            req_has_image_input(wrapped),
            "content-array image part routes to the image-input lanes"
        );
        let wrapped_text = br#"{"model":"m","input":[{"content":[{"type":"text","text":"a"}]}]}"#;
        assert!(
            !req_has_image_input(wrapped_text),
            "content-array text-only stays on the proxy path"
        );
    }

    #[test]
    fn unit__candle_lane_serves__clipmodel_and_siglipmodel_only() {
        // CLIPModel + SiglipModel rows keep the in-process candle lane
        // (clip.rs and siglip.rs respectively).
        assert!(candle_lane_serves(Some("CLIPModel")));
        assert!(candle_lane_serves(Some("SiglipModel")));
        // Every other resolved arch rides the child proxy: VLM towers,
        // bert embedders, speech rows - their children own multimodal
        // /v1/embeddings via mmproj.
        assert!(!candle_lane_serves(Some("Qwen3VLForConditionalGeneration")));
        assert!(!candle_lane_serves(Some("bert")));
        assert!(!candle_lane_serves(Some("qwen3tts")));
        // A row with no recorded arch never guesses its way into the
        // candle lane (weights would not be there).
        assert!(!candle_lane_serves(None));
    }

    #[test]
    fn unit__multipart_extract__model_field_after_file_part() {
        let body = b"--blazar-b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\nRIFF--blazar-b-fake-bytes\r\n--blazar-b\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nm1\r\n--blazar-b--\r\n";
        assert_eq!(extract_model_multipart(body, CT).as_deref(), Some("m1"));
    }

    #[test]
    fn unit__multipart_extract__model_field_before_file_part() {
        let body = b"--blazar-b\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nqwen3-0.6b\r\n--blazar-b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"b.mp3\"\r\n\r\nID3-bytes\r\n--blazar-b--\r\n";
        assert_eq!(
            extract_model_multipart(body, CT).as_deref(),
            Some("qwen3-0.6b")
        );
    }

    #[test]
    fn unit__multipart_extract__binary_bytes_never_misread_as_model() {
        // hostile/odd audio that contains a decoy header-looking sequence
        let body = b"--blazar-b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"x.wav\"\r\n\r\nname=\"model\"\r\n\r\ndecoy\r\n--blazar-b--\r\n";
        assert_eq!(extract_model_multipart(body, CT), None);
    }

    #[test]
    fn unit__multipart_extract__no_boundary_header_is_none() {
        assert_eq!(
            extract_model_multipart(b"whatever", "application/json"),
            None
        );
    }

    fn row(name: &str, state: &str, idle: u64) -> (String, String, u64) {
        (name.into(), state.into(), idle)
    }

    #[test]
    fn unit__adapters_target__prefers_mru_ready_engine_over_store_first() {
        // store-first would hijack with the draft-only model (live bug:
        // doomed spawn + 502); the engine actually in use must win.
        let live = vec![row("qwen2.5-0.5b-instruct", "ready", 5)];
        assert_eq!(
            adapters_target(&live, Some("dflash-qwen3-8b-q8_0")),
            Some("qwen2.5-0.5b-instruct")
        );
    }

    #[test]
    fn unit__adapters_target__ignores_non_ready_rows() {
        let live = vec![
            row("loading-model", "loading", 0),
            row("stopping-model", "stopping", 0),
        ];
        assert_eq!(
            adapters_target(&live, Some("store-first")),
            Some("store-first")
        );
    }

    #[test]
    fn unit__adapters_target__tie_breaks_on_name_deterministically() {
        let live = vec![row("b-model", "ready", 7), row("a-model", "ready", 7)];
        assert_eq!(adapters_target(&live, Some("s")), Some("a-model"));
    }

    #[test]
    fn unit__adapters_target__no_live_no_store_is_none() {
        assert_eq!(adapters_target(&[], None), None);
    }

    #[test]
    fn unit__adapters_target__cold_gateway_falls_back_to_store_first() {
        assert_eq!(
            adapters_target(&[], Some("only-pulled")),
            Some("only-pulled")
        );
    }

    #[test]
    #[allow(non_snake_case)]
    fn unit__inject_default_think_off__hf_dir_template_gates_the_bridge() {
        // HF-layout model dir: tokenizer_config.json carries the chat
        // template (the sglang evidence class - GGUF-only detection used
        // to fail open here and qwen templates thought by default).
        let dir = std::env::temp_dir().join(format!("blazar-think-hf-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"chat_template": "{%- if enable_thinking -%}<think>"}"#,
        )
        .unwrap();
        let row = blazar_core::ModelRow {
            name: "m".into(),
            repo: "registry.ollama.ai/library/m".into(),
            quant: "BF16".into(),
            path: dir.to_string_lossy().to_string(),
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
        };
        let mut v = json!({"model": "m", "messages": []});
        assert!(inject_default_think_off_row(Some(&row), &mut v));
        assert_eq!(v["chat_template_kwargs"]["enable_thinking"], false);
        assert_eq!(v["chat_template_kwargs"]["thinking"], false);
        // Explicit caller kwargs win - no key is forced over them.
        let mut explicit = json!({
            "model": "m",
            "chat_template_kwargs": {"enable_thinking": true}
        });
        assert!(inject_default_think_off_row(Some(&row), &mut explicit));
        assert_eq!(explicit["chat_template_kwargs"]["enable_thinking"], true);
        assert_eq!(explicit["chat_template_kwargs"]["thinking"], false);
        // An explicit reasoning_effort means deliberate steering: no
        // default injection at all.
        let mut effort = json!({"model": "m", "reasoning_effort": "low"});
        assert!(!inject_default_think_off_row(Some(&row), &mut effort));
        // No row (unresolvable model): fail-open, body untouched.
        let mut none = json!({"model": "m", "messages": []});
        assert!(!inject_default_think_off_row(None, &mut none));
        assert!(none.get("chat_template_kwargs").is_none());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn unit__inject_reasoning_effort_kwarg__bridges_top_level_field() {
        let mut v = json!({
            "model": "m1",
            "reasoning_effort": "low",
            "messages": [],
        });
        assert!(inject_reasoning_effort_kwarg(&mut v));
        assert_eq!(v["chat_template_kwargs"]["reasoning_effort"], "low");
        // Top-level field stays (children that DO read it still can).
        assert_eq!(v["reasoning_effort"], "low");
    }

    #[test]
    fn unit__path_gated_for__per_lane_truth_table() {
        use blazar_core::engine_kind::EngineKind;
        // llamacpp: everything passes (it is the reference surface set).
        for p in LLAMACPP_ONLY_PATHS {
            assert!(!path_gated_for(EngineKind::LlamaCpp, p), "{p}");
        }
        // sglang 0.5.21 live-probed subset: served, not gated.
        for p in SGLANG_SERVES_PATHS {
            assert!(!path_gated_for(EngineKind::Sglang, p), "{p}");
        }
        // sglang: everything else in the list stays gated, including
        // the rerank aliases the child does not serve.
        for p in ["/props", "/slots", "/infill", "/rerank", "/v1/reranking"] {
            assert!(path_gated_for(EngineKind::Sglang, p), "{p}");
        }
        // Sub-path coverage keeps working for the gated remainder.
        assert!(path_gated_for(EngineKind::Sglang, "/slots/0"));
        // mistralrs/mlx: the full list gates, verified subset included.
        for kind in [EngineKind::MistralRs, EngineKind::Mlx] {
            for p in SGLANG_SERVES_PATHS {
                assert!(path_gated_for(kind, p), "{kind:?} {p}");
            }
            assert!(path_gated_for(kind, "/props"));
        }
        // Unknown-to-the-list paths never gate on any lane.
        for kind in [
            EngineKind::LlamaCpp,
            EngineKind::Sglang,
            EngineKind::MistralRs,
        ] {
            assert!(!path_gated_for(kind, "/v1/chat/completions"));
        }
    }

    #[test]
    fn unit__inject_reasoning_effort_kwarg__explicit_user_kwarg_wins() {
        let mut v = json!({
            "reasoning_effort": "low",
            "chat_template_kwargs": {"reasoning_effort": "max"},
        });
        assert!(!inject_reasoning_effort_kwarg(&mut v));
        assert_eq!(v["chat_template_kwargs"]["reasoning_effort"], "max");
        // Existing kwargs object keeps its siblings untouched.
        let mut v2 = json!({
            "reasoning_effort": "low",
            "chat_template_kwargs": {"enable_thinking": true},
        });
        assert!(inject_reasoning_effort_kwarg(&mut v2));
        assert_eq!(v2["chat_template_kwargs"]["enable_thinking"], true);
        assert_eq!(v2["chat_template_kwargs"]["reasoning_effort"], "low");
    }

    #[test]
    fn unit__inject_reasoning_effort_kwarg__non_string_and_empty_ignored() {
        let mut num = json!({"reasoning_effort": 3});
        assert!(!inject_reasoning_effort_kwarg(&mut num));
        assert!(num.get("chat_template_kwargs").is_none());
        let mut empty = json!({"reasoning_effort": ""});
        assert!(!inject_reasoning_effort_kwarg(&mut empty));
        let mut absent = json!({"model": "m1"});
        assert!(!inject_reasoning_effort_kwarg(&mut absent));
    }

    #[test]
    fn unit__cloud_tool_gate__cloud_builtins_teach_local_functions_pass() {
        let pass = serde_json::json!({
            "model": "m",
            "tools": [{"type": "function", "function": {"name": "get_weather"}}]
        });
        assert!(cloud_tool_gate(&pass).is_none());

        for t in [
            "web_search",
            "mcp",
            "tool_search",
            "file_search",
            "computer_use",
        ] {
            let body = serde_json::json!({
                "model": "m",
                "tools": [{"type": t}]
            });
            let msg =
                cloud_tool_gate(&body).unwrap_or_else(|| panic!("cloud tool {t} must be gated"));
            assert!(
                msg.contains(t),
                "teaching message names the rejected type: {msg}"
            );
            assert!(
                msg.contains("function"),
                "teaching message points at the function-tool alternative: {msg}"
            );
        }

        // tools that are not an array, or entries without a type, pass through:
        // translation/validation downstream handles those shapes.
        assert!(cloud_tool_gate(&serde_json::json!({"tools": "nope"})).is_none());
        assert!(
            cloud_tool_gate(&serde_json::json!({"tools": [{"function": {"name": "x"}}]})).is_none()
        );
    }

    #[test]
    fn unit__take_keep_alive__ollama_spellings_and_the_field_never_stays() {
        // Same spellings as /api/chat, and the child never sees the field.
        for (raw, expect) in [
            (json!("30m"), Some(1_800)),
            (json!(300), Some(300)),
            (json!("-1"), Some(-1)),
            (json!("1h30m"), Some(5_400)),
            (json!(0), Some(0)),
        ] {
            let mut body = json!({"model": "m1", "keep_alive": raw, "messages": []});
            assert_eq!(take_keep_alive(&mut body), expect, "{raw}");
            assert!(
                body.get("keep_alive").is_none(),
                "{raw}: field must be stripped"
            );
            assert_eq!(body, json!({"model": "m1", "messages": []}));
        }
        // null and an unparseable value pin nothing: the ollama lane's
        // fallback, the daemon's default idle policy. Both are stripped.
        for raw in [serde_json::Value::Null, json!("later")] {
            let mut body = json!({"model": "m1", "keep_alive": raw});
            assert_eq!(take_keep_alive(&mut body), None, "{raw}");
            assert_eq!(body, json!({"model": "m1"}));
        }
        // Absent: nothing to read, nothing to rewrite.
        let mut bare = json!({"model": "m1"});
        assert_eq!(take_keep_alive(&mut bare), None);
        assert_eq!(bare, json!({"model": "m1"}));
    }
}
