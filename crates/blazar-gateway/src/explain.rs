//! `blazar explain <model>` / `GET /api/explain/{model}` - the effective
//! configuration card, with provenance for every value it shows. Answers
//! the ollama#18229 class of confusion ("loaded context length: 32768 -
//! but WHERE did 32768 come from?") before the user has to go digging:
//! each line names its source (overlay pin, config default, or the live
//! child's argv) and admits `unknown` when the value is only decided at
//! spawn time.
//!
//! Data sources are all existing surfaces: the store (model row, engine
//! rows), `Config::effective_*` resolution (overlay > global), the
//! supervisor census (`ps()` - what the live child actually holds), and
//! the spec-mode tiering shared with the supervisor. Nothing here spawns
//! a child or compiles a profile: explain is read-only and honest about
//! what only a spawn can decide.

use std::sync::Arc;

use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};

use crate::state::AppState;
use blazar_core::config::{RoutingMode, RoutingPolicy};
use blazar_core::engine_kind::ShardFormat;

/// Reason the routing lane resolved the way it did, stated as facts about
/// the inputs (never invented internals of `serving_lane`). Pure so the
/// wording is pinnable without a daemon. `tuned` is the resolved lane's
/// kind when the model's own tuning selected it (no pin, auto mode).
/// `derived` says the policy came from the model's own workload rather
/// than from `engine_routing.policy`, so the wording never credits the
/// configured value for a decision it did not make.
#[must_use]
pub fn lane_reason(
    mode: RoutingMode,
    pin: Option<&str>,
    shape: blazar_core::engine_kind::FormatShape,
    policy: RoutingPolicy,
    derived: bool,
    tuned: Option<blazar_core::engine_kind::EngineKind>,
) -> String {
    if matches!(mode, RoutingMode::Manual) {
        return "engine_routing.mode = manual - the active engine serves every model".into();
    }
    if pin.is_some() {
        return "model_overrides.<model>.engine pins the lane".into();
    }
    if let Some(kind) = tuned {
        return format!(
            "the model's own {kind:?} tuning selects the lane, ahead of engine_routing.policy"
        );
    }
    if shape.diffusion {
        return "diffusion component set routes to the sdcpp lane".into();
    }
    if shape.shards == ShardFormat::MlxLayout {
        // Checked before the quantized-safetensors arm, mirroring
        // route_format: only mlx-lm decodes MLX dirs, so the format
        // forces the lane ahead of any policy preference.
        return "MLX quant dir - the mlx lane is the only decoder, format-forced ahead of policy"
            .into();
    }
    if shape.shards == ShardFormat::QuantizedSafetensors {
        return format!(
            "quantized safetensors dir under {} picks the lane",
            policy_label(policy, derived)
        );
    }
    if shape.shards.is_dir() {
        return format!(
            "HF safetensors dir under {} picks the lane",
            policy_label(policy, derived)
        );
    }
    "GGUF file with no overlay pin - the global active lane serves it".into()
}

/// The policy as the card names it: the configured one, or the one the
/// model's own workload derived.
fn policy_label(policy: RoutingPolicy, derived: bool) -> String {
    if derived {
        format!("the workload-derived {policy:?} policy (engine_routing.workload_aware)")
    } else {
        format!("engine_routing.policy = {policy:?}")
    }
}

/// Where the REQUESTED ctx number came from (overlay pin vs config
/// default). Pure for pinning.
#[must_use]
pub fn requested_ctx_source(overlay_ctx_set: bool, model: &str, default_ctx: u32) -> String {
    if overlay_ctx_set {
        format!("model_overrides.{model}.ctx")
    } else {
        format!("config default_ctx = {default_ctx}")
    }
}

/// Honesty line for the EFFECTIVE ctx when no live child holds the model:
/// the spawn-time planner (auto-fit, VRAM budget) may still shrink it.
/// Pure for pinning.
#[must_use]
pub fn cold_ctx_note() -> &'static str {
    "config estimate - model not resident; the spawn-time planner may shrink it to fit VRAM"
}

/// The honest quant label for an MLX dir: the quantization block in
/// config.json carries the real `bits/group_size`. The store's `quant`
/// column only records tensor storage dtype (e.g. BF16), which says
/// nothing about the MLX quant strength shown to the user.
#[must_use]
pub fn mlx_quant_display(path: &str) -> String {
    let block = std::fs::read(std::path::Path::new(path).join("config.json"))
        .ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .and_then(|c| c.get("quantization").cloned());
    match block {
        Some(q) => {
            let bits = q.get("bits").and_then(serde_json::Value::as_u64);
            let group = q.get("group_size").and_then(serde_json::Value::as_u64);
            match (bits, group) {
                (Some(b), Some(g)) => format!("MLX {b}-bit (group {g})"),
                (Some(b), None) => format!("MLX {b}-bit"),
                _ => "MLX (config.json quantization block unrecognized)".into(),
            }
        }
        None => "MLX (unquantized f16/bf16 weights)".into(),
    }
}

/// `GET /api/explain/{model}` - the effective-config card.
/// Store lookup for the routing lane: (global active row as
/// tag/kind/manifest JSON, lane resolution, every installed row's
/// tag/manifest JSON, what the model's tuning fits, the policy the
/// verdict ran under). The manifests ride along so the admission
/// preview below reads the lane's probed facts, not a hardcoded
/// snapshot.
type LaneLookup = (
    Option<(String, blazar_core::engine_kind::EngineKind, String)>,
    Result<Option<(String, blazar_core::engine_kind::EngineKind)>, String>,
    Vec<(String, String)>,
    blazar_core::engine_kind::TuningAffinity,
    blazar_core::routing_policy::PolicyDecision,
);

#[allow(clippy::too_many_lines)] // the card IS one document: model facts, lane, context, slots, speculation, cache, residents
pub async fn explain(State(state): State<Arc<AppState>>, Path(model): Path<String>) -> Response {
    // Store resolution first: unknown models fail with teaching, never a
    // half-empty card that looks authoritative.
    // Canonical gateway ladder (exact -> colon-swap -> colonless strip ->
    // prefix -> suggestion) so the `name:quant` display form /api/tags emits
    // resolves here exactly like it does on /api/chat.
    let resolved = match crate::proxy::resolve_model_for_handler(&state, &model) {
        Ok(Ok(row)) => row.name,
        Ok(Err(teach)) => return crate::error_response(404, &teach),
        Err(message) => {
            return crate::error_response(
                503,
                &format!(
                    "store could not resolve model {model:?} ({message}) - retry once the store recovers"
                ),
            );
        }
    };
    let row = match state.read_store("models.get", |s| s.get_model(&resolved)) {
        Ok(Some(row)) => row,
        Ok(None) => {
            return crate::error_response(
                404,
                &format!(
                    "unknown model: {model} - `blazar ls` lists the store, `blazar pull` adds one"
                ),
            );
        }
        Err(message) => {
            return crate::error_response(
                503,
                &format!(
                    "store could not read model {model} ({message}) - retry once the store recovers"
                ),
            );
        }
    };

    let overlay = state.cfg().overlay_for(&resolved);
    let safetensors = std::path::Path::new(&row.path).is_dir();
    // MLX dirs are safetensors-shaped; the token marker plus the
    // dir gate is the discriminator the router uses (folded inside
    // detect, which keeps the MLX-beats-quantized cascade in one place).
    let shape = blazar_core::engine_kind::FormatShape {
        diffusion: row.has_component_set(),
        shards: blazar_core::engine_kind::ShardFormat::detect(
            safetensors,
            blazar_core::store::quantized_safetensors_signal(&resolved, "", &row.path),
            row.is_mlx(),
            row.is_litert_bundle(),
        ),
    };

    // Lane + kind via the same decision the CLI/router make. The reason
    // string is derived from the INPUTS (facts), not from inside
    // serving_lane. The global tag rides along so the no-lane case can
    // still name the engine that WOULD serve (mirrors routed_engine_lane).
    let lane: Option<LaneLookup> = state.with_store(|s| {
        // The policy the spawn would apply for this model: derived from
        // its own workload when engine_routing.workload_aware is on,
        // else the configured one. Decided first so the early returns
        // below can carry it too.
        let decision = blazar_core::routing_policy::derive_policy_from_store(
            s,
            state.cfg().engine_routing.policy,
            state.cfg().engine_routing.workload_aware,
            &resolved,
        );
        let engine_rows = match s.list_engines() {
            Ok(rows) => rows,
            Err(message) => {
                return (
                    None,
                    Err(format!("engine rows unreadable: {message}")),
                    Vec::new(),
                    blazar_core::engine_kind::TuningAffinity::default(),
                    decision,
                );
            }
        };
        // The serving slot holder: audio and sd.cpp lanes keep their own
        // flags and are never routing candidates.
        let global = engine_rows
            .iter()
            .find(|r| r.active && r.kind.is_serving_lane())
            .map(|r| (r.tag.clone(), r.kind, r.manifest.clone()));
        let Some((g_tag, g_kind, g_manifest)) = global else {
            return (
                None,
                Err("no engine installed - blazar engine install --kind <kind>".into()),
                Vec::new(),
                blazar_core::engine_kind::TuningAffinity::default(),
                decision,
            );
        };
        let installed: Vec<(
            String,
            blazar_core::engine_kind::EngineKind,
            blazar_core::engine_kind::LaneClass,
        )> = blazar_core::store::startable_rows(&engine_rows)
            .map(|r| (r.tag.clone(), r.kind, r.lane_class()))
            .collect();
        let manifests: Vec<(String, String)> = engine_rows
            .iter()
            .map(|r| (r.tag.clone(), r.manifest.clone()))
            .collect();
        // The model's own tuning, judged against the same rows the
        // verdict reads, so the card's reason states the real decision.
        let tuning = blazar_core::engine_kind::TuningAffinity::derive(
            &overlay,
            &blazar_runtime::lane_flag_sets(&engine_rows),
        );
        let verdict = blazar_core::engine_kind::serving_lane(
            state.cfg().engine_routing.mode,
            decision.policy,
            overlay.engine.as_deref(),
            shape,
            g_kind,
            &installed,
            &tuning,
        );
        (
            Some((g_tag, g_kind, g_manifest)),
            verdict,
            manifests,
            tuning,
            decision,
        )
    });
    // The static spec tier (overlay > config) and the catalog draft it
    // resolves to. The speculation card and the device-capacity preview
    // below both read them, and the preview has to run before `lane` is
    // consumed by the engine card.
    let static_mode =
        blazar_runtime::resolve_spec_mode(None, overlay.spec.clone(), &state.cfg().spec);
    let static_draft_row = state
        .with_store(|s| blazar_runtime::resolve_draft_row(s, &resolved, &static_mode))
        .flatten();
    let static_draft_path = static_draft_row.as_ref().map(|r| r.path.clone());
    // The resolved lane's kind + manifest: the spawn gate reads its
    // draft and projector predicates off them, so the preview does too.
    let capacity_lane = match &lane {
        Some((_, Ok(Some((tag, kind))), manifests, _, _)) => {
            Some((*kind, manifest_json_for(manifests, tag), tag.clone()))
        }
        Some((Some((g_tag, g_kind, g_manifest)), Ok(None), _, _, _)) => {
            Some((*g_kind, Some(g_manifest.clone()), g_tag.clone()))
        }
        _ => None,
    };
    // Admission preview: would a spawn of this model on the resolved
    // lane be admitted RIGHT NOW? Same config-read + lane teaches the
    // supervisor runs, stated here so a refusal surfaces at the banner
    // (CLI) instead of as the first turn's 400. Computed before the
    // engine match below consumes `lane`.
    let mut admission_load: Value = match &lane {
        Some((_, Ok(Some((tag, kind))), manifests, _, _)) => admission_for_lane(
            *kind,
            manifest_json_for(manifests, tag).as_deref(),
            &state,
            &row.path,
        ),
        Some((Some((_, g_kind, g_manifest)), Ok(None), _, _, _)) => admission_for_lane(
            *g_kind,
            Some(g_manifest.clone()).as_deref(),
            &state,
            &row.path,
        ),
        // the global row vanished between reads (or no lane was read
        // at all): honest no-lane
        Some((None, Ok(None), _, _, _)) | None => json!({
            "verdict": "no-lane",
            "reason": "store unavailable - engine rows unreadable"
        }),
        Some((_, Err(teach), _, _, _)) => {
            json!({ "verdict": "no-lane", "reason": teach })
        }
    };
    // Device-capacity half of the preview: the bytes the spawn gate
    // would charge, judged the way the gate judges them. A refusal here
    // carries the text the spawn returns, so the `run` banner and `plan`
    // say it before a turn pays for it. Live receipt 2026-11-27: this
    // card read "ok" for a 5.2 GiB model the gate refused as 12.7 GiB.
    let device = match &capacity_lane {
        Some((kind, manifest, _)) => Some(
            device_admission_for_lane(
                *kind,
                manifest.as_deref(),
                &state,
                &row,
                &static_mode,
                static_draft_path.as_deref(),
                &overlay,
            )
            .await,
        ),
        None => None,
    };
    if let Some(device) = &device {
        admission_load["vram"] = device.vram.clone();
        if device.refused && admission_load["verdict"] == "ok" {
            admission_load["verdict"] = json!("refused");
            admission_load["reason"] = device.vram["reason"].clone();
        }
    }

    // Host-RAM twin of the admission preview (same before-the-engine-
    // match discipline): the floor + committed arithmetic the spawn
    // guard applies, stated per resolved lane so a RAM refusal is
    // visible BEFORE a turn pays for it.
    let host_admission = match &lane {
        Some((_, Ok(Some((_, kind))), _, _, _)) => {
            host_admission_for_lane(*kind, &state, row.bytes, row.mmproj_path.as_deref())
        }
        Some((Some((_, g_kind, _)), Ok(None), _, _, _)) => {
            host_admission_for_lane(*g_kind, &state, row.bytes, row.mmproj_path.as_deref())
        }
        Some((None, Ok(None), _, _, _)) | None => json!({
            "verdict": "no-lane",
            "reason": "store unavailable - engine rows unreadable"
        }),
        Some((_, Err(teach), _, _, _)) => {
            json!({ "verdict": "no-lane", "reason": teach })
        }
    };

    let engine = match lane {
        Some((_, Ok(Some((tag, kind))), _, tuning, decision)) => json!({
            "tag": tag,
            "kind": format!("{kind:?}").to_lowercase(),
            "source": if overlay.engine.is_some() { "pin" } else { "auto" },
            "reason": lane_reason(
                state.cfg().engine_routing.mode,
                overlay.engine.as_deref(),
                shape,
                decision.policy,
                decision.derived,
                (overlay.engine.is_none() && tuning.mentions(kind)).then_some(kind),
            ),
            "policy": {
                "configured": format!("{:?}", state.cfg().engine_routing.policy).to_lowercase(),
                "effective": format!("{:?}", decision.policy).to_lowercase(),
                "source": if decision.derived { "workload" } else { "config" },
                "reason": decision.reason,
            },
        }),
        Some((g, Ok(None), _, _, _)) => json!({
            "tag": g.map(|(t, _, _)| t),
            "kind": Value::Null,
            "source": "global",
            "reason": "no per-model lane resolved - the global active engine serves it",
        }),
        Some((_, Err(teach), _, _, _)) => json!({
            "tag": Value::Null,
            "kind": Value::Null,
            "source": "error",
            "reason": teach,
        }),
        // with_store returned None: the store was open for the model row
        // moments ago and closed under us - surface, never guess.
        None => json!({
            "tag": Value::Null,
            "kind": Value::Null,
            "source": "error",
            "reason": "store unavailable - engine rows unreadable",
        }),
    };

    // Context: requested (config precedence) vs effective (what a live
    // child actually holds - admission_ctx's discipline, stated with
    // sources).
    let requested = state.cfg().effective_ctx(&resolved);
    let resident_ctx = state
        .sup
        .ps()
        .into_iter()
        .find(|p| p.name == resolved && p.ctx > 0)
        .map(|p| p.ctx);
    let context = if shape.shards == ShardFormat::MlxLayout {
        // mlx_lm owns the context window: the gateway passes no ctx flag
        // (compile_mlx ships ctx 0) - the shrink-to-fit ladder is a
        // llama.cpp concept that does not govern this lane.
        json!({
            "requested": "runtime-managed",
            "requested_source": "mlx_lm owns the context window - no gateway ctx knob for this lane",
            "effective": "runtime-managed",
            "effective_source": "mlx_lm",
            "limitation": "kv-bits / kv-group-size / prompt-cache flags pass through model_overrides argv",
        })
    } else {
        let (effective, effective_source, limitation) = match resident_ctx {
            Some(c) => {
                let lim = if c < requested {
                    "live child holds less ctx than requested (auto-fit divided it across slots, or a VRAM-budget respawn)"
                } else {
                    "none observed"
                };
                (c, "live child argv", lim)
            }
            None => (requested, cold_ctx_note(), "unknown until first spawn"),
        };
        json!({
            "requested": requested,
            "requested_source": requested_ctx_source(overlay.ctx.is_some(), &resolved, state.cfg().default_ctx),
            "effective": effective,
            "effective_source": effective_source,
            "limitation": limitation,
        })
    };

    // Slots: live census when resident; honest "sized at spawn" otherwise.
    // PsRow slot fields are Option (mid-reshape / slot-less engines) - the
    // card passes them through rather than guessing.
    let residents: Vec<Value> = state
        .sup
        .ps()
        .into_iter()
        .filter(|p| p.name == resolved)
        .map(|p| {
            json!({
                "engine": p.engine,
                "state": p.state,
                "slots": p.slots,
                "slots_configured": p.slots_configured,
                "in_flight": p.in_flight,
                "ctx": p.ctx,
                // Runtime-managed lanes only - see ollama::ps; keeps a
                // mlx ceiling from reading as a compiled window here too.
                "capacity": p.capacity,
                "gpu": p.gpu,
                "device": p.device,
                "pid": p.pid,
                "spec_mode": p.spec_mode,
                "spec_effective": p.spec_effective,
                "draft": p.draft,
                "warnings": p.warnings,
            })
        })
        .collect();
    let live = residents.iter().filter_map(|r| r["slots"].as_u64()).max();
    let live_inflight: i64 = residents
        .iter()
        .filter_map(|r| r["in_flight"].as_i64())
        .sum();
    // The slot shapes `blazar tune --slots` raced for this model on this
    // engine, each tagged with whether it ran on this hardware - a
    // receipt raced elsewhere is shown but never steers growth here.
    let receipt: Value = match &capacity_lane {
        Some((_, manifest, tag)) => state
            .with_store(|s| s.list_shape_receipts(&resolved, tag).ok())
            .flatten()
            .map(|rows| {
                let live = manifest
                    .as_deref()
                    .and_then(blazar_core::store::EvidenceAxes::hw_fingerprint_from_manifest);
                rows.iter()
                    .map(|r| {
                        json!({
                            "clients": r.clients,
                            "slots": r.slots,
                            "agg_tok_per_s": r.agg_tok_per_s,
                            "per_stream_tok_per_s": r.per_stream_tok_per_s,
                            "ctx": r.ctx,
                            "measured_at": r.measured_at,
                            "hw_match": live.as_deref() == Some(r.hw_fingerprint.as_str()),
                        })
                    })
                    .collect::<Vec<_>>()
            })
            .map_or(Value::Null, |rows| json!(rows)),
        None => Value::Null,
    };
    let slots = json!({
        "live": live,
        "receipt": receipt,
        "live_in_flight": live_inflight,
        "adaptive_slots": state.cfg().adaptive_slots,
        "slots_policy": state.cfg().slots_policy,
        "note": if live.is_some() {
            ""
        } else {
            match state.cfg().slots_policy {
                blazar_core::config::SlotsPolicy::Demand => {
                    "slots = 0 (auto) spawns at one slot and grows on sustained queueing"
                }
                blazar_core::config::SlotsPolicy::Capacity => {
                    "slots = 0 (auto) is sized at spawn from device capacity"
                }
            }
        },
    });

    // Speculation: a live spawn's receipts when resident (its own
    // spec_mode + draft), else the STATIC tier (overlay > config). The
    // per-request override and the spec governor sit above both - say so,
    // never pretend the static answer is the whole truth.
    let live_spec = residents
        .iter()
        .find(|r| !r["spec_mode"].as_str().unwrap_or("").is_empty())
        .map(|r| {
            (
                r["spec_mode"].clone(),
                r["draft"].clone(),
                r["spec_effective"].clone(),
            )
        });
    let (mode, draft, source, effective) = match &live_spec {
        Some((m, d, e)) => (
            m.clone(),
            d.clone(),
            "live child".to_string(),
            e.as_str().unwrap_or_default().to_string(),
        ),
        None => (
            static_mode.clone().into(),
            static_draft_path.clone().map_or(Value::Null, Value::String),
            if overlay.spec.is_some() {
                format!("model_overrides.{resolved}.spec")
            } else {
                format!("config spec = {}", state.cfg().spec)
            },
            // No live child: `auto` has not resolved to anything yet -
            // the verdict below teaches what it WILL resolve to here.
            String::new(),
        ),
    };
    let seeks_draft = matches!(static_mode.as_str(), "auto" | "eagle3" | "eagle");
    // Whether the draft this mode resolves to engages on this box, and
    // the lever when it does not - the gate's own numbers.
    let spec_verdict = if live_spec.is_some() {
        SpecVerdict::plain("live")
    } else {
        static_spec_verdict(
            &resolved,
            &static_mode,
            blazar_core::catalog::pair_for_spec_mode(&resolved, &static_mode),
            static_draft_row.as_ref(),
            &row.path,
            device.as_ref(),
        )
    };
    let draft_mib = static_draft_row
        .as_ref()
        .map(|r| u64::try_from(r.bytes.max(0)).unwrap_or(0) / MIB);
    let speculation = json!({
        "mode": mode,
        "source": source,
        "draft_model": draft,
        // Posture the LIVE child engages (what `auto` resolved to);
        // null when no child is resident - the verdict covers that tier.
        "effective": if effective.is_empty() { Value::Null } else { json!(effective) },
        "note": if seeks_draft && static_draft_row.is_none() && live_spec.is_none() {
            "mode seeks an external draft model but none is pulled (catalog pair missing or not pulled)"
        } else {
            "per-request options.spec / X-Blazar-Spec and the spec governor can override this at spawn"
        },
        "verdict": spec_verdict.verdict,
        "draft_mib": draft_mib,
        "pair_floor_mib": device.as_ref().and_then(|d| d.preview).map(|p| p.pair_floor / MIB),
        "card_budget_mib": device.as_ref().and_then(|d| d.largest_mib),
        "remedy": spec_verdict.remedy,
    });

    // Cache: KV quant grades (empty = the engine's auto ladder decides)
    // and the semantic cache config surface.
    let (kv_k, kv_v) = state.cfg().effective_cache_type_kv(&resolved);
    // The KV ladder is a llama.cpp concept; on the mlx lane the runtime
    // manages KV and shaping flags ride argv passthrough.
    let (kv_key_label, kv_value_label) = if shape.shards == ShardFormat::MlxLayout {
        (
            "mlx runtime".to_string(),
            "kv-bits / kv-group-size via model_overrides argv".to_string(),
        )
    } else if kv_k.is_empty() {
        ("auto ladder".to_string(), "auto ladder".to_string())
    } else {
        (kv_k.clone(), kv_v.clone())
    };
    let cache = json!({
        "kv_k": kv_key_label,
        "kv_v": kv_value_label,
        "kv_advisory": kv_advisory(shape, kv_k.as_str(), requested, resident_ctx, &resolved),
        "semantic_cache": {
            "enabled": state.cfg().semantic_cache.enabled,
            "model": state.cfg().semantic_cache.model,
            "threshold": state.cfg().semantic_cache.threshold,
            "ttl_secs": state.cfg().semantic_cache.ttl_secs,
        },
    });

    let admission = json!({
        "gateway_requests_inflight": state.requests.inflight_count(),
        "load": admission_load,
    });

    let card = json!({
        "object": "blazar.explain",
        "model": {
            "name": row.name,
            "repo": row.repo,
            "quant": if shape.shards == ShardFormat::MlxLayout { mlx_quant_display(&row.path) } else { row.quant },
            "bytes": row.bytes,
            "arch": row.arch,
            "params_b": row.params,
            "ctx_train": row.ctx_train,
            "shards": row.shards,
            "format": match shape.shards {
                ShardFormat::MlxLayout => "mlx-dir",
                ShardFormat::GgufFile => "gguf",
                ShardFormat::LitertBundle => "litertlm",
                ShardFormat::SafetensorsDir | ShardFormat::QuantizedSafetensors => {
                    "safetensors-dir"
                }
            },
            "mmproj": row.mmproj_path.is_some(),
            "path": row.path,
        },
        "engine": engine,
        "context": context,
        "slots": slots,
        "speculation": speculation,
        "cache": cache,
        "admission": admission,
        "host": host_admission,
        "residents": residents,
    });
    (StatusCode::OK, axum::Json(card)).into_response()
}

/// The manifest JSON blob of one installed engine row, by tag.
fn manifest_json_for(manifests: &[(String, String)], tag: &str) -> Option<String> {
    manifests
        .iter()
        .find(|(t, _)| t == tag)
        .map(|(_, m)| m.clone())
}

/// Admission preview for a resolved lane: runs the pure verdict inside
/// the store closure so a metadata-read failure gets the SAME
/// store-aware remedy a spawn would surface (installed-lane suffix).
/// Store unavailable = honest no-lane verdict, never a guess.
fn admission_for_lane(
    kind: blazar_core::engine_kind::EngineKind,
    manifest: Option<&str>,
    state: &Arc<AppState>,
    path: &str,
) -> Value {
    state
        .with_store(|s| {
            let remedy = |teach: String| {
                blazar_runtime::supervisor::store_aware_remedy(s, kind, path, teach)
            };
            load_admission(path, kind, manifest, &remedy)
        })
        .unwrap_or_else(|| {
            json!({
                "verdict": "no-lane",
                "reason": "store unavailable - engine rows unreadable"
            })
        })
}

/// Host-RAM admission preview for a resolved lane: floor/peak/steady
/// from the SAME core arithmetic the spawn guard refuses on, checked
/// against live `MemAvailable` minus the ledger's committed charge
/// (resident file-backed shares + in-flight spawn reservations).
/// Read-only, like its GPU twin. The card's offload axis is 0: the
/// spawn-time pin is argv-dependent and already clamped to live RAM by
/// the planner, so the card names the lever instead of guessing a
/// number.
fn host_admission_for_lane(
    kind: blazar_core::engine_kind::EngineKind,
    state: &Arc<AppState>,
    model_bytes_i64: i64,
    mmproj_path: Option<&str>,
) -> Value {
    use blazar_core::profile::{
        HostMemLane, host_floor_mib, host_levers, host_mem_lane, host_peak_bytes, host_steady_bytes,
    };
    let lane = host_mem_lane(kind);
    let lane_label = match lane {
        HostMemLane::MmapStreaming => "mmap-streaming",
        HostMemLane::PythonRuntime => "python-runtime",
    };
    let model_bytes = u64::try_from(model_bytes_i64.max(0)).unwrap_or(u64::MAX);
    let mmproj_bytes = mmproj_path
        .and_then(|p| std::fs::metadata(p).ok())
        .map_or(0, |m| m.len());
    let floor_mib = host_floor_mib(model_bytes / (1024 * 1024), 0);
    let peak_bytes = host_peak_bytes(lane, model_bytes, mmproj_bytes, 0);
    let steady_bytes = host_steady_bytes(lane, model_bytes, 0);
    let committed_bytes = state.sup.host_committed_bytes();
    let base = json!({
        "lane": lane_label,
        "floor_mib": floor_mib,
        "peak_bytes": peak_bytes,
        "steady_bytes": steady_bytes,
        "committed_bytes": committed_bytes,
        "reserved_bytes": state.sup.host_reserved_bytes(),
        "levers": host_levers(),
        "offload_note": match lane {
            HostMemLane::PythonRuntime =>
                "sglang cpu-offload adds to the floor at spawn (planner clamps the pin to live RAM)",
            HostMemLane::MmapStreaming =>
                "weights fault in from the file as inference touches them (mmap streaming)",
        },
    });
    if let Some(s) = blazar_runtime::probe::host_mem_snapshot() {
        let effective_mib = s
            .available_mib
            .saturating_sub(committed_bytes / (1024 * 1024));
        let mut v = base;
        v["available_mib"] = json!(s.available_mib);
        v["effective_available_mib"] = json!(effective_mib);
        v["verdict"] = if effective_mib < floor_mib {
            json!("refuse")
        } else {
            json!("fit")
        };
        v
    } else {
        let mut v = base;
        v["available_mib"] = Value::Null;
        v["effective_available_mib"] = Value::Null;
        v["verdict"] = json!("unknown");
        v["reason"] = json!(
            "host memory snapshot unavailable on this platform - the spawn guard still enforces its floor"
        );
        v
    }
}

const MIB: u64 = 1024 * 1024;

/// The device half of the admission preview for one engine lane: the
/// `admission.load.vram` object plus the charge and the gate's verdict
/// for the speculation card.
struct DevicePreviewCard {
    vram: Value,
    /// The spawn gate would return `MODEL_TOO_LARGE`.
    refused: bool,
    /// Model weights, as the store records them.
    weights: u64,
    /// Largest admissible card, when one is judgeable.
    largest_mib: Option<u64>,
    charge: Option<blazar_core::profile::DeviceCharge>,
    preview: Option<blazar_core::profile::DevicePreview>,
}

impl DevicePreviewCard {
    /// A lane the preview cannot judge: budgets quoted, verdict
    /// `unknown`, the reason naming what the spawn settles.
    fn unjudgeable(
        reason: &str,
        weights: u64,
        budgets: blazar_core::profile::DeviceBudgets,
    ) -> Self {
        let largest_mib = budgets.largest.map(|b| b / MIB);
        let vram = json!({
            "verdict": "unknown",
            "reason": reason,
            "weights_mib": weights / MIB,
            "card_mib": largest_mib,
            "pool_mib": budgets.pool.map(|p| p / MIB),
        });
        Self {
            vram,
            refused: false,
            weights,
            largest_mib,
            charge: None,
            preview: None,
        }
    }
}

/// The preview's verdict and its reason, in the spawn gate's words: a
/// refusal carries exactly the text the gate returns.
fn judged_fit(
    row: &blazar_core::store::ModelRow,
    weights: u64,
    charge: &blazar_core::profile::DeviceCharge,
    preview: blazar_core::profile::DevicePreview,
    budgets: blazar_core::profile::DeviceBudgets,
    rpc_extends_pool: bool,
) -> (&'static str, Option<String>) {
    use blazar_core::profile::{DeviceFit, DraftFate};
    use blazar_runtime::supervisor::{ProjectorLever, RefusedFloor};
    match preview.fit {
        DeviceFit::Fits => ("fit", None),
        DeviceFit::Refused => {
            let Some(budget) = preview.budget else {
                return (
                    "unknown",
                    Some(
                        "no GPU budget could be read on this box - the spawn gate judges fit"
                            .into(),
                    ),
                );
            };
            let draft = if preview.draft == DraftFate::Rides {
                charge.draft_bytes
            } else {
                0
            };
            let projector_lever = match (charge.projector_bytes > 0, charge.projector_explicit) {
                (false, _) => None,
                (true, true) => Some(ProjectorLever::Explicit),
                (true, false) => Some(ProjectorLever::Policy),
            };
            let teaching = blazar_runtime::Supervisor::model_too_large_teaching(&RefusedFloor {
                name: &row.name,
                floor: preview.floor,
                weights,
                projector: charge.projector_bytes,
                projector_lever,
                draft,
                reserve: 0,
                host_offload: 0,
                pair_charged: false,
                spanning_ranks: None,
                rpc_fleet: false,
                budget,
            });
            ("refuse", Some(teaching))
        }
        DeviceFit::SpawnDecides => {
            let reason = match preview.budget {
                Some(b) if budgets.pool.is_some_and(|pool| pool == b) => {
                    if budgets.cards > 1 {
                        format!(
                            "fits only sharded across the {} cards - the spawn planner decides at spawn",
                            budgets.cards
                        )
                    } else {
                        "fits only the summed cards - a sharded spawn decides at spawn".to_string()
                    }
                }
                Some(_) => {
                    "fits only a sharded spawn - the spawn planner decides at spawn".to_string()
                }
                None if rpc_extends_pool => {
                    "rpc workers extend the device pool - the spawn gate probes the fleet at spawn"
                        .to_string()
                }
                None => "no GPU budget could be read on this box - the spawn gate judges fit"
                    .to_string(),
            };
            ("unknown", Some(reason))
        }
    }
}

/// Replay the spawn gate's device admission for a spawn of one model on
/// one engine lane that is NOT being made: the charge the gate computes
/// (`device_charge`), the box budgets it refuses against
/// (`Supervisor::admission_budgets`) and its hold rule
/// (`preview_device_admission`). What only a spawn can settle - the
/// sglang lane's offload-derived floor, an rpc fleet's remote VRAM,
/// sharding - renders `unknown`: the preview must never refuse a spawn
/// the gate admits. Live receipt 2026-11-27: the card read "ok" for a
/// 5.2 GiB model the gate refused as 12.7 GiB.
async fn device_admission_for_lane(
    kind: blazar_core::engine_kind::EngineKind,
    manifest_json: Option<&str>,
    state: &Arc<AppState>,
    row: &blazar_core::store::ModelRow,
    spec_mode: &str,
    draft_path: Option<&str>,
    overlay: &blazar_core::config::ModelOverride,
) -> DevicePreviewCard {
    use blazar_core::profile::{
        DeviceBudgets, DeviceFit, DraftFate, SpawnLoad, preview_device_admission,
    };

    let weights = u64::try_from(row.bytes.max(0)).unwrap_or(u64::MAX);
    let budgets: DeviceBudgets = state.sup.admission_budgets(&row.name);
    if kind == blazar_core::engine_kind::EngineKind::Sglang {
        return DevicePreviewCard::unjudgeable(
            "the sglang lane derives its floor at spawn (host offload, engaged draft) - the spawn gate judges it",
            weights,
            budgets,
        );
    }
    let Some(manifest) =
        manifest_json.and_then(|mj| serde_json::from_str::<blazar_runtime::Manifest>(mj).ok())
    else {
        return DevicePreviewCard::unjudgeable(
            "engine manifest unreadable - the spawn gate judges fit",
            weights,
            budgets,
        );
    };
    // The GGUF header and the draft / projector file sizes are disk
    // reads: off the async executor. A failed read is an unknown
    // verdict, never a guessed one.
    let charge = {
        let (path, name, mmproj_path) =
            (row.path.clone(), row.name.clone(), row.mmproj_path.clone());
        let (spec_mode, draft_path, config, overlay) = (
            spec_mode.to_string(),
            draft_path.map(str::to_string),
            state.cfg(),
            overlay.clone(),
        );
        let (flags, spec_types) = (manifest.flags, manifest.spec_types);
        tokio::task::spawn_blocking(move || {
            let meta = blazar_runtime::supervisor::read_model_meta(&path, kind).ok();
            let gguf = meta.as_ref().and_then(|m| match m.borrow_meta() {
                blazar_core::hfmeta::ModelMeta::Gguf(g) => Some(g),
                blazar_core::hfmeta::ModelMeta::Hf(_) => None,
            });
            blazar_core::profile::device_charge(&SpawnLoad {
                model_name: &name,
                spec_mode: &spec_mode,
                model_path: &path,
                draft_path: draft_path.as_deref(),
                gguf,
                config: &config,
                overlay: &overlay,
                mmproj_path: mmproj_path.as_deref(),
                mmproj_force: false,
                supported_flags: &flags,
                spec_types: &spec_types,
            })
        })
        .await
        .ok()
    };
    let Some(charge) = charge else {
        return DevicePreviewCard::unjudgeable(
            "the model header could not be read - the spawn gate judges fit",
            weights,
            budgets,
        );
    };
    // An rpc fleet adds remote VRAM the gate probes only at spawn.
    let rpc_extends_pool = kind == blazar_core::engine_kind::EngineKind::LlamaCpp
        && (!state.cfg().effective_rpc_servers(&row.name).is_empty() || state.cfg().fleet_enabled);
    let preview = preview_device_admission(weights, &charge, spec_mode, budgets, rpc_extends_pool);
    let (verdict, reason) = judged_fit(row, weights, &charge, preview, budgets, rpc_extends_pool);
    let mib = |b: u64| b / MIB;
    let draft_charged = if preview.draft == DraftFate::Rides {
        charge.draft_bytes
    } else {
        0
    };
    let refused = preview.fit == DeviceFit::Refused;
    let vram = json!({
        "verdict": verdict,
        "reason": reason,
        "floor_mib": mib(preview.floor),
        "weights_mib": mib(weights),
        "projector_mib": mib(charge.projector_bytes),
        "draft_mib": mib(draft_charged),
        "draft_held": preview.draft == DraftFate::Held,
        "pair_floor_mib": mib(preview.pair_floor),
        "budget_mib": preview.budget.map(mib),
        "card_mib": budgets.largest.map(mib),
        "pool_mib": budgets.pool.map(mib),
    });
    DevicePreviewCard {
        vram,
        refused,
        weights,
        largest_mib: budgets.largest.map(mib),
        charge: Some(charge),
        preview: Some(preview),
    }
}

/// The speculation card's verdict for a model that is not resident:
/// whether the draft this mode resolves to engages on this box, and the
/// lever when it does not.
struct SpecVerdict {
    verdict: &'static str,
    remedy: Option<String>,
}

impl SpecVerdict {
    fn plain(verdict: &'static str) -> Self {
        Self {
            verdict,
            remedy: None,
        }
    }

    fn with_remedy(verdict: &'static str, remedy: String) -> Self {
        Self {
            verdict,
            remedy: Some(remedy),
        }
    }
}

/// Whether the draft a static spec mode resolves to engages here, from
/// the device preview's charge and verdict. `device` is `None` when no
/// engine lane resolved.
fn static_spec_verdict(
    model: &str,
    mode: &str,
    pair: Option<&blazar_core::catalog::SpecPair>,
    draft_row: Option<&blazar_core::store::ModelRow>,
    main_path: &str,
    device: Option<&DevicePreviewCard>,
) -> SpecVerdict {
    use blazar_core::profile::{
        DeviceFit, DraftFate, EmbeddedMtp, spec_pair_floor_bytes, unpulled_draft_teaching,
    };
    let Some(pair) = pair else {
        return SpecVerdict::plain("none");
    };
    let auto = mode == "auto";
    let Some(device) = device else {
        return SpecVerdict::with_remedy(
            "unknown",
            "no engine lane resolved - the spawn gate judges the pair".into(),
        );
    };
    if auto
        && device
            .charge
            .is_some_and(|c| c.embedded_mtp == EmbeddedMtp::Engages)
    {
        return SpecVerdict::plain("embedded-mtp");
    }
    let draft_mib =
        |row: &blazar_core::store::ModelRow| u64::try_from(row.bytes.max(0)).unwrap_or(0) / MIB;
    let Some(draft) = draft_row else {
        let remedy = match (auto, device.charge, device.largest_mib) {
            (true, Some(charge), Some(card_mib)) => unpulled_draft_teaching(
                model,
                &pair.spec_type,
                &pair.draft_repo,
                device.weights / MIB,
                spec_pair_floor_bytes(device.weights, charge.projector_bytes, 0) / MIB,
                card_mib,
            ),
            (true, _, _) => format!(
                "spec=auto: draft pair {} for {model} is not pulled; running dense - `blazar pull {}` engages it only when model + draft + KV floor + spawn overhead fit one card (no card budget could be read)",
                pair.spec_type, pair.draft_repo
            ),
            (false, _, _) => format!(
                "spec = \"{mode}\" for {model} needs its draft - run: blazar pull {} (or set spec = \"auto\")",
                pair.draft_repo
            ),
        };
        return SpecVerdict::with_remedy("not-pulled", remedy);
    };
    let Some((charge, preview)) = device.charge.zip(device.preview) else {
        return SpecVerdict::with_remedy(
            "unknown",
            "the device preview could not be read - the spawn gate judges the pair".into(),
        );
    };
    if !charge.draft_rides {
        return if draft.path == main_path {
            SpecVerdict::with_remedy(
                "self-draft",
                format!(
                    "the catalog's {} draft for {model} resolves to the main model file - running dense; pull the separate draft (`blazar pull {}`)",
                    pair.spec_type, pair.draft_repo
                ),
            )
        } else {
            SpecVerdict::with_remedy(
                "engine-lacks",
                format!(
                    "the resolved engine does not advertise {} - `blazar engine update`, or set spec = \"auto\"",
                    pair.spec_type
                ),
            )
        };
    }
    match preview.draft {
        DraftFate::Held => SpecVerdict::with_remedy(
            "card-too-small",
            format!(
                "auto holds the draft back on this box - the spawn runs dense; `blazar rm {}` frees {} MiB of disk (it can never engage here)",
                draft.name,
                draft_mib(draft)
            ),
        ),
        DraftFate::ShardedOrHeld => SpecVerdict::with_remedy(
            "sharded-or-dense",
            "the pair fits only sharded across the cards - the spawn planner decides between sharding it and running dense".into(),
        ),
        DraftFate::Rides => match preview.fit {
            DeviceFit::Fits => SpecVerdict::plain("fits"),
            DeviceFit::Refused => SpecVerdict::with_remedy(
                "card-too-small",
                format!(
                    "a spec = \"{mode}\" spawn is refused on this box: the pair needs {} MiB against a {} MiB card - set spec = \"auto\" (runs dense) or serve on a larger card",
                    preview.pair_floor / MIB,
                    preview.budget.map_or(0, |b| b / MIB)
                ),
            ),
            DeviceFit::SpawnDecides => SpecVerdict::with_remedy(
                "sharded-at-spawn",
                "the pair fits only sharded across the cards - the spawn planner places it".into(),
            ),
        },
        DraftFate::NotInPlay => SpecVerdict::plain("none"),
    }
}

/// The admission verdict a spawn on ONE engine lane would hit right
/// now, from the same gates the supervisor runs at ensure time: the
/// kind-aware metadata read (wrong-lane pairs teach the remedy), the
/// `*.packed` code-store teach (any lane), and the sglang quant
/// registry teach (probed facts from the lane manifest - any parse
/// miss degrades to the measured const fallback, same as an old
/// manifest). Read-only: it never spawns; the point is stating a
/// refusal the first turn would hit BEFORE the turn pays for it. The
/// GGUF diffusion-paradigm guards are argv-level and stay spawn-side.
fn load_admission(
    path: &str,
    kind: blazar_core::engine_kind::EngineKind,
    manifest_json: Option<&str>,
    remedy: &dyn Fn(String) -> String,
) -> Value {
    use blazar_core::engine_kind::EngineKind as K;
    use blazar_core::hfmeta::ModelMeta;
    let meta = match blazar_runtime::supervisor::read_model_meta(path, kind) {
        Ok(m) => m,
        Err(teach) => return json!({ "verdict": "refused", "reason": remedy(teach) }),
    };
    let dir = std::path::Path::new(path);
    match meta.borrow_meta() {
        ModelMeta::Hf(h) => {
            if let Some(teach) = blazar_core::hfmeta::code_store_teach(dir) {
                return json!({ "verdict": "refused", "reason": teach });
            }
            if matches!(kind, K::Sglang) {
                let facts = manifest_json
                    .and_then(|mj| serde_json::from_str::<blazar_runtime::Manifest>(mj).ok())
                    .map(|m| m.sglang_lane_facts())
                    .unwrap_or_default();
                if let Some(teach) = blazar_core::hfmeta::sglang_lane_teach(h, dir, &facts) {
                    return json!({ "verdict": "refused", "reason": teach });
                }
            }
            json!({ "verdict": "ok" })
        }
        ModelMeta::Gguf(_) => json!({ "verdict": "ok" }),
    }
}

/// C3 per-phase KV-quant advisory for the explain card. llama.cpp
/// documents the ladder as f16 (lossless, largest KV footprint) >
/// `q8_0` (near-lossless, roughly half the footprint) > `q4_0`
/// (measurable quality impact, quarter footprint). The advisory says
/// which tier the config sits at and when one step down pays; it never
/// invents byte counts (per-token KV size depends on the model's
/// layer/head geometry, which this card does not read). Turbo grades
/// (turbo3/turbo4, fork lanes) get their own arm: they sit outside the
/// upstream ladder, so the honest answer is their compression ratio and
/// the receipt pointer, not a next step.
fn kv_advisory(
    shape: blazar_core::engine_kind::FormatShape,
    kv_k: &str,
    requested_ctx: u32,
    resident_ctx: Option<u32>,
    model: &str,
) -> Value {
    if shape.shards == blazar_core::engine_kind::ShardFormat::MlxLayout {
        return json!({
            "applies": false,
            "reason": "mlx runtime owns KV quantization (kv-bits / kv-group-size via argv)",
        });
    }
    let ctx_in_play = resident_ctx.unwrap_or(requested_ctx);
    let long_ctx = ctx_in_play >= 32_768;
    let (grade, next_step, why) = if kv_k.is_empty() {
        (
            "f16 (engine auto ladder)",
            Some("cache_type_k = \"q8_0\" + cache_type_v = \"q8_0\""),
            if long_ctx {
                "effective ctx >= 32k: q8_0 KV roughly halves the KV footprint with \
                 near-lossless quality - the standard first step when ctx or VRAM is tight"
            } else {
                "KV stays f16 unless ctx or VRAM pressure appears (q8_0 is the first \
                 step when it does)"
            },
        )
    } else if kv_k.eq_ignore_ascii_case("q8_0") {
        (
            "q8_0",
            Some("cache_type_* = \"q4_0\" (only when VRAM-bound and quality-tolerant)"),
            "already at the near-lossless tier; q4_0 trades measurable quality for a \
             quarter of the f16 footprint",
        )
    } else if kv_k.eq_ignore_ascii_case("q4_0") {
        (
            "q4_0",
            None,
            "most aggressive KV tier; stepping back up to q8_0 restores quality if \
             generations degrade",
        )
    } else if kv_k.eq_ignore_ascii_case("turbo3") || kv_k.eq_ignore_ascii_case("turbo4") {
        (
            kv_k,
            None,
            "fork-lane KV grade (WHT-rotated): ~4.3x (turbo3) / 3.8x (turbo4) the f16 \
             footprint, ppl-equivalent on receipt-backed models - see `measured`. \
             Upstream llama-server refuses these grades at load; run them on a \
             turboquant lane (`blazar engine offers`)",
        )
    } else {
        (
            kv_k,
            None,
            "custom cache_type_k grade; ladder advice does not apply",
        )
    };
    json!({
        "applies": true,
        "current": grade,
        "effective_ctx": ctx_in_play,
        "next_step": next_step,
        "why": why,
        "measured": kv_quality_measured(model),
    })
}

/// Measured KV-quant quality receipts (populated by the ppl A/B
/// campaign: llama-perplexity on a fixed corpus, identical ctx, only
/// the cache types varied). The registry now lives in blazar-core -
/// the tuner's quality-eligibility gate reads the same file, and two
/// compiled-in copies would drift. The ladder ordering above is
/// documented llama.cpp behavior; these receipts are the measured
/// proof for the exact checkpoints that were benched, with conditions
/// stamped in the artifact the `source` field names. Unknown model =
/// honest null - a number borrowed from a different checkpoint would
/// be fabrication.
fn kv_quality_receipts() -> &'static Value {
    blazar_core::kv_quality::receipts()
}

/// Case-insensitive match on the basename without extension, so store
/// rows ("Qwen3.5-9B-Q4_K_M.gguf") and request-level names
/// ("qwen3.5-9b-q4_k_m") hit the same receipt.
fn kv_model_key(model: &str) -> String {
    let base = model.rsplit(['/', '\\']).next().unwrap_or(model);
    base.trim_end_matches(".gguf").to_ascii_lowercase()
}

/// Pure matcher so tests can pin the lookup without touching the
/// compiled-in registry. Returns every receipt for the model - one per
/// measured context window - as a JSON array, or `Value::Null` when the
/// model has never been measured. Multiple windows (e.g. ctx 2048 and
/// 32768) are distinct receipts, not competing numbers.
fn kv_quality_measured_from(registry: &Value, model: &str) -> Value {
    let Some(receipts) = registry["receipts"].as_array() else {
        return Value::Null;
    };
    let key = kv_model_key(model);
    let matched: Vec<&Value> = receipts
        .iter()
        .filter(|r| r["model"].as_str().is_some_and(|m| kv_model_key(m) == key))
        .collect();
    match matched.len() {
        0 => Value::Null,
        _ => Value::Array(matched.into_iter().cloned().collect()),
    }
}

fn kv_quality_measured(model: &str) -> Value {
    kv_quality_measured_from(kv_quality_receipts(), model)
}

#[cfg(test)]
mod tests {
    #![allow(non_snake_case)]
    use super::*;

    use blazar_core::engine_kind::ShardFormat;

    /// Positional sugar for the routing-axis struct: domain gate
    /// first, shard shape second.
    fn fs(diffusion: bool, shards: ShardFormat) -> blazar_core::engine_kind::FormatShape {
        blazar_core::engine_kind::FormatShape { diffusion, shards }
    }

    #[test]
    fn unit__judged_fit__refusal_quotes_the_gates_own_teaching() {
        use blazar_core::profile::{
            DeviceBudgets, DeviceCharge, DeviceFit, DevicePreview, DraftFate, EmbeddedMtp,
            spec_pair_floor_bytes,
        };
        let row = blazar_core::store::ModelRow {
            name: "qwen3.5-9b".into(),
            repo: "qwen/qwen3.5-9b".into(),
            quant: "q4_k_m".into(),
            path: "/models/qwen3.5-9b.gguf".into(),
            bytes: (5_366 * MIB).cast_signed(),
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
        let weights = 5_366 * MIB;
        let charge = DeviceCharge {
            embedded_mtp: EmbeddedMtp::Absent,
            draft_rides: true,
            draft_bytes: 5_596 * MIB,
            projector_bytes: 0,
            projector_explicit: false,
        };
        let pair_floor = spec_pair_floor_bytes(weights, charge.projector_bytes, charge.draft_bytes);
        let budget = 8_188 * MIB;
        let preview = DevicePreview {
            fit: DeviceFit::Refused,
            floor: pair_floor,
            pair_floor,
            draft: DraftFate::Rides,
            budget: Some(budget),
        };
        let (verdict, reason) = judged_fit(
            &row,
            weights,
            &charge,
            preview,
            DeviceBudgets {
                largest: Some(budget),
                pool: Some(budget),
                cards: 1,
            },
            false,
        );
        assert_eq!(verdict, "refuse");
        let teach = reason.expect("a refusal carries the gate's teaching");
        // The refusal is the spawn gate's own text: floor, denominator,
        // and the wait-will-not-help clause surfaces pin on.
        assert!(teach.contains("admission floor 11.9 GiB"), "{teach}");
        assert!(teach.contains("largest card 8.0 GiB"), "{teach}");
        assert!(teach.contains("can never change this"), "{teach}");
        // The draft the pair actually loads is named in the floor - the
        // original bug quoted a floor of bytes the spawn never charged.
        assert!(teach.contains("speculative draft 5.5 GiB"), "{teach}");
        assert!(teach.contains("blazar fit"), "{teach}");
    }

    #[test]
    fn unit__static_spec_verdict__held_draft_teaches_the_lever() {
        use blazar_core::profile::{
            DeviceCharge, DeviceFit, DevicePreview, DraftFate, EmbeddedMtp,
        };
        let model = "qwen3.5-9b";
        let pair = blazar_core::catalog::pair_for_spec_mode(model, "auto")
            .expect("the catalog resolves a pair for qwen3.5-9b auto");
        let draft_row = blazar_core::store::ModelRow {
            name: "qwen3.5-9b-mtp".into(),
            repo: "qwen/qwen3.5-9b-mtp".into(),
            quant: "q4_k_m".into(),
            path: "/models/qwen3.5-9b-mtp.gguf".into(),
            bytes: (5_596 * MIB).cast_signed(),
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
        let weights = 5_366 * MIB;
        let budget = 8_188 * MIB;
        let charge = DeviceCharge {
            embedded_mtp: EmbeddedMtp::Absent,
            draft_rides: true,
            draft_bytes: 5_596 * MIB,
            projector_bytes: 0,
            projector_explicit: false,
        };
        // The preview `preview_device_admission` produces for this box:
        // the pair can never fit, so auto holds the draft and the dense
        // floor fits the largest card.
        let preview = DevicePreview {
            fit: DeviceFit::Fits,
            floor: weights + 512 * MIB + 700 * MIB,
            pair_floor: weights + charge.draft_bytes + 512 * MIB + 700 * MIB,
            draft: DraftFate::Held,
            budget: Some(budget),
        };
        let device = DevicePreviewCard {
            vram: serde_json::json!({}),
            refused: false,
            weights,
            largest_mib: Some(budget / MIB),
            charge: Some(charge),
            preview: Some(preview),
        };
        let verdict = static_spec_verdict(
            model,
            "auto",
            Some(pair),
            Some(&draft_row),
            "/models/qwen3.5-9b.gguf",
            Some(&device),
        );
        assert_eq!(verdict.verdict, "card-too-small");
        let remedy = verdict.remedy.expect("a held draft names its lever");
        assert!(remedy.contains("auto holds the draft back"), "{remedy}");
        assert!(remedy.contains("blazar rm qwen3.5-9b-mtp"), "{remedy}");
        assert!(remedy.contains("5596 MiB"), "{remedy}");
        assert!(remedy.contains("it can never engage here"), "{remedy}");
    }

    #[test]
    fn unit__kv_quality_measured__normalized_match_null_and_multi_window() {
        let reg: Value = serde_json::json!({
            "receipts": [
                {
                    "model": "Qwen3.5-9B.gguf",
                    "ctx": 2048,
                    "rungs": [
                        {"kv": "f16", "ppl": 12.0},
                        {"kv": "q8_0/q8_0", "ppl": 12.1},
                        {"kv": "q4_0/q4_0", "ppl": 13.4}
                    ],
                    "source": "bench-artifacts/x/"
                },
                {
                    "model": "qwen3.5-9b",
                    "ctx": 32768,
                    "rungs": [
                        {"kv": "q8_0/q8_0", "ppl": 8.2},
                        {"kv": "q4_0/q4_0", "ppl": 8.3}
                    ],
                    "source": "bench-artifacts/y/"
                }
            ]
        });
        // file-style and bare store-style keys normalize to the SAME key
        // and hit the SAME receipts (both ctx windows)
        let hits = kv_quality_measured_from(&reg, "qwen3.5-9b");
        assert!(hits.is_array());
        assert_eq!(hits.as_array().map(Vec::len), Some(2));
        assert_eq!(hits[0]["ctx"], 2048);
        assert_eq!(hits[0]["rungs"].as_array().map(Vec::len), Some(3));
        assert_eq!(hits[1]["ctx"], 32768);
        assert_eq!(hits[1]["rungs"].as_array().map(Vec::len), Some(2));
        // unknown model, missing receipts array, null registry: honest null
        assert!(kv_quality_measured_from(&reg, "other-model").is_null());
        assert!(kv_quality_measured_from(&serde_json::json!({}), "x").is_null());
        assert!(kv_quality_measured_from(&Value::Null, "x").is_null());
    }

    #[test]
    fn unit__kv_quality_receipts__compiled_registry_parses_with_provenance() {
        let reg = kv_quality_receipts();
        assert!(reg.is_object(), "registry/kv-quant-quality.json must parse");
        let receipts = reg["receipts"].as_array().expect("receipts array");
        // every row fully stamped - no naked numbers without provenance
        for r in receipts {
            assert!(r["model"].is_string());
            assert!(
                r["rungs"]
                    .as_array()
                    .is_some_and(|a| !a.is_empty() && a.iter().all(|g| g["ppl"].is_number()))
            );
            assert!(r["source"].is_string());
        }
    }

    #[test]
    fn unit__kv_advisory__grades_context_and_measured_shape() {
        let adv = kv_advisory(
            fs(false, ShardFormat::GgufFile),
            "",
            4096,
            None,
            "any-model",
        );
        assert_eq!(adv["applies"], true);
        assert_eq!(adv["current"], "f16 (engine auto ladder)");
        assert!(adv["measured"].is_null() || adv["measured"][0]["rungs"].is_array());
        let adv = kv_advisory(
            fs(false, ShardFormat::GgufFile),
            "q8_0",
            65536,
            None,
            "any-model",
        );
        assert_eq!(adv["current"], "q8_0");
        assert_eq!(adv["effective_ctx"], 65536);
        // resident ctx wins over requested when reporting the tier decision
        let adv = kv_advisory(
            fs(false, ShardFormat::GgufFile),
            "",
            65536,
            Some(8192),
            "any-model",
        );
        assert_eq!(adv["effective_ctx"], 8192);
        let adv = kv_advisory(
            fs(false, ShardFormat::MlxLayout),
            "q8_0",
            4096,
            None,
            "any-model",
        );
        assert_eq!(adv["applies"], false);
        // turbo grades: fork-lane arm - compression ratio + lane hint,
        // never an upstream-ladder next step
        let adv = kv_advisory(
            fs(false, ShardFormat::GgufFile),
            "turbo3",
            16384,
            None,
            "qwen3.5-9b",
        );
        assert_eq!(adv["current"], "turbo3");
        assert!(
            adv["why"]
                .as_str()
                .is_some_and(|w| w.contains("turboquant lane"))
        );
        assert!(adv["measured"].is_null() || adv["measured"][0]["rungs"].is_array());
    }

    #[test]
    fn unit__mlx_quant_display__reads_the_quantization_block() {
        let dir = std::env::temp_dir().join(format!("mlxq-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // quantized dir: bits + group_size
        std::fs::write(
            dir.join("config.json"),
            r#"{"quantization": {"bits": 4, "group_size": 64, "version": 2}}"#,
        )
        .unwrap();
        assert_eq!(
            mlx_quant_display(dir.to_str().unwrap()),
            "MLX 4-bit (group 64)"
        );
        // unquantized dir: no quantization block
        std::fs::write(dir.join("config.json"), r#"{"model_type": "qwen2"}"#).unwrap();
        assert_eq!(
            mlx_quant_display(dir.to_str().unwrap()),
            "MLX (unquantized f16/bf16 weights)"
        );
        // missing config.json entirely
        std::fs::remove_file(dir.join("config.json")).unwrap();
        assert_eq!(
            mlx_quant_display(dir.to_str().unwrap()),
            "MLX (unquantized f16/bf16 weights)"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn unit__lane_reason__mlx_dir_is_format_forced_before_policy() {
        use blazar_core::config::{RoutingMode, RoutingPolicy as P};
        // MLX arm must fire even when the quantized-safetensors shape would
        // otherwise claim the row for policy-based sglang routing - the
        // router checks the mlx axis first and so does this string.
        assert_eq!(
            lane_reason(
                RoutingMode::Auto,
                None,
                fs(false, ShardFormat::MlxLayout),
                P::Quality,
                false,
                None,
            ),
            "MLX quant dir - the mlx lane is the only decoder, format-forced ahead of policy"
        );
    }

    #[test]
    fn unit__lane_reason__states_input_facts_per_branch() {
        use blazar_core::config::{RoutingMode, RoutingPolicy as P};
        let r = |mode, pin, d, f, p| lane_reason(mode, pin, fs(d, f), p, false, None);
        assert_eq!(
            r(
                RoutingMode::Manual,
                None,
                false,
                ShardFormat::GgufFile,
                P::Quality
            ),
            "engine_routing.mode = manual - the active engine serves every model"
        );
        assert_eq!(
            r(
                RoutingMode::Auto,
                Some("x"),
                false,
                ShardFormat::GgufFile,
                P::Quality
            ),
            "model_overrides.<model>.engine pins the lane"
        );
        assert_eq!(
            r(
                RoutingMode::Auto,
                None,
                true,
                ShardFormat::GgufFile,
                P::Quality
            ),
            "diffusion component set routes to the sdcpp lane"
        );
        let s = r(
            RoutingMode::Auto,
            None,
            false,
            ShardFormat::QuantizedSafetensors,
            P::Quality,
        );
        assert!(s.starts_with("quantized safetensors dir under"));
        let s = r(
            RoutingMode::Auto,
            None,
            false,
            ShardFormat::SafetensorsDir,
            P::Latency,
        );
        assert!(s.starts_with("HF safetensors dir under"));
        assert_eq!(
            r(
                RoutingMode::Auto,
                None,
                false,
                ShardFormat::GgufFile,
                P::Quality
            ),
            "GGUF file with no overlay pin - the global active lane serves it"
        );
        // The model's own tuning outranks the policy, and the card says
        // so for exactly the kind the tuning selected.
        assert_eq!(
            lane_reason(
                RoutingMode::Auto,
                None,
                fs(false, ShardFormat::SafetensorsDir),
                P::Quality,
                false,
                Some(blazar_core::engine_kind::EngineKind::Vllm),
            ),
            "the model's own Vllm tuning selects the lane, ahead of engine_routing.policy"
        );
        // A pin explains itself as a pin even when the model is tuned.
        assert_eq!(
            lane_reason(
                RoutingMode::Auto,
                Some("x"),
                fs(false, ShardFormat::SafetensorsDir),
                P::Quality,
                false,
                Some(blazar_core::engine_kind::EngineKind::Vllm),
            ),
            "model_overrides.<model>.engine pins the lane"
        );
    }

    #[test]
    fn unit__lane_reason__names_the_policy_the_workload_derived() {
        use blazar_core::config::{RoutingMode, RoutingPolicy as P};
        // A policy derived from the model's own workload must not be
        // credited to engine_routing.policy: the card names its source.
        assert_eq!(
            lane_reason(
                RoutingMode::Auto,
                None,
                fs(false, ShardFormat::SafetensorsDir),
                P::Latency,
                true,
                None,
            ),
            "HF safetensors dir under the workload-derived Latency policy (engine_routing.workload_aware) picks the lane"
        );
        assert_eq!(
            lane_reason(
                RoutingMode::Auto,
                None,
                fs(false, ShardFormat::QuantizedSafetensors),
                P::Throughput,
                true,
                None,
            ),
            "quantized safetensors dir under the workload-derived Throughput policy (engine_routing.workload_aware) picks the lane"
        );
        // Not derived: the wording stays the historical one.
        assert_eq!(
            lane_reason(
                RoutingMode::Auto,
                None,
                fs(false, ShardFormat::SafetensorsDir),
                P::Latency,
                false,
                None,
            ),
            "HF safetensors dir under engine_routing.policy = Latency picks the lane"
        );
    }

    #[test]
    fn unit__ctx_sources__overlay_vs_default_and_cold_note() {
        assert_eq!(
            requested_ctx_source(true, "m", 8192),
            "model_overrides.m.ctx"
        );
        assert_eq!(
            requested_ctx_source(false, "m", 8192),
            "config default_ctx = 8192"
        );
        assert!(cold_ctx_note().contains("spawn-time planner"));
    }

    /// Fixture: an HF safetensors dir with a config.json (plus an
    /// optional index) - the same on-disk shape `load_admission` reads.
    fn admission_fixture_dir(slug: &str, config: &str, index: Option<&str>) -> String {
        let dir = std::env::temp_dir().join(format!("explain-adm-{slug}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), config).unwrap();
        if let Some(idx) = index {
            std::fs::write(dir.join("model.safetensors.index.json"), idx).unwrap();
        }
        dir.to_str().unwrap().to_string()
    }

    fn sglang_manifest(version: &str, quant_methods: &serde_json::Value) -> String {
        serde_json::json!({
            "tag": format!("sglang-{version}"),
            "build_number": 5023,
            "version_raw": format!("sglang {version}"),
            "devices": [],
            "flags": [],
            "spec_types": [],
            "server_path": "engines/x/server",
            "quant_methods": quant_methods.clone(),
        })
        .to_string()
    }

    #[test]
    fn unit__load_admission__sglang_refusal_names_method_and_lane_facts() {
        use blazar_core::engine_kind::EngineKind as K;
        let dir = admission_fixture_dir(
            "torchao",
            r#"{"architectures":["Qwen3ForCausalLM"],"torch_dtype":"bfloat16",
                "quantization_config":{"quant_method":"torchao","format":"int4"}}"#,
            None,
        );
        // probed registry: refusal names the probed version AND list
        let v = load_admission(
            &dir,
            K::Sglang,
            Some(&sglang_manifest(
                "0.5.23",
                &serde_json::json!(["awq", "fp8"]),
            )),
            &|t| t,
        );
        assert_eq!(v["verdict"], "refused");
        let reason = v["reason"].as_str().expect("reason");
        assert!(reason.contains("'torchao'"), "{reason}");
        assert!(reason.contains("0.5.23"), "{reason}");
        assert!(reason.contains("supported: awq, fp8"), "{reason}");
        assert!(reason.contains("blazar fit"), "{reason}");
        // manifest predating the quant probe: const fallback list (a
        // const-only entry proves the probed two-entry list lost) with
        // the lane's own version
        let v = load_admission(
            &dir,
            K::Sglang,
            Some(
                &serde_json::json!({
                    "tag": "sglang-0.5.21", "build_number": 5021,
                    "version_raw": "sglang 0.5.21", "devices": [], "flags": [],
                    "spec_types": [], "server_path": "engines/x/server",
                })
                .to_string(),
            ),
            &|t| t,
        );
        assert_eq!(v["verdict"], "refused");
        let reason = v["reason"].as_str().expect("reason");
        assert!(reason.contains("0.5.21"), "{reason}");
        assert!(reason.contains("awq_marlin"), "{reason}");
        // no manifest at all: version unknown, const list still answers
        let v = load_admission(&dir, K::Sglang, None, &|t| t);
        assert_eq!(v["verdict"], "refused");
        assert!(v["reason"].as_str().unwrap().contains("version unknown"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn unit__load_admission__loadable_quant_ok_and_read_failure_carries_remedy() {
        use blazar_core::engine_kind::EngineKind as K;
        let dir = admission_fixture_dir(
            "awq",
            r#"{"architectures":["Qwen3ForCausalLM"],"torch_dtype":"bfloat16",
                "quantization_config":{"quant_method":"awq","bits":4}}"#,
            None,
        );
        let v = load_admission(
            &dir,
            K::Sglang,
            Some(&sglang_manifest(
                "0.5.23",
                &serde_json::json!(["awq", "fp8"]),
            )),
            &|t| t,
        );
        assert_eq!(v["verdict"], "ok", "{v}");
        // wrong-lane pair (safetensors dir on the llama.cpp lane):
        // refused with the SAME teaching a spawn would surface, remedy
        // applied by the caller
        let v = load_admission(&dir, K::LlamaCpp, None, &|t| {
            format!("{t} [+installed lanes]")
        });
        assert_eq!(v["verdict"], "refused");
        let reason = v["reason"].as_str().expect("reason");
        assert!(
            reason.contains("not servable by the llama.cpp engine"),
            "{reason}"
        );
        assert!(reason.contains("[+installed lanes]"), "{reason}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn unit__load_admission__packed_code_store_refuses_any_dir_lane() {
        use blazar_core::engine_kind::EngineKind as K;
        let dir = admission_fixture_dir(
            "packed",
            r#"{"architectures":["Qwen3ForCausalLM"],"torch_dtype":"bfloat16"}"#,
            Some(
                r#"{"metadata":{"total_size":1},"weight_map":{
                "model.layers.0.self_attn.q_proj.weight.packed":"model-00001-of-00002.safetensors"}}"#,
            ),
        );
        let v = load_admission(&dir, K::Sglang, None, &|t| t);
        assert_eq!(v["verdict"], "refused");
        assert!(
            v["reason"]
                .as_str()
                .unwrap()
                .contains("custom quant code store")
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
