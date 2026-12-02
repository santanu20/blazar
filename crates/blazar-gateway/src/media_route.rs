//! Media capability plane and router (minimal slice).
//!
//! Two tiers of truth about what a media lane can do:
//!
//! * Predicted - derived from the store row and the curated diffusion
//!   family table BEFORE any child exists (admission time). This answers
//!   "can this lane ever do X?" for capability discovery without a boot
//!   and for request gating against a family's surface.
//! * Confirmed - a live child's own capability document. The upstream
//!   vocabulary (`generation_features` and friends) is not mapped onto
//!   this plane yet; that mapping lands with the family catch-up work,
//!   so nothing here parses it into decisions today.
//!
//! The router is an ordered filter, not a scoring engine: hard
//! constraints first (the requested features must be a subset of the
//! candidate's), then quality tier, then free VRAM, then queue depth.
//! `images_gate` keeps its teaching messages and delegates the DECISION
//! to [`route_single`]; the multi-candidate [`route_media`] is the spine
//! the family-selection work plugs into.

use std::collections::BTreeSet;

use blazar_core::store::ModelRow;

use crate::error_codes::BlazarCode;

/// Feature vocabulary of the plane: exactly the surfaces the image and
/// video gate decides on today. Reference-media and OpenAI-dialect
/// request fields keep their own structural gates - the router does not
/// re-gate what already gates.
pub const FEATURE_IMAGE_GENERATION: &str = "image_generation";
pub const FEATURE_VIDEO_GENERATION: &str = "video_generation";
pub const FEATURE_IMAGE_EDITS: &str = "image_edits";

/// Features a store row can serve, predicted from the component layout
/// and the curated family table. Empty for non-diffusion rows (text
/// models carry no media surface at all). Uncurated component sets are
/// treated as image families: that is what the serving gate does today.
#[must_use]
pub fn predicted_features(row: &ModelRow) -> BTreeSet<&'static str> {
    let mut features = BTreeSet::new();
    if !row.has_component_set() {
        return features;
    }
    let video_family = blazar_runtime::diffusion::family_mode(&row.repo)
        .is_some_and(|mode| matches!(mode, blazar_runtime::diffusion::FamilyMode::Vid));
    if video_family {
        features.insert(FEATURE_VIDEO_GENERATION);
    } else {
        features.insert(FEATURE_IMAGE_GENERATION);
    }
    if row.serves_image_edits() {
        features.insert(FEATURE_IMAGE_EDITS);
    }
    features
}

/// Typed routing decision for one row on one surface - the decision core
/// `images_gate` maps onto its teaching messages. The variants carry the
/// REASON, not the wording, so the message layer stays free to refine
/// (the edits refusal distinguishes a visionless family from a set
/// pulled without its vision encoder, for example).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SingleRoute {
    /// The row can serve the requested feature.
    Serve,
    /// A media surface was requested against a text (non-diffusion) row.
    NotDiffusionSet,
    /// The family serves the other generation surface.
    FamilyWrongSurface,
    /// Image edits requested without the vision-encoder companion.
    EditsNeedVisionEncoder,
}

/// Decide one candidate row against one requested feature. `None` row
/// serves: no row means federation or an uncurated name, and the
/// caller's own ladders decide - exactly what the gate always did.
#[must_use]
pub fn route_single(requested: &'static str, row: Option<&ModelRow>) -> SingleRoute {
    let Some(row) = row else {
        return SingleRoute::Serve;
    };
    if !row.has_component_set() {
        return SingleRoute::NotDiffusionSet;
    }
    if requested == FEATURE_IMAGE_EDITS {
        return if row.serves_image_edits() {
            SingleRoute::Serve
        } else {
            SingleRoute::EditsNeedVisionEncoder
        };
    }
    let video_family = blazar_runtime::diffusion::family_mode(&row.repo)
        .is_some_and(|mode| matches!(mode, blazar_runtime::diffusion::FamilyMode::Vid));
    match (requested, video_family) {
        (FEATURE_VIDEO_GENERATION, false) | (FEATURE_IMAGE_GENERATION, true) => {
            SingleRoute::FamilyWrongSurface
        }
        _ => SingleRoute::Serve,
    }
}

/// One routable lane with the inputs the ordered filter ranks by.
#[derive(Debug, Clone)]
pub struct LaneCandidate {
    /// Store/engine name, for the teaching text.
    pub name: String,
    /// Predicted or confirmed feature set.
    pub features: BTreeSet<String>,
    /// Operator-declared or model-derived quality tier; 0 is best.
    pub quality_tier: u32,
    /// Free VRAM the census reports, in MiB; `None` = unknown (ranks
    /// below any measured lane).
    pub free_vram_mib: Option<u64>,
    /// In-flight request count on the lane.
    pub queue_depth: u32,
}

/// Outcome of the multi-candidate router.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RouteDecision {
    /// Index into the candidate slice the caller passed.
    Serve(usize),
    /// Teaching text naming the unsupported features and the closest
    /// lane's supported set.
    Reject(String),
}

/// Ordered filter over candidates: hard constraints (feature subset),
/// then quality tier, then free VRAM, then queue depth. Ties keep the
/// candidate order (stable). An empty `requested` set constrains nothing.
#[must_use]
pub fn route_media(requested: &[String], candidates: &[LaneCandidate]) -> RouteDecision {
    let capable: Vec<usize> = candidates
        .iter()
        .enumerate()
        .filter(|(_, candidate)| requested.iter().all(|f| candidate.features.contains(f)))
        .map(|(index, _)| index)
        .collect();
    if capable.is_empty() {
        if candidates.is_empty() {
            return RouteDecision::Reject(
                "no media lane is installed for this surface".to_string(),
            );
        }
        // Closest = the candidate missing the fewest requested features;
        // ties keep the first lane so the text is deterministic.
        let (index, _) = candidates
            .iter()
            .enumerate()
            .map(|(index, candidate)| {
                (
                    index,
                    requested
                        .iter()
                        .filter(|f| !candidate.features.contains(*f))
                        .count(),
                )
            })
            .min_by_key(|(index, missing)| (*missing, *index))
            .expect("candidates is non-empty");
        let unsupported: Vec<&str> = requested
            .iter()
            .filter(|f| !candidates[index].features.contains(*f))
            .map(String::as_str)
            .collect();
        let supported: Vec<&str> = candidates[index]
            .features
            .iter()
            .map(String::as_str)
            .collect();
        return RouteDecision::Reject(format!(
            "no installed media lane serves: {unsupported:?}; closest lane {:?} serves: \
             {supported:?} - request a feature it serves, or pull a family that carries the \
             missing ones",
            candidates[index].name
        ));
    }
    let mut ranked = capable;
    ranked.sort_by(|a, b| {
        let (left, right) = (&candidates[*a], &candidates[*b]);
        left.quality_tier
            .cmp(&right.quality_tier)
            .then(right.free_vram_mib.cmp(&left.free_vram_mib))
            .then(left.queue_depth.cmp(&right.queue_depth))
            .then(a.cmp(b))
    });
    RouteDecision::Serve(ranked[0])
}

/// Typed fault codes each media lane answers with today - exactly the
/// codes the lane's render sites emit, so `/api/fit` can advertise them
/// without inventing a catalog the lanes never produce.
#[must_use]
pub fn lane_fault_codes(lane: &str) -> &'static [BlazarCode] {
    match lane {
        // whisper.rs: child death and inference transport (EngineCrashed),
        // boot config/load and diarize mapping (BadGateway), VAD teaching
        // (BadRequest), the WAVE upload guard (Unprocessable), a vanished
        // model file (Internal).
        "whisper" => &[
            BlazarCode::EngineCrashed,
            BlazarCode::BadGateway,
            BlazarCode::BadRequest,
            BlazarCode::Unprocessable,
            BlazarCode::Internal,
        ],
        // whisper.rs speech.cpp lane: boot and transport failures are
        // the child dying (EngineCrashed); an uninstalled engine or an
        // unpulled model teaches (501 rendered as Internal-class by the
        // generic openai_error).
        "speechcpp" => &[BlazarCode::EngineCrashed, BlazarCode::Internal],
        // tts.rs: piper/kokoro process failures (EngineCrashed), ffmpeg
        // and lane relay faults (BadGateway, GatewayTimeout), knob and
        // voice teaching (BadRequest), an unpulled voice (NotFound), a
        // malformed piper container (Internal).
        "speech" => &[
            BlazarCode::EngineCrashed,
            BlazarCode::BadGateway,
            BlazarCode::BadRequest,
            BlazarCode::GatewayTimeout,
            BlazarCode::NotFound,
            BlazarCode::Internal,
        ],
        // images.rs: child transport and render faults (BadGateway),
        // gate and dialect teaching (BadRequest), child death through the
        // retry path (EngineCrashed), response build (Internal).
        "images" => &[
            BlazarCode::BadGateway,
            BlazarCode::BadRequest,
            BlazarCode::EngineCrashed,
            BlazarCode::Internal,
        ],
        _ => &[],
    }
}

#[cfg(test)]
#[allow(non_snake_case)] // suite convention: unit__scenario__expected
mod tests {
    use super::*;

    fn row(repo: &str, flags: &[&str]) -> ModelRow {
        ModelRow {
            name: "lane-under-test".into(),
            repo: repo.into(),
            quant: "Q4_K_M".into(),
            path: "/dev/null".into(),
            bytes: 1,
            sha256: None,
            mmproj_path: None,
            components: flags
                .iter()
                .map(|flag| blazar_core::store::ComponentFile::new(flag, "component.bin"))
                .collect(),
            shards: 1,
            arch: None,
            params: None,
            ctx_train: None,
            pulled_at: 1,
            last_used_at: 1,
            license: None,
        }
    }

    fn set(features: &[&'static str]) -> BTreeSet<&'static str> {
        features.iter().copied().collect()
    }

    #[test]
    fn unit__predicted_features__component_layout_decides_the_surface_set() {
        // Text row: no component set, no media surface at all.
        assert!(predicted_features(&row("Qwen/Qwen3-8B-GGUF", &[])).is_empty());
        // Video family: the video surface (plus edits when it carries the
        // vision encoder).
        assert_eq!(
            predicted_features(&row("QuantStack/Wan2.2-TI2V-5B-GGUF", &["--vae"])),
            set(&[FEATURE_VIDEO_GENERATION])
        );
        assert_eq!(
            predicted_features(&row(
                "Comfy-Org/Wan_2.1_ComfyUI_repackaged",
                &["--vae", "--llm_vision"]
            )),
            set(&[FEATURE_VIDEO_GENERATION, FEATURE_IMAGE_EDITS])
        );
        // Image family, with and without the edits companion.
        assert_eq!(
            predicted_features(&row("abenzerps/Qwen-Image-2.1-GGUF", &["--vae"])),
            set(&[FEATURE_IMAGE_GENERATION])
        );
        assert_eq!(
            predicted_features(&row(
                "abenzerps/Qwen-Image-2.1-GGUF",
                &["--vae", "--llm_vision"]
            )),
            set(&[FEATURE_IMAGE_GENERATION, FEATURE_IMAGE_EDITS])
        );
        // Uncurated component set: image-surface behaviour, same as the
        // serving gate's partition today.
        assert_eq!(
            predicted_features(&row("unknown/mirror-diffusion", &["--model"])),
            set(&[FEATURE_IMAGE_GENERATION])
        );
    }

    #[test]
    fn unit__route_single__decision_matrix_matches_the_gate() {
        // No row: the caller's own ladders decide.
        assert_eq!(
            route_single(FEATURE_IMAGE_GENERATION, None),
            SingleRoute::Serve
        );
        // Text rows never serve a media surface.
        assert_eq!(
            route_single(FEATURE_IMAGE_GENERATION, Some(&row("o/text", &[]))),
            SingleRoute::NotDiffusionSet
        );
        // Surface partition: family mode against the requested surface.
        assert_eq!(
            route_single(
                FEATURE_IMAGE_GENERATION,
                Some(&row("QuantStack/Wan2.2-TI2V-5B-GGUF", &["--vae"]))
            ),
            SingleRoute::FamilyWrongSurface
        );
        assert_eq!(
            route_single(
                FEATURE_VIDEO_GENERATION,
                Some(&row("abenzerps/Qwen-Image-2.1-GGUF", &["--vae"]))
            ),
            SingleRoute::FamilyWrongSurface
        );
        assert_eq!(
            route_single(
                FEATURE_VIDEO_GENERATION,
                Some(&row("QuantStack/Wan2.2-TI2V-5B-GGUF", &["--vae"]))
            ),
            SingleRoute::Serve
        );
        // Uncurated set: video surface refuses, image surface serves.
        assert_eq!(
            route_single(
                FEATURE_VIDEO_GENERATION,
                Some(&row("unknown/mirror", &["--model"]))
            ),
            SingleRoute::FamilyWrongSurface
        );
        assert_eq!(
            route_single(
                FEATURE_IMAGE_GENERATION,
                Some(&row("unknown/mirror", &["--model"]))
            ),
            SingleRoute::Serve
        );
        // Edits: decided by the vision companion alone, whatever the mode.
        assert_eq!(
            route_single(
                FEATURE_IMAGE_EDITS,
                Some(&row("abenzerps/Qwen-Image-2.1-GGUF", &["--vae"]))
            ),
            SingleRoute::EditsNeedVisionEncoder
        );
        assert_eq!(
            route_single(
                FEATURE_IMAGE_EDITS,
                Some(&row(
                    "abenzerps/Qwen-Image-2.1-GGUF",
                    &["--vae", "--llm_vision"]
                ))
            ),
            SingleRoute::Serve
        );
    }

    fn candidate(
        name: &str,
        features: &[&str],
        tier: u32,
        free_vram_mib: Option<u64>,
        queue_depth: u32,
    ) -> LaneCandidate {
        LaneCandidate {
            name: name.into(),
            features: features
                .iter()
                .map(std::string::ToString::to_string)
                .collect(),
            quality_tier: tier,
            free_vram_mib,
            queue_depth,
        }
    }

    fn wanted(features: &[&str]) -> Vec<String> {
        features
            .iter()
            .map(std::string::ToString::to_string)
            .collect()
    }

    #[test]
    fn unit__route_media__constraints_gate_then_tier_vram_queue_decide() {
        // Stage 1: an incapable lane never wins, whatever its ranking.
        let candidates = vec![
            candidate("img-lane", &[FEATURE_IMAGE_GENERATION], 0, Some(8000), 0),
            candidate("vid-lane", &[FEATURE_VIDEO_GENERATION], 3, None, 9),
        ];
        assert_eq!(
            route_media(&wanted(&[FEATURE_VIDEO_GENERATION]), &candidates),
            RouteDecision::Serve(1)
        );
        // Stage 2: lower tier wins among the capable.
        let candidates = vec![
            candidate("a", &[FEATURE_IMAGE_GENERATION], 2, Some(4000), 0),
            candidate("b", &[FEATURE_IMAGE_GENERATION], 1, Some(1000), 5),
        ];
        assert_eq!(
            route_media(&wanted(&[FEATURE_IMAGE_GENERATION]), &candidates),
            RouteDecision::Serve(1)
        );
        // Stage 3: more free VRAM wins at equal tier; unknown ranks last.
        let candidates = vec![
            candidate("measured", &[FEATURE_IMAGE_GENERATION], 0, Some(1000), 0),
            candidate("roomier", &[FEATURE_IMAGE_GENERATION], 0, Some(4000), 0),
            candidate("blind", &[FEATURE_IMAGE_GENERATION], 0, None, 0),
        ];
        assert_eq!(
            route_media(&wanted(&[FEATURE_IMAGE_GENERATION]), &candidates),
            RouteDecision::Serve(1)
        );
        assert_eq!(
            route_media(
                &wanted(&[FEATURE_IMAGE_GENERATION]),
                &[
                    candidate("blind", &[FEATURE_IMAGE_GENERATION], 0, None, 0),
                    candidate("measured", &[FEATURE_IMAGE_GENERATION], 0, Some(1000), 0),
                ]
            ),
            RouteDecision::Serve(1)
        );
        // Stage 4: shallower queue wins; full ties keep input order.
        let candidates = vec![
            candidate("busy", &[FEATURE_IMAGE_GENERATION], 0, Some(1000), 4),
            candidate("idle", &[FEATURE_IMAGE_GENERATION], 0, Some(1000), 1),
        ];
        assert_eq!(
            route_media(&wanted(&[FEATURE_IMAGE_GENERATION]), &candidates),
            RouteDecision::Serve(1)
        );
        let candidates = vec![
            candidate("first", &[FEATURE_IMAGE_GENERATION], 0, Some(1000), 1),
            candidate("second", &[FEATURE_IMAGE_GENERATION], 0, Some(1000), 1),
        ];
        assert_eq!(
            route_media(&wanted(&[FEATURE_IMAGE_GENERATION]), &candidates),
            RouteDecision::Serve(0)
        );
        // An empty request constrains nothing: tier picks.
        assert_eq!(route_media(&[], &candidates), RouteDecision::Serve(0));
    }

    #[test]
    fn unit__route_media__rejection_teaches_the_missing_feature_and_the_closest_lane() {
        let candidates = vec![
            candidate("img-lane", &[FEATURE_IMAGE_GENERATION], 0, None, 0),
            candidate("vid-lane", &[FEATURE_VIDEO_GENERATION], 0, None, 0),
        ];
        let RouteDecision::Reject(message) = route_media(
            &wanted(&[FEATURE_VIDEO_GENERATION, FEATURE_IMAGE_EDITS]),
            &candidates,
        ) else {
            panic!("no candidate serves both features; the router must reject");
        };
        assert!(
            message.contains("image_edits"),
            "the unsupported feature must be named: {message}"
        );
        assert!(
            message.contains("\"vid-lane\"") && message.contains("video_generation"),
            "the closest lane and its supported set must be named: {message}"
        );
        // No lanes at all: the surface itself is the answer.
        let RouteDecision::Reject(message) = route_media(&wanted(&[FEATURE_IMAGE_EDITS]), &[])
        else {
            panic!("no candidates must reject");
        };
        assert!(message.contains("no media lane is installed"), "{message}");
    }

    #[test]
    fn unit__lane_fault_codes__known_lanes_carry_codes_that_remediate() {
        for lane in ["whisper", "speech", "images"] {
            let codes = lane_fault_codes(lane);
            assert!(!codes.is_empty(), "{lane} must advertise its codes");
            for code in codes {
                assert!(
                    !code.remediation().is_empty(),
                    "{lane}: {code:?} must carry a recovery hint"
                );
            }
        }
        assert_eq!(lane_fault_codes("no-such-lane"), []);
    }

    #[test]
    fn unit__route_media__sixty_four_lanes_decide_in_under_a_millisecond() {
        let candidates: Vec<LaneCandidate> = (0..64)
            .map(|i| {
                candidate(
                    &format!("lane-{i}"),
                    &[
                        FEATURE_IMAGE_GENERATION,
                        FEATURE_VIDEO_GENERATION,
                        FEATURE_IMAGE_EDITS,
                        "ref_videos",
                        "ref_audios",
                        "lora",
                        "cache_mode",
                        "upscale",
                        "variations",
                        "seed",
                        "steps",
                        "guidance",
                    ],
                    i % 3,
                    Some(4000 + u64::from(i % 8) * 500),
                    i % 5,
                )
            })
            .collect();
        let requested = wanted(&[FEATURE_IMAGE_GENERATION, "lora", "seed"]);
        let rounds = 1000;
        let start = std::time::Instant::now();
        for _ in 0..rounds {
            let decision = route_media(&requested, &candidates);
            assert!(matches!(decision, RouteDecision::Serve(_)));
        }
        let per_decision = start.elapsed().as_secs_f64() / f64::from(rounds);
        println!("route_media over 64 candidates: {per_decision:.6} s per decision");
        assert!(
            per_decision < 0.001,
            "routing decision must stay under 1 ms: {per_decision:.6} s"
        );
    }
}
