//! Engine kind: which upstream project an installed engine row belongs
//! to. Drives repo/asset resolution, manifest probing, profile argv
//! compilation, and gateway feature gating. Stored in the `engines.kind`
//! column (string-backed, default `llamacpp`) - the single source of
//! truth; the manifest JSON never duplicates it.

use std::collections::BTreeSet;
use std::fmt;
use std::str::FromStr;

use rusqlite::types::{FromSql, FromSqlError, ToSql, ToSqlOutput, ValueRef};

/// The upstream inference server an engine row wraps.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "lowercase")]
pub enum EngineKind {
    /// ggml-org/llama.cpp `llama-server` (prebuilt assets + source build).
    #[default]
    LlamaCpp,
    /// EricLBuehler/mistral.rs `mistralrs serve` (prebuilt assets).
    MistralRs,
    /// sgl-project/sglang `python -m sglang.launch_server` (pip venv;
    /// HF safetensors models, Linux CUDA/ROCm upstream).
    Sglang,
    /// vllm-project/vllm `vllm serve` (pip venv; HF safetensors
    /// models, Linux CUDA upstream). `PagedAttention` throughput
    /// flagship for shard directories: continuous batching at high
    /// concurrency, OpenAI-native surface.
    Vllm,
    /// leejet/stable-diffusion.cpp `sd-server` (prebuilt assets +
    /// source build; diffusion/image component sets - never text).
    SdCpp,
    /// ggml-org/whisper.cpp `whisper-server` (prebuilt assets; lazy
    /// audio lane for transcription/translation - serves no model rows,
    /// so it never appears in format routing in either direction).
    Whisper,
    /// rhasspy/piper neural TTS (prebuilt assets; lazy audio lane for
    /// speech synthesis - the gateway synthesizes per request through
    /// the one-shot `piper` CLI, so like Whisper it serves no model
    /// rows and never appears in format routing in either direction).
    Piper,
    /// hexgrad/Kokoro-82M TTS via the `kokoro-onnx` pip package (uv
    /// venv + digest-verified model assets; lazy audio lane like Piper
    /// and Whisper - a lazily-spawned python shim child loads the ONNX
    /// model once and serves /tts, so it serves no model rows and never
    /// appears in format routing in either direction).
    Kokoro,
    /// nyosegawa/speech.cpp `speech serve` (prebuilt assets; lazy audio
    /// lane for the ASR model classes whisper.cpp cannot load -
    /// Parakeet-TDT today. An OpenAI-audio-shaped HTTP child spawned
    /// per request class, so like Whisper it serves no model rows and
    /// never appears in format routing in either direction).
    SpeechCpp,
    /// ml-explore/mlx-lm `mlx_lm.server` (pip venv; MLX-format
    /// community dirs - safetensors + a `quantization` block in
    /// config.json. Backend matrix: `mlx-cuda` on Linux/NVIDIA,
    /// `mlx` on Apple Silicon; MLX quants are lane-exclusive - no
    /// other kind decodes them).
    Mlx,
    /// An OpenAI-compatible host runtime the daemon supervises as a
    /// child but does not argv-configure per model (v0: google-ai-edge
    /// LiteRT-LM `litert-lm serve`, pip venv). The child serves its
    /// OWN model registry globally (every model it has imported), so
    /// blazar spawns ONE shared child per lane - the router-key
    /// pattern - and `.litertlm` bundles route here exclusively.
    OpenAiHost,
}

impl EngineKind {
    /// Every lane the binary knows, in declaration order - the single
    /// census that "walk every lane" surfaces key off (`blazar engine
    /// update --all`, doctor currency checks). A lane shipped without a
    /// row here is silently skipped by those walks while their summaries
    /// still report success, so grow this in the same edit that adds a
    /// variant (every `match` in this file forces the visit anyway).
    pub const ALL: [EngineKind; 11] = [
        EngineKind::LlamaCpp,
        EngineKind::MistralRs,
        EngineKind::Sglang,
        EngineKind::Vllm,
        EngineKind::SdCpp,
        EngineKind::Whisper,
        EngineKind::Piper,
        EngineKind::Kokoro,
        EngineKind::SpeechCpp,
        EngineKind::Mlx,
        EngineKind::OpenAiHost,
    ];

    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            EngineKind::LlamaCpp => "llamacpp",
            EngineKind::MistralRs => "mistralrs",
            EngineKind::Sglang => "sglang",
            EngineKind::Vllm => "vllm",
            EngineKind::SdCpp => "sdcpp",
            EngineKind::Whisper => "whisper",
            EngineKind::Piper => "piper",
            EngineKind::Kokoro => "kokoro",
            EngineKind::SpeechCpp => "speechcpp",
            EngineKind::Mlx => "mlx",
            EngineKind::OpenAiHost => "openaihost",
        }
    }

    /// Lazy audio lanes serve transcription/speech, not model rows:
    /// they never claim the serving-active flag (see
    /// [`EngineManager::use_tag`](crate::engine) guards), never join
    /// format routing in either direction, and are selected by their
    /// lane pin rather than the spawn router.
    #[must_use]
    pub fn is_lazy_lane(self) -> bool {
        matches!(
            self,
            EngineKind::Whisper | EngineKind::Piper | EngineKind::Kokoro | EngineKind::SpeechCpp
        )
    }

    /// Text-serving lanes that ride a managed Python venv child
    /// (`mistral.rs`, `sglang`, `mlx_lm`, `litert-lm`): they can hold and
    /// succeed to the serving-active slot, ranked under the native
    /// llama.cpp lane by the store's heal policy. The match is
    /// exhaustive on purpose - a new engine kind must decide its tier
    /// here at compile time instead of silently inheriting one.
    #[must_use]
    pub fn is_venv_serving_lane(self) -> bool {
        match self {
            EngineKind::MistralRs
            | EngineKind::Sglang
            | EngineKind::Vllm
            | EngineKind::Mlx
            | EngineKind::OpenAiHost => true,
            EngineKind::LlamaCpp
            | EngineKind::SdCpp
            | EngineKind::Whisper
            | EngineKind::Piper
            | EngineKind::Kokoro
            | EngineKind::SpeechCpp => false,
        }
    }

    /// Whether this lane competes for the SERVING slot of the per-slot
    /// `active` flag. The serving kinds - the native llama.cpp lane plus
    /// the venv text lanes above - share ONE slot: activating any of them
    /// demotes the others, because a chat request is served by exactly
    /// one text lane and that lane is the row `Store::active_engine`
    /// answers. Every other kind owns its own slot (sd.cpp today), so
    /// installing or selecting it never deactivates the engine that
    /// serves chat. Lazy audio lanes never claim a flag at all.
    #[must_use]
    pub fn is_serving_lane(self) -> bool {
        matches!(self, Self::LlamaCpp) || self.is_venv_serving_lane()
    }

    /// The serving kinds' names as SQL string literals, comma-separated:
    /// the `kind IN (...)` list of the store's per-slot unique index.
    /// SQLite cannot bind a parameter inside `CREATE INDEX`, so the list
    /// is spelled out here, next to the predicate it must agree with -
    /// `unit__is_serving_lane__predicate_and_sql_list_agree_over_every_kind`
    /// holds the two together over every lane.
    pub const SERVING_LANE_KINDS_SQL: &str =
        "'llamacpp','mistralrs','sglang','vllm','mlx','openaihost'";

    /// Whether this engine's HTTP surface carries the llama-server
    /// `/slots/{id}?action=save|restore` checkpoint API the session
    /// bank speaks. Only `llama-server` (and router fronts built on
    /// it) implements it; every other lane's children would just 404,
    /// so the supervisor skips banking there instead of issuing dead
    /// requests. Extend the match when a lane grows the API - the
    /// predicate is the single gate both bank paths read.
    #[must_use]
    pub fn supports_slot_banks(self) -> bool {
        matches!(self, EngineKind::LlamaCpp)
    }

    /// Format+policy-driven route for `[engine_routing] mode = "auto"`:
    /// pick the serving engine for one model from the installed kinds.
    ///
    /// GGUF runs everywhere but llamacpp's quant kernels are the
    /// reference (mistral.rs is the overlap fallback) - for every
    /// policy, until a quant-matched mistral.rs GGUF row lands in the
    /// engine matrix (that experiment is pending).
    ///
    /// safetensors routes by policy, on measured evidence: quality and
    /// throughput prefer sglang (0.612-vs-0.575 quality and
    /// 752-vs-509 tok/s conc4, engine matrix 2026-09-17); latency
    /// prefers mistral.rs (26-ms-vs-73-ms warm TTFT and 8-s-vs-92-s
    /// cold boot - the F16 matrix run). Fallbacks keep the format
    /// served when the preferred lane is not installed. `None` =
    /// nothing installed can serve the format (caller teaches; e.g.
    /// safetensors with only llamacpp installed).
    ///
    /// `quantized` (AWQ/GPTQ/FP8 safetensors checkpoints) collapses the
    /// candidate list to sglang: mistral.rs prebuilt builds dequant
    /// these checkpoints broken (live-proven v0.9.3: dtype-mismatch
    /// empty 200s on default dtype; f16 workaround emits garbage
    /// tokens) while the same lanes serve BF16 dirs perfectly - so a
    /// quantized dir routes sglang-only, and an absent sglang teaches
    /// instead of routing into a known-broken lane.
    ///
    /// `mlx` (MLX-format community dirs - safetensors with an MLX
    /// `quantization` block) routes Mlx-only and is checked BEFORE the
    /// quantized arm: MLX quants share the safetensors+quantized shape
    /// but only mlx-lm decodes the layout, so a present sglang must not
    /// shadow the mlx lane and an absent mlx lane teaches rather than
    /// falling back into a lane that would emit garbage. Like `SdCpp`,
    /// Mlx is invisible to every other row's routing in reverse: GGUF
    /// and plain safetensors never land on it.
    ///
    /// This is the TEXT routing table: `SdCpp` is invisible to it by
    /// construction (no preference order names it), so a text model on
    /// a box with only an sd.cpp lane teaches `FormatUnserved` instead of
    /// spawning an image server against a text request. The reverse
    /// gate (diffusion component sets require the sdcpp kind) lives at
    /// the model-domain layer where the component paths are known.
    #[must_use]
    pub fn route_format(
        shape: FormatShape,
        installed: &[EngineKind],
        policy: crate::config::RoutingPolicy,
    ) -> Option<EngineKind> {
        // Domain gate (bidirectional by construction): a diffusion
        // component set (DiT+VAE+TE) has exactly one serving kind, and
        // the text lanes never see those rows; conversely the preference
        // orders below never name SdCpp, so text models can never land
        // on the image engine.
        if shape.diffusion {
            return installed.iter().copied().find(|k| *k == EngineKind::SdCpp);
        }
        match shape.shards {
            // MLX gate: same one-kind domain rule - an MLX-format dir
            // has exactly one decoder, and no preference order names
            // Mlx so other rows can never land on it. Matched before
            // the quantized arm: MLX dirs are quantized-safetensors-
            // shaped, and a present sglang must not shadow the only
            // lane that decodes the layout.
            ShardFormat::MlxLayout => {
                return installed.iter().copied().find(|k| *k == EngineKind::Mlx);
            }
            // LiteRT bundle gate: same one-kind domain rule - a
            // `.litertlm` file has exactly one decoder lane, and no
            // preference order names OpenAiHost, so other rows can
            // never land on it in reverse either.
            ShardFormat::LitertBundle => {
                return installed
                    .iter()
                    .copied()
                    .find(|k| *k == EngineKind::OpenAiHost);
            }
            ShardFormat::QuantizedSafetensors => {
                return installed.iter().copied().find(|k| *k == EngineKind::Sglang);
            }
            ShardFormat::SafetensorsDir | ShardFormat::GgufFile => {}
        }
        // Ordered pick: first preference-order entry with an installed
        // row wins. Iterating the order (not a 2-slot destructure) keeps
        // every arm of format_preference_order authoritative however
        // many candidates a format names.
        let order = Self::format_preference_order(shape.shards, policy);
        order.iter().copied().find(|k| installed.contains(k))
    }

    /// The policy-ordered candidate kinds for a format, best first -
    /// the order [`route_format`](Self::route_format) tries and the
    /// order the CLI's just-in-time install offer recommends them in.
    /// A slice, not a fixed-size array: GGUF names two candidates
    /// while the safetensors policies name three, and a future lane
    /// must not need a signature change to join an order.
    #[must_use]
    pub fn format_preference_order(
        shards: ShardFormat,
        policy: crate::config::RoutingPolicy,
    ) -> &'static [EngineKind] {
        use crate::config::RoutingPolicy;
        if shards.is_dir() {
            match policy {
                // vllm first under throughput: PagedAttention continuous
                // batching wins aggregate tok/s at concurrency (the
                // lane's reason to exist). Latency keeps mistral.rs
                // first - a vllm child's startup and queueing make it
                // the last resort for warm-TTFT-sensitive shapes - and
                // quality keeps sglang first on its measured lead;
                // vllm is the third candidate there so a roster
                // missing both incumbents still serves.
                RoutingPolicy::Latency => {
                    &[EngineKind::MistralRs, EngineKind::Sglang, EngineKind::Vllm]
                }
                RoutingPolicy::Quality => {
                    &[EngineKind::Sglang, EngineKind::MistralRs, EngineKind::Vllm]
                }
                RoutingPolicy::Throughput => {
                    &[EngineKind::Vllm, EngineKind::Sglang, EngineKind::MistralRs]
                }
            }
        } else {
            &[EngineKind::LlamaCpp, EngineKind::MistralRs]
        }
    }
}

/// Typed [`serving_lane`] failure for callers that act on the reason
/// (the CLI's just-in-time engine install offer) instead of only
/// teaching. The rendered text is byte-identical to the historical
/// string errors - it flows into API bodies and validate expectations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LaneError {
    /// The model's engine pin names a kind with no installed row.
    PinKindMissing { kind: EngineKind, roster: String },
    /// The model's engine pin matches no installed tag or kind.
    PinUnknown { pin: String, roster: String },
    /// No installed engine serves the model's format. A quantized
    /// safetensors shape (AWQ/GPTQ/FP8) narrows the teaching to
    /// sglang, the only lane that serves those.
    FormatUnserved { shape: FormatShape, roster: String },
    /// A diffusion component set (DiT+VAE+TE) with no sdcpp engine
    /// installed - text lanes cannot serve it, so the teaching narrows
    /// to the one lane that can.
    DiffusionUnserved { roster: String },
    /// An MLX-format community dir with no mlx engine installed - the
    /// MLX quant layout is lane-exclusive, so the teaching narrows
    /// to the one lane that can decode it.
    MlxUnserved { roster: String },
    /// A `.litertlm` bundle with no `OpenAiHost` engine installed - the
    /// bundle format is lane-exclusive, so the teaching narrows to the
    /// one lane that can decode it.
    LitertUnserved { roster: String },
}

impl LaneError {
    /// Kinds whose installation would unblock this model, best first.
    /// Empty = installing nothing helps (unknown pin) - caller teaches.
    #[must_use]
    pub fn missing_kinds(&self, policy: crate::config::RoutingPolicy) -> Vec<EngineKind> {
        match self {
            Self::PinKindMissing { kind, .. } => vec![*kind],
            Self::PinUnknown { .. } => Vec::new(),
            Self::DiffusionUnserved { .. } => vec![EngineKind::SdCpp],
            Self::MlxUnserved { .. } => vec![EngineKind::Mlx],
            Self::LitertUnserved { .. } => vec![EngineKind::OpenAiHost],
            Self::FormatUnserved { shape, .. } => {
                if shape.shards == ShardFormat::QuantizedSafetensors {
                    vec![EngineKind::Sglang]
                } else {
                    EngineKind::format_preference_order(shape.shards, policy).to_vec()
                }
            }
        }
    }
}

impl fmt::Display for LaneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PinKindMissing { kind, roster } => write!(
                f,
                "no {kind} engine installed - blazar engine install --kind {kind} (installed: {roster})"
            ),
            Self::PinUnknown { pin, roster } => write!(
                f,
                "model engine pin \"{pin}\" matches no installed tag or kind - installed: {roster}"
            ),
            Self::FormatUnserved { shape, roster }
                if shape.shards == ShardFormat::QuantizedSafetensors =>
            {
                write!(
                    f,
                    "no installed engine serves quantized safetensors (AWQ/GPTQ/FP8) - sglang is the lane for those; blazar engine install --kind sglang (installed: {roster})"
                )
            }
            Self::FormatUnserved { shape, roster } => write!(
                f,
                "no installed engine serves the {} format - install one (vllm|sglang|mistralrs for safetensors, llamacpp for GGUF); installed: {roster}",
                if shape.shards.is_dir() {
                    "safetensors"
                } else {
                    "GGUF"
                }
            ),
            Self::DiffusionUnserved { roster } => write!(
                f,
                "no installed engine serves diffusion component sets (DiT+VAE+text-encoder) \
                 - sdcpp is the lane for those; blazar engine install --kind sdcpp \
                 (installed: {roster})"
            ),
            Self::MlxUnserved { roster } => write!(
                f,
                "no installed engine serves MLX-format models (mlx-community dirs) \
                 - mlx is the lane for those; blazar engine install --kind mlx \
                 (installed: {roster})"
            ),
            Self::LitertUnserved { roster } => write!(
                f,
                "no installed engine serves .litertlm bundles (LiteRT-LM) \
                 - openaihost is the lane for those; blazar engine install --kind openaihost \
                 (installed: {roster})"
            ),
        }
    }
}

/// The single routing decision both the supervisor (adapter pick at
/// spawn) and the gateway (per-child protocol quirks, e.g. mistral.rs's
/// `default` model id) consult - one source so they can never disagree.
///
/// `pin` = the per-model `engine = "..."` override (exact tag first, then
/// kind), `global` = the daemon's active engine kind, `installed` =
/// (tag, kind) rows newest-first, `tuning` = what the model's own
/// override was tuned for (the tier between the pin and the policy
/// order). `Ok(None)` = serve on the global lane,
/// Provenance class of an installed lane, used as the tiebreak when
/// several lanes of the same [`EngineKind`] could serve a model: a
/// `Fork` lane (llama.cpp fork built for an architecture mainline
/// lacks) is a capability shim, never the default for architectures a
/// `Mainstream` lane already serves.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum LaneClass {
    #[default]
    Mainstream,
    Fork,
}

/// The model's shard shape on disk - what the router discriminates on,
/// independent of how it is served. The variants are mutually exclusive
/// by construction: a model is exactly one of these shapes, and each
/// carries a different decoder contract.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ShardFormat {
    /// A single GGUF file (the llama.cpp-native shape).
    #[default]
    GgufFile,
    /// A directory of plain HF safetensors shards.
    SafetensorsDir,
    /// Safetensors shards carrying a quantization block (AWQ/GPTQ/FP8)
    /// - only sglang decodes those.
    QuantizedSafetensors,
    /// MLX `quantization` layout - only mlx-lm decodes it. Quant-
    /// safetensors-shaped, but a different decoder contract, so it
    /// outranks the quantized arm in every cascade.
    MlxLayout,
    /// A single `.litertlm` bundle (LiteRT-LM and kin) - only the
    /// `OpenAiHost` lane decodes it. A self-contained file like GGUF,
    /// but a different runtime contract, so it gates before the
    /// gguf/safetensors preference orders exactly like `MlxLayout`.
    LitertBundle,
}

impl ShardFormat {
    /// Collapse the three raw detection signals into the one shape the
    /// model actually is. Detection order mirrors the routing cascades:
    /// MLX wins over plain quantized because an MLX dir is quant-shaped
    /// yet only mlx-lm can decode it; quantization and MLX only count
    /// inside a shard directory (a GGUF file is already its own shape).
    // Four named bools stay clearer than a params struct at the five
    // call sites (each name carries the detection signal it feeds).
    #[allow(clippy::fn_params_excessive_bools)]
    #[must_use]
    pub fn detect(is_dir: bool, quantized: bool, mlx: bool, litert: bool) -> Self {
        // `.litertlm` bundles are single files whose runtime contract
        // (an external OpenAI-compatible host serving its own registry)
        // no other lane can honor - gate them before everything else,
        // the same one-kind domain rule MLX dirs get.
        if litert {
            return Self::LitertBundle;
        }
        if is_dir && mlx {
            Self::MlxLayout
        } else if is_dir && quantized {
            Self::QuantizedSafetensors
        } else if is_dir {
            Self::SafetensorsDir
        } else {
            Self::GgufFile
        }
    }

    /// Any of the directory-of-shards shapes (everything but GGUF and
    /// the self-contained `.litertlm` bundle).
    #[must_use]
    pub fn is_dir(self) -> bool {
        !matches!(self, Self::GgufFile | Self::LitertBundle)
    }
}

/// The format facts every routing verdict is made on: what the model
/// IS, independent of how it is served. The axes travel as one struct
/// so a call site cannot hand them over in the wrong order (bare bools
/// read identically once shuffled, and the shuffle is the bug).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FormatShape {
    /// Diffusion component set (DiT+VAE+TE) - the image domain gate,
    /// orthogonal to the shard format: diffusion models ship as
    /// safetensors dirs, and the domain, not the container, routes
    /// them.
    pub diffusion: bool,
    /// The shard shape the router discriminates on.
    pub shards: ShardFormat,
}

/// What a model's own tuning says about the lane it should run on - the
/// routing tier between an explicit pin and the policy order. A model
/// tuned for a lane (a nested `[model_overrides.<model>.sglang]` table,
/// or `extra_args` that only one lane's flags accept) runs on that
/// lane's newest installed build, so an `engine update` never strands
/// it and no config has to name an engine version.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TuningAffinity {
    /// Kinds with a nested tuning table in the override.
    pub tables: Vec<EngineKind>,
    /// Installed kinds whose probed flags accept every `extra_args` flag
    /// token of the override (empty when it carries none).
    pub args_fit: Vec<EngineKind>,
}

/// The affinity of a model with no lane tuning: the policy order alone
/// decides its lane.
pub static NO_TUNING: TuningAffinity = TuningAffinity {
    tables: Vec::new(),
    args_fit: Vec::new(),
};

impl TuningAffinity {
    /// Read the affinity of one model's override against the installed
    /// lanes and the flags each one probed.
    #[must_use]
    pub fn derive(
        overlay: &crate::config::ModelOverride,
        lanes: &[(EngineKind, BTreeSet<String>)],
    ) -> Self {
        let extra_args = overlay.extra_args.as_deref().unwrap_or(&[]);
        Self {
            tables: overlay.tuned_kinds(),
            args_fit: lanes
                .iter()
                .filter(|(kind, flags)| {
                    let required = required_flags(*kind, extra_args);
                    !required.is_empty() && required.iter().all(|flag| flags.contains(*flag))
                })
                .map(|(kind, _)| *kind)
                .collect(),
        }
    }

    /// The tuned kinds, best first: the nested tables, then the lanes
    /// the `extra_args` fit. A kind named by both keeps its first place.
    #[must_use]
    pub fn candidates(&self) -> Vec<EngineKind> {
        let mut kinds = self.tables.clone();
        for kind in &self.args_fit {
            if !kinds.contains(kind) {
                kinds.push(*kind);
            }
        }
        kinds
    }

    /// Whether the override was tuned for this kind.
    #[must_use]
    pub fn mentions(&self, kind: EngineKind) -> bool {
        self.tables.contains(&kind) || self.args_fit.contains(&kind)
    }
}

/// The `extra_args` flag names one lane's compile step looks up in its
/// probed manifest: llama.cpp and sglang read long flags by the name
/// before `=`; every other lane takes the whole token.
fn required_flags(kind: EngineKind, extra_args: &[String]) -> Vec<&str> {
    let reads_long_flags = matches!(kind, EngineKind::LlamaCpp | EngineKind::Sglang);
    extra_args
        .iter()
        .filter(|token| token.starts_with(if reads_long_flags { "--" } else { "-" }))
        .map(String::as_str)
        .map(|token| {
            if reads_long_flags {
                token.split('=').next().unwrap_or(token)
            } else {
                token
            }
        })
        .collect()
}

/// The installed row that serves `kind`. Among same-kind lanes a
/// Mainstream build wins over a Fork shim - a fork exists to serve
/// architectures mainline lacks, so overlaps (same arch in both) belong
/// on the maintained build. Stable `min_by_key` keeps the caller's order
/// (newest first) inside each class.
#[must_use]
pub fn lane_row(
    installed: &[(String, EngineKind, LaneClass)],
    kind: EngineKind,
) -> Option<(String, EngineKind)> {
    installed
        .iter()
        .filter(|(_, k, _)| *k == kind)
        .min_by_key(|(_, _, class)| u8::from(*class == LaneClass::Fork))
        .map(|(tag, _, _)| (tag.clone(), kind))
}

/// What the tuning tier decides for one model.
enum TunedPick {
    /// No tuned lane can serve the model: the policy order decides.
    Unrouted,
    /// The tuned lane is the global engine, which serves it directly.
    GlobalEngine,
    /// Route to this installed row.
    Lane((String, EngineKind)),
}

/// The lane a model's own tuning selects, ahead of the policy order:
/// among the tuned kinds that can decode this shape and are installed,
/// the one the routing policy ranks first.
fn tuned_lane(
    shape: FormatShape,
    policy: crate::config::RoutingPolicy,
    global: EngineKind,
    installed: &[(String, EngineKind, LaneClass)],
    tuning: &TuningAffinity,
) -> TunedPick {
    let order = EngineKind::format_preference_order(shape.shards, policy);
    let rank = |kind: EngineKind| {
        order
            .iter()
            .position(|candidate| *candidate == kind)
            .unwrap_or(usize::MAX)
    };
    // The stable sort keeps a nested table ahead of an `extra_args` fit
    // when the policy ranks both kinds alike.
    let mut candidates = tuning.candidates();
    candidates.sort_by_key(|kind| rank(*kind));
    let Some((row, kind)) = candidates
        .into_iter()
        .filter(|kind| {
            EngineKind::route_format(shape, std::slice::from_ref(kind), policy) == Some(*kind)
        })
        .find_map(|kind| lane_row(installed, kind))
    else {
        return TunedPick::Unrouted;
    };
    if kind == global {
        TunedPick::GlobalEngine
    } else {
        TunedPick::Lane((row, kind))
    }
}

/// no routed adapter needed; `Ok(Some((tag, kind)))` = route this spawn
/// to a local adapter of that row; `Err(teaching)` = nothing installed
/// can serve the model (or the pin names something absent).
pub fn serving_lane(
    mode: crate::config::RoutingMode,
    policy: crate::config::RoutingPolicy,
    pin: Option<&str>,
    shape: FormatShape,
    global: EngineKind,
    installed: &[(String, EngineKind, LaneClass)],
    tuning: &TuningAffinity,
) -> Result<Option<(String, EngineKind)>, String> {
    serving_lane_typed(mode, policy, pin, shape, global, installed, tuning)
        .map_err(|e| e.to_string())
}

/// [`serving_lane`] under the policy this model's own workload derives -
/// the lane exactly as the daemon spawns it. Every caller that
/// predicts a lane (gateway listings and gates, explain, the CLI) goes
/// through here, so a prediction and the spawn can never disagree about
/// the policy.
#[allow(clippy::too_many_arguments)] // serving_lane's flat signature plus its evidence
pub fn serving_lane_for(
    store: &crate::store::Store,
    routing: &crate::config::EngineRouting,
    model: &str,
    pin: Option<&str>,
    shape: FormatShape,
    global: EngineKind,
    installed: &[(String, EngineKind, LaneClass)],
    tuning: &TuningAffinity,
) -> Result<Option<(String, EngineKind)>, LaneError> {
    let policy = crate::routing_policy::derive_policy_from_store(
        store,
        routing.policy,
        routing.workload_aware,
        model,
    );
    serving_lane_typed(
        routing.mode,
        policy.policy,
        pin,
        shape,
        global,
        installed,
        tuning,
    )
}

/// [`serving_lane`] with the failure reason typed - callers that act on
/// the reason (CLI just-in-time install offer) read the variant; every
/// other caller keeps the string form.
pub fn serving_lane_typed(
    mode: crate::config::RoutingMode,
    policy: crate::config::RoutingPolicy,
    pin: Option<&str>,
    shape: FormatShape,
    global: EngineKind,
    installed: &[(String, EngineKind, LaneClass)],
    tuning: &TuningAffinity,
) -> Result<Option<(String, EngineKind)>, LaneError> {
    use crate::config::RoutingMode;
    let roster = || {
        installed
            .iter()
            .map(|(t, k, _)| format!("{t} ({k})"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    if let Some(pin) = pin {
        if let Some(row) = installed.iter().find(|(t, _, _)| t == pin) {
            return Ok(Some((row.0.clone(), row.1)));
        }
        if let Ok(kind) = pin.parse::<EngineKind>() {
            if let Some((tag, _, _)) = installed.iter().find(|(_, k, _)| *k == kind) {
                return Ok(Some((tag.clone(), kind)));
            }
            return Err(LaneError::PinKindMissing {
                kind,
                roster: roster(),
            });
        }
        return Err(LaneError::PinUnknown {
            pin: pin.to_string(),
            roster: roster(),
        });
    }
    if mode == RoutingMode::Manual {
        return Ok(None);
    }
    match tuned_lane(shape, policy, global, installed, tuning) {
        TunedPick::Unrouted => {}
        TunedPick::GlobalEngine => return Ok(None),
        TunedPick::Lane(pick) => return Ok(Some(pick)),
    }
    let kinds: Vec<EngineKind> = installed.iter().map(|(_, k, _)| *k).collect();
    match EngineKind::route_format(shape, &kinds, policy) {
        Some(kind) if kind == global => Ok(None),
        // `kinds` is built from `installed`, so a matching row always
        // exists; the None arm is pure type-shape.
        Some(kind) => Ok(lane_row(installed, kind)),
        None if shape.diffusion => Err(LaneError::DiffusionUnserved { roster: roster() }),
        None if shape.shards == ShardFormat::MlxLayout => {
            Err(LaneError::MlxUnserved { roster: roster() })
        }
        None if shape.shards == ShardFormat::LitertBundle => {
            Err(LaneError::LitertUnserved { roster: roster() })
        }
        None => Err(LaneError::FormatUnserved {
            shape,
            roster: roster(),
        }),
    }
}

/// The child-facing `--served-model-name` for an sglang spawn. sglang
/// reserves `:` in served names for its `LoRA` `model:adapter` syntax
/// and asserts at startup on any colon, so quant-tagged registry rows
/// (`m:4bit`, `m:safetensors`) would kill the child before the model
/// loads. The gateway's request-body stamp must byte-match what the
/// argv registered (a mismatched body model 404s inside the child), so
/// both derive from this one function. `LlamaCpp` accepts the raw row
/// name and keeps it.
#[must_use]
pub fn sglang_child_model_name(row_name: &str) -> String {
    row_name.replace(':', "--")
}

/// Borrowed lane view for [`advertising_lanes`]: (tag, routing class,
/// mined GGUF arch set - `None` = nothing mined, advertises nothing).
pub type LaneArchView<'a> = (
    &'a str,
    LaneClass,
    Option<&'a std::collections::BTreeSet<String>>,
);

/// Lanes the spawn-time capability rescue considers for `arch` - the
/// ONE preference rule shared by the supervisor's rescue and every
/// listing preview (list ENGINE cell, /api/tags, /v1/models): among
/// installed llama.cpp lanes whose mined arch set advertises the
/// architecture, a Mainstream build beats a Fork shim, and the caller's
/// (newest-first) order wins inside each class. `exclude` drops the
/// lane that already failed (spawn) or the lane the router picked
/// (preview prediction).
#[must_use]
pub fn advertising_lanes<'a>(
    arch: &str,
    exclude: Option<&str>,
    lanes: &[LaneArchView<'a>],
) -> Vec<&'a str> {
    let mut hits: Vec<(&str, LaneClass)> = lanes
        .iter()
        .filter(|(t, _, _)| Some(*t) != exclude)
        .filter(|(_, _, set)| set.is_some_and(|s| s.contains(arch)))
        .map(|(t, class, _)| (*t, *class))
        .collect();
    // Stable sort: mainstream first, caller order preserved inside each
    // class - byte-for-byte the supervisor's rescue pick.
    hits.sort_by_key(|(_, class)| u8::from(*class == LaneClass::Fork));
    hits.into_iter().map(|(tag, _)| tag).collect()
}

/// Lane-level capability contract (schema v1): the consolidation of
/// every per-kind predicate and routing-table fact this file already
/// owns, in one queryable card. Derived, never asserted - each field
/// is computed from the predicates/tables above, so a lane that grows
/// a capability updates the card by updating the predicate it cites,
/// and the card cannot drift from the router or the supervisor gates.
/// NOT load-bearing: scheduling and routing keep reading the
/// predicates; this is the surface `engine card` / `/api/engines`
/// render for humans and tooling.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct LaneCapabilities {
    /// Bump when a field's meaning changes; readers reject unknown
    /// future versions instead of guessing at new semantics.
    pub schema_version: u16,
    pub kind: EngineKind,
    /// Coarse serving class: "text" | "image" | "transcription" |
    /// "speech" (audio lanes split by direction).
    pub lane_class: String,
    /// What the lane serves: text | image | audio.
    pub modalities: Vec<String>,
    /// Model formats this kind can decode, named as the routing table
    /// discriminates them. Empty = lazy audio lanes, which serve no
    /// model rows and never join format routing.
    pub formats_served: Vec<String>,
    /// [`EngineKind::supports_slot_banks`] - the session-bank API gate.
    pub slot_banks: bool,
    /// [`EngineKind::is_venv_serving_lane`] - the serving-succession tier.
    pub venv_serving_lane: bool,
}

impl EngineKind {
    /// The derived capability card for this lane. Every field cites its
    /// predicate; the formats list mirrors the routing tables
    /// ([`EngineKind::route_format`] preference orders + domain gates)
    /// so the card and the router cannot disagree.
    #[must_use]
    pub fn lane_capabilities(self) -> LaneCapabilities {
        let (lane_class, modalities, formats_served) = match self {
            EngineKind::LlamaCpp => ("text", vec!["text"], vec!["gguf"]),
            // GGUF overlap fallback in the file lane's preference order.
            EngineKind::MistralRs => ("text", vec!["text"], vec!["gguf", "safetensors"]),
            // Quantized safetensors (AWQ/GPTQ/FP8) gate sglang-only.
            EngineKind::Sglang => (
                "text",
                vec!["text"],
                vec!["safetensors", "quantized-safetensors"],
            ),
            // Third candidate in every dir preference order.
            EngineKind::Vllm => ("text", vec!["text"], vec!["safetensors"]),
            // Diffusion component sets (DiT+VAE+TE) - image domain gate.
            EngineKind::SdCpp => ("image", vec!["image"], vec!["diffusion-components"]),
            // Lazy audio lanes: transcription / speech synthesis. They
            // serve no model rows, so no format can land on them.
            EngineKind::Whisper | EngineKind::SpeechCpp => {
                ("transcription", vec!["audio"], Vec::new())
            }
            EngineKind::Piper | EngineKind::Kokoro => ("speech", vec!["audio"], Vec::new()),
            // MLX quant layout - one-kind domain gate.
            EngineKind::Mlx => ("text", vec!["text"], vec!["mlx"]),
            // `.litertlm` bundles - one-kind domain gate.
            EngineKind::OpenAiHost => ("text", vec!["text"], vec!["litertlm"]),
        };
        LaneCapabilities {
            schema_version: 1,
            kind: self,
            lane_class: lane_class.into(),
            modalities: modalities.into_iter().map(String::from).collect(),
            formats_served: formats_served.into_iter().map(String::from).collect(),
            slot_banks: self.supports_slot_banks(),
            venv_serving_lane: self.is_venv_serving_lane(),
        }
    }
}

impl fmt::Display for EngineKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for EngineKind {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "llamacpp" => Ok(EngineKind::LlamaCpp),
            "mistralrs" => Ok(EngineKind::MistralRs),
            "sglang" => Ok(EngineKind::Sglang),
            "vllm" => Ok(EngineKind::Vllm),
            "sdcpp" => Ok(EngineKind::SdCpp),
            "whisper" => Ok(EngineKind::Whisper),
            "piper" => Ok(EngineKind::Piper),
            "kokoro" => Ok(EngineKind::Kokoro),
            "speechcpp" => Ok(EngineKind::SpeechCpp),
            "mlx" => Ok(EngineKind::Mlx),
            "openaihost" => Ok(EngineKind::OpenAiHost),
            other => Err(format!(
                "unknown engine kind {other:?} (supported: llamacpp, mistralrs, sglang, vllm, sdcpp, whisper, piper, kokoro, speechcpp, mlx, openaihost)"
            )),
        }
    }
}

impl ToSql for EngineKind {
    fn to_sql(&self) -> rusqlite::Result<ToSqlOutput<'_>> {
        Ok(ToSqlOutput::Borrowed(ValueRef::Text(
            self.as_str().as_bytes(),
        )))
    }
}

impl FromSql for EngineKind {
    fn column_result(value: ValueRef<'_>) -> Result<Self, FromSqlError> {
        let text = String::column_result(value)?;
        EngineKind::from_str(&text).map_err(|e| FromSqlError::Other(e.into()))
    }
}

#[cfg(test)]
#[allow(non_snake_case)]
mod tests {
    use super::FormatShape;
    use super::ShardFormat::{GgufFile, LitertBundle, QuantizedSafetensors, SafetensorsDir};

    /// Positional sugar for the routing-axis struct: domain gate first,
    /// shard shape second.
    fn shape(diffusion: bool, shards: ShardFormat) -> FormatShape {
        FormatShape { diffusion, shards }
    }

    use super::*;

    #[test]
    #[allow(non_snake_case)] // suite convention: unit__scenario__expected
    fn unit__is_venv_serving_lane__exactly_the_venv_text_lanes() {
        // The heal/v14 serving-succession tier rests on this predicate:
        // a lane flipping sides here changes who can hold or succeed to
        // the serving-active slot. Every kind is asserted so a new lane
        // fails this test until its tier is decided.
        let venv: Vec<&str> = EngineKind::ALL
            .iter()
            .filter(|k| k.is_venv_serving_lane())
            .map(|k| k.as_str())
            .collect();
        assert_eq!(venv, ["mistralrs", "sglang", "vllm", "mlx", "openaihost"]);
        let native: Vec<&str> = EngineKind::ALL
            .iter()
            .filter(|k| !k.is_venv_serving_lane())
            .map(|k| k.as_str())
            .collect();
        assert_eq!(
            native,
            [
                "llamacpp",
                "sdcpp",
                "whisper",
                "piper",
                "kokoro",
                "speechcpp"
            ]
        );
    }

    #[test]
    #[allow(non_snake_case)] // suite convention: unit__scenario__expected
    fn unit__is_serving_lane__predicate_and_sql_list_agree_over_every_kind() {
        // The serving slot is defined twice on purpose: once as the Rust
        // predicate every reader filters with, once as the SQL name list
        // inside the store's unique index. A lane added to one and not
        // the other would let the index and the readers disagree on what
        // a slot is, so every variant is asserted against both.
        let listed: BTreeSet<&str> = EngineKind::SERVING_LANE_KINDS_SQL
            .split(',')
            .map(|name| name.trim_matches('\''))
            .collect();
        let serving: BTreeSet<&str> = EngineKind::ALL
            .iter()
            .filter(|k| k.is_serving_lane())
            .map(|k| k.as_str())
            .collect();
        assert_eq!(
            listed, serving,
            "the SQL list must name exactly the serving kinds"
        );
        assert_eq!(
            listed.len(),
            EngineKind::SERVING_LANE_KINDS_SQL.split(',').count(),
            "a duplicate name in the SQL list would hide behind the set"
        );
        for kind in EngineKind::ALL {
            // The list carries serde names, and the serde name of every
            // kind is its canonical string - what the kind column holds.
            assert_eq!(serde_json::to_value(kind).unwrap(), kind.as_str());
            assert_eq!(
                kind.is_serving_lane(),
                kind == EngineKind::LlamaCpp || kind.is_venv_serving_lane()
            );
            // Lazy lanes never claim a flag: none may sit in the slot.
            assert!(!(kind.is_serving_lane() && kind.is_lazy_lane()));
        }
    }

    #[test]
    #[allow(non_snake_case)] // suite convention: unit__scenario__expected
    fn unit__all__names_every_lane_exactly_once() {
        // No-wildcard match: a new variant fails THIS match at compile
        // time until the arm lands, and the equality below then forces
        // the variant into `ALL` - a lane missing from `ALL` is
        // silently skipped by `blazar engine update --all`.
        let names: Vec<&str> = EngineKind::ALL
            .iter()
            .map(|k| match k {
                EngineKind::LlamaCpp => "llamacpp",
                EngineKind::MistralRs => "mistralrs",
                EngineKind::Sglang => "sglang",
                EngineKind::Vllm => "vllm",
                EngineKind::SdCpp => "sdcpp",
                EngineKind::Whisper => "whisper",
                EngineKind::Piper => "piper",
                EngineKind::Kokoro => "kokoro",
                EngineKind::SpeechCpp => "speechcpp",
                EngineKind::Mlx => "mlx",
                EngineKind::OpenAiHost => "openaihost",
            })
            .collect();
        assert_eq!(names.len(), 11, "ALL must carry all 11 lanes");
        let mut uniq = names.clone();
        uniq.sort_unstable();
        uniq.dedup();
        assert_eq!(uniq.len(), names.len(), "duplicate lane in ALL");
        // Cross-check against as_str so the census can never drift
        // from the canonical names the store/gateway speak.
        for kind in EngineKind::ALL {
            assert!(names.contains(&kind.as_str()));
        }
    }

    #[test]
    #[allow(non_snake_case)] // suite convention: unit__scenario__expected
    fn unit__sglang_child_model_name__colon_sanitized_byte_stable() {
        // The registry quant tag is the crash vector (sglang's LoRA
        // `model:adapter` reservation); every colon maps to "--" so the
        // argv registration and the gateway stamp stay byte-identical.
        assert_eq!(
            sglang_child_model_name("qwen3.5-9b-eoq-v3:safetensors"),
            "qwen3.5-9b-eoq-v3--safetensors"
        );
        assert_eq!(sglang_child_model_name("m:4bit:tail"), "m--4bit--tail");
        // Colon-free names pass through untouched.
        assert_eq!(sglang_child_model_name("plain-name"), "plain-name");
        assert_eq!(sglang_child_model_name(""), "");
    }

    #[test]
    #[allow(non_snake_case)] // suite convention: unit__scenario__expected
    fn unit__advertising_lanes__mainstream_first_newest_within_class() {
        use std::collections::BTreeSet;
        let set = |archs: &[&str]| {
            archs
                .iter()
                .map(|s| (*s).to_string())
                .collect::<BTreeSet<String>>()
        };
        let s = set(&["x-arch"]);
        let lanes: Vec<LaneArchView> = vec![
            ("fork-new", LaneClass::Fork, Some(&s)),
            ("fork-old", LaneClass::Fork, Some(&s)),
            ("main-old", LaneClass::Mainstream, Some(&s)),
            ("main-none", LaneClass::Mainstream, None),
        ];
        // Mainstream beats fork regardless of order; caller order
        // (newest-first) holds inside each class; a None set never
        // advertises; exclude drops exactly the named lane.
        assert_eq!(
            advertising_lanes("x-arch", None, &lanes),
            vec!["main-old", "fork-new", "fork-old"]
        );
        assert_eq!(
            advertising_lanes("x-arch", Some("main-old"), &lanes),
            vec!["fork-new", "fork-old"]
        );
        assert_eq!(advertising_lanes("other-arch", None, &lanes).len(), 0);
        assert_eq!(
            advertising_lanes("x-arch", None, &[("m", LaneClass::Mainstream, None)]).len(),
            0
        );
    }

    #[test]
    fn unit__engine_kind_roundtrip__db_and_serde() {
        #[derive(serde::Deserialize)]
        struct Old {
            #[serde(default)]
            kind: EngineKind,
        }
        for k in [
            EngineKind::LlamaCpp,
            EngineKind::MistralRs,
            EngineKind::Sglang,
            EngineKind::Vllm,
            EngineKind::SdCpp,
            EngineKind::Whisper,
            EngineKind::Piper,
            EngineKind::Mlx,
            EngineKind::OpenAiHost,
        ] {
            assert_eq!(EngineKind::from_str(k.as_str()), Ok(k));
            let json = serde_json::to_string(&k).unwrap();
            assert_eq!(serde_json::from_str::<EngineKind>(&json).unwrap(), k);
        }
        assert_eq!(
            EngineKind::from_str("notalane").unwrap_err(),
            "unknown engine kind \"notalane\" (supported: llamacpp, mistralrs, sglang, vllm, sdcpp, whisper, piper, kokoro, speechcpp, mlx, openaihost)"
        );
        // serde default on missing field = llamacpp (old rows).
        assert_eq!(
            serde_json::from_str::<Old>("{}").unwrap().kind,
            EngineKind::LlamaCpp
        );
    }

    /// The `[engine_routing]` format+policy table: GGUF prefers llamacpp
    /// with mistral.rs as the overlap fallback (every policy); safetensors
    /// is sglang under quality/throughput (0.612-vs-0.575, 752-vs-509
    /// conc4) and mistral.rs under latency (26-vs-73 ms warm TTFT, 8-vs-
    /// 92 s cold); nothing installed that can serve = None (caller
    /// teaches).
    #[test]
    fn unit__route_format__prefers_native_and_falls_back() {
        use crate::config::RoutingPolicy::{Latency, Quality, Throughput};
        use EngineKind::{LlamaCpp, MistralRs, Sglang};

        let all = [LlamaCpp, MistralRs, Sglang];
        assert_eq!(
            EngineKind::route_format(shape(false, GgufFile), &all, Quality),
            Some(LlamaCpp)
        );
        assert_eq!(
            EngineKind::route_format(shape(false, SafetensorsDir), &all, Quality),
            Some(Sglang)
        );
        assert_eq!(
            EngineKind::route_format(shape(false, SafetensorsDir), &all, Throughput),
            Some(Sglang)
        );
        // Latency flips safetensors to mistral.rs on TTFT/cold evidence;
        // GGUF stays on llamacpp quant kernels regardless.
        assert_eq!(
            EngineKind::route_format(shape(false, SafetensorsDir), &all, Latency),
            Some(MistralRs)
        );
        assert_eq!(
            EngineKind::route_format(shape(false, GgufFile), &all, Latency),
            Some(LlamaCpp)
        );

        // Quantized safetensors (AWQ/GPTQ/FP8): sglang-only, every
        // policy - mistral.rs dequant is broken on these checkpoints
        // (live-proven v0.9.3), so it must never be the fallback, and
        // a latency policy must not flip a quantized dir onto it.
        assert_eq!(
            EngineKind::route_format(shape(false, QuantizedSafetensors), &all, Quality),
            Some(Sglang)
        );
        assert_eq!(
            EngineKind::route_format(shape(false, QuantizedSafetensors), &all, Latency),
            Some(Sglang)
        );
        assert_eq!(
            EngineKind::route_format(
                shape(false, QuantizedSafetensors),
                &[LlamaCpp, MistralRs],
                Quality
            ),
            None,
            "quantized dir with no sglang = unservable (teach), never mistral.rs"
        );
        // GGUF ignores the quantized flag - GGUF quants are their own
        // well-served lane. Under the enum that contract lives in
        // detect(): a quant signal outside a shard directory maps to
        // the GGUF shape, so the router never sees a "quantized GGUF".
        assert_eq!(ShardFormat::detect(false, true, false, false), GgufFile);
        // `.litertlm` gates before every other signal: the bundle's
        // runtime contract (an external host serving its own registry)
        // makes dir/quant/mlx facts about it irrelevant.
        assert_eq!(ShardFormat::detect(false, false, false, true), LitertBundle);
        assert_eq!(ShardFormat::detect(true, true, true, true), LitertBundle);

        // Overlap fallbacks: GGUF without llamacpp, safetensors without
        // sglang - both land on mistral.rs.
        assert_eq!(
            EngineKind::route_format(shape(false, GgufFile), &[MistralRs, Sglang], Quality),
            Some(MistralRs)
        );
        assert_eq!(
            EngineKind::route_format(
                shape(false, SafetensorsDir),
                &[LlamaCpp, MistralRs],
                Quality
            ),
            Some(MistralRs)
        );
        // Latency without mistral.rs falls back to sglang.
        assert_eq!(
            EngineKind::route_format(shape(false, SafetensorsDir), &[LlamaCpp, Sglang], Latency),
            Some(Sglang)
        );

        // Unserved formats teach instead of guessing.
        assert_eq!(
            EngineKind::route_format(shape(false, SafetensorsDir), &[LlamaCpp], Quality),
            None
        );
        assert_eq!(
            EngineKind::route_format(shape(false, GgufFile), &[Sglang], Quality),
            None
        );

        // Domain gate (sd.cpp lane): text formats never route onto the
        // image engine - an sdcpp-only box teaches FormatUnserved, and
        // an installed sdcpp lane is invisible beside text kinds.
        assert_eq!(
            EngineKind::route_format(shape(false, GgufFile), &[EngineKind::SdCpp], Quality),
            None,
            "GGUF with only an sdcpp lane = unservable (teach), never the image engine"
        );
        // Beside text kinds the image lane is invisible: GGUF still picks
        // llamacpp, and a text-safetensors roster that lacks sglang and
        // mistral.rs teaches unserved rather than touching sdcpp.
        assert_eq!(
            EngineKind::route_format(
                shape(false, GgufFile),
                &[EngineKind::SdCpp, LlamaCpp],
                Quality
            ),
            Some(LlamaCpp)
        );
        assert_eq!(
            EngineKind::route_format(
                shape(false, SafetensorsDir),
                &[EngineKind::SdCpp, LlamaCpp],
                Quality
            ),
            None
        );
    }

    /// vllm takes the throughput crown when installed but never displaces
    /// the incumbents under quality/latency; third-slot reachability keeps
    /// a vllm+llamacpp roster serving (no incumbent present) and GGUF
    /// ignores the lane entirely.
    #[test]
    fn unit__route_format__vllm_wins_throughput_and_stays_third_slot() {
        use crate::config::RoutingPolicy::{Latency, Quality, Throughput};
        use EngineKind::{LlamaCpp, MistralRs, Sglang, Vllm};

        let with_vllm = [LlamaCpp, MistralRs, Sglang, Vllm];
        assert_eq!(
            EngineKind::route_format(shape(false, SafetensorsDir), &with_vllm, Throughput),
            Some(Vllm)
        );
        assert_eq!(
            EngineKind::route_format(shape(false, SafetensorsDir), &with_vllm, Quality),
            Some(Sglang)
        );
        assert_eq!(
            EngineKind::route_format(shape(false, SafetensorsDir), &with_vllm, Latency),
            Some(MistralRs)
        );
        assert_eq!(
            EngineKind::route_format(shape(false, SafetensorsDir), &[LlamaCpp, Vllm], Quality),
            Some(Vllm),
            "no incumbent installed: vllm serves as the third candidate"
        );
        assert_eq!(
            EngineKind::route_format(shape(false, GgufFile), &with_vllm, Throughput),
            Some(LlamaCpp),
            "GGUF preference never names vllm"
        );
    }

    /// The JIT-install offer derives its menu from the typed failure:
    /// pin-to-missing-kind offers exactly that kind, format-missing
    /// offers the policy-ordered candidates, unknown pins offer nothing.
    #[test]
    fn unit__route_format__domain_gate_is_bidirectional() {
        use crate::config::RoutingPolicy::Quality;
        use EngineKind::{LlamaCpp, SdCpp, Sglang};

        // A diffusion component set routes to sdcpp and ONLY sdcpp -
        // every text lane is unroutable for the row, whatever else is
        // installed (GGUF-format DiT would otherwise prefer llamacpp).
        let mixed = [SdCpp, LlamaCpp, Sglang];
        assert_eq!(
            EngineKind::route_format(shape(true, GgufFile), &mixed, Quality),
            Some(SdCpp)
        );
        assert_eq!(
            EngineKind::route_format(shape(true, SafetensorsDir), &mixed, Quality),
            Some(SdCpp)
        );
        // Reverse gate: text rows can never land on the image engine -
        // the preference orders do not name it (pinned in the sibling
        // test via [SdCpp, LlamaCpp] GGUF->LlamaCpp and safetensors->None).
        assert_eq!(
            EngineKind::route_format(shape(false, GgufFile), &[SdCpp], Quality),
            None
        );
        // No sdcpp installed: the set is unservable (caller teaches via
        // LaneError::DiffusionUnserved, not a silent text-lane fallback).
        assert_eq!(
            EngineKind::route_format(shape(true, GgufFile), &[LlamaCpp, Sglang], Quality),
            None
        );
    }

    /// The `.litertlm` lane is a one-kind domain like diffusion, but the
    /// gate runs on the shard format itself: an installed `OpenAiHost` row
    /// claims the bundle, a text-only roster teaches, and the `OpenAiHost`
    /// row is invisible to every text format.
    #[test]
    fn unit__route_format__litert_bundle_single_lane_domain() {
        use crate::config::RoutingMode::Auto;
        use crate::config::RoutingPolicy::Quality;
        use EngineKind::{LlamaCpp, Mlx, OpenAiHost, Sglang};

        // Claimed: the only roster that serves the bundle is the host lane.
        assert_eq!(
            EngineKind::route_format(shape(false, LitertBundle), &[OpenAiHost], Quality),
            Some(OpenAiHost)
        );
        assert_eq!(
            EngineKind::route_format(
                shape(false, LitertBundle),
                &[LlamaCpp, Sglang, OpenAiHost],
                Quality
            ),
            Some(OpenAiHost),
            "text lanes never shadow the bundle lane - no policy order names OpenAiHost for other formats"
        );
        // Unserved: a text roster (or an MLX box) teaches instead of
        // falling back to a lane that cannot decode the bundle.
        assert_eq!(
            EngineKind::route_format(shape(false, LitertBundle), &[LlamaCpp, Sglang], Quality),
            None
        );
        assert_eq!(
            EngineKind::route_format(shape(false, LitertBundle), &[Mlx], Quality),
            None
        );
        // Reverse invisibility: the host lane never claims text formats.
        assert_eq!(
            EngineKind::route_format(shape(false, GgufFile), &[OpenAiHost], Quality),
            None
        );
        assert_eq!(
            EngineKind::route_format(shape(false, SafetensorsDir), &[OpenAiHost], Quality),
            None
        );

        // The typed lane verdict carries the teaching: LitertUnserved
        // names the openaihost install command and the roster.
        let installed: Vec<(String, EngineKind, LaneClass)> =
            vec![("b1".into(), LlamaCpp, LaneClass::Mainstream)];
        let err = serving_lane_typed(
            Auto,
            Quality,
            None,
            shape(false, LitertBundle),
            LlamaCpp,
            &installed,
            &TuningAffinity::default(),
        )
        .unwrap_err();
        assert!(matches!(err, LaneError::LitertUnserved { .. }), "{err}");
        let text = err.to_string();
        assert!(
            text.contains("blazar engine install --kind openaihost"),
            "{text}"
        );
        assert!(text.contains(".litertlm"), "{text}");
        assert_eq!(err.missing_kinds(Quality), vec![OpenAiHost]);

        // Pin semantics: a pin that names the openaihost kind resolves
        // even for text shapes (explicit user override beats shape
        // preference, the standing pin contract); a pin onto a text tag
        // for a bundle row is honored too - the spawn then fails
        // honestly in that lane's compile rather than the router
        // second-guessing the user.
        let mixed: Vec<(String, EngineKind, LaneClass)> = vec![
            ("b1".into(), LlamaCpp, LaneClass::Mainstream),
            ("lit".into(), OpenAiHost, LaneClass::Mainstream),
        ];
        assert_eq!(
            serving_lane_typed(
                Auto,
                Quality,
                Some("openaihost"),
                shape(false, LitertBundle),
                LlamaCpp,
                &mixed,
                &TuningAffinity::default(),
            ),
            Ok(Some(("lit".into(), OpenAiHost)))
        );
        assert_eq!(
            serving_lane_typed(
                Auto,
                Quality,
                Some("b1"),
                shape(false, LitertBundle),
                LlamaCpp,
                &mixed,
                &TuningAffinity::default(),
            ),
            Ok(Some(("b1".into(), LlamaCpp)))
        );
    }

    #[test]
    fn unit__lane_error__missing_kinds_per_class() {
        use crate::config::RoutingPolicy::{Latency, Quality};
        use EngineKind::{LlamaCpp, MistralRs, SdCpp, Sglang, Vllm};

        let roster = "b1 (llamacpp)".to_string();
        assert_eq!(
            LaneError::PinKindMissing {
                kind: Sglang,
                roster: roster.clone()
            }
            .missing_kinds(Quality),
            vec![Sglang]
        );
        assert_eq!(
            LaneError::PinUnknown {
                pin: "bogus".into(),
                roster: roster.clone()
            }
            .missing_kinds(Quality),
            Vec::<EngineKind>::new()
        );
        // A diffusion set has exactly one unblocking kind - and its
        // teaching names the install command for it.
        let diff = LaneError::DiffusionUnserved {
            roster: roster.clone(),
        };
        assert_eq!(diff.missing_kinds(Quality), vec![SdCpp]);
        let text = diff.to_string();
        assert!(
            text.contains("blazar engine install --kind sdcpp"),
            "{text}"
        );
        assert!(text.contains("diffusion component sets"), "{text}");
        // Policy orders the format candidates: quality wants sglang
        // first, latency wants mistral.rs first, both trailing vllm as
        // the third candidate; GGUF is fixed (vllm is not a GGUF lane).
        assert_eq!(
            LaneError::FormatUnserved {
                shape: shape(false, SafetensorsDir),
                roster: roster.clone()
            }
            .missing_kinds(Quality),
            vec![Sglang, MistralRs, Vllm]
        );
        assert_eq!(
            LaneError::FormatUnserved {
                shape: shape(false, SafetensorsDir),
                roster: roster.clone()
            }
            .missing_kinds(Latency),
            vec![MistralRs, Sglang, Vllm]
        );
        assert_eq!(
            LaneError::FormatUnserved {
                shape: shape(false, GgufFile),
                roster
            }
            .missing_kinds(Quality),
            vec![LlamaCpp, MistralRs]
        );
        // Quantized safetensors offer narrows to sglang alone - the
        // JIT install menu must not recommend a known-broken lane.
        assert_eq!(
            LaneError::FormatUnserved {
                shape: shape(false, QuantizedSafetensors),
                roster: "b1 (llamacpp)".to_string()
            }
            .missing_kinds(Latency),
            vec![Sglang]
        );
        assert_eq!(
            LaneError::FormatUnserved {
                shape: shape(false, QuantizedSafetensors),
                roster: "b1 (llamacpp)".to_string()
            }
            .to_string(),
            "no installed engine serves quantized safetensors (AWQ/GPTQ/FP8) - sglang is the lane for those; blazar engine install --kind sglang (installed: b1 (llamacpp))"
        );
    }

    /// The typed errors must render BYTE-IDENTICAL to the historical
    /// string errors - the text flows into API bodies and validate
    /// expectations; parity is the contract.
    #[test]
    fn unit__serving_lane_error_text__byte_identical_to_historical() {
        use crate::config::{RoutingMode, RoutingPolicy};
        use EngineKind::LlamaCpp;

        let installed = vec![("b1".to_string(), LlamaCpp, LaneClass::Mainstream)];
        let cases = [("sglang", true), ("bogus-tag", true), (":irrelevant", true)];
        for (pin, safetensors) in cases {
            let shards = if safetensors {
                SafetensorsDir
            } else {
                GgufFile
            };
            let typed = serving_lane_typed(
                RoutingMode::Auto,
                RoutingPolicy::Quality,
                Some(pin),
                shape(false, shards),
                LlamaCpp,
                &installed,
                &TuningAffinity::default(),
            )
            .unwrap_err()
            .to_string();
            let historical = serving_lane(
                RoutingMode::Auto,
                RoutingPolicy::Quality,
                Some(pin),
                shape(false, shards),
                LlamaCpp,
                &installed,
                &TuningAffinity::default(),
            )
            .unwrap_err();
            assert_eq!(typed, historical, "pin {pin}");
        }
        // Format-missing class: same parity, plus the exact wording.
        let fmt_typed = serving_lane_typed(
            RoutingMode::Auto,
            RoutingPolicy::Quality,
            None,
            shape(false, SafetensorsDir),
            LlamaCpp,
            &installed,
            &TuningAffinity::default(),
        )
        .unwrap_err()
        .to_string();
        assert_eq!(
            fmt_typed,
            "no installed engine serves the safetensors format - install one (vllm|sglang|mistralrs for safetensors, llamacpp for GGUF); installed: b1 (llamacpp)"
        );
    }

    /// A fork lane never shadows a mainstream lane of the same kind for
    /// overlapping formats, even when the fork is newer (installed lists
    /// arrive newest-first); a fork still serves when it is the only
    /// lane of the kind, and a pin forces it explicitly.
    #[test]
    fn unit__serving_lane__mainstream_beats_newer_fork_same_kind() {
        use crate::config::RoutingMode::Auto;
        use crate::config::RoutingPolicy::Quality;
        use EngineKind::LlamaCpp;
        // Newest-first, exactly as `list_engines` yields rows: the fork
        // was installed after the mainstream build.
        let installed = vec![
            (
                "fork-acme_x-7c81a9f0-cuda".to_string(),
                LlamaCpp,
                LaneClass::Fork,
            ),
            ("b11026-cuda".to_string(), LlamaCpp, LaneClass::Mainstream),
        ];
        // GGUF model with a non-llamacpp global engine: mainstream wins.
        let pick = serving_lane(
            Auto,
            Quality,
            None,
            shape(false, GgufFile),
            EngineKind::Sglang,
            &installed,
            &TuningAffinity::default(),
        )
        .unwrap();
        assert_eq!(pick.map(|(t, _)| t), Some("b11026-cuda".to_string()));
        // Pin still forces the fork when the user asks for it.
        let pinned = serving_lane(
            Auto,
            Quality,
            Some("fork-acme_x-7c81a9f0-cuda"),
            shape(false, GgufFile),
            EngineKind::Sglang,
            &installed,
            &TuningAffinity::default(),
        )
        .unwrap();
        assert_eq!(
            pinned.map(|(t, _)| t),
            Some("fork-acme_x-7c81a9f0-cuda".to_string())
        );
        // Fork-only roster: the fork serves (it is the shim of last
        // resort, not a dead lane).
        let fork_only = vec![(
            "fork-acme_x-7c81a9f0-cuda".to_string(),
            LlamaCpp,
            LaneClass::Fork,
        )];
        let pick = serving_lane(
            Auto,
            Quality,
            None,
            shape(false, GgufFile),
            EngineKind::Sglang,
            &fork_only,
            &TuningAffinity::default(),
        )
        .unwrap();
        assert_eq!(
            pick.map(|(t, _)| t),
            Some("fork-acme_x-7c81a9f0-cuda".to_string())
        );
        // Newest mainstream still wins over an OLDER mainstream (the
        // pre-fork behavior is untouched on mainstream-only boxes).
        let two_mainstream = vec![
            ("b11100-cuda".to_string(), LlamaCpp, LaneClass::Mainstream),
            ("b11026-cuda".to_string(), LlamaCpp, LaneClass::Mainstream),
        ];
        let pick = serving_lane(
            Auto,
            Quality,
            None,
            shape(false, GgufFile),
            EngineKind::Sglang,
            &two_mainstream,
            &TuningAffinity::default(),
        )
        .unwrap();
        assert_eq!(pick.map(|(t, _)| t), Some("b11100-cuda".to_string()));
    }

    /// The capability card is DERIVED, not asserted: every boolean
    /// field must equal the predicate it cites, for every lane - a new
    /// predicate flip that forgets the card (or vice versa) fails here.
    #[test]
    fn unit__lane_capabilities__card_fields_equal_source_predicates() {
        for kind in EngineKind::ALL {
            let card = kind.lane_capabilities();
            assert_eq!(card.kind, kind);
            assert_eq!(card.slot_banks, kind.supports_slot_banks(), "{kind}");
            assert_eq!(
                card.venv_serving_lane,
                kind.is_venv_serving_lane(),
                "{kind}"
            );
            // Lazy audio lanes are exactly the no-format lanes: they
            // never join routing, so their formats list is empty.
            assert_eq!(
                card.formats_served.is_empty(),
                kind.is_lazy_lane(),
                "{kind}: lazy audio lanes serve no model rows"
            );
            // Lane class matches the audio/text/image split.
            let expected_class = match kind {
                EngineKind::SdCpp => "image",
                EngineKind::Whisper | EngineKind::SpeechCpp => "transcription",
                EngineKind::Piper | EngineKind::Kokoro => "speech",
                _ => "text",
            };
            assert_eq!(card.lane_class, expected_class, "{kind}");
        }
    }

    /// A safetensors roster with every lane kind installed, newest-first
    /// tags spelled like real store rows.
    fn full_dir_roster() -> Vec<(String, EngineKind, LaneClass)> {
        use EngineKind::{LlamaCpp, MistralRs, Sglang, Vllm};
        vec![
            ("b1".to_string(), LlamaCpp, LaneClass::Mainstream),
            ("sglang-1.0.1".to_string(), Sglang, LaneClass::Mainstream),
            ("vllm-0.36.0".to_string(), Vllm, LaneClass::Mainstream),
            (
                "mistralrs-v0.9.5".to_string(),
                MistralRs,
                LaneClass::Mainstream,
            ),
        ]
    }

    /// The stored-traffic form predicts under the workload-derived
    /// policy, as the spawn does: latency-dominant traffic picks
    /// mistral.rs although the configured policy says quality. With
    /// workload-aware routing off the quality order stands.
    #[test]
    #[allow(non_snake_case)]
    fn unit__serving_lane_for__predicts_under_the_model_s_derived_policy() {
        use crate::config::RoutingMode::Auto;
        use crate::config::RoutingPolicy::Quality;
        use EngineKind::{LlamaCpp, MistralRs, Sglang};

        let tmp = tempfile::tempdir().unwrap();
        let dirs = crate::dirs::BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        let store = crate::store::Store::open(&dirs).unwrap();
        let day: i64 = store
            .conn()
            .query_row(
                "SELECT CAST(strftime('%Y%m%d','now') AS INTEGER)",
                [],
                |r| r.get(0),
            )
            .unwrap();
        let traffic: Vec<(i64, String, String, i64)> = (0
            ..crate::routing_policy::WORKLOAD_POLICY_MIN_REQUESTS)
            .map(|_| (day, "m".into(), "interactive_chat".into(), 1))
            .collect();
        store.add_usage_workload_deltas(&traffic).unwrap();

        let installed = full_dir_roster();
        let dir = shape(false, SafetensorsDir);
        let routing = crate::config::EngineRouting {
            mode: Auto,
            policy: Quality,
            workload_aware: true,
        };
        let derived = serving_lane_for(
            &store,
            &routing,
            "m",
            None,
            dir,
            LlamaCpp,
            &installed,
            &TuningAffinity::default(),
        )
        .unwrap();
        assert_eq!(derived, Some(("mistralrs-v0.9.5".to_string(), MistralRs)));
        let off = crate::config::EngineRouting {
            workload_aware: false,
            ..routing
        };
        let configured = serving_lane_for(
            &store,
            &off,
            "m",
            None,
            dir,
            LlamaCpp,
            &installed,
            &TuningAffinity::default(),
        )
        .unwrap();
        assert_eq!(configured, Some(("sglang-1.0.1".to_string(), Sglang)));
    }

    /// A model tuned for one lane (nested table) runs on that lane's
    /// newest installed build even when the policy order prefers another
    /// kind; an untuned model gets the policy verdict, unchanged.
    #[test]
    fn unit__serving_lane__tuned_kind_outranks_the_policy_order() {
        use crate::config::RoutingMode::Auto;
        use crate::config::RoutingPolicy::Latency;
        use EngineKind::{LlamaCpp, MistralRs, Sglang};

        let installed = full_dir_roster();
        let dir = shape(false, SafetensorsDir);
        let sglang_tuned = TuningAffinity {
            tables: vec![Sglang],
            args_fit: vec![],
        };
        // Latency ranks mistral.rs first; the sglang-tuned model still
        // lands on sglang - and the tag comes from the roster, so an
        // engine update moves it with no config change.
        let tuned = serving_lane(
            Auto,
            Latency,
            None,
            dir,
            LlamaCpp,
            &installed,
            &sglang_tuned,
        )
        .unwrap();
        assert_eq!(tuned, Some(("sglang-1.0.1".to_string(), Sglang)));
        let untuned = serving_lane(
            Auto,
            Latency,
            None,
            dir,
            LlamaCpp,
            &installed,
            &TuningAffinity::default(),
        )
        .unwrap();
        assert_eq!(untuned, Some(("mistralrs-v0.9.5".to_string(), MistralRs)));
    }

    /// A pin still outranks the tuning, and manual mode ignores it -
    /// both keep their standing contract.
    #[test]
    fn unit__serving_lane__pin_outranks_tuning_and_manual_mode_ignores_it() {
        use crate::config::RoutingMode::{Auto, Manual};
        use crate::config::RoutingPolicy::Quality;
        use EngineKind::{LlamaCpp, Sglang, Vllm};

        let installed = full_dir_roster();
        let dir = shape(false, SafetensorsDir);
        let sglang_tuned = TuningAffinity {
            tables: vec![Sglang],
            args_fit: vec![],
        };
        let pinned = serving_lane(
            Auto,
            Quality,
            Some("vllm-0.36.0"),
            dir,
            LlamaCpp,
            &installed,
            &sglang_tuned,
        )
        .unwrap();
        assert_eq!(pinned, Some(("vllm-0.36.0".to_string(), Vllm)));
        let manual = serving_lane(
            Manual,
            Quality,
            None,
            dir,
            LlamaCpp,
            &installed,
            &sglang_tuned,
        )
        .unwrap();
        assert_eq!(manual, None);
    }

    /// The tuned lane being the global engine means "the global lane
    /// serves" - never a detour to a kind the policy prefers instead.
    #[test]
    fn unit__serving_lane__tuned_global_kind_serves_globally() {
        use crate::config::RoutingMode::Auto;
        use crate::config::RoutingPolicy::Latency;
        use EngineKind::{MistralRs, Sglang};

        let installed = vec![
            (
                "mistralrs-v0.9.5".to_string(),
                MistralRs,
                LaneClass::Mainstream,
            ),
            ("sglang-1.0.1".to_string(), Sglang, LaneClass::Mainstream),
        ];
        let sglang_tuned = TuningAffinity {
            tables: vec![Sglang],
            args_fit: vec![],
        };
        let pick = serving_lane(
            Auto,
            Latency,
            None,
            shape(false, SafetensorsDir),
            Sglang,
            &installed,
            &sglang_tuned,
        )
        .unwrap();
        assert_eq!(pick, None);
    }

    /// Tuning only chooses among lanes that can decode the model: a
    /// table for a lane that cannot serve the shape (sglang on a GGUF
    /// file, or under the diffusion domain gate) is ignored, and so is
    /// a tuned lane that is not installed - the policy order decides.
    #[test]
    fn unit__serving_lane__unservable_or_absent_tuned_kind_falls_to_policy() {
        use crate::config::RoutingMode::Auto;
        use crate::config::RoutingPolicy::Quality;
        use EngineKind::{LlamaCpp, MistralRs, SdCpp, Sglang};

        let sglang_tuned = TuningAffinity {
            tables: vec![Sglang],
            args_fit: vec![],
        };
        let gguf_roster = vec![
            ("b1".to_string(), LlamaCpp, LaneClass::Mainstream),
            ("sglang-1.0.1".to_string(), Sglang, LaneClass::Mainstream),
        ];
        let gguf = serving_lane(
            Auto,
            Quality,
            None,
            shape(false, GgufFile),
            MistralRs,
            &gguf_roster,
            &sglang_tuned,
        )
        .unwrap();
        assert_eq!(gguf, Some(("b1".to_string(), LlamaCpp)));
        let diffusion_roster = vec![
            ("sd-master".to_string(), SdCpp, LaneClass::Mainstream),
            ("sglang-1.0.1".to_string(), Sglang, LaneClass::Mainstream),
        ];
        let diffusion = serving_lane(
            Auto,
            Quality,
            None,
            shape(true, SafetensorsDir),
            LlamaCpp,
            &diffusion_roster,
            &sglang_tuned,
        )
        .unwrap();
        assert_eq!(diffusion, Some(("sd-master".to_string(), SdCpp)));
        let no_sglang = vec![(
            "mistralrs-v0.9.5".to_string(),
            MistralRs,
            LaneClass::Mainstream,
        )];
        let fallback = serving_lane(
            Auto,
            Quality,
            None,
            shape(false, SafetensorsDir),
            LlamaCpp,
            &no_sglang,
            &sglang_tuned,
        )
        .unwrap();
        assert_eq!(fallback, Some(("mistralrs-v0.9.5".to_string(), MistralRs)));
    }

    /// When several tuned lanes can serve the model, the routing policy
    /// orders them.
    #[test]
    fn unit__serving_lane__policy_orders_the_tuned_kinds() {
        use crate::config::RoutingMode::Auto;
        use crate::config::RoutingPolicy::{Quality, Throughput};
        use EngineKind::{LlamaCpp, Sglang, Vllm};

        let installed = full_dir_roster();
        let dir = shape(false, SafetensorsDir);
        let both = TuningAffinity {
            tables: vec![Sglang],
            args_fit: vec![Vllm],
        };
        let throughput =
            serving_lane(Auto, Throughput, None, dir, LlamaCpp, &installed, &both).unwrap();
        assert_eq!(throughput, Some(("vllm-0.36.0".to_string(), Vllm)));
        let quality = serving_lane(Auto, Quality, None, dir, LlamaCpp, &installed, &both).unwrap();
        assert_eq!(quality, Some(("sglang-1.0.1".to_string(), Sglang)));
    }

    /// A kind's row is its newest mainstream build, a fork shim only
    /// when it is the kind's sole row; an uninstalled kind has none.
    #[test]
    fn unit__lane_row__mainstream_ahead_of_fork_then_newest() {
        use EngineKind::{Sglang, Vllm};

        let rows = vec![
            ("fork-x".to_string(), Sglang, LaneClass::Fork),
            ("sglang-2.0.0".to_string(), Sglang, LaneClass::Mainstream),
            ("sglang-1.0.1".to_string(), Sglang, LaneClass::Mainstream),
        ];
        assert_eq!(
            lane_row(&rows, Sglang),
            Some(("sglang-2.0.0".to_string(), Sglang))
        );
        assert_eq!(lane_row(&rows, Vllm), None);
    }

    /// Probed flag sets as the lanes store them.
    fn flag_set(names: &[&str]) -> BTreeSet<String> {
        names.iter().copied().map(str::to_string).collect()
    }

    /// The affinity reads the nested tables and the lanes whose probed
    /// flags accept every `extra_args` flag; nothing in the override
    /// means no affinity at all.
    #[test]
    fn unit__tuning_affinity__derive_reads_tables_and_flag_fit() {
        use crate::config::ModelOverride;
        use crate::config::{SglangTuning, VllmTuning};
        use EngineKind::{LlamaCpp, MistralRs, Sglang};

        let lanes = vec![
            (LlamaCpp, flag_set(&["--max-running-requests"])),
            (
                Sglang,
                flag_set(&["--max-running-requests", "--mamba-full-memory-ratio"]),
            ),
            (MistralRs, flag_set(&["--max-running-requests"])),
        ];
        let mut overlay = ModelOverride {
            sglang: Some(SglangTuning::default()),
            extra_args: Some(vec![
                "--max-running-requests".to_string(),
                "2".to_string(),
                "--mamba-full-memory-ratio=0.5".to_string(),
            ]),
            ..ModelOverride::default()
        };
        let affinity = TuningAffinity::derive(&overlay, &lanes);
        assert_eq!(affinity.tables, vec![Sglang]);
        assert_eq!(affinity.args_fit, vec![Sglang]);
        assert_eq!(affinity.candidates(), vec![Sglang]);
        assert!(affinity.mentions(Sglang));
        assert!(!affinity.mentions(LlamaCpp));
        // Two tables: declaration order, both tuned.
        overlay.vllm = Some(VllmTuning::default());
        assert_eq!(overlay.tuned_kinds(), vec![Sglang, EngineKind::Vllm]);

        // No table, but flags every one of these lanes accepts: the
        // model is tuned for all of them, and the policy orders them.
        let flags_only = ModelOverride {
            extra_args: Some(vec!["--max-running-requests".to_string(), "8".into()]),
            ..ModelOverride::default()
        };
        assert_eq!(
            TuningAffinity::derive(&flags_only, &lanes),
            TuningAffinity {
                tables: vec![],
                args_fit: vec![LlamaCpp, Sglang, MistralRs],
            }
        );
    }

    /// An override with no usable flag token (absent, empty, a bare
    /// value, or one no lane probed) claims no lane through
    /// `extra_args`.
    #[test]
    fn unit__tuning_affinity__no_flag_token_fits_no_lane() {
        use crate::config::ModelOverride;
        use EngineKind::Sglang;

        let lanes = vec![(Sglang, flag_set(&["--max-running-requests"]))];
        for extra_args in [
            None,
            Some(vec![]),
            Some(vec!["8".to_string()]),
            Some(vec!["--unknown-flag".to_string()]),
        ] {
            let overlay = ModelOverride {
                extra_args,
                ..ModelOverride::default()
            };
            assert_eq!(
                TuningAffinity::derive(&overlay, &lanes),
                TuningAffinity::default()
            );
        }
    }

    /// `extra_args` are read the way each lane's compile step reads them:
    /// llama.cpp and sglang look up the long-flag name before `=`, the
    /// other lanes the whole dashed token.
    #[test]
    fn unit__required_flags__mirrors_each_lane_validator() {
        use EngineKind::{LlamaCpp, Sglang, Vllm};

        let args = vec![
            "--ctx-size=4096".to_string(),
            "8192".to_string(),
            "-q".to_string(),
        ];
        assert_eq!(required_flags(LlamaCpp, &args), vec!["--ctx-size"]);
        assert_eq!(required_flags(Sglang, &args), vec!["--ctx-size"]);
        assert_eq!(required_flags(Vllm, &args), vec!["--ctx-size=4096", "-q"]);
    }

    /// The card's formats list cannot drift from the router: for every
    /// claimed format, a roster with only this lane installed must
    /// route that format's shape TO this lane; and for every format
    /// NOT claimed, the same roster must teach unserved.
    #[test]
    fn unit__lane_capabilities__formats_mirror_the_routing_table() {
        use crate::config::RoutingPolicy::Quality;
        let shape_for = |fmt: &str| match fmt {
            "gguf" => shape(false, GgufFile),
            "safetensors" => shape(false, SafetensorsDir),
            "quantized-safetensors" => shape(false, QuantizedSafetensors),
            "mlx" => shape(false, ShardFormat::MlxLayout),
            "litertlm" => shape(false, LitertBundle),
            "diffusion-components" => shape(true, ShardFormat::SafetensorsDir),
            other => panic!("unknown format token {other:?} - extend the map"),
        };
        let all_formats = [
            "gguf",
            "safetensors",
            "quantized-safetensors",
            "mlx",
            "litertlm",
            "diffusion-components",
        ];
        for kind in EngineKind::ALL {
            let card = kind.lane_capabilities();
            if kind.is_lazy_lane() {
                continue; // pinned above: audio lanes carry no formats
            }
            for fmt in all_formats {
                let roster = [kind];
                let routed = EngineKind::route_format(shape_for(fmt), &roster, Quality);
                if card.formats_served.iter().any(|f| f == fmt) {
                    assert_eq!(
                        routed,
                        Some(kind),
                        "{kind} claims {fmt} but a lone {kind} roster cannot serve it"
                    );
                } else {
                    assert_eq!(
                        routed, None,
                        "{kind} card omits {fmt} but a lone {kind} roster routes it"
                    );
                }
            }
        }
    }

    /// The card serializes and round-trips - it is a wire/JSON surface
    /// (`engine card --json`, `/api/engines`), so field drift between
    /// serialize and deserialize must fail here, not in a client.
    #[test]
    fn unit__lane_capabilities__serde_roundtrip_all_kinds() {
        for kind in EngineKind::ALL {
            let card = kind.lane_capabilities();
            let json = serde_json::to_string(&card).unwrap();
            let back: LaneCapabilities = serde_json::from_str(&json).unwrap();
            assert_eq!(back, card);
            // Stable shape pins: the version and kind tokens clients
            // branch on land as expected.
            assert!(json.contains("\"schema_version\":1"), "{json}");
            assert!(json.contains(&format!("\"kind\":\"{}\"", kind.as_str())));
        }
    }
}
