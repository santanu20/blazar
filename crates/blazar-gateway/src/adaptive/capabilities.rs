//! What the serving model can do, as each lane can honestly resolve it
//! (v3 §2: the router's capability inputs). Local models are read from
//! their chat template and live slot context - the same evidence class
//! the think gates and prompt-fit preflight already use. Remotes have
//! no template to read, so the router only learns what the admin pinned.

use std::sync::Arc;

use super::router::ModelCapabilities;
use crate::state::AppState;

/// Resolve the capabilities for the model a request names. The model
/// string is the one the lanes route on: a `remote:model` prefix takes
/// the remote reading, anything else the local one.
pub(crate) fn resolve(state: &Arc<AppState>, model: &str) -> ModelCapabilities {
    if crate::remotes::split_remote(model, &state.cfg()).is_some() {
        remote(&state.cfg(), model)
    } else {
        local(state, model)
    }
}

/// Local engines: the chat template says whether the model can think
/// and call tools, the admission context says how many prompt tokens
/// fit. Both readings are the ones other gateway gates already trust
/// (the think-off default, the prompt-fit preflight), so the router can
/// never disagree with them about the same model.
fn local(state: &Arc<AppState>, model: &str) -> ModelCapabilities {
    // The row resolution is the canonical one the lanes use; an
    // unresolved name still reports honest zeros - the router simply
    // does not route stages that need a capability it cannot prove.
    let row = state
        .with_store(|s| crate::proxy::resolve_model(s, model).ok())
        .flatten();
    let (can_think, can_call_tools) = match row.as_ref() {
        Some(row) => (
            crate::ollama::template_supports_thinking_cached(row),
            crate::ollama::template_calls_tools_cached(row),
        ),
        // No row: the request fails model resolution on its lane long
        // before any adaptive stage would matter; report nothing.
        None => (false, false),
    };
    // The live per-slot context of a resident instance when one exists
    // (auto-fit may have traded depth for width), the configured
    // estimate otherwise - exactly the bound the prompt-fit preflight
    // enforces against.
    let usable_context_tokens = match crate::preflight::admission_ctx(state, model) {
        0 => None,
        ctx => Some(u64::from(ctx)),
    };
    ModelCapabilities {
        can_think,
        can_call_tools,
        usable_context_tokens,
        thinking_toggles: row
            .as_ref()
            .map_or(&[], crate::ollama::template_thinking_toggles_cached),
    }
}

/// Whether a lane's decoder hard-constrains a structured-output
/// request: the grammar arrives with the request and the engine's
/// sampler enforces it token by token (llama.cpp grammars, sglang
/// xgrammar, vllm guided decoding - the capability matrix's
/// `structured_output` rows). Lanes without that surface (mlx and
/// mistralrs decorate their JSON - the fence normalizer's own live
/// note - and `LiteRT-LM` speaks the field without the decoder behind it)
/// take the schema prefill fallback instead. Audio and diffusion lanes
/// never serve a schema request, so their value here is never read.
#[must_use]
pub(crate) fn kind_constrains_decoding(kind: blazar_core::engine_kind::EngineKind) -> bool {
    use blazar_core::engine_kind::EngineKind;
    matches!(
        kind,
        EngineKind::LlamaCpp | EngineKind::Sglang | EngineKind::Vllm
    )
}

/// Whether the lane that would serve this model hard-constrains
/// structured output. Remotes answer true - their native
/// `response_format` handling is the constraint, and seeding an
/// assistant turn into a provider's strict conversation shape is not
/// ours to do. A lane that cannot be resolved reads true too: an
/// unknown lane gets no prefill, never a guess.
pub(crate) fn lane_constrains_decoding(state: &Arc<AppState>, model: &str) -> bool {
    if crate::remotes::split_remote(model, &state.cfg()).is_some() {
        return true;
    }
    crate::proxy::routed_kind_for(state, model).is_none_or(kind_constrains_decoding)
}

/// Remotes: no template, no slots, no probe to read. The thinking
/// re-ask stays a local-lane stage (v3 §1), so the router never draws
/// it here. Tool calling is unknown rather than provably absent: the
/// `OpenAI` protocol the remote speaks carries tool definitions, and
/// the agent loop degrades in one bounded call when the model never
/// uses them - a `decompose_mode = agent` pin is the admin's statement
/// that the remote's models do call tools, and the default `auto`
/// policy draws the loop only for an input map-reduce cannot cover or
/// to measure it against map-reduce. The usable context is read
/// only from an explicit per-model override: an unpinned remote's real
/// window is unknowable, and the global default would be a guess the
/// estimate path could decompose a servable request on. No template
/// toggle is stated either: `chat_template_kwargs` is not an `OpenAI`
/// field, and a strict provider would reject the whole request for it,
/// so a remote retry is a plain re-ask.
fn remote(config: &blazar_core::Config, model: &str) -> ModelCapabilities {
    let usable_context_tokens = config
        .model_overrides
        .get(model)
        .and_then(|entry| entry.ctx)
        .map(u64::from);
    ModelCapabilities {
        can_think: false,
        can_call_tools: true,
        usable_context_tokens,
        thinking_toggles: &[],
    }
}

#[cfg(test)]
mod tests {
    #![allow(non_snake_case)] // suite convention: unit__scenario__expected

    use super::*;

    fn remote_config() -> blazar_core::Config {
        let mut config = blazar_core::Config::default();
        config.remotes.push(blazar_core::Remote {
            name: "far".into(),
            url: "http://127.0.0.1:9".into(),
            key: String::new(),
            allow_insecure_http: false,
        });
        config
    }

    #[test]
    fn unit__remote__thinks_never_and_reads_only_an_explicit_pin() {
        let config = remote_config();
        let unpinned = remote(&config, "far:m1");
        assert!(!unpinned.can_think, "the thinking re-ask is a local stage");
        assert!(unpinned.can_call_tools, "the protocol carries tools");
        assert_eq!(
            unpinned.usable_context_tokens, None,
            "an unpinned remote window is unknown, not guessed"
        );

        let mut pinned = remote_config();
        pinned.model_overrides.insert(
            "far:m1".to_string(),
            blazar_core::ModelOverride {
                ctx: Some(2048),
                ..blazar_core::ModelOverride::default()
            },
        );
        assert_eq!(remote(&pinned, "far:m1").usable_context_tokens, Some(2048));
        // A pin on a different name never leaks onto this model.
        assert_eq!(remote(&pinned, "far:other").usable_context_tokens, None);
    }

    #[test]
    fn unit__kind_constrains_decoding__the_grammar_lanes_say_yes() {
        use blazar_core::engine_kind::EngineKind;
        for constrained in [EngineKind::LlamaCpp, EngineKind::Sglang, EngineKind::Vllm] {
            assert!(
                kind_constrains_decoding(constrained),
                "{constrained:?} constrains its decoder"
            );
        }
        for unconstrained in [
            EngineKind::MistralRs,
            EngineKind::Mlx,
            EngineKind::OpenAiHost,
        ] {
            assert!(
                !kind_constrains_decoding(unconstrained),
                "{unconstrained:?} needs the prefill fallback"
            );
        }
    }

    #[test]
    fn unit__remote__unrelated_local_overrides_are_not_a_remote_pin() {
        let mut config = remote_config();
        config.default_ctx = 512;
        assert_eq!(
            remote(&config, "far:m1").usable_context_tokens,
            None,
            "the global default_ctx is a local bound, never a remote claim"
        );
    }
}
