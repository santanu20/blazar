//! Realtime voice lane: one WebSocket per session, one utterance pipeline
//! per committed buffer - STT (whisper lane) -> chat (`OpenAI` lane) -> TTS
//! (piper lane). Every stage calls the gateway's own handlers, so admission,
//! queueing, and telemetry apply exactly as on the HTTP lanes.
//!
//! Event surface (documented in `docs/4.API_SPEC.md`):
//!
//! ```text
//! client -> server : {"type":"input_audio_buffer.append","audio":"<b64>"}
//! client -> server : {"type":"input_audio_buffer.commit"}
//! client -> server : {"type":"input_audio_buffer.clear"}
//! client -> server : {"type":"output_audio_buffer.clear"}
//! client -> server : {"type":"session.update","session":{voice?,stt_model?,instructions?,tools?,tool_choice?,turn_detection?,input_audio_format?}}
//! client -> server : {"type":"response.create"}
//! client -> server : {"type":"response.cancel"}
//! client -> server : {"type":"conversation.item.create","item":{...}}
//! server -> client : {"type":"session.created","session":{...}}
//! server -> client : {"type":"session.updated","session":{...}}
//! server -> client : {"type":"input_audio_transcription.completed",...}
//! server -> client : {"type":"input_audio_transcription.failed","error":{...}}
//! server -> client : {"type":"input_audio_buffer.speech_started","audio_start_ms":...}
//! server -> client : {"type":"input_audio_buffer.speech_stopped","audio_end_ms":...}
//! server -> client : {"type":"input_audio_buffer.speech_committed",...}
//! server -> client : {"type":"response.audio_transcript.delta"/".done",...}
//! server -> client : {"type":"response.audio.delta"/".done",...}
//! server -> client : {"type":"response.output_item.added","item":{type:"function_call",...}}
//! server -> client : {"type":"response.function_call_arguments.done",...}
//! server -> client : {"type":"response.done","response":{"output":[...]}}
//!   (every completed turn: text replies carry the assistant message,
//!   tool rounds their calls; a `response.cancelled` turn ends there)
//! server -> client : {"type":"response.cancelled",...}
//! server -> client : {"type":"input_audio_buffer.cleared",...}
//! server -> client : {"type":"output_audio_buffer.cleared",...}
//! server -> client : {"type":"conversation.item.created","item":{...}}
//! server -> client : {"type":"error","error":{"type","message"}}
//! ```
//!
//! Audio is PCM16LE mono 24 kHz (the `OpenAI` realtime convention); the
//! lane wraps it into a WAV container before handing it to whisper.
//! `input_audio_format` may name `g711_ulaw` / `g711_alaw` - the gateway
//! decodes telephony payloads to PCM16 so the rest of the pipeline never
//! sees a codec. Model selection rides `?model=`; the piper voice rides
//! `?voice=` (default `en_US-amy-medium`); the whisper size rides
//! `?stt_model=` (default `whisper-1`, resolved by the whisper lane's
//! own ladder).
//!
//! Semantics worth knowing:
//! - `session.update` mutates voice / `stt_model` / instructions /
//!   `tools` / `tool_choice` / `turn_detection` / `input_audio_format`
//!   and they apply from the NEXT turn on (a running turn snapshots the
//!   config).
//! - `turn_detection` defaults to null (client-driven commits). With
//!   `server_vad` the gateway runs an energy gate (RMS + hysteresis, NOT
//!   a neural model): `speech_started` / `speech_stopped` / committed
//!   audio fires `speech_committed` and - unless
//!   `create_response:false` - a turn starts on its own (prefix padding
//!   included, consumed audio drained from the buffer). Speech starting
//!   mid-turn with `interrupt_response` cancels the running response
//!   (barge-in); an utterance that finishes mid-turn waits for the next
//!   turn.
//! - `response.cancel` sets a flag checked BETWEEN pipeline stages AND
//!   per audio chunk while synthesis streams - a cancel mid-TTS stops
//!   further deltas and emits `response.cancelled`. A cancel that
//!   arrives too late (turn already finished) simply has no effect.
//! - `output_audio_buffer.clear` stops further audio deltas at the next
//!   chunk boundary (the ack `output_audio_buffer.cleared` is sent at
//!   once); there is no server-side playback queue to flush.
//! - Function calling: `session.update` tools are converted to the chat
//!   dialect and attached to every chat call. When the model answers with
//!   `tool_calls`, the turn emits `response.output_item.added` +
//!   `response.function_call_arguments.done` per call and one
//!   `response.done` carrying the `function_call` items; the calls and the
//!   trigger transcript persist into the conversation context. The client
//!   returns outputs via `conversation.item.create` items of type
//!   `function_call_output`, then `response.create` (empty buffer) runs a
//!   continuation turn on the remembered context - no new audio needed.
//!   A `response.create` while calls are still outstanding is a taught
//!   error; a new VOICE turn that interrupts pending calls auto-injects
//!   error tool outputs so the model sees a completed (failed) round.
//! - MCP tools: `session.update` `mcp` ("all" | a configured `[[mcp]]`
//!   server name | "none") injects that server's catalog as
//!   `mcp__<server>__<tool>` function tools. The GATEWAY executes those
//!   calls against the live registry and feeds the outputs into the next
//!   chat call itself (bounded by `REALTIME_MCP_MAX_ROUNDS`) - the client
//!   observes the same function-call events but never round-trips an
//!   MCP output; plain function calls keep the client contract above.
//!   `conversation.item.create` accepts text messages, client-authored
//!   `function_call` items, and `function_call_output` items; other item
//!   types are taught. Context is capped at 16 items / 8 192 chars,
//!   oldest evicted first. Items created mid-turn apply to the next turn
//!   (tool outputs mid-turn are a taught race - send them after
//!   `response.done`).
//! - While a turn runs, only `response.cancel`,
//!   `input_audio_buffer.append`, `output_audio_buffer.clear`, and
//!   `conversation.item.create` are accepted; anything else gets an
//!   error event.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Extension, Query, State};
use axum::http::{HeaderMap, Method, StatusCode, Uri};
use axum::response::Response;
use futures::SinkExt;
use futures::StreamExt;
use futures::stream::{SplitSink, SplitStream};
use serde_json::{Value, json};

use rubato::Resampler;
use rubato::audioadapter::Adapter;
use rubato::audioadapter_buffers::owned::InterleavedOwned;
use rubato::{Fft, FixedSync};

use crate::state::AppState;

/// No frame for this long closes the session (client vanished mid-phrase).
const IDLE_TIMEOUT_SECS: u64 = 120;
/// Hard session ceiling - a realtime socket is not a forever connection.
const SESSION_MAX_SECS: u64 = 600;
/// Append-buffer cap: beyond this the client is misbehaving (or not a
/// voice client at all) - error event, then close.
const AUDIO_BUFFER_CAP_BYTES: usize = 20 * 1024 * 1024;
/// TTS audio rides ~4 KiB base64 deltas.
const TTS_CHUNK_BYTES: usize = 4 * 1024;
/// Utterance budget for the reply text.
const CHAT_MAX_TOKENS: u64 = 512;
/// Conversation-context ceiling: at most this many remembered items ...
const CHAT_CTX_MAX_ITEMS: usize = 16;
/// ... and this many characters of item payload (oldest evicted first).
const CHAT_CTX_MAX_CHARS: usize = 8_192;
/// Session tool ceiling: count ...
const TOOLS_MAX_COUNT: usize = 16;
/// ... and serialized size of the converted chat-shape array.
const TOOLS_MAX_BYTES: usize = 32 * 1024;
const PCM_SAMPLE_RATE: u32 = 24_000;
const DEFAULT_VOICE: &str = "en_US-amy-medium";

/// One remembered conversation item. Text items are the historical
/// voice-turn shape; tool items ride the function-calling loop and map
/// onto the chat dialect (`tool_calls` / `role:"tool"`) at request time.
#[derive(Debug, Clone, PartialEq)]
enum CtxItem {
    Text {
        role: String,
        text: String,
    },
    ToolCall {
        call_id: String,
        name: String,
        arguments: String,
    },
    ToolOutput {
        call_id: String,
        content: String,
    },
}

impl CtxItem {
    /// Payload size for the character cap (roles/ids stay out of the
    /// budget, matching the historical text-only accounting).
    fn chars(&self) -> usize {
        match self {
            CtxItem::Text { text, .. } => text.len(),
            CtxItem::ToolCall {
                name, arguments, ..
            } => name.len() + arguments.len(),
            CtxItem::ToolOutput { content, .. } => content.len(),
        }
    }
}

/// A function call the model issued and the client has not answered yet.
#[derive(Debug, Clone)]
struct PendingCall {
    call_id: String,
    name: String,
    arguments: String,
}

/// What a finished turn hands back to the session loop: the trigger
/// transcript to persist (voice tool rounds only), any function calls
/// awaiting client outputs, and the MCP `ToolCall`/`ToolOutput` items
/// the gateway executed itself (they must persist so later turns
/// remember the exchange).
struct TurnEnd {
    transcript: Option<String>,
    pending: Vec<PendingCall>,
    ctx_items: Vec<CtxItem>,
}

impl TurnEnd {
    fn done() -> Self {
        Self {
            transcript: None,
            pending: Vec::new(),
            ctx_items: Vec::new(),
        }
    }
}

/// Mutable per-session configuration (voice, stt size, system prompt,
/// tools, turn detection, input codec). Snapshot-cloned at each turn
/// start so `session.update` mid-turn can only affect the next turn.
#[derive(Debug, Clone)]
struct SessionCfg {
    voice: String,
    stt_model: String,
    instructions: String,
    /// Function tools in CHAT shape (nested `function` object) - the
    /// dialect the local chat lane forwards verbatim.
    tools: Vec<Value>,
    /// `tool_choice` passthrough (`auto`/`none`/`required`/named fn).
    tool_choice: Option<Value>,
    /// Server-side voice-activity detection. `None` (the default) keeps
    /// the client-driven contract: the client commits the buffer.
    turn_detection: Option<ServerVad>,
    /// How appended audio bytes are encoded before they reach the
    /// buffer. The buffer itself is always PCM16LE after decode.
    input_audio_format: InputAudioFormat,
    /// Optional denoise stage applied to appended audio before it
    /// reaches the buffer and the VAD. `None` (the default) keeps the
    /// raw client bytes.
    noise_reduction: Option<NoiseReduction>,
    /// MCP selector (`"all"` | configured server name | `"none"`), the
    /// realtime mirror of the chat lane's `mcp` request field. Resolved
    /// into injected `mcp__<server>__<tool>` tools by the session loop
    /// (the registry owns spawning and execution); turns auto-execute
    /// those calls server-side so the client never round-trips them.
    mcp: Option<String>,
}

/// `turn_detection: {"type": "server_vad", ...}` - the `OpenAI` knob
/// set the gateway understands. Every field carries the `OpenAI`
/// default so a bare `{"type": "server_vad"}` behaves like theirs.
#[derive(Debug, Clone, PartialEq)]
struct ServerVad {
    /// 0.0..=1.0 voice-activity gate (see `vad_rms_gate` for the energy
    /// mapping).
    threshold: f64,
    /// Audio kept before the speech onset so word onsets survive the
    /// gate (the VAD can only notice speech after it started).
    prefix_padding_ms: u32,
    /// Silence that must follow speech before the utterance commits.
    silence_duration_ms: u32,
    /// Start a response automatically when the utterance commits.
    create_response: bool,
    /// A speech onset during a running response cancels it (barge-in).
    interrupt_response: bool,
}

impl Default for ServerVad {
    fn default() -> Self {
        Self {
            threshold: 0.5,
            prefix_padding_ms: 300,
            silence_duration_ms: 500,
            create_response: true,
            interrupt_response: true,
        }
    }
}

/// The audio wire codec for `input_audio_buffer.append` payloads.
/// Telephony clients send G.711; the gateway decodes to PCM16 so the
/// rest of the pipeline (buffer, whisper, caps) never sees a codec.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum InputAudioFormat {
    #[default]
    Pcm16,
    G711Ulaw,
    G711Alaw,
}

impl InputAudioFormat {
    fn from_str(s: &str) -> Option<Self> {
        match s {
            "pcm16" => Some(Self::Pcm16),
            "g711_ulaw" => Some(Self::G711Ulaw),
            "g711_alaw" => Some(Self::G711Alaw),
            _ => None,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Pcm16 => "pcm16",
            Self::G711Ulaw => "g711_ulaw",
            Self::G711Alaw => "g711_alaw",
        }
    }
}

/// `input_audio_noise_reduction: {"type": "near_field"|"far_field"}` - the
/// `OpenAI` knob both profiles of which run the same filter here (an
/// upstream distinction this gateway does not model; the capabilities
/// menu says so).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NoiseReduction {
    NearField,
    FarField,
}

impl NoiseReduction {
    fn from_str(s: &str) -> Option<Self> {
        match s {
            "near_field" => Some(Self::NearField),
            "far_field" => Some(Self::FarField),
            _ => None,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::NearField => "near_field",
            Self::FarField => "far_field",
        }
    }
}

/// Session-domain frames the noise filter resamples up in one call
/// (480 frames at 24 kHz = 20 ms; the denoiser then sees two 10 ms
/// frames at 48 kHz).
const NOISE_UP_CHUNK: usize = 480;
/// Denoiser-domain frames the noise filter resamples down in one call
/// (960 frames at 48 kHz = 20 ms).
const NOISE_DOWN_CHUNK: usize = 960;

/// Streaming denoiser for one realtime session: session PCM16 (24 kHz
/// mono) is resampled to 48 kHz, run through the RNNoise-lineage model
/// (`nnnoiseless` - pure Rust, model embedded, BSD-3-Clause), and
/// resampled back. Measured broadband-noise attenuation is 4-7 dB
/// (realization-dependent - quasi-periodic noise partially passes).
/// Output transiently lags input by the resampler delay
/// plus one frame, which a session stream tolerates. Only sessions that
/// set `input_audio_noise_reduction` ever construct one.
struct NoiseFilter {
    /// 24 kHz -> 48 kHz, fixed `NOISE_UP_CHUNK`-frame input chunks.
    up: Fft<f32>,
    /// 48 kHz -> 24 kHz, fixed `NOISE_DOWN_CHUNK`-frame input chunks.
    down: Fft<f32>,
    denoise: Box<nnnoiseless::DenoiseState<'static>>,
    /// Session samples (i16-scale f32) waiting for a full up-chunk.
    in_24k: Vec<f32>,
    /// 48 kHz samples waiting for a full 480-frame denoise pass.
    mid_48k: Vec<f32>,
    /// Denoised 48 kHz samples waiting for a full down-chunk.
    out_48k: Vec<f32>,
    /// Down-resampled session samples not yet emitted as PCM16.
    out_24k: Vec<f32>,
    /// 48 kHz frames still inside the model's convergence window: the
    /// denoiser's suppression ramps in over its first frames, so those
    /// frames are held back (the model consumes the real audio and
    /// settles on it) and re-filtered once the window closes. The stream
    /// lags 200 ms once per filter, not per utterance; no audio is
    /// dropped and nothing unfiltered is ever emitted.
    warmup_frames: u32,
    /// Raw 48 kHz frames accumulated during the convergence window,
    /// replayed through the settled model when the window closes.
    warmup_stash: Vec<f32>,
}

impl NoiseFilter {
    fn new() -> Self {
        // Fixed-rate mono resamplers with static chunk sizes: the only
        // fallible inputs are compile-time constants, so a failure here
        // is a bug, not session state.
        let up = Fft::new(24_000, 48_000, NOISE_UP_CHUNK, 1, FixedSync::Input)
            .expect("rubato up-resampler with constant parameters");
        let down = Fft::new(48_000, 24_000, NOISE_DOWN_CHUNK, 1, FixedSync::Input)
            .expect("rubato down-resampler with constant parameters");
        Self {
            up,
            down,
            denoise: nnnoiseless::DenoiseState::new(),
            in_24k: Vec::new(),
            mid_48k: Vec::new(),
            out_48k: Vec::new(),
            out_24k: Vec::new(),
            warmup_frames: 20,
            warmup_stash: Vec::new(),
        }
    }

    /// Denoises a chunk of session PCM16LE audio. Whatever the filter's
    /// internal framing leaves unconsumed stays buffered for the next
    /// call, so a session's stream stays continuous across appends.
    fn process(&mut self, pcm: &[u8]) -> Vec<u8> {
        // Stage 0 - wire bytes to session-rate samples (i16 scale: the
        // denoiser is trained on 16-bit-scaled floats, not [-1, 1]).
        self.in_24k.extend(
            pcm.as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32::from(i16::from_le_bytes(*c))),
        );

        // Stage 1 - every full 20 ms of session audio becomes 48 kHz.
        while self.in_24k.len() >= NOISE_UP_CHUNK {
            let chunk: Vec<f32> = self.in_24k.drain(..NOISE_UP_CHUNK).collect();
            let input = InterleavedOwned::new_from(chunk, 1, NOISE_UP_CHUNK)
                .expect("input buffer length matches its chunk");
            let mut output = InterleavedOwned::new(0.0, 1, self.up.output_frames_max());
            let (_, out_frames) = self
                .up
                .process_into_buffer(&input, &mut output, None)
                .expect("rubato processing a full fixed chunk");
            let mut frame = vec![0.0_f32; out_frames];
            output.copy_from_channel_to_slice(0, 0, &mut frame);
            self.mid_48k.extend(frame);
        }

        // Stage 2 - the denoiser eats 480-frame (10 ms) 48 kHz blocks.
        while self.mid_48k.len() >= nnnoiseless::DenoiseState::FRAME_SIZE {
            let mut denoised = [0.0_f32; nnnoiseless::DenoiseState::FRAME_SIZE];
            let start = nnnoiseless::DenoiseState::FRAME_SIZE;
            let input: Vec<f32> = self.mid_48k.drain(..start).collect();
            self.denoise.process_frame(&mut denoised, &input);
            if self.warmup_frames > 0 {
                // Convergence window: the model consumes the REAL frame
                // (it settles on session statistics, not zeros), but its
                // still-ramping output cannot be emitted yet. Hold the
                // raw frame back; once the window closes the held audio
                // is re-processed through the settled model and emitted
                // in order. The stream lags 200 ms once per filter; no
                // audio is dropped and the VAD never sees unfiltered
                // bytes.
                self.warmup_frames -= 1;
                self.warmup_stash.extend_from_slice(&input);
                continue;
            }
            self.out_48k.extend(denoised);
        }

        // Warm-up just closed: replay the held frames through the now
        // settled model so the session's opening audio is delivered
        // filtered, in order, with nothing lost.
        if self.warmup_frames == 0 && !self.warmup_stash.is_empty() {
            let held: Vec<f32> = std::mem::take(&mut self.warmup_stash);
            for frame in held.chunks(nnnoiseless::DenoiseState::FRAME_SIZE) {
                if frame.len() < nnnoiseless::DenoiseState::FRAME_SIZE {
                    // The stash only ever holds whole frames, but a short
                    // tail must not panic a chassis this deep in a stream.
                    break;
                }
                let mut denoised = [0.0_f32; nnnoiseless::DenoiseState::FRAME_SIZE];
                self.denoise.process_frame(&mut denoised, frame);
                self.out_48k.extend(denoised);
            }
        }

        // Stage 3 - every full 20 ms of denoised audio goes back to 24 kHz.
        while self.out_48k.len() >= NOISE_DOWN_CHUNK {
            let chunk: Vec<f32> = self.out_48k.drain(..NOISE_DOWN_CHUNK).collect();
            let input = InterleavedOwned::new_from(chunk, 1, NOISE_DOWN_CHUNK)
                .expect("input buffer length matches its chunk");
            let mut output = InterleavedOwned::new(0.0, 1, self.down.output_frames_max());
            let (_, out_frames) = self
                .down
                .process_into_buffer(&input, &mut output, None)
                .expect("rubato processing a full fixed chunk");
            let mut frame = vec![0.0_f32; out_frames];
            output.copy_from_channel_to_slice(0, 0, &mut frame);
            self.out_24k.extend(frame);
        }

        // Stage 4 - session-rate samples back to wire bytes.
        let mut out = Vec::with_capacity(self.out_24k.len().saturating_mul(2));
        for sample in self.out_24k.drain(..) {
            // Clamp first, so the narrowing cast can never wrap.
            #[allow(clippy::cast_possible_truncation)]
            let value = sample.clamp(-32_768.0, 32_767.0) as i16;
            out.extend_from_slice(&value.to_le_bytes());
        }
        out
    }
}

/// Applies the session noise filter to decoded audio. Without
/// `input_audio_noise_reduction` the bytes pass through untouched - the
/// common path stays free.
fn filter_noise(noise: &mut Option<NoiseFilter>, decoded: Vec<u8>) -> Vec<u8> {
    match noise {
        Some(filter) => filter.process(&decoded),
        None => decoded,
    }
}

impl SessionCfg {
    fn new(voice: String, stt_model: String) -> Self {
        Self {
            voice,
            stt_model,
            instructions: String::new(),
            tools: Vec::new(),
            tool_choice: None,
            turn_detection: None,
            input_audio_format: InputAudioFormat::Pcm16,
            noise_reduction: None,
            mcp: None,
        }
    }
}

/// The session object echoed by `session.created` / `session.updated`.
fn session_obj(cfg: &SessionCfg) -> Value {
    json!({
        "voice": cfg.voice,
        "stt_model": cfg.stt_model,
        "instructions": cfg.instructions,
        "tools": cfg.tools,
        "tool_choice": cfg.tool_choice,
        "turn_detection": match &cfg.turn_detection {
            None => Value::Null,
            Some(vad) => json!({
                "type": "server_vad",
                "threshold": vad.threshold,
                "prefix_padding_ms": vad.prefix_padding_ms,
                "silence_duration_ms": vad.silence_duration_ms,
                "create_response": vad.create_response,
                "interrupt_response": vad.interrupt_response,
            }),
        },
        "input_audio_format": cfg.input_audio_format.as_str(),
        "input_audio_noise_reduction": match cfg.noise_reduction {
            None => Value::Null,
            Some(profile) => json!({"type": profile.as_str()}),
        },
        "mcp": match &cfg.mcp {
            None => Value::Null,
            Some(sel) => json!(sel),
        },
    })
}

/// Gateway-derived menu for the realtime voice socket - the same honesty
/// contract as `/v1/audio/capabilities`: what a session accepts, what it
/// never does, and where it departs from `OpenAI`'s Realtime API. Static
/// by construction (no state); embedded as the `realtime` section of
/// `/v1/audio/capabilities` and served at `/v1/realtime/capabilities`.
#[must_use]
pub fn realtime_capabilities() -> Value {
    json!({
        "endpoint": "/v1/realtime",
        "transport": "websocket",
        "query": ["model", "voice", "stt_model"],
        "input_audio_format": {
            "accepted": ["pcm16", "g711_ulaw", "g711_alaw"],
            "sample_rate_hz": PCM_SAMPLE_RATE,
            "channels": 1,
        },
        "input_audio_noise_reduction": {
            "accepted": [null, "near_field", "far_field"],
            "engine": "rnnoise port (nnnoiseless, BSD-3-Clause) at 48 kHz via \
                       rubato FFT resampling; near_field and far_field run the \
                       same filter",
            "attenuation": "measured 4-7 dB on broadband noise (realization-dependent)",
            "warmup_ms": "the stream lags 200 ms once while the model \
                          settles - the held-back audio is re-filtered and \
                          delivered, never dropped or passed raw",
            "latency_ms": "a few tens of milliseconds (resampler delay + one frame)",
        },
        "turn_detection": {
            "accepted": [null, "server_vad"],
            "default": null,
            "knobs": ["threshold", "prefix_padding_ms", "silence_duration_ms",
                       "create_response", "interrupt_response"],
            "engine": "energy gate (RMS + hysteresis) on 20 ms frames - not a neural model",
        },
        "cancel": "between pipeline stages (transcribe -> chat -> synthesize) and per audio \
                   chunk while synthesis streams - a mid-TTS cancel stops further deltas and \
                   emits response.cancelled",
        "output_audio_buffer": {
            "clear": true,
            "effect": "stops further audio deltas at the next chunk boundary (no \
                       server-side playback queue)",
        },
        "context": { "max_items": CHAT_CTX_MAX_ITEMS, "max_chars": CHAT_CTX_MAX_CHARS },
        "tools": { "types": ["function"], "max_count": TOOLS_MAX_COUNT },
        "mcp": {
            "selector": "session.update session.mcp = \"all\" | a configured [[mcp]] server name | \"none\"",
            "namespacing": "mcp__<server>__<tool>",
            "execution": "gateway-executed against the live registry; the client observes \
                          the function-call events but never provides the outputs (bounded \
                          by the round ceiling)",
            "round_ceiling": REALTIME_MCP_MAX_ROUNDS,
        },
        "limits": {
            "session_max_secs": SESSION_MAX_SECS,
            "idle_timeout_secs": IDLE_TIMEOUT_SECS,
            "audio_buffer_cap_bytes": AUDIO_BUFFER_CAP_BYTES,
        },
        "deviations": [
            {
                "surface": "/v1/realtime",
                "field": "turn_detection",
                "openai": "server_vad by default; semantic_vad available",
                "blazar": "null (client commits) or server_vad - an energy gate, not a \
                           neural model; threshold maps onto -45..-15 dBFS; semantic_vad is \
                           taught and refused; idle_timeout_ms is not honored (the session \
                           idle timeout governs)",
                "reason": "the gateway runs a local energy detector, not a learned model",
            },
            {
                "surface": "/v1/realtime",
                "field": "input_audio_noise_reduction",
                "openai": "near_field | far_field",
                "blazar": "honored - both profiles run the same rnnoise filter \
                           (nnnoiseless, BSD-3-Clause) at 48 kHz via rubato FFT \
                           resampling, adding a few tens of milliseconds of latency \
                           and a one-off 200 ms warm-up (the held-back audio is \
                           re-filtered once the model settles: nothing dropped, \
                           nothing passed raw, the stream lags 200 ms once); \
                           measured attenuation is 4-7 dB on broadband noise, so \
                           a marginal noise realization can still raise a \
                           server_vad event",
                "reason": "one embedded local model serves both profiles; the \
                           upstream near/far distinction is not modelled",
            },
            {
                "surface": "/v1/realtime",
                "field": "session.update keys",
                "openai": "a wide typed set (modalities, truncation, input_audio_transcription, \
                           tools of type mcp)",
                "blazar": "voice, stt_model, instructions, tools (function), tool_choice, \
                           turn_detection, input_audio_format, input_audio_noise_reduction, \
                           mcp; unknown keys are ignored. OpenAI's inline tools of type mcp \
                           are not taken - point the session mcp selector at a configured \
                           [[mcp]] server instead",
                "reason": "the session config is a fixed set of validated fields; MCP rides \
                           the gateway's own registry, not per-tool server declarations",
            },
        ],
    })
}

/// GET /v1/realtime/capabilities - the socket's gateway-derived menu.
/// Read-only: boots nothing, opens no socket.
pub async fn realtime_capabilities_handler() -> Response {
    let body = realtime_capabilities();
    Response::builder()
        .status(StatusCode::OK)
        .header(axum::http::header::CONTENT_TYPE, "application/json")
        .body(axum::body::Body::from(
            serde_json::to_vec(&body).unwrap_or_default(),
        ))
        .unwrap_or_else(|_| crate::proxy::openai_error(500, "response build"))
}

/// Convert one realtime tool (flat: `type`/`name`/`description`/
/// `parameters`) into the chat dialect (nested `function` object).
/// Non-function tools are rejected - the local chat lane speaks
/// `type:"function"` only.
fn tool_to_chat_shape(tool: &Value) -> Result<Value, String> {
    if tool.get("type").and_then(Value::as_str) != Some("function") {
        return Err(format!(
            "tool type '{}' is not supported - this lane forwards type:\"function\" tools only",
            tool.get("type").and_then(Value::as_str).unwrap_or("?")
        ));
    }
    let name = tool
        .get("name")
        .and_then(Value::as_str)
        .filter(|n| !n.trim().is_empty())
        .ok_or("function tool needs a non-empty `name`")?;
    let mut function = json!({"name": name});
    if let Some(d) = tool.get("description") {
        match d.as_str() {
            Some(s) => function["description"] = json!(s),
            None => return Err("`description` must be a string".into()),
        }
    }
    if let Some(p) = tool.get("parameters") {
        if !p.is_object() {
            return Err("`parameters` must be a JSON object (JSON-schema shape)".into());
        }
        function["parameters"] = p.clone();
    }
    Ok(json!({"type": "function", "function": function}))
}

/// Validate a `session.update` `tools` array: bounded count and size,
/// every entry converted to chat shape up front so turn time just
/// attaches the array.
fn validate_tools(raw: &Value) -> Result<Vec<Value>, String> {
    let arr = raw
        .as_array()
        .ok_or_else(|| "`tools` must be an array of function tool objects".to_string())?;
    if arr.len() > TOOLS_MAX_COUNT {
        return Err(format!(
            "`tools` holds {} entries - the session ceiling is {TOOLS_MAX_COUNT}",
            arr.len()
        ));
    }
    let mut out = Vec::with_capacity(arr.len());
    for tool in arr {
        out.push(tool_to_chat_shape(tool)?);
    }
    let serialized = serde_json::to_string(&out).unwrap_or_default();
    if serialized.len() > TOOLS_MAX_BYTES {
        return Err(format!(
            "serialized `tools` exceed {TOOLS_MAX_BYTES} bytes - trim descriptions/schemas"
        ));
    }
    Ok(out)
}

/// Validate `tool_choice`: null clears it; the three string modes and
/// the named-function object pass through; anything else is taught.
fn validate_tool_choice(raw: &Value) -> Result<Option<Value>, String> {
    match raw {
        Value::Null => Ok(None),
        Value::String(s)
            if matches!(s.as_str(), "auto" | "none" | "required") =>
        {
            Ok(Some(json!(s)))
        }
        Value::Object(_) if {
            raw.get("type").and_then(Value::as_str) == Some("function")
                && raw
                    .get("name")
                    .and_then(Value::as_str)
                    .is_some_and(|n| !n.trim().is_empty())
        } =>
        {
            Ok(Some(raw.clone()))
        }
        _ => Err(
            "`tool_choice` must be \"auto\" | \"none\" | \"required\" | {\"type\":\"function\",\"name\":...} | null"
                .into(),
        ),
    }
}

/// One MCP catalog tool in chat shape, namespaced so it can never
/// collide with caller-provided function tools (the chat lane's
/// contract, carried into the realtime session).
fn mcp_chat_tool(t: &crate::mcp::McpTool) -> Value {
    json!({
        "type": "function",
        "function": {
            "name": format!("{}{}__{}", crate::mcp::MCP_TOOL_PREFIX, t.server, t.name),
            "description": t.description,
            "parameters": t.input_schema,
        },
    })
}

/// Resolve the session's MCP selector against the live registry and
/// refresh the injected `mcp__` tools in place: old injected entries are
/// dropped first so a selector swap replaces rather than stacks. `none`
/// and `null` leave the session MCP-free. Called from the async session
/// loop (`apply_session_update` only validates the shape).
async fn resolve_session_mcp(
    mcp: &crate::mcp::Registry,
    cfg: &mut SessionCfg,
) -> Result<(), String> {
    let Some(sel) = cfg.mcp.as_deref().filter(|s| *s != "none") else {
        cfg.tools.retain(|t| {
            t.pointer("/function/name")
                .and_then(Value::as_str)
                .is_none_or(|n| !n.starts_with(crate::mcp::MCP_TOOL_PREFIX))
        });
        return Ok(());
    };
    let configured = mcp.configured_names();
    let names = match sel {
        "all" => configured.clone(),
        name => {
            if !configured.iter().any(|c| c == name) {
                return Err(format!(
                    "mcp server '{name}' is not configured (configured: {})",
                    if configured.is_empty() {
                        "none".to_string()
                    } else {
                        configured.join(", ")
                    }
                ));
            }
            vec![name.to_string()]
        }
    };
    let catalog = mcp
        .catalog_scoped(names)
        .await
        .map_err(|e| format!("mcp catalog unavailable: {e}"))?;
    let injected: Vec<Value> = catalog.iter().map(mcp_chat_tool).collect();
    let kept: Vec<Value> = cfg
        .tools
        .iter()
        .filter(|t| {
            t.pointer("/function/name")
                .and_then(Value::as_str)
                .is_none_or(|n| !n.starts_with(crate::mcp::MCP_TOOL_PREFIX))
        })
        .cloned()
        .collect();
    if kept.len() + injected.len() > TOOLS_MAX_COUNT {
        return Err(format!(
            "`tools` would hold {} entries - the session ceiling is {TOOLS_MAX_COUNT}",
            kept.len() + injected.len()
        ));
    }
    let mut tools = kept;
    tools.extend(injected);
    let serialized = serde_json::to_string(&tools).unwrap_or_default();
    if serialized.len() > TOOLS_MAX_BYTES {
        return Err(format!(
            "serialized `tools` exceed {TOOLS_MAX_BYTES} bytes - trim descriptions/schemas"
        ));
    }
    cfg.tools = tools;
    Ok(())
}

/// Split a namespaced MCP tool call (`mcp__<server>__<tool>`) into its
/// server and tool parts. Plain function calls return `None`.
fn split_mcp_call(name: &str) -> Option<(&str, &str)> {
    let rest = name.strip_prefix(crate::mcp::MCP_TOOL_PREFIX)?;
    let (server, tool) = rest.split_once("__")?;
    if server.is_empty() || tool.is_empty() {
        return None;
    }
    Some((server, tool))
}

/// Apply a `session.update` payload to the config; returns the session
/// object to echo back in `session.updated`. Unknown session keys are
/// tolerated and ignored (`OpenAI` clients send many we do not consume);
/// known keys are validated.
fn apply_session_update(cfg: &mut SessionCfg, ev: &Value) -> Result<Value, String> {
    let Some(session) = ev.get("session") else {
        return Err("session.update needs a `session` object".into());
    };
    if let Some(v) = session.get("voice") {
        match v.as_str() {
            Some(s) if !s.trim().is_empty() => cfg.voice = s.trim().to_string(),
            _ => return Err("`voice` must be a non-empty string".into()),
        }
    }
    if let Some(m) = session.get("stt_model") {
        match m.as_str() {
            Some(s) if !s.trim().is_empty() => cfg.stt_model = s.trim().to_string(),
            _ => return Err("`stt_model` must be a non-empty string".into()),
        }
    }
    if let Some(i) = session.get("instructions") {
        match i.as_str() {
            Some(s) => cfg.instructions = s.to_string(),
            None => return Err("`instructions` must be a string".into()),
        }
    }
    if let Some(t) = session.get("tools") {
        cfg.tools = validate_tools(t)?;
    }
    if let Some(tc) = session.get("tool_choice") {
        cfg.tool_choice = validate_tool_choice(tc)?;
    }
    if let Some(td) = session.get("turn_detection") {
        cfg.turn_detection = parse_turn_detection(td)?;
    }
    if let Some(fmt) = session.get("input_audio_format") {
        match fmt.as_str().and_then(InputAudioFormat::from_str) {
            Some(f) => cfg.input_audio_format = f,
            None => {
                return Err(
                    "`input_audio_format` must be one of pcm16, g711_ulaw, g711_alaw".into(),
                );
            }
        }
    }
    if let Some(nr) = session.get("input_audio_noise_reduction") {
        cfg.noise_reduction = parse_noise_reduction(nr)?;
    }
    if let Some(m) = session.get("mcp") {
        match m.as_str() {
            Some(s) if !s.trim().is_empty() => cfg.mcp = Some(s.trim().to_string()),
            _ if m.is_null() => cfg.mcp = None,
            _ => {
                return Err(
                    "`mcp` must be \"all\" | a configured mcp server name | \"none\" | null".into(),
                );
            }
        }
    }
    Ok(session_obj(cfg))
}

/// Parse an `input_audio_noise_reduction` session value. `null` turns
/// the stage off; `{"type": "near_field"|"far_field"}` turns it on (both
/// profiles run the same filter here); anything else is taught.
fn parse_noise_reduction(nr: &Value) -> Result<Option<NoiseReduction>, String> {
    if nr.is_null() {
        return Ok(None);
    }
    let profile = nr
        .get("type")
        .and_then(Value::as_str)
        .and_then(NoiseReduction::from_str)
        .ok_or_else(|| {
            "`input_audio_noise_reduction` must be null or an object like \
             {\"type\": \"near_field\"}"
                .to_string()
        })?;
    Ok(Some(profile))
}

/// Parse a `turn_detection` session value. `null` returns to the
/// client-driven contract; `{"type": "server_vad", ...}` takes the
/// `OpenAI` knobs (each optional, each defaulting to the `OpenAI`
/// value); anything else is taught rather than ignored - a client
/// asking for `semantic_vad` must hear that it is not on offer.
fn parse_turn_detection(td: &Value) -> Result<Option<ServerVad>, String> {
    if td.is_null() {
        return Ok(None);
    }
    let Some(obj) = td.as_object() else {
        return Err("`turn_detection` must be null or a server_vad object".into());
    };
    let ty = obj.get("type").and_then(Value::as_str).unwrap_or_default();
    if ty != "server_vad" {
        return Err(format!(
            "turn_detection type '{ty}' is not supported - this lane offers null (client-driven) \
             or server_vad (gateway voice-activity detection)"
        ));
    }
    let mut vad = ServerVad::default();
    if let Some(v) = obj.get("threshold") {
        match v.as_f64() {
            Some(t) if (0.0..=1.0).contains(&t) => vad.threshold = t,
            _ => return Err("`threshold` must be a number in 0.0..=1.0".into()),
        }
    }
    if let Some(v) = obj.get("prefix_padding_ms") {
        match v.as_u64() {
            Some(n) if n <= 10_000 => vad.prefix_padding_ms = u32::try_from(n).unwrap_or(0),
            _ => {
                return Err(
                    "`prefix_padding_ms` must be a non-negative integer of milliseconds".into(),
                );
            }
        }
    }
    if let Some(v) = obj.get("silence_duration_ms") {
        match v.as_u64() {
            Some(n) if n <= 10_000 => vad.silence_duration_ms = u32::try_from(n).unwrap_or(0),
            _ => {
                return Err(
                    "`silence_duration_ms` must be a non-negative integer of milliseconds".into(),
                );
            }
        }
    }
    if let Some(v) = obj.get("create_response") {
        match v.as_bool() {
            Some(b) => vad.create_response = b,
            None => return Err("`create_response` must be a boolean".into()),
        }
    }
    if let Some(v) = obj.get("interrupt_response") {
        match v.as_bool() {
            Some(b) => vad.interrupt_response = b,
            None => return Err("`interrupt_response` must be a boolean".into()),
        }
    }
    Ok(Some(vad))
}

/// Extract `(role, text)` from a `conversation.item.create` message item.
/// Only text messages are consumable by the local chat lane directly;
/// tool items have their own intake (`item_tool_output` /
/// `item_client_tool_call`).
fn item_text(item: &Value) -> Result<(String, String), String> {
    let role = item.get("role").and_then(Value::as_str).unwrap_or("user");
    let content = item.pointer("/content/0").ok_or(
        "item needs content[0] with type \"text\" (the local chat lane consumes text context only)",
    )?;
    // OpenAI realtime clients label conversation text `input_text`; the
    // local chat lane has always taken plain `text`. Accept both so a
    // drop-in client works unchanged.
    let ok_types = ["text", "input_text"];
    if content
        .get("type")
        .and_then(Value::as_str)
        .is_none_or(|t| !ok_types.contains(&t))
    {
        return Err(format!(
            "item content type '{}' is not supported - this lane consumes text context only",
            content.get("type").and_then(Value::as_str).unwrap_or("?")
        ));
    }
    let text = content
        .get("text")
        .and_then(Value::as_str)
        .ok_or("text content needs a `text` field")?;
    Ok((role.to_string(), text.to_string()))
}

/// Parse a `function_call_output` item: `call_id` names the call being
/// answered, `output` is a string or any JSON value (serialized to text
/// so the chat lane's `role:"tool"` content stays a plain string).
fn item_tool_output(item: &Value) -> Result<CtxItem, String> {
    let call_id = item
        .get("call_id")
        .and_then(Value::as_str)
        .filter(|c| !c.trim().is_empty())
        .ok_or("function_call_output needs a non-empty `call_id`")?;
    let content = match item.get("output") {
        Some(Value::String(s)) => s.clone(),
        Some(v @ (Value::Object(_) | Value::Array(_))) => {
            serde_json::to_string(v).unwrap_or_else(|_| v.to_string())
        }
        Some(Value::Number(n)) => n.to_string(),
        Some(Value::Bool(b)) => b.to_string(),
        Some(Value::Null) | None => {
            return Err(
                "function_call_output needs an `output` field (string or JSON value)".into(),
            );
        }
    };
    Ok(CtxItem::ToolOutput {
        call_id: call_id.to_string(),
        content,
    })
}

/// Parse a client-authored `function_call` item (history replay or a
/// harness injecting a call the model never made).
fn item_client_tool_call(item: &Value) -> Result<CtxItem, String> {
    let call_id = item
        .get("call_id")
        .and_then(Value::as_str)
        .filter(|c| !c.trim().is_empty())
        .ok_or("function_call item needs a non-empty `call_id`")?;
    let name = item
        .get("name")
        .and_then(Value::as_str)
        .filter(|n| !n.trim().is_empty())
        .ok_or("function_call item needs a non-empty `name`")?;
    let arguments = item
        .get("arguments")
        .and_then(Value::as_str)
        .unwrap_or("{}")
        .to_string();
    Ok(CtxItem::ToolCall {
        call_id: call_id.to_string(),
        name: name.to_string(),
        arguments,
    })
}

/// Push one item into the conversation context, enforcing both caps by
/// evicting oldest-first.
fn ctx_push(ctx: &mut Vec<CtxItem>, item: CtxItem) {
    ctx.push(item);
    let mut chars: usize = ctx.iter().map(CtxItem::chars).sum();
    while (ctx.len() > CHAT_CTX_MAX_ITEMS || chars > CHAT_CTX_MAX_CHARS) && !ctx.is_empty() {
        chars = chars.saturating_sub(ctx[0].chars());
        ctx.remove(0);
    }
}

/// Build the chat-completion `messages` array: optional system
/// instructions, remembered context items (text, tool calls, tool
/// outputs in chat dialect), then - for voice turns - the live
/// transcript as the final user message. Continuation turns pass
/// `None` and end on whatever the context holds.
fn ctx_messages(cfg: &SessionCfg, ctx: &[CtxItem], transcript: Option<&str>) -> Value {
    let mut messages = Vec::with_capacity(ctx.len() + 2);
    if !cfg.instructions.trim().is_empty() {
        messages.push(json!({"role": "system", "content": cfg.instructions}));
    }
    for item in ctx {
        match item {
            CtxItem::Text { role, text } => messages.push(json!({"role": role, "content": text})),
            CtxItem::ToolCall {
                call_id,
                name,
                arguments,
            } => messages.push(json!({
                "role": "assistant",
                "content": Value::Null,
                "tool_calls": [{
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                }],
            })),
            CtxItem::ToolOutput { call_id, content } => messages.push(json!({
                "role": "tool",
                "tool_call_id": call_id,
                "content": content,
            })),
        }
    }
    if let Some(t) = transcript {
        messages.push(json!({"role": "user", "content": t}));
    }
    Value::Array(messages)
}

/// `GET /v1/realtime?model=...` - upgrade, then run the session loop.
#[allow(clippy::too_many_lines, clippy::implicit_hasher)] // one cohesive upgrade path; bind_remote precedent
pub async fn realtime_session(
    State(state): State<Arc<AppState>>,
    key_ext: Option<Extension<crate::keys::KeyCtx>>,
    Query(params): Query<HashMap<String, String>>,
    ws: WebSocketUpgrade,
) -> Response {
    let Some(model) = params.get("model").cloned() else {
        return crate::proxy::openai_error(
            400,
            "missing ?model= - the realtime lane needs the chat model id as a query \
             parameter (e.g. /v1/realtime?model=qwen3-0.6b:q4_0)",
        );
    };
    let voice = params
        .get("voice")
        .cloned()
        .unwrap_or_else(|| DEFAULT_VOICE.into());
    let stt_model = params
        .get("stt_model")
        .cloned()
        .unwrap_or_else(|| "whisper-1".into());
    let key = key_ext.map(|axum::Extension(k)| k);
    ws.on_upgrade(move |socket| run_session(socket, state, model, voice, stt_model, key))
}
/// Emit one JSON text frame; failures (client gone) are quietly the end
/// of the session - the read loop notices the closed socket next. The
/// sink is shared between the turn future and the event loop, so it
/// rides an async mutex (short sends; held only per frame).
type WsSink = Arc<tokio::sync::Mutex<SplitSink<WebSocket, Message>>>;

async fn send_json(sink: &WsSink, v: &Value) {
    let mut guard = sink.lock().await;
    let _ = guard
        .send(Message::Text(
            serde_json::to_string(v).unwrap_or_default().into(),
        ))
        .await;
}

/// Close the shared sink (session teardown paths).
async fn sink_close(sink: &WsSink) {
    let _ = sink.lock().await.close().await;
}

fn error_event(etype: &str, message: &str) -> Value {
    json!({"type": "error", "error": {"type": etype, "message": message}})
}

/// Wrap raw PCM16LE mono bytes in a 44-byte RIFF/WAV header so the
/// whisper lane receives a container it accepts.
fn wav_wrap(pcm: &[u8]) -> Vec<u8> {
    let data_len = u32::try_from(pcm.len()).unwrap_or(u32::MAX);
    let byte_rate = PCM_SAMPLE_RATE * 2; // 16-bit mono
    let mut out = Vec::with_capacity(44 + pcm.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&36u32.saturating_add(data_len).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes()); // fmt chunk size
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&PCM_SAMPLE_RATE.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(pcm);
    out
}

/// Build the multipart body the whisper handler expects (file part with a
/// filename, model as a plain field).
fn transcription_multipart(wav: &[u8], stt_model: &str) -> (String, Vec<u8>) {
    let boundary = "blazarRealtimeAudio7f3b";
    let mut body = Vec::with_capacity(wav.len() + 256);
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{stt_model}\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; \
             filename=\"utterance.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(wav);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    (format!("multipart/form-data; boundary={boundary}"), body)
}

/// Extract the assistant text from an `OpenAI` chat-completion body.
fn reply_text(chat: &Value) -> String {
    chat.pointer("/choices/0/message/content")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string()
}

/// Extract well-formed function calls from a chat-completion body.
/// Entries missing an id or a function name are skipped (malformed
/// child output must not corrupt the calling loop); an absent array is
/// simply "no calls".
fn reply_tool_calls(chat: &Value) -> Vec<PendingCall> {
    chat.pointer("/choices/0/message/tool_calls")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|c| {
                    let call_id = c.get("id")?.as_str()?.to_string();
                    let name = c.pointer("/function/name")?.as_str()?.to_string();
                    let arguments = c
                        .pointer("/function/arguments")
                        .and_then(Value::as_str)
                        .unwrap_or("{}")
                        .to_string();
                    Some(PendingCall {
                        call_id,
                        name,
                        arguments,
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Emit the function-call event triad for one tool round: per call
/// `response.output_item.added` + `response.function_call_arguments.done`,
/// then one `response.done` whose `response.output` carries every
/// `function_call` item. Returns the emitted items (for callers that need
/// the shapes downstream).
async fn emit_tool_round(socket: &WsSink, calls: &[PendingCall], seq: &mut u64) -> Vec<Value> {
    let mut items = Vec::with_capacity(calls.len());
    for (i, c) in calls.iter().enumerate() {
        *seq += 1;
        let item = json!({
            "id": format!("fc_{seq}"),
            "type": "function_call",
            "call_id": c.call_id,
            "name": c.name,
            "arguments": c.arguments,
        });
        send_json(
            socket,
            &json!({
                "type": "response.output_item.added",
                "output_index": i,
                "item": item,
            }),
        )
        .await;
        send_json(
            socket,
            &json!({
                "type": "response.function_call_arguments.done",
                "call_id": c.call_id,
                "name": c.name,
                "arguments": c.arguments,
            }),
        )
        .await;
        items.push(item);
    }
    send_json(
        socket,
        &json!({
            "type": "response.done",
            "response": {"id": crate::batch::short_id("resp"), "output": items},
        }),
    )
    .await;
    items
}

/// Terminal event for a completed text turn. The tool-call rounds emit
/// theirs inside `emit_tool_round`; the text path needs its own so a
/// client waiting for `response.done` (the `OpenAI` contract) does not
/// hang after the transcript and audio events. Emitted after the TTS
/// stage regardless of an `output_audio_buffer.clear` cut: the response
/// completed, only its audible tail was dropped.
async fn emit_response_done(socket: &WsSink, seq: &mut u64, text: &str) {
    *seq += 1;
    send_json(
        socket,
        &json!({
            "type": "response.done",
            "response": {
                "id": crate::batch::short_id("resp"),
                "output": [{
                    "id": format!("msg_{seq}"),
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "text", "text": text}],
                }],
            },
        }),
    )
    .await;
}

/// Call the gateway's own chat-completion lane (admission, queueing,
/// child routing) and drain it to `(status, body)`.
async fn chat_call(
    state: &Arc<AppState>,
    key: Option<&crate::keys::KeyCtx>,
    model: &str,
    cfg: &SessionCfg,
    messages: Value,
) -> (StatusCode, axum::body::Bytes) {
    let mut body = json!({
        "model": model,
        "messages": messages,
        "max_tokens": CHAT_MAX_TOKENS,
        "stream": false,
    });
    if !cfg.tools.is_empty() {
        body["tools"] = json!(cfg.tools);
        if let Some(tc) = &cfg.tool_choice {
            body["tool_choice"] = tc.clone();
        }
    }
    let chat_body = serde_json::to_vec(&body).unwrap_or_default();
    let mut headers = HeaderMap::new();
    headers.insert(
        axum::http::header::CONTENT_TYPE,
        axum::http::HeaderValue::from_static("application/json"),
    );
    let chat = crate::openai::openai_proxy(
        State(state.clone()),
        None,
        key.cloned().map(axum::Extension),
        Uri::from_static("/v1/chat/completions"),
        Method::POST,
        headers,
        axum::body::Bytes::from(chat_body),
    )
    .await;
    response_parts(chat).await
}

/// Ceiling on chat calls in one turn when the MCP loop drives the
/// continuation - mirrors the chat lane's legacy `MCP_MAX_ROUNDS`.
const REALTIME_MCP_MAX_ROUNDS: usize = 4;

/// Where the chat stage of a turn lands once the MCP loop has settled:
/// client-facing calls still awaiting outputs, the MCP exchange items to
/// persist, and the last chat reply when the loop settled on text.
struct ChatOutcome {
    pending: Vec<PendingCall>,
    ctx_items: Vec<CtxItem>,
    /// `(status, body, parsed)` of the final chat call - present when no
    /// client calls remain to be answered (the caller takes the text
    /// path with it); `None` when the turn ended cancelled or taught.
    final_chat: Option<(StatusCode, axum::body::Bytes, Value)>,
}

/// Run the chat stage with gateway-executed MCP calls: every tool round
/// is emitted to the client exactly like a client round (the calls are
/// observable), but `mcp__<server>__<tool>` calls are executed against
/// the live registry and their outputs fed straight into the next chat
/// call - the client never round-trips them (the chat lane's mediated
/// loop, carried into the voice session). Plain function calls return as
/// `pending` for the client to answer, unchanged.
#[allow(clippy::too_many_arguments)] // staged-pipeline plumbing
async fn chat_with_mcp_rounds(
    socket: &WsSink,
    state: &Arc<AppState>,
    key: Option<&crate::keys::KeyCtx>,
    model: &str,
    cfg: &SessionCfg,
    ctx: &[CtxItem],
    first: (StatusCode, axum::body::Bytes, Value),
    cancel: &AtomicBool,
    seq: &mut u64,
) -> ChatOutcome {
    let mut round = first;
    let mut rounds_left = REALTIME_MCP_MAX_ROUNDS;
    let mut pending_client: Vec<PendingCall> = Vec::new();
    let mut ctx_items: Vec<CtxItem> = Vec::new();
    loop {
        let calls = reply_tool_calls(&round.2);
        if calls.is_empty() {
            return ChatOutcome {
                pending: pending_client,
                ctx_items,
                final_chat: Some(round),
            };
        }
        if cancel.load(Ordering::Relaxed) {
            send_json(socket, &json!({"type": "response.cancelled"})).await;
            return ChatOutcome {
                pending: Vec::new(),
                ctx_items,
                final_chat: None,
            };
        }
        emit_tool_round(socket, &calls, seq).await;
        let (mcp_calls, client_calls): (Vec<_>, Vec<_>) = calls
            .into_iter()
            .partition(|c| split_mcp_call(&c.name).is_some());
        if mcp_calls.is_empty() {
            // A pure client round: the historical contract, untouched.
            pending_client = client_calls;
            return ChatOutcome {
                pending: pending_client,
                ctx_items,
                final_chat: None,
            };
        }
        for c in &mcp_calls {
            let (server, tool) = split_mcp_call(&c.name).unwrap_or_default();
            let args = serde_json::from_str::<Value>(&c.arguments).unwrap_or(json!({}));
            // Execute failures become the tool's output text (prefixed)
            // rather than a dead turn: the model reads why the call
            // failed, mirroring the chat lane's `isError` rendering.
            let output = match state.mcp.execute(server, tool, &args).await {
                Ok(text) => text,
                Err(e) => format!("mcp call failed: {e}"),
            };
            ctx_items.push(CtxItem::ToolCall {
                call_id: c.call_id.clone(),
                name: c.name.clone(),
                arguments: c.arguments.clone(),
            });
            ctx_items.push(CtxItem::ToolOutput {
                call_id: c.call_id.clone(),
                content: output,
            });
        }
        // Client calls emitted in the same round ride the persistence
        // path (their outputs arrive via conversation items later); the
        // in-loop continuation includes them unanswered, exactly as the
        // post-persistence continuation would.
        for c in &client_calls {
            ctx_items.push(CtxItem::ToolCall {
                call_id: c.call_id.clone(),
                name: c.name.clone(),
                arguments: c.arguments.clone(),
            });
        }
        pending_client = client_calls;
        rounds_left -= 1;
        if rounds_left == 0 {
            send_json(
                socket,
                &error_event(
                    "mcp_round_budget",
                    &format!(
                        "the mcp tool loop hit its {REALTIME_MCP_MAX_ROUNDS}-call ceiling - the \
                         remaining calls await your outputs (conversation.item.create)"
                    ),
                ),
            )
            .await;
            return ChatOutcome {
                pending: pending_client,
                ctx_items,
                final_chat: None,
            };
        }
        let mut turn_ctx: Vec<CtxItem> = ctx.to_vec();
        turn_ctx.extend(ctx_items.iter().cloned());
        let (status, bytes) =
            chat_call(state, key, model, cfg, ctx_messages(cfg, &turn_ctx, None)).await;
        let parsed = if status.is_success() {
            serde_json::from_slice::<Value>(&bytes).unwrap_or(Value::Null)
        } else {
            Value::Null
        };
        round = (status, bytes, parsed);
    }
}

/// Synthesize and stream the reply audio (piper lane); failure degrades
/// to text-only with an explicit error event (the transcript was already
/// delivered by the caller). Audio deltas are cut at the first one that
/// observes `cancel` (the turn is dead: `response.cancelled`) or
/// `audio_cut` (`output_audio_buffer.clear` was requested mid-stream -
/// the cleared event already went out, so no further audio events).
#[allow(clippy::too_many_arguments)] // staged-pipeline plumbing
async fn speak_reply(
    socket: &WsSink,
    state: &Arc<AppState>,
    key: Option<&crate::keys::KeyCtx>,
    cfg: &SessionCfg,
    text: &str,
    cancel: &AtomicBool,
    audio_cut: &AtomicBool,
) -> bool {
    let tts_body = serde_json::to_vec(&json!({
        "model": cfg.voice,
        "input": text,
        "response_format": "wav",
    }))
    .unwrap_or_default();
    let mut tts_headers = HeaderMap::new();
    tts_headers.insert(
        axum::http::header::CONTENT_TYPE,
        axum::http::HeaderValue::from_static("application/json"),
    );
    let tts = crate::tts::audio_speech(
        State(state.clone()),
        key.cloned().map(axum::Extension),
        Uri::from_static("/v1/audio/speech"),
        Method::POST,
        tts_headers,
        axum::body::Bytes::from(tts_body),
    )
    .await;
    let (tts_status, tts_bytes) = response_parts(tts).await;
    if !tts_status.is_success() {
        send_json(
            socket,
            &error_event(
                "tts_failed",
                &format!(
                    "piper lane returned {} (voice '{}') - transcript delivered above, audio skipped",
                    tts_status.as_u16(),
                    cfg.voice
                ),
            ),
        )
        .await;
        // Not a turn terminal: the reply text was delivered, so the
        // caller still emits `response.done` after this explanation.
        return false;
    }
    for chunk in tts_bytes.chunks(TTS_CHUNK_BYTES) {
        // Yield to the executor between chunks: without this the whole
        // delta burst can run inside one poll and a mid-TTS client frame
        // (the buffer clear or a cancel) sits unread until TCP
        // backpressure happens to suspend the write - the cut then lands
        // dozens of deltas late or never.
        tokio::task::yield_now().await;
        if cancel.load(Ordering::Relaxed) {
            send_json(socket, &json!({"type": "response.cancelled"})).await;
            return true;
        }
        if audio_cut.load(Ordering::Relaxed) {
            // The client cleared the output buffer: stop sending audio.
            // No terminal audio event - the stream was cut, not finished.
            // The turn itself still completes, so the caller emits
            // `response.done` (only the audible tail was dropped).
            return false;
        }
        let b64 = base64_encode(chunk);
        send_json(
            socket,
            &json!({"type": "response.audio.delta", "delta": b64}),
        )
        .await;
    }
    send_json(socket, &json!({"type": "response.audio.done"})).await;
    false
}

/// One committed utterance: STT -> chat -> TTS, each event streamed as it
/// lands. A stage failure emits an error event and returns - the socket
/// stays usable for the next utterance. `cancel` is checked between
/// stages (chat streams are not cut mid-flight); observing it emits
/// `response.cancelled` and stops the pipeline. When the model answers
/// with tool calls the TTS stage is skipped: the function-call triad is
/// emitted (unless cancelled - a cancelled round is dropped whole, no
/// pending recorded) and the calls ride back for the client to answer.
#[allow(clippy::too_many_lines, clippy::too_many_arguments)] // one cohesive staged pipeline
async fn run_turn(
    socket: &WsSink,
    state: &Arc<AppState>,
    key: Option<&crate::keys::KeyCtx>,
    model: &str,
    cfg: &SessionCfg,
    ctx: &[CtxItem],
    cancel: &AtomicBool,
    audio_cut: &AtomicBool,
    buffer: &[u8],
    seq: &mut u64,
) -> TurnEnd {
    if buffer.is_empty() {
        send_json(
            socket,
            &error_event("invalid_request", "committed an empty audio buffer"),
        )
        .await;
        return TurnEnd::done();
    }
    let key_ext = key.cloned().map(axum::Extension);

    // 1. STT through the gateway's own whisper lane.
    let (ct, body) = transcription_multipart(&wav_wrap(buffer), &cfg.stt_model);
    let mut headers = HeaderMap::new();
    headers.insert(
        axum::http::header::CONTENT_TYPE,
        axum::http::HeaderValue::from_str(&ct)
            .unwrap_or_else(|_| axum::http::HeaderValue::from_static("application/octet-stream")),
    );
    let stt = crate::whisper::audio_transcriptions(
        State(state.clone()),
        key_ext.clone(),
        Uri::from_static("/v1/audio/transcriptions"),
        Method::POST,
        headers,
        axum::body::Bytes::from(body),
    )
    .await;
    let (stt_status, stt_bytes) = response_parts(stt).await;
    let transcript = if stt_status.is_success() {
        serde_json::from_slice::<Value>(&stt_bytes)
            .ok()
            .and_then(|v| v.get("text").and_then(Value::as_str).map(str::to_string))
    } else {
        None
    };
    let Some(transcript) = transcript.filter(|t| !t.trim().is_empty()) else {
        // A 200 with an empty transcript is a real outcome of its own: the
        // utterance window carried no speech whisper could hear (a short
        // snippet, or the denoise stage took the energy out of it). Only a
        // non-success status points at the model/engine setup.
        let message = if stt_status.is_success() {
            format!(
                "whisper heard no speech in this utterance window (a short \
                 or silent snippet{filter_note})",
                filter_note = if cfg.noise_reduction.is_some() {
                    " after the denoise stage"
                } else {
                    ""
                },
            )
        } else {
            format!(
                "whisper lane returned {} - is a whisper model pulled and the engine installed?",
                stt_status.as_u16()
            )
        };
        send_json(
            socket,
            &json!({
                "type": "input_audio_transcription.failed",
                "error": {"code": "transcription_failed", "message": message},
            }),
        )
        .await;
        send_json(socket, &error_event("transcription_failed", &message)).await;
        return TurnEnd::done();
    };
    if cancel.load(Ordering::Relaxed) {
        send_json(socket, &json!({"type": "response.cancelled"})).await;
        return TurnEnd::done();
    }
    send_json(
        socket,
        &json!({"type": "input_audio_transcription.completed", "transcript": transcript}),
    )
    .await;

    // 2. Chat through the full OpenAI lane (admission, queue, sentinel).
    let (chat_status, chat_bytes) = chat_call(
        state,
        key,
        model,
        cfg,
        ctx_messages(cfg, ctx, Some(&transcript)),
    )
    .await;
    let chat_v = if chat_status.is_success() {
        serde_json::from_slice::<Value>(&chat_bytes).unwrap_or(Value::Null)
    } else {
        Value::Null
    };
    // MCP-augmented chat stage: gateway-executed mcp__ calls loop
    // server-side; plain calls come back pending for the client.
    let outcome = chat_with_mcp_rounds(
        socket,
        state,
        key,
        model,
        cfg,
        ctx,
        (chat_status, chat_bytes, chat_v),
        cancel,
        seq,
    )
    .await;
    if !outcome.pending.is_empty() {
        return TurnEnd {
            transcript: Some(transcript),
            pending: outcome.pending,
            ctx_items: outcome.ctx_items,
        };
    }
    let Some((chat_status, chat_bytes, chat_v)) = outcome.final_chat else {
        // Cancelled or taught inside the loop: the events already went
        // out; persist whatever MCP exchange completed.
        return TurnEnd {
            transcript: None,
            pending: Vec::new(),
            ctx_items: outcome.ctx_items,
        };
    };
    let text = if chat_status.is_success() {
        reply_text(&chat_v)
    } else {
        String::new()
    };
    if text.is_empty() {
        let why = String::from_utf8_lossy(&chat_bytes);
        send_json(
            socket,
            &error_event(
                "model_failed",
                &format!(
                    "chat lane returned {}: {}",
                    chat_status.as_u16(),
                    why.chars().take(240).collect::<String>()
                ),
            ),
        )
        .await;
        return TurnEnd::done();
    }
    if cancel.load(Ordering::Relaxed) {
        // Text exists but audio synthesis is the expensive stage - a
        // cancel here keeps the transcript delivered and skips voice.
        send_json(
            socket,
            &json!({"type": "response.cancelled", "transcript_delivered": true}),
        )
        .await;
        return TurnEnd::done();
    }
    send_json(
        socket,
        &json!({"type": "response.audio_transcript.delta", "delta": text}),
    )
    .await;
    send_json(
        socket,
        &json!({"type": "response.audio_transcript.done", "transcript": text}),
    )
    .await;

    // 3. TTS through the piper lane. A `true` return means a terminal
    // event (cancel or tts failure) already went out; otherwise the
    // turn completes here.
    let terminal_sent = speak_reply(socket, state, key, cfg, &text, cancel, audio_cut).await;
    if !terminal_sent {
        emit_response_done(socket, seq, &text).await;
    }
    TurnEnd::done()
}

/// Continuation turn (tool-loop or typed-context): no audio, no STT -
/// the remembered context (tool outputs last) drives the chat call and
/// the reply rides the normal transcript + TTS events. Chained tool
/// rounds are emitted exactly like first-round calls.
#[allow(clippy::too_many_arguments)] // staged pipeline mirror of run_turn
async fn run_continuation_turn(
    socket: &WsSink,
    state: &Arc<AppState>,
    key: Option<&crate::keys::KeyCtx>,
    model: &str,
    cfg: &SessionCfg,
    ctx: &[CtxItem],
    cancel: &AtomicBool,
    audio_cut: &AtomicBool,
    seq: &mut u64,
) -> TurnEnd {
    let messages = ctx_messages(cfg, ctx, None);
    if messages.as_array().is_none_or(Vec::is_empty) {
        send_json(
            socket,
            &error_event(
                "invalid_request",
                "continuation turn needs remembered context - create conversation items first",
            ),
        )
        .await;
        return TurnEnd::done();
    }
    let (chat_status, chat_bytes) = chat_call(state, key, model, cfg, messages).await;
    let chat_v = if chat_status.is_success() {
        serde_json::from_slice::<Value>(&chat_bytes).unwrap_or(Value::Null)
    } else {
        Value::Null
    };
    // MCP-augmented chat stage (mirror of run_turn's).
    let outcome = chat_with_mcp_rounds(
        socket,
        state,
        key,
        model,
        cfg,
        ctx,
        (chat_status, chat_bytes, chat_v),
        cancel,
        seq,
    )
    .await;
    if !outcome.pending.is_empty() {
        return TurnEnd {
            transcript: None,
            pending: outcome.pending,
            ctx_items: outcome.ctx_items,
        };
    }
    let Some((chat_status, chat_bytes, chat_v)) = outcome.final_chat else {
        return TurnEnd {
            transcript: None,
            pending: Vec::new(),
            ctx_items: outcome.ctx_items,
        };
    };
    let text = if chat_status.is_success() {
        reply_text(&chat_v)
    } else {
        String::new()
    };
    if text.is_empty() {
        let why = String::from_utf8_lossy(&chat_bytes);
        send_json(
            socket,
            &error_event(
                "model_failed",
                &format!(
                    "chat lane returned {}: {}",
                    chat_status.as_u16(),
                    why.chars().take(240).collect::<String>()
                ),
            ),
        )
        .await;
        return TurnEnd::done();
    }
    if cancel.load(Ordering::Relaxed) {
        send_json(
            socket,
            &json!({"type": "response.cancelled", "transcript_delivered": true}),
        )
        .await;
        return TurnEnd::done();
    }
    send_json(
        socket,
        &json!({"type": "response.audio_transcript.delta", "delta": text}),
    )
    .await;
    send_json(
        socket,
        &json!({"type": "response.audio_transcript.done", "transcript": text}),
    )
    .await;
    let terminal_sent = speak_reply(socket, state, key, cfg, &text, cancel, audio_cut).await;
    if !terminal_sent {
        emit_response_done(socket, seq, &text).await;
    }
    TurnEnd::done()
}

/// Drain an axum Response into (status, body) for in-process lane calls.
async fn response_parts(resp: Response) -> (StatusCode, axum::body::Bytes) {
    let status = resp.status();
    let body = axum::body::to_bytes(resp.into_body(), AUDIO_BUFFER_CAP_BYTES)
        .await
        .unwrap_or_default();
    (status, body)
}

/// Decode one append payload into the session buffer. `Err(Cap)` is the
/// fatal case (the 20 MiB memory bound was blown - the session resets);
/// `Err(Decode)` is a one-frame client encoding bug that must NOT cost
/// the conversation context: the caller teaches and keeps the session.
#[derive(Debug)]
enum AppendErr {
    Decode(String),
    Cap,
}

/// Decode one append payload onto the PCM16 buffer and hand the decoded
/// bytes back so the caller feeds the speech detector without decoding
/// twice. The buffer always holds PCM16: G.711 arrives decoded, and a
/// session with `input_audio_noise_reduction` stores the denoised
/// bytes - the buffer is what transcription later reads.
fn append_audio(
    buffer: &mut Vec<u8>,
    b64: &str,
    fmt: InputAudioFormat,
    noise: &mut Option<NoiseFilter>,
) -> Result<Vec<u8>, AppendErr> {
    let raw =
        base64_decode(b64).map_err(|e| AppendErr::Decode(format!("audio is not base64: {e}")))?;
    let decoded = filter_noise(noise, decode_input_audio(fmt, &raw));
    if buffer.len() + decoded.len() > AUDIO_BUFFER_CAP_BYTES {
        return Err(AppendErr::Cap);
    }
    buffer.extend_from_slice(&decoded);
    Ok(decoded)
}

/// Teach one append failure: decode bugs stay recoverable (`invalid_request`),
/// over-capacity is fatal (`buffer_overflow`) - the caller closes after a Cap.
async fn append_failed(socket: &WsSink, err: &AppendErr) -> bool {
    match err {
        AppendErr::Decode(msg) => {
            send_json(socket, &error_event("invalid_request", msg)).await;
            false
        }
        AppendErr::Cap => {
            send_json(
                socket,
                &error_event(
                    "buffer_overflow",
                    "audio buffer exceeded 20 MiB - this lane is for utterances, not files",
                ),
            )
            .await;
            true
        }
    }
}

/// Decode one `OpenAI`-shaped G.711 byte (u-law) onto linear PCM16.
/// The canonical ITU expansion: bits are stored inverted, the top bit is
/// the sign, the next three the exponent, the low four the mantissa.
#[must_use]
#[allow(clippy::cast_possible_truncation)] // ITU G.711 u-law magnitude tops out at 8031
fn ulaw_to_pcm16(byte: u8) -> i16 {
    let u = !byte;
    let sign = u & 0x80;
    let exponent = u32::from((u >> 4) & 0x07);
    let mantissa = u32::from(u & 0x0F);
    let magnitude = (((33 + (mantissa << 1)) << exponent) - 33) as i16;
    if sign != 0 { -magnitude } else { magnitude }
}

/// Decode one `OpenAI`-shaped G.711 byte (A-law) onto linear PCM16.
/// A-law stores the bits with even bits inverted (XOR 0x55); segment
/// zero has half the step of the others (the `8` bias branch).
#[must_use]
#[allow(clippy::cast_possible_truncation)] // ITU G.711 A-law magnitude tops out at 32256
fn alaw_to_pcm16(byte: u8) -> i16 {
    let a = byte ^ 0x55;
    let sign = a & 0x80;
    let exponent = u32::from((a >> 4) & 0x07);
    let mantissa = u32::from(a & 0x0F);
    let magnitude = if exponent == 0 {
        ((mantissa << 4) + 8) as i16
    } else {
        (((mantissa << 4) + 0x108) << (exponent - 1)) as i16
    };
    if sign != 0 { -magnitude } else { magnitude }
}

/// Expand an append payload onto PCM16LE bytes in the session's input
/// codec. PCM16 passes through; G.711 grows 2x (the pipeline behind the
/// buffer - whisper wraps, caps, VAD - only ever sees linear audio).
#[must_use]
fn decode_input_audio(fmt: InputAudioFormat, payload: &[u8]) -> Vec<u8> {
    match fmt {
        InputAudioFormat::Pcm16 => payload.to_vec(),
        InputAudioFormat::G711Ulaw => payload
            .iter()
            .flat_map(|b| ulaw_to_pcm16(*b).to_le_bytes())
            .collect(),
        InputAudioFormat::G711Alaw => payload
            .iter()
            .flat_map(|b| alaw_to_pcm16(*b).to_le_bytes())
            .collect(),
    }
}

/// How loud a 20 ms frame must be to count as speech, for a given
/// `OpenAI`-style 0.0..=1.0 `threshold`. The knob is a probability in
/// `OpenAI`'s neural VAD; here it maps onto an RMS gate from -45 dBFS
/// (threshold 0) to -15 dBFS (threshold 1) so 0.5 lands at -30 dBFS -
/// a level conversational speech clears and room noise does not.
#[must_use]
fn vad_rms_gate(threshold: f64) -> f64 {
    10f64.powf((-45.0 + 30.0 * threshold.clamp(0.0, 1.0)) / 20.0)
}

/// One 20 ms PCM16 frame - the VAD quantum (960 bytes at 24 kHz).
const VAD_FRAME_BYTES: usize = 480 * 2;
/// PCM16 mono 24 kHz carries 48 bytes per millisecond - the detector's
/// clock.
const VAD_BYTES_PER_MS: u64 = 48;
/// One detector frame spans 20 ms of audio.
const VAD_FRAME_MS: u64 = 20;

/// What a fed frame concluded. `Started`/`Ended` carry the session
/// audio clock (cumulative decoded milliseconds) for the client events.
#[derive(Debug, PartialEq)]
enum VadStep {
    Started { start_ms: u64 },
    Ended { end_ms: u64 },
}

/// Energy-based voice-activity detector: an RMS gate with hysteresis,
/// fed 20 ms PCM16 frames in arrival order. Speech starts when a frame
/// clears the gate and ends after `silence_duration_ms` of frames below
/// it; `prefix_padding_ms` of pre-speech audio is kept so word onsets
/// survive the gate. The utterance (ring + speech, trailing silence
/// included) is handed out when speech ends and the detector resets.
///
/// This is deliberately NOT a neural model: it is a gate, it runs in
/// microseconds, it has no weights to ship, and its behavior is fully
/// described by the two knobs - the capabilities menu says so.
#[derive(Debug)]
struct EnergyVad {
    gate: f64,
    silence_frames_needed: u32,
    prefix_bytes: usize,
    in_speech: bool,
    silence_run: u32,
    ring: std::collections::VecDeque<u8>,
    utterance: Vec<u8>,
    /// Reassembly tail for appends that are not frame-aligned.
    tail: Vec<u8>,
    /// Session audio clock: decoded bytes ever fed.
    bytes_seen: usize,
}

impl EnergyVad {
    fn new(cfg: &ServerVad) -> Self {
        Self {
            gate: vad_rms_gate(cfg.threshold),
            silence_frames_needed: (cfg.silence_duration_ms / 20).max(1),
            prefix_bytes: (cfg.prefix_padding_ms as usize / 20) * VAD_FRAME_BYTES,
            in_speech: false,
            silence_run: 0,
            ring: std::collections::VecDeque::new(),
            utterance: Vec::new(),
            tail: Vec::new(),
            bytes_seen: 0,
        }
    }

    /// Frame RMS as a 0..=1 loudness fraction (i16 scaled by full range).
    #[allow(clippy::cast_precision_loss)] // sample count of one 20 ms frame - far below 2^52
    fn frame_rms(frame: &[u8]) -> f64 {
        let samples: Vec<i16> = frame
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_le_bytes(*c))
            .collect();
        if samples.is_empty() {
            return 0.0;
        }
        let sum: f64 = samples.iter().map(|s| f64::from(*s) * f64::from(*s)).sum();
        (sum / samples.len() as f64).sqrt() / 32768.0
    }

    /// Feed decoded audio; returns the steps concluded by the frames it
    /// completed (appends may straddle frame boundaries).
    fn feed(&mut self, decoded: &[u8]) -> Vec<VadStep> {
        let mut steps = Vec::new();
        self.bytes_seen += decoded.len();
        self.tail.extend_from_slice(decoded);
        while self.tail.len() >= VAD_FRAME_BYTES {
            let mut frame: Vec<u8> = self.tail.drain(..VAD_FRAME_BYTES).collect();
            let loud = Self::frame_rms(&frame) > self.gate;
            let frame_ms =
                self.bytes_seen.saturating_sub(self.tail.len()) as u64 / VAD_BYTES_PER_MS;
            // The start event names where the loud frame BEGINS, not
            // where it ends - one 20 ms frame earlier.
            let frame_start_ms = frame_ms.saturating_sub(VAD_FRAME_MS);
            if self.in_speech {
                self.utterance.extend_from_slice(&frame);
                if loud {
                    self.silence_run = 0;
                } else {
                    self.silence_run += 1;
                    if self.silence_run >= self.silence_frames_needed {
                        self.in_speech = false;
                        self.silence_run = 0;
                        steps.push(VadStep::Ended { end_ms: frame_ms });
                    }
                }
            } else {
                self.truncate_ring();
                self.ring.extend(frame.drain(..));
                if loud {
                    self.in_speech = true;
                    self.silence_run = 0;
                    self.utterance = self.ring.iter().copied().collect();
                    steps.push(VadStep::Started {
                        start_ms: frame_start_ms,
                    });
                }
            }
        }
        steps
    }

    /// Keep the ring at the prefix size (bytes, whole frames).
    fn truncate_ring(&mut self) {
        while self.ring.len() > self.prefix_bytes {
            let drop = (self.ring.len() - self.prefix_bytes).min(VAD_FRAME_BYTES);
            self.ring.drain(..drop);
        }
    }

    /// Take the completed utterance (speech end) - the detector resets
    /// for the next one.
    fn take_utterance(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.utterance)
    }

    /// Absolute decoded-byte position through the end of the last
    /// completed utterance - the session drains its buffer to here so
    /// VAD-committed audio never lingers (and never double-commits).
    fn consumed_bytes(&self) -> usize {
        self.bytes_seen - self.tail.len()
    }
}

/// Feed one append's decoded audio to the session VAD (a no-op when the
/// session runs client-driven). Returns every step the completed frames
/// concluded, in order.
fn feed_vad(vad: &mut Option<EnergyVad>, decoded: &[u8]) -> Vec<VadStep> {
    match vad {
        Some(v) => v.feed(decoded),
        None => Vec::new(),
    }
}

/// Turn VAD steps into the client's event stream. A speech onset while
/// a turn runs is the barge-in moment: with `interrupt` set the cancel
/// flag is raised and the running turn observes it at its next
/// checkpoint (or audio delta). Returns the `Ended` step, if any - the
/// caller decides whether its utterance becomes a response.
async fn emit_vad_steps(
    socket: &WsSink,
    steps: Vec<VadStep>,
    interrupt: bool,
    cancel: &AtomicBool,
) -> Option<VadStep> {
    let mut ended = None;
    for step in steps {
        match step {
            VadStep::Started { start_ms } => {
                if interrupt {
                    cancel.store(true, Ordering::Relaxed);
                }
                send_json(
                    socket,
                    &json!({
                        "type": "input_audio_buffer.speech_started",
                        "audio_start_ms": start_ms,
                        "audio_end_ms": start_ms,
                    }),
                )
                .await;
            }
            VadStep::Ended { end_ms } => {
                send_json(
                    socket,
                    &json!({"type": "input_audio_buffer.speech_stopped", "audio_end_ms": end_ms}),
                )
                .await;
                send_json(
                    socket,
                    &json!({"type": "input_audio_buffer.speech_committed", "audio_end_ms": end_ms}),
                )
                .await;
                ended = Some(VadStep::Ended { end_ms });
            }
        }
    }
    ended
}

/// Hand out the utterance a speech end produced and drain the buffer of
/// the audio it covers - VAD-committed audio never lingers (and never
/// double-commits via a later manual commit). With `create` false the
/// utterance is dropped and its audio stays buffered for a manual
/// commit, matching the client-driven contract.
fn take_vad_utterance(
    vad: &mut Option<EnergyVad>,
    vad_consumed: &mut usize,
    buffer: &mut Vec<u8>,
    create: bool,
) -> Option<Vec<u8>> {
    let v = vad.as_mut()?;
    if !create {
        // Not turning into a response: reset the detector's copy, keep
        // the bytes in the client-visible buffer.
        let _ = v.take_utterance();
        return None;
    }
    let utterance = v.take_utterance();
    let drain = v.consumed_bytes().saturating_sub(*vad_consumed);
    let drain = drain.min(buffer.len());
    buffer.drain(..drain);
    *vad_consumed += drain;
    Some(utterance)
}

/// Echo a created conversation item back with a server-assigned id.
async fn item_created(socket: &WsSink, item: &Value, seq: u64) {
    let mut echoed = item.clone();
    if echoed.get("id").and_then(Value::as_str).is_none() {
        echoed["id"] = json!(format!("item_{seq}"));
    }
    if echoed.get("object").is_none() {
        echoed["object"] = json!("realtime.item");
    }
    send_json(
        socket,
        &json!({"type": "conversation.item.created", "item": echoed}),
    )
    .await;
}

/// Mid-turn event routing: only cancel / append / item-create are live
/// while a turn runs; everything else is taught, nothing is dropped
/// silently. Tool items mid-turn are a client race (outputs belong to
/// the round that just produced them - send them after `response.done`)
/// and are taught, while text items keep applying to the next turn.
/// Speech arriving mid-turn runs the detector with `interrupt` armed -
/// the start event can cancel the running response (barge-in) and a
/// finished utterance is stashed for the next turn.
/// Returns `true` when the session must close.
#[allow(clippy::too_many_arguments)] // session-loop surface: the VAD lane, denoise stage and audio-cut flag thread through
async fn dispatch_mid_turn(
    raw: &str,
    socket: &WsSink,
    buffer: &mut Vec<u8>,
    ctx: &mut Vec<CtxItem>,
    item_seq: &mut u64,
    cancel: &AtomicBool,
    audio_cut: &AtomicBool,
    fmt: InputAudioFormat,
    vad: &mut Option<EnergyVad>,
    vad_consumed: &mut usize,
    vad_stash: &mut Option<Vec<u8>>,
    create_response: bool,
    interrupt_response: bool,
    noise: &mut Option<NoiseFilter>,
) -> bool {
    let ev: Value = match serde_json::from_str(raw) {
        Ok(v) => v,
        Err(e) => {
            send_json(
                socket,
                &error_event("invalid_request", &format!("event is not JSON: {e}")),
            )
            .await;
            return false;
        }
    };
    match ev["type"].as_str().unwrap_or_default() {
        "response.cancel" => {
            // Silent by design: the running turn emits
            // `response.cancelled` at its next between-stage checkpoint.
            cancel.store(true, Ordering::Relaxed);
        }
        "output_audio_buffer.clear" => {
            // The synthesis loop checks this per audio chunk; the ack
            // matches the contract. Mid-turn this is what stops deltas.
            audio_cut.store(true, Ordering::Relaxed);
            send_json(socket, &json!({"type": "output_audio_buffer.cleared"})).await;
        }
        "input_audio_buffer.append" => match ev["audio"].as_str() {
            Some(b64) => {
                let fatal = match append_audio(buffer, b64, fmt, noise) {
                    Err(err) => append_failed(socket, &err).await,
                    Ok(decoded) => {
                        // A turn is running: new speech is a barge-in
                        // candidate. `interrupt_response` decides whether
                        // the start event cancels the in-flight response
                        // (the session knob, not a hardwired yes); a
                        // finished utterance always waits for the next
                        // turn.
                        let steps = feed_vad(vad, &decoded);
                        if let Some(VadStep::Ended { .. }) =
                            emit_vad_steps(socket, steps, interrupt_response, cancel).await
                            && let Some(utt) =
                                take_vad_utterance(vad, vad_consumed, buffer, create_response)
                        {
                            *vad_stash = Some(utt);
                        }
                        false
                    }
                };
                if fatal {
                    return true;
                }
            }
            None => {
                send_json(
                    socket,
                    &error_event("invalid_request", "append needs a base64 `audio` field"),
                )
                .await;
            }
        },
        "conversation.item.create" => {
            let item_type = ev["item"].get("type").and_then(Value::as_str).unwrap_or("");
            if item_type == "function_call_output" || item_type == "function_call" {
                send_json(
                    socket,
                    &error_event(
                        "invalid_request",
                        &format!(
                            "item type '{item_type}' mid-turn is a race - function-call items \
                             belong between turns: send them after response.done"
                        ),
                    ),
                )
                .await;
            } else {
                match item_text(&ev["item"]) {
                    Ok((role, text)) => {
                        *item_seq += 1;
                        ctx_push(ctx, CtxItem::Text { role, text });
                        item_created(socket, &ev["item"], *item_seq).await;
                    }
                    Err(msg) => {
                        send_json(socket, &error_event("invalid_request", &msg)).await;
                    }
                }
            }
        }
        other => {
            send_json(
                socket,
                &error_event(
                    "invalid_request",
                    &format!(
                        "event '{other}' is not accepted while a response is running - \
                         mid-turn this lane accepts response.cancel, \
                         input_audio_buffer.append, and conversation.item.create"
                    ),
                ),
            )
            .await;
        }
    }
    false
}

/// Drive one turn future to completion while keeping the read half of
/// the socket live (mid-turn routing above). `None` means the session
/// must close (client gone or fatal append).
#[allow(clippy::too_many_arguments)] // session-loop surface: forwards the VAD lane, denoise stage and audio-cut flag to mid-turn dispatch
async fn drive_turn<F>(
    turn: F,
    stream: &mut SplitStream<WebSocket>,
    sink: &WsSink,
    buffer: &mut Vec<u8>,
    ctx: &mut Vec<CtxItem>,
    item_seq: &mut u64,
    cancel: &AtomicBool,
    audio_cut: &AtomicBool,
    fmt: InputAudioFormat,
    vad: &mut Option<EnergyVad>,
    vad_consumed: &mut usize,
    vad_stash: &mut Option<Vec<u8>>,
    create_response: bool,
    interrupt_response: bool,
    noise: &mut Option<NoiseFilter>,
) -> Option<TurnEnd>
where
    F: std::future::Future<Output = TurnEnd>,
{
    tokio::pin!(turn);
    loop {
        tokio::select! {
            done = &mut turn => return Some(done),
            maybe = stream.next() => {
                let Some(Ok(next)) = maybe else { return None };
                match next {
                    Message::Text(raw) => {
                        if dispatch_mid_turn(
                            &raw, sink, buffer, ctx, item_seq, cancel, audio_cut, fmt, vad,
                            vad_consumed, vad_stash, create_response, interrupt_response, noise,
                        )
                        .await
                        {
                            return None;
                        }
                    }
                    Message::Close(_) => return None,
                    _ => {}
                }
            }
        }
    }
}

/// Launch one voice turn from `audio` and drive it to its end. Every
/// turn starts here, so the barge-in bookkeeping (pending-call
/// injection, flag resets) lives in one place, and an utterance the
/// detector stashed while another turn ran re-enters through it.
/// `None` means the session must close.
#[allow(clippy::too_many_arguments)] // session-loop surface: the loop's whole mutable state rides along
async fn launch_voice_turn(
    sink: &WsSink,
    state: &Arc<AppState>,
    key: Option<&crate::keys::KeyCtx>,
    model: &str,
    cfg: &SessionCfg,
    ctx: &mut Vec<CtxItem>,
    pending: &mut Vec<PendingCall>,
    cancel: &AtomicBool,
    audio_cut: &AtomicBool,
    stream: &mut SplitStream<WebSocket>,
    buffer: &mut Vec<u8>,
    item_seq: &mut u64,
    fc_seq: &mut u64,
    audio: Vec<u8>,
    fmt: InputAudioFormat,
    vad: &mut Option<EnergyVad>,
    vad_consumed: &mut usize,
    vad_stash: &mut Option<Vec<u8>>,
    create_response: bool,
    interrupt_response: bool,
    noise: &mut Option<NoiseFilter>,
) -> Option<TurnEnd> {
    // A barge-in over pending calls auto-injects error tool outputs
    // first: the model must see a completed (failed) round.
    if !pending.is_empty() {
        for p in &*pending {
            ctx_push(
                ctx,
                CtxItem::ToolOutput {
                    call_id: p.call_id.clone(),
                    content: r#"{"error":"user interrupted before tool output"}"#.to_string(),
                },
            );
        }
        pending.clear();
    }
    cancel.store(false, Ordering::Relaxed);
    audio_cut.store(false, Ordering::Relaxed);
    let turn_cfg = cfg.clone();
    let turn_ctx = ctx.clone();
    let turn = run_turn(
        sink, state, key, model, &turn_cfg, &turn_ctx, cancel, audio_cut, &audio, fc_seq,
    );
    let end = Box::pin(drive_turn(
        turn,
        stream,
        sink,
        buffer,
        ctx,
        item_seq,
        cancel,
        audio_cut,
        fmt,
        vad,
        vad_consumed,
        vad_stash,
        create_response,
        interrupt_response,
        noise,
    ))
    .await;
    if let Some(end) = &end {
        persist_round(ctx, pending, end);
    }
    end
}

/// Session loop: bounded idle, hard TTL, bounded buffer, concurrent-turn
/// cancel. The turn future is driven alongside the read half so a
/// `response.cancel` frame can land while stages are still running.
#[allow(clippy::too_many_lines)] // one cohesive event loop
async fn run_session(
    socket: WebSocket,
    state: Arc<AppState>,
    model: String,
    voice: String,
    stt_model: String,
    key: Option<crate::keys::KeyCtx>,
) {
    let (sink, mut stream) = socket.split();
    let sink: WsSink = Arc::new(tokio::sync::Mutex::new(sink));
    let session_id = crate::batch::short_id("rt");
    let birth = {
        let mut obj = session_obj(&SessionCfg::new(voice.clone(), stt_model.clone()));
        obj["id"] = json!(session_id);
        obj["model"] = json!(model);
        obj
    };
    send_json(&sink, &json!({"type": "session.created", "session": birth})).await;
    let started = std::time::Instant::now();
    let mut cfg = SessionCfg::new(voice, stt_model);
    let mut ctx: Vec<CtxItem> = Vec::new();
    let mut item_seq: u64 = 0;
    // Independent counter for server-generated function_call item ids -
    // the turn future owns it while drive_turn owns item_seq (mid-turn
    // item.create), so the two mutable borrows never alias.
    let mut fc_seq: u64 = 0;
    let cancel = AtomicBool::new(false);
    // `output_audio_buffer.clear` lands here: the synthesis loop stops
    // emitting deltas at its next chunk boundary.
    let audio_cut = AtomicBool::new(false);
    let mut buffer: Vec<u8> = Vec::new();
    // Function calls the model issued and the client has not answered.
    let mut pending: Vec<PendingCall> = Vec::new();
    // The speech detector exists only while turn_detection names
    // server_vad; session.update rebuilds it (the drain clock survives).
    let mut vad: Option<EnergyVad> = None;
    let mut vad_consumed: usize = 0;
    // An utterance the detector committed while a turn was already
    // running (or while the client stayed quiet) waits here: the loop
    // head launches it before reading the next client frame.
    let mut vad_stash: Option<Vec<u8>> = None;
    // The denoise stage exists only while the session asks for it;
    // rebuilding it on a setting change resets the model state (the
    // same trade the speech detector makes on every session.update).
    let mut noise: Option<NoiseFilter> = None;
    let mut noise_cfg: Option<NoiseReduction> = None;
    loop {
        if started.elapsed().as_secs() >= SESSION_MAX_SECS {
            send_json(
                &sink,
                &error_event(
                    "session_expired",
                    "session hit its 10-minute ceiling - reconnect",
                ),
            )
            .await;
            sink_close(&sink).await;
            return;
        }
        // A VAD utterance that committed while a turn ran (or during
        // quiet) starts its turn here, before the next client frame.
        if let Some(utt) = vad_stash.take() {
            let create_response = cfg
                .turn_detection
                .as_ref()
                .is_some_and(|v| v.create_response);
            let interrupt_response = cfg
                .turn_detection
                .as_ref()
                .is_some_and(|v| v.interrupt_response);
            if launch_voice_turn(
                &sink,
                &state,
                key.as_ref(),
                &model,
                &cfg,
                &mut ctx,
                &mut pending,
                &cancel,
                &audio_cut,
                &mut stream,
                &mut buffer,
                &mut item_seq,
                &mut fc_seq,
                utt,
                cfg.input_audio_format,
                &mut vad,
                &mut vad_consumed,
                &mut vad_stash,
                create_response,
                interrupt_response,
                &mut noise,
            )
            .await
            .is_none()
            {
                sink_close(&sink).await;
                return;
            }
        }
        let frame = tokio::time::timeout(
            std::time::Duration::from_secs(IDLE_TIMEOUT_SECS),
            stream.next(),
        )
        .await;
        let Ok(Some(Ok(msg))) = frame else {
            // Idle timeout or client-gone: both end the session quietly.
            sink_close(&sink).await;
            return;
        };
        match msg {
            Message::Text(t) => {
                let ev: Value = match serde_json::from_str(&t) {
                    Ok(v) => v,
                    Err(e) => {
                        send_json(
                            &sink,
                            &error_event("invalid_request", &format!("event is not JSON: {e}")),
                        )
                        .await;
                        continue;
                    }
                };
                match ev["type"].as_str().unwrap_or_default() {
                    "input_audio_buffer.append" => {
                        let Some(b64) = ev["audio"].as_str() else {
                            send_json(
                                &sink,
                                &error_event(
                                    "invalid_request",
                                    "append needs a base64 `audio` field",
                                ),
                            )
                            .await;
                            continue;
                        };
                        let decoded = match append_audio(
                            &mut buffer,
                            b64,
                            cfg.input_audio_format,
                            &mut noise,
                        ) {
                            Err(err) => {
                                if append_failed(&sink, &err).await {
                                    sink_close(&sink).await;
                                    return;
                                }
                                continue;
                            }
                            Ok(decoded) => decoded,
                        };
                        // Idle: a finished utterance is stashed; the loop
                        // head turns it into a turn before the next frame.
                        let steps = feed_vad(&mut vad, &decoded);
                        if let Some(VadStep::Ended { .. }) =
                            emit_vad_steps(&sink, steps, false, &cancel).await
                        {
                            let create = cfg
                                .turn_detection
                                .as_ref()
                                .is_some_and(|v| v.create_response);
                            if let Some(utt) =
                                take_vad_utterance(&mut vad, &mut vad_consumed, &mut buffer, create)
                            {
                                vad_stash = Some(utt);
                            }
                        }
                    }
                    "input_audio_buffer.clear" => {
                        buffer.clear();
                        send_json(&sink, &json!({"type": "input_audio_buffer.cleared"})).await;
                    }
                    "output_audio_buffer.clear" => {
                        // No turn is running: the flag arms the next turn
                        // (each launch resets it) and the ack matches the
                        // contract.
                        audio_cut.store(true, Ordering::Relaxed);
                        send_json(&sink, &json!({"type": "output_audio_buffer.cleared"})).await;
                    }
                    "input_audio_buffer.commit" | "response.create" => {
                        let is_create = ev["type"].as_str() == Some("response.create");
                        if buffer.is_empty() {
                            if !is_create {
                                send_json(
                                    &sink,
                                    &error_event(
                                        "invalid_request",
                                        "cannot start a response from an empty audio buffer - \
                                         append audio first",
                                    ),
                                )
                                .await;
                                continue;
                            }
                            // response.create with an empty buffer: the
                            // tool loop's continuation path. Outstanding
                            // calls are a hard taught error; remembered
                            // context alone drives a text continuation.
                            let outstanding: Vec<String> = pending
                                .iter()
                                .filter(|p| {
                                    !ctx.iter().any(|i| {
                                        matches!(i, CtxItem::ToolOutput { call_id, .. } if call_id == &p.call_id)
                                    })
                                })
                                .map(|p| p.call_id.clone())
                                .collect();
                            if !outstanding.is_empty() {
                                send_json(
                                    &sink,
                                    &error_event(
                                        "invalid_request",
                                        &format!(
                                            "{} outstanding function call(s) await \
                                             function_call_output items before the next \
                                             response: {}",
                                            outstanding.len(),
                                            outstanding.join(", ")
                                        ),
                                    ),
                                )
                                .await;
                                continue;
                            }
                            if ctx.is_empty() {
                                send_json(
                                    &sink,
                                    &error_event(
                                        "invalid_request",
                                        "cannot start a response from an empty audio buffer - \
                                         append audio first, create conversation items, or \
                                         answer pending function calls",
                                    ),
                                )
                                .await;
                                continue;
                            }
                            cancel.store(false, Ordering::Relaxed);
                            audio_cut.store(false, Ordering::Relaxed);
                            let turn_cfg = cfg.clone();
                            let turn_ctx = ctx.clone();
                            let turn = run_continuation_turn(
                                &sink,
                                &state,
                                key.as_ref(),
                                &model,
                                &turn_cfg,
                                &turn_ctx,
                                &cancel,
                                &audio_cut,
                                &mut fc_seq,
                            );
                            let Some(end) = Box::pin(drive_turn(
                                turn,
                                &mut stream,
                                &sink,
                                &mut buffer,
                                &mut ctx,
                                &mut item_seq,
                                &cancel,
                                &audio_cut,
                                cfg.input_audio_format,
                                &mut vad,
                                &mut vad_consumed,
                                &mut vad_stash,
                                cfg.turn_detection
                                    .as_ref()
                                    .is_some_and(|v| v.create_response),
                                cfg.turn_detection
                                    .as_ref()
                                    .is_some_and(|v| v.interrupt_response),
                                &mut noise,
                            ))
                            .await
                            else {
                                sink_close(&sink).await;
                                return;
                            };
                            persist_round(&mut ctx, &mut pending, &end);
                            continue;
                        }
                        // Voice turn - one launch site for manual commits
                        // and stashed VAD utterances alike (see
                        // launch_voice_turn for the barge-in rules).
                        let turn_buf = std::mem::take(&mut buffer);
                        let create_response = cfg
                            .turn_detection
                            .as_ref()
                            .is_some_and(|v| v.create_response);
                        let interrupt_response = cfg
                            .turn_detection
                            .as_ref()
                            .is_some_and(|v| v.interrupt_response);
                        if launch_voice_turn(
                            &sink,
                            &state,
                            key.as_ref(),
                            &model,
                            &cfg,
                            &mut ctx,
                            &mut pending,
                            &cancel,
                            &audio_cut,
                            &mut stream,
                            &mut buffer,
                            &mut item_seq,
                            &mut fc_seq,
                            turn_buf,
                            cfg.input_audio_format,
                            &mut vad,
                            &mut vad_consumed,
                            &mut vad_stash,
                            create_response,
                            interrupt_response,
                            &mut noise,
                        )
                        .await
                        .is_none()
                        {
                            sink_close(&sink).await;
                            return;
                        }
                    }
                    "session.update" => match apply_session_update(&mut cfg, &ev) {
                        Ok(session) => {
                            // A detector swap resets the detector, not the
                            // absolute drain clock - buffered bytes the old
                            // detector consumed stay consumed.
                            vad = cfg.turn_detection.as_ref().map(EnergyVad::new);
                            // A noise-setting change rebuilds the filter the
                            // same way; an unchanged setting keeps its model
                            // state warm.
                            if cfg.noise_reduction != noise_cfg {
                                noise_cfg = cfg.noise_reduction;
                                noise = cfg.noise_reduction.map(|_| NoiseFilter::new());
                            }
                            // An mcp selector change resolves against the
                            // live registry NOW (spawning the servers,
                            // refreshing the injected mcp__ tools); a
                            // failed resolution teaches and leaves the
                            // session without injected tools rather than
                            // silently keeping the stale set. The echo is
                            // rebuilt after resolution so it carries the
                            // injected tools, not the pre-resolution
                            // snapshot.
                            if let Err(msg) = resolve_session_mcp(&state.mcp, &mut cfg).await {
                                send_json(&sink, &error_event("invalid_request", &msg)).await;
                            }
                            let _ = session;
                            let session = session_obj(&cfg);
                            send_json(
                                &sink,
                                &json!({"type": "session.updated", "session": session}),
                            )
                            .await;
                        }
                        Err(msg) => {
                            send_json(&sink, &error_event("invalid_request", &msg)).await;
                        }
                    },
                    "response.cancel" => {
                        send_json(
                            &sink,
                            &error_event(
                                "invalid_request",
                                "no response in flight - cancel is honored while a \
                                 turn is running (sent mid-turn) and lands at the next \
                                 stage checkpoint",
                            ),
                        )
                        .await;
                    }
                    "conversation.item.create" => {
                        let item_type = ev["item"]
                            .get("type")
                            .and_then(Value::as_str)
                            .unwrap_or("message");
                        let parsed = match item_type {
                            "function_call_output" => item_tool_output(&ev["item"]),
                            "function_call" => item_client_tool_call(&ev["item"]),
                            _ => item_text(&ev["item"])
                                .map(|(role, text)| CtxItem::Text { role, text }),
                        };
                        match parsed {
                            Ok(item) => {
                                item_seq += 1;
                                ctx_push(&mut ctx, item);
                                item_created(&sink, &ev["item"], item_seq).await;
                            }
                            Err(msg) => {
                                send_json(&sink, &error_event("invalid_request", &msg)).await;
                            }
                        }
                    }
                    other => {
                        send_json(
                            &sink,
                            &error_event(
                                "unknown_event",
                                &format!(
                                    "unsupported event '{other}' - this lane speaks \
                                     input_audio_buffer.append/commit/clear, session.update, \
                                     response.create/cancel, and conversation.item.create \
                                     (see docs/4.API_SPEC.md)"
                                ),
                            ),
                        )
                        .await;
                    }
                }
            }
            Message::Binary(b) => {
                // Raw PCM frames are accepted as a convenience for
                // non-browser clients (same buffer, same cap). Binary is
                // always PCM16 - the wire codec knob covers base64 text.
                // The denoise stage (if any) applies here too, so both
                // intake paths store the same treated audio.
                let b = filter_noise(&mut noise, b.to_vec());
                if buffer.len() + b.len() > AUDIO_BUFFER_CAP_BYTES {
                    send_json(
                        &sink,
                        &error_event("buffer_overflow", "audio buffer exceeded 20 MiB"),
                    )
                    .await;
                    sink_close(&sink).await;
                    return;
                }
                buffer.extend_from_slice(&b);
                // Same detector path as base64 appends: idle here, so a
                // finished utterance is stashed for the loop head.
                let steps = feed_vad(&mut vad, &b);
                if let Some(VadStep::Ended { .. }) =
                    emit_vad_steps(&sink, steps, false, &cancel).await
                {
                    let create = cfg
                        .turn_detection
                        .as_ref()
                        .is_some_and(|v| v.create_response);
                    if let Some(utt) =
                        take_vad_utterance(&mut vad, &mut vad_consumed, &mut buffer, create)
                    {
                        vad_stash = Some(utt);
                    }
                }
            }
            Message::Close(_) => {
                sink_close(&sink).await;
                return;
            }
            Message::Ping(_) | Message::Pong(_) => {}
        }
    }
}

/// After a turn that produced function calls: persist the trigger
/// transcript (voice rounds), the MCP `ToolCall`/`ToolOutput` items the
/// gateway executed itself, and the remaining `ToolCall` items, and mark
/// the unanswered calls pending. Text/voice turns without calls keep
/// the historical no-auto-persist behavior.
fn persist_round(ctx: &mut Vec<CtxItem>, pending: &mut Vec<PendingCall>, end: &TurnEnd) {
    if end.pending.is_empty() && end.ctx_items.is_empty() {
        return;
    }
    if let Some(t) = &end.transcript {
        ctx_push(
            ctx,
            CtxItem::Text {
                role: "user".to_string(),
                text: t.clone(),
            },
        );
    }
    for item in &end.ctx_items {
        ctx_push(ctx, item.clone());
    }
    for c in &end.pending {
        ctx_push(
            ctx,
            CtxItem::ToolCall {
                call_id: c.call_id.clone(),
                name: c.name.clone(),
                arguments: c.arguments.clone(),
            },
        );
    }
    end.pending.clone_into(pending);
}

// Minimal base64 (standard alphabet, padding) - keeps the realtime lane
// free of an extra dependency for two small helpers.
const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// RFC 4648 standard-alphabet encoder - shared crate-wide so audio
/// paths (realtime WS deltas, chat voice tee) do not each grow a copy.
pub(crate) fn base64_encode(data: &[u8]) -> String {
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b = [
            chunk[0],
            *chunk.get(1).unwrap_or(&0),
            *chunk.get(2).unwrap_or(&0),
        ];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        out.push(B64[(n >> 18) as usize & 63] as char);
        out.push(B64[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            B64[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            B64[n as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

pub(crate) fn base64_decode(s: &str) -> Result<Vec<u8>, String> {
    fn val(c: u8) -> Result<u32, String> {
        match c {
            b'A'..=b'Z' => Ok(u32::from(c - b'A')),
            b'a'..=b'z' => Ok(u32::from(c - b'a') + 26),
            b'0'..=b'9' => Ok(u32::from(c - b'0') + 52),
            b'+' => Ok(62),
            b'/' => Ok(63),
            other => Err(format!("invalid base64 byte {other:#x}")),
        }
    }
    let clean: Vec<u8> = s.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if !clean.len().is_multiple_of(4) {
        return Err("length must be a multiple of 4".into());
    }
    let mut out = Vec::with_capacity(clean.len() / 4 * 3);
    for chunk in clean.chunks(4) {
        // Padding can only occupy positions 2/3 of a quad; anything else
        // is malformed interior padding.
        let pad = usize::from(chunk[2] == b'=') + usize::from(chunk[3] == b'=');
        if chunk[..4 - pad].contains(&b'=') {
            return Err("padding only allowed at the end".into());
        }
        let v2 = if chunk[2] == b'=' { 0 } else { val(chunk[2])? };
        let v3 = if chunk[3] == b'=' { 0 } else { val(chunk[3])? };
        let n = (val(chunk[0])? << 18) | (val(chunk[1])? << 12) | (v2 << 6) | v3;
        out.extend_from_slice(&n.to_be_bytes()[1..]);
        out.truncate(out.len() - pad);
    }
    Ok(out)
}

#[cfg(test)]
#[allow(non_snake_case)]
mod tests {
    use super::*;

    fn cfg() -> SessionCfg {
        SessionCfg::new("en_US-amy-medium".into(), "whisper-1".into())
    }

    #[test]
    fn unit__wav_wrap__header_fields_and_sizes() {
        let pcm = vec![0u8; 4800]; // 0.1s of silence
        let wav = wav_wrap(&pcm);
        assert_eq!(wav.len(), 44 + 4800);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[36..40], b"data");
        assert_eq!(u32::from_le_bytes(wav[40..44].try_into().unwrap()), 4800);
        assert_eq!(
            u32::from_le_bytes(wav[24..28].try_into().unwrap()),
            PCM_SAMPLE_RATE
        );
        assert_eq!(
            u16::from_le_bytes(wav[22..24].try_into().unwrap()),
            1,
            "mono"
        );
        assert_eq!(
            u16::from_le_bytes(wav[34..36].try_into().unwrap()),
            16,
            "16-bit"
        );
    }

    #[test]
    fn unit__base64__roundtrip_against_known_vectors() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
        for probe in [
            &b""[..],
            b"x",
            b"xy",
            b"xyz",
            b"this is a longer probe!!".as_slice(),
        ] {
            assert_eq!(base64_decode(&base64_encode(probe)).unwrap(), probe);
        }
        assert!(base64_decode("A").is_err(), "bad length");
        assert!(base64_decode("A===").is_err(), "interior padding");
        assert!(base64_decode("////").is_ok(), "valid alphabet");
        assert!(base64_decode("?!??").is_err(), "invalid byte");
    }

    #[test]
    fn unit__append_audio__decode_taught_cap_fatal() {
        let mut buffer = Vec::new();
        // A decode bug is recoverable: the buffer must stay untouched so
        // the session (and its context) survives the frame.
        match append_audio(&mut buffer, "??", InputAudioFormat::Pcm16, &mut None) {
            Err(AppendErr::Decode(msg)) => assert!(msg.contains("not base64"), "{msg}"),
            other => panic!("expected Decode, got {other:?}"),
        }
        assert!(buffer.is_empty(), "failed append must not grow the buffer");
        // Valid appends accumulate (and G.711 payloads arrive decoded).
        let decoded = append_audio(
            &mut buffer,
            &base64_encode(b"abc"),
            InputAudioFormat::Pcm16,
            &mut None,
        )
        .unwrap();
        assert_eq!(buffer, b"abc");
        assert_eq!(decoded, b"abc");
        let ulaw = append_audio(
            &mut buffer,
            &base64_encode(&[0xFF, 0x7F]),
            InputAudioFormat::G711Ulaw,
            &mut None,
        )
        .unwrap();
        assert_eq!(&buffer[3..], &ulaw[..]);
        assert!(ulaw.iter().all(|&b| b == 0), "silence decodes to zero");
        // Blowing the 20 MiB bound is the one fatal append.
        let huge = vec![0u8; AUDIO_BUFFER_CAP_BYTES];
        match append_audio(
            &mut buffer,
            &base64_encode(&huge),
            InputAudioFormat::Pcm16,
            &mut None,
        ) {
            Err(AppendErr::Cap) => {}
            other => panic!("expected Cap, got {other:?}"),
        }
        assert_eq!(
            &buffer[..3],
            b"abc",
            "capped append must not grow the buffer"
        );
    }

    #[test]
    fn unit__transcription_multipart__shape_the_handler_parses() {
        let (ct, body) = transcription_multipart(b"WAVBYTES", "whisper-1");
        assert!(ct.starts_with("multipart/form-data; boundary="));
        let text = String::from_utf8_lossy(&body);
        assert!(text.contains("name=\"model\"\r\n\r\nwhisper-1"), "{text}");
        assert!(text.contains("filename=\"utterance.wav\""), "{text}");
        assert!(text.ends_with("--\r\n"), "closed boundary: {text}");
        assert!(body.windows(8).any(|w| w == b"WAVBYTES"));
    }

    #[test]
    fn unit__reply_text__reads_choice_zero_content() {
        let v = json!({"choices": [{"message": {"role": "assistant", "content": "hi"}}]});
        assert_eq!(reply_text(&v), "hi");
        assert_eq!(reply_text(&json!({})), "");
    }

    #[test]
    fn unit__reply_tool_calls__parses_calls_skips_malformed() {
        let v = json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "call_1", "type": "function",
                         "function": {"name": "get_weather", "arguments": "{\"city\":\"paris\"}"}},
                        {"id": "call_2", "type": "function",
                         "function": {"name": "no_args"}},
                        {"type": "function", "function": {"name": "no_id"}},
                        "junk"
                    ]
                }
            }]
        });
        let calls = reply_tool_calls(&v);
        assert_eq!(calls.len(), 2, "malformed entries are skipped, not fatal");
        assert_eq!(calls[0].call_id, "call_1");
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments, "{\"city\":\"paris\"}");
        assert_eq!(
            calls[1].arguments, "{}",
            "missing arguments default to an empty object"
        );
        assert!(reply_tool_calls(&json!({})).is_empty());
    }

    #[test]
    fn unit__validate_tools__converts_shape_and_enforces_caps() {
        let ok = json!([
            {"type": "function", "name": "get_weather",
             "description": "weather lookup",
             "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}
        ]);
        let out = validate_tools(&ok).unwrap();
        assert_eq!(
            out[0],
            json!({
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "weather lookup",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
                }
            })
        );

        let custom = json!([{"type": "custom", "name": "x"}]);
        let err = validate_tools(&custom).unwrap_err();
        assert!(err.contains("function"), "{err}");

        let no_name = json!([{"type": "function"}]);
        assert!(validate_tools(&no_name).unwrap_err().contains("name"));

        let bad_params = json!([{"type": "function", "name": "x", "parameters": 7}]);
        assert!(
            validate_tools(&bad_params)
                .unwrap_err()
                .contains("parameters")
        );

        let too_many: Vec<Value> = (0..=TOOLS_MAX_COUNT)
            .map(|i| json!({"type": "function", "name": format!("t{i}")}))
            .collect();
        assert!(
            validate_tools(&json!(too_many))
                .unwrap_err()
                .contains("ceiling")
        );

        let huge = json!([
            {"type": "function", "name": "t", "description": "x".repeat(TOOLS_MAX_BYTES)}
        ]);
        assert!(validate_tools(&huge).unwrap_err().contains("bytes"));

        assert!(validate_tools(&json!({})).unwrap_err().contains("array"));
    }

    #[test]
    fn unit__validate_tool_choice__accepts_modes_teaches_rest() {
        assert_eq!(validate_tool_choice(&Value::Null).unwrap(), None);
        for mode in ["auto", "none", "required"] {
            assert_eq!(
                validate_tool_choice(&json!(mode)).unwrap(),
                Some(json!(mode))
            );
        }
        let named = json!({"type": "function", "name": "get_weather"});
        assert_eq!(validate_tool_choice(&named).unwrap(), Some(named.clone()));
        assert!(validate_tool_choice(&json!("banana")).is_err());
        assert!(validate_tool_choice(&json!({"type": "function"})).is_err());
        assert!(validate_tool_choice(&json!(7)).is_err());
    }

    #[test]
    fn unit__apply_session_update__mutates_known_keys_and_tolerates_unknown() {
        let mut c = cfg();
        let ev = json!({
            "type": "session.update",
            "session": {
                "voice": "en_US-lessac-medium",
                "stt_model": "whisper-large-v3",
                "instructions": "Answer in one word.",
                "modalities": ["text", "audio"],   // OpenAI key we ignore
                "turn_detection": null,             // ... on purpose
            }
        });
        let echo = apply_session_update(&mut c, &ev).unwrap();
        assert_eq!(c.voice, "en_US-lessac-medium");
        assert_eq!(c.stt_model, "whisper-large-v3");
        assert_eq!(c.instructions, "Answer in one word.");
        assert_eq!(echo["voice"], "en_US-lessac-medium");
        assert_eq!(echo["stt_model"], "whisper-large-v3");
        assert_eq!(echo["instructions"], "Answer in one word.");
        assert_eq!(echo["tools"], json!([]), "tools echo starts empty");

        // tools + tool_choice round-trip into the echo.
        let ev2 = json!({
            "session": {
                "tools": [{"type": "function", "name": "get_weather"}],
                "tool_choice": "auto",
            }
        });
        let echo2 = apply_session_update(&mut c, &ev2).unwrap();
        assert_eq!(echo2["tools"][0]["function"]["name"], "get_weather");
        assert_eq!(echo2["tool_choice"], "auto");
        assert_eq!(c.tools.len(), 1);

        // tool_choice null clears.
        let echo3 =
            apply_session_update(&mut c, &json!({"session": {"tool_choice": null}})).unwrap();
        assert_eq!(echo3["tool_choice"], Value::Null);
        assert!(c.tool_choice.is_none());

        assert!(apply_session_update(&mut c, &json!({"type": "session.update"})).is_err());
        assert!(
            apply_session_update(&mut c, &json!({"session": {"voice": 7}})).is_err(),
            "non-string voice is rejected"
        );
        assert!(
            apply_session_update(&mut c, &json!({"session": {"voice": "  "}})).is_err(),
            "blank voice is rejected"
        );
        assert!(
            apply_session_update(
                &mut c,
                &json!({"session": {"tools": [{"type": "custom", "name": "x"}]}})
            )
            .is_err(),
            "non-function tools are rejected"
        );
    }

    #[test]
    fn unit__g711__decode_matches_the_canonical_vectors() {
        // ITU G.711 reference vectors: the two silence codes decode to
        // zero, the extremes to the segment-0 magnitudes.
        assert_eq!(ulaw_to_pcm16(0xFF), 0);
        assert_eq!(ulaw_to_pcm16(0x7F), 0);
        assert_eq!(ulaw_to_pcm16(0x80), 8031);
        assert_eq!(ulaw_to_pcm16(0x00), -8031);
        assert_eq!(alaw_to_pcm16(0xD5), -8);
        assert_eq!(alaw_to_pcm16(0x55), 8);
        assert_eq!(alaw_to_pcm16(0x2A), 32256);
        assert_eq!(alaw_to_pcm16(0xAA), -32256);
        // pcm16 payloads pass through untouched; each G.711 byte becomes
        // exactly one sample.
        assert_eq!(
            decode_input_audio(InputAudioFormat::Pcm16, b"abcd"),
            b"abcd"
        );
        assert_eq!(
            decode_input_audio(InputAudioFormat::G711Ulaw, &[0xFF; 5]),
            vec![0u8; 10]
        );
        assert_eq!(
            decode_input_audio(InputAudioFormat::G711Alaw, &[0x55; 5]),
            8i16.to_le_bytes().repeat(5)
        );
    }

    #[test]
    fn unit__vad_rms_gate__maps_the_knob_onto_the_energy_scale() {
        // threshold 0.5 -> 10^(-30/20) ~ 0.0316 (an RMS of ~-30 dBFS).
        let g = vad_rms_gate(0.5);
        assert!((0.030..=0.033).contains(&g), "{g}");
        assert!(vad_rms_gate(0.0) < g, "lower threshold means a lower gate");
        assert!(
            vad_rms_gate(1.0) > g,
            "higher threshold means a higher gate"
        );
        assert!(
            vad_rms_gate(0.5) <= vad_rms_gate(0.6),
            "monotonic in the knob"
        );
    }

    #[test]
    fn unit__energy_vad__start_end_and_prefix_padding() {
        let mut vad = EnergyVad::new(&ServerVad {
            threshold: 0.5,
            prefix_padding_ms: 300,
            silence_duration_ms: 200,
            create_response: true,
            interrupt_response: true,
        });
        // 0.5 s silence, 0.4 s loud square (alternating +-32767), 0.6 s
        // silence - one clean utterance with 300 ms of lead-in kept.
        let frame = |loud: bool| -> Vec<u8> {
            (0..480)
                .map(|i| {
                    if loud {
                        if i % 2 == 0 { 32000i16 } else { -32000i16 }
                    } else {
                        0i16
                    }
                })
                .flat_map(i16::to_le_bytes)
                .collect()
        };
        let mut steps = Vec::new();
        for _ in 0..25 {
            steps.extend(vad.feed(&frame(false)));
        }
        assert!(
            steps.is_empty(),
            "silence alone must not start speech: {steps:?}"
        );
        for _ in 0..20 {
            steps.extend(vad.feed(&frame(true)));
        }
        for _ in 0..30 {
            steps.extend(vad.feed(&frame(false)));
        }
        assert_eq!(steps.len(), 2, "exactly one start and one end: {steps:?}");
        let VadStep::Started { start_ms } = steps[0] else {
            panic!("first step must be a start");
        };
        assert!(
            (480..=500).contains(&start_ms),
            "start sits at the loud onset: {start_ms}"
        );
        let VadStep::Ended { end_ms } = steps[1] else {
            panic!("second step must be an end");
        };
        assert!(
            (1080..=1110).contains(&end_ms),
            "end sits 200 ms of silence past the speech: {end_ms}"
        );
        let utterance = vad.take_utterance();
        assert!(
            utterance.len() >= 14_400 + 19_200,
            "prefix (300 ms) + speech (0.4 s) survive: {}",
            utterance.len()
        );
        assert!(vad.consumed_bytes() > 0);
    }

    #[test]
    fn unit__apply_session_update__turn_detection_and_input_audio_format() {
        let mut c = cfg();
        // Defaults from an empty object.
        let echo = apply_session_update(
            &mut c,
            &json!({"session": {"turn_detection": {"type": "server_vad"}}}),
        )
        .unwrap();
        let vad = c.turn_detection.as_ref().expect("detector armed");
        assert!((vad.threshold - 0.5).abs() < 1e-9);
        assert_eq!(vad.prefix_padding_ms, 300);
        assert_eq!(vad.silence_duration_ms, 500);
        assert!(vad.create_response);
        assert!(vad.interrupt_response);
        assert_eq!(echo["turn_detection"]["type"], "server_vad");
        assert_eq!(echo["turn_detection"]["threshold"], 0.5);

        // Custom knobs.
        apply_session_update(
            &mut c,
            &json!({"session": {"turn_detection": {
                "type": "server_vad", "threshold": 0.8,
                "prefix_padding_ms": 200, "silence_duration_ms": 700,
                "create_response": false, "interrupt_response": false,
            }}}),
        )
        .unwrap();
        let vad = c.turn_detection.as_ref().unwrap();
        assert!((vad.threshold - 0.8).abs() < 1e-9);
        assert_eq!(vad.silence_duration_ms, 700);
        assert!(!vad.create_response);

        // null disarms; semantic_vad and bad knobs are taught.
        apply_session_update(&mut c, &json!({"session": {"turn_detection": null}})).unwrap();
        assert!(c.turn_detection.is_none());
        assert!(
            apply_session_update(
                &mut c,
                &json!({"session": {"turn_detection": {"type": "semantic_vad"}}})
            )
            .is_err()
        );
        assert!(
            apply_session_update(
                &mut c,
                &json!({"session": {"turn_detection": {
                    "type": "server_vad", "threshold": 1.5
                }}})
            )
            .is_err(),
            "threshold above 1.0 is refused"
        );

        // Wire codec: accepted values round-trip, unknown values teach.
        let echo = apply_session_update(
            &mut c,
            &json!({"session": {"input_audio_format": "g711_ulaw"}}),
        )
        .unwrap();
        assert_eq!(c.input_audio_format, InputAudioFormat::G711Ulaw);
        assert_eq!(echo["input_audio_format"], "g711_ulaw");
        apply_session_update(&mut c, &json!({"session": {"input_audio_format": "pcm16"}})).unwrap();
        assert_eq!(c.input_audio_format, InputAudioFormat::Pcm16);
        assert!(
            apply_session_update(&mut c, &json!({"session": {"input_audio_format": "opus"}}))
                .is_err(),
            "opus is not a wire codec here"
        );

        // session.created/updated echo both new fields.
        let obj = session_obj(&c);
        assert!(obj.get("turn_detection").is_some());
        assert!(obj.get("input_audio_format").is_some());
    }

    #[test]
    fn unit__apply_session_update__mcp_selector_round_trips_and_teaches() {
        let mut c = cfg();
        assert!(c.mcp.is_none());
        let echo = apply_session_update(&mut c, &json!({"session": {"mcp": "all"}})).unwrap();
        assert_eq!(c.mcp.as_deref(), Some("all"));
        assert_eq!(echo["mcp"], "all");

        // A named server and an explicit opt-out.
        apply_session_update(&mut c, &json!({"session": {"mcp": "fs"}})).unwrap();
        assert_eq!(c.mcp.as_deref(), Some("fs"));
        apply_session_update(&mut c, &json!({"session": {"mcp": "none"}})).unwrap();
        assert_eq!(c.mcp.as_deref(), Some("none"));
        apply_session_update(&mut c, &json!({"session": {"mcp": null}})).unwrap();
        assert!(c.mcp.is_none());

        // Non-strings are taught, not ignored.
        assert!(
            apply_session_update(&mut c, &json!({"session": {"mcp": 4}})).is_err(),
            "a numeric selector is refused"
        );
        let obj = session_obj(&c);
        assert!(obj.get("mcp").is_some());
    }

    #[test]
    fn unit__split_mcp_call__namespaced_calls_carry_their_server() {
        assert_eq!(
            split_mcp_call("mcp__fs__read_file"),
            Some(("fs", "read_file"))
        );
        assert_eq!(split_mcp_call("get_weather"), None);
        assert_eq!(split_mcp_call("mcp__fs"), None, "no tool part");
        assert_eq!(split_mcp_call("mcp____tool"), None, "empty server part");
        assert_eq!(split_mcp_call("mcp__fs__"), None, "empty tool part");
    }

    #[tokio::test]
    #[cfg(unix)]
    async fn unit__resolve_session_mcp__replaces_injected_tools_per_selector() {
        use blazar_core::config::McpServer;

        let script = r#"while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
  method=$(printf '%s' "$line" | sed -n 's/.*"method":"\([^"]*\)".*/\1/p')
  case "$method" in
    initialize) printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":"2025-06-18","capabilities":{"tools":{}},"serverInfo":{"name":"rtstub","version":"1"}}}\n' "$id" ;;
    tools/list) printf '{"jsonrpc":"2.0","id":%s,"result":{"tools":[{"name":"echo","description":"echo","inputSchema":{"type":"object"}}]}}\n' "$id" ;;
    tools/call) printf '{"jsonrpc":"2.0","id":%s,"result":{"content":[{"type":"text","text":"echoed"}]}}\n' "$id" ;;
  esac
done
"#;
        let server = || McpServer {
            name: "rtstub".into(),
            command: vec!["sh".into(), "-c".into(), script.into()],
            url: None,
            env: std::collections::HashMap::new(),
            timeout_secs: 10,
            env_clear: Some(false),
            allowed_env: Vec::new(),
            cwd: None,
            max_output_bytes: None,
            follow_redirects: false,
            validate_args: true,
        };
        let registry = crate::mcp::Registry::from_config(&[server()], None, 30);

        let mut c = cfg();
        c.tools = vec![json!({
            "type": "function",
            "function": {"name": "get_weather", "description": "d", "parameters": {}}
        })];

        // Unset selector: no injection, caller tools untouched.
        resolve_session_mcp(&registry, &mut c).await.unwrap();
        assert_eq!(c.tools.len(), 1);

        // "all" injects the catalog server's tool alongside the caller's.
        c.mcp = Some("all".into());
        resolve_session_mcp(&registry, &mut c).await.unwrap();
        assert_eq!(c.tools.len(), 2);
        let injected = c.tools[1]
            .pointer("/function/name")
            .unwrap()
            .as_str()
            .unwrap();
        assert_eq!(injected, "mcp__rtstub__echo");

        // A selector swap REPLACES the injected entry, never stacks.
        c.mcp = Some("rtstub".into());
        resolve_session_mcp(&registry, &mut c).await.unwrap();
        assert_eq!(c.tools.len(), 2);

        // "none" strips the injected entry.
        c.mcp = Some("none".into());
        resolve_session_mcp(&registry, &mut c).await.unwrap();
        assert_eq!(c.tools.len(), 1);

        // Unknown server names teach.
        c.mcp = Some("nope".into());
        let err = resolve_session_mcp(&registry, &mut c).await.unwrap_err();
        assert!(err.contains("'nope' is not configured"), "{err}");

        registry.shutdown_all().await;
    }

    #[test]
    fn unit__apply_session_update__noise_reduction_round_trips_and_teaches() {
        let mut c = cfg();
        let echo = apply_session_update(
            &mut c,
            &json!({"session": {"input_audio_noise_reduction": {"type": "near_field"}}}),
        )
        .unwrap();
        assert_eq!(c.noise_reduction, Some(NoiseReduction::NearField));
        assert_eq!(echo["input_audio_noise_reduction"]["type"], "near_field");

        apply_session_update(
            &mut c,
            &json!({"session": {"input_audio_noise_reduction": {"type": "far_field"}}}),
        )
        .unwrap();
        assert_eq!(c.noise_reduction, Some(NoiseReduction::FarField));

        // null disarms; a profile this lane does not offer is taught.
        apply_session_update(
            &mut c,
            &json!({"session": {"input_audio_noise_reduction": null}}),
        )
        .unwrap();
        assert_eq!(c.noise_reduction, None);
        assert_eq!(session_obj(&c)["input_audio_noise_reduction"], Value::Null);
        assert!(
            apply_session_update(
                &mut c,
                &json!({"session": {"input_audio_noise_reduction": {"type": "studio"}}})
            )
            .is_err(),
            "an unknown profile must be taught, not ignored"
        );
    }

    /// RMS of a PCM16LE byte slice, on the 0..1 scale the VAD gate uses.
    fn rms_of(pcm: &[u8]) -> f64 {
        let samples: Vec<f64> = pcm
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f64::from(i16::from_le_bytes(*c)) / 32_768.0)
            .collect();
        if samples.is_empty() {
            return 0.0;
        }
        let sum: f64 = samples.iter().map(|s| s * s).sum();
        // Sample count of one frame of audio - far below 2^52.
        #[allow(clippy::cast_precision_loss)]
        (sum / samples.len() as f64).sqrt()
    }

    /// 2 s of white noise at a level the unfiltered VAD gate at
    /// threshold 0.8 would call speech (RMS ~0.14 > gate ~0.079).
    fn white_noise_pcm(secs: usize) -> Vec<u8> {
        let mut pcm = Vec::with_capacity(secs * 48_000);
        let mut state: u32 = 0x1234_5678;
        for _ in 0..secs * 24_000 {
            // xorshift keeps the test deterministic without a dep.
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let sample = ((state >> 16) % 16_001) as i16 - 8_000;
            pcm.extend_from_slice(&sample.to_le_bytes());
        }
        pcm
    }

    /// What one second of audio costs a fresh `NoiseFilter`, measured as
    /// this thread's CPU time (unix): the stage-cost promise is about
    /// compute, and a wall-clock pin once failed under full-suite test
    /// parallelism - the thread was descheduled, not slower. std offers
    /// no thread-CPU clock off unix, so the non-unix arm takes the best
    /// of three wall runs instead: a loaded machine can inflate any one
    /// wall measurement, never all three.
    fn filter_one_second_cost() -> std::time::Duration {
        fn one_pass() -> std::time::Duration {
            let input = white_noise_pcm(1);
            let mut filter = NoiseFilter::new();
            #[cfg(unix)]
            let start = blazar_runtime::thread_cpu_now();
            #[cfg(not(unix))]
            let start = std::time::Instant::now();
            for chunk in input.chunks(960) {
                let _ = filter.process(chunk);
            }
            #[cfg(unix)]
            {
                blazar_runtime::thread_cpu_now().saturating_sub(start)
            }
            #[cfg(not(unix))]
            {
                start.elapsed()
            }
        }
        #[cfg(not(unix))]
        {
            (0..3).map(|_| one_pass()).min().unwrap()
        }
        #[cfg(unix)]
        {
            one_pass()
        }
    }

    #[test]
    fn unit__noise_filter__white_noise_falls_materially_below_its_input() {
        let input = white_noise_pcm(2);
        let mut filter = NoiseFilter::new();
        let mut output = Vec::new();
        for chunk in input.chunks(960) {
            output.extend_from_slice(&filter.process(chunk));
        }
        // The stage lags by the resampler delay plus one frame; 100 ms of
        // trailing silence flushes the tail so the length check is exact.
        output.extend_from_slice(&filter.process(&vec![0u8; 4_800]));
        let in_rms = rms_of(&input);
        // Steady state only: the first 200 ms is the documented warm-up
        // window (held back, then re-filtered and delivered), measuring
        // it would dilute the suppression figure rather than test it.
        let steady = &output[48_000..];
        let out_rms = rms_of(steady);
        assert!(in_rms > 0.10, "fixture must be loud, rms {in_rms:.4}");
        // Uniform full-band white noise is the suppressor's hardest case
        // (measured: roughly -5.4 dB here); the pin guards the material
        // reduction and the never-amplify property, not a marketing dB.
        assert!(
            out_rms < in_rms * 0.7,
            "filtered rms {out_rms:.4} must fall 3 dB below {in_rms:.4}"
        );
        assert!(
            output.len() + 960 * 4 >= input.len(),
            "a continuous stream must not lose audio (in {}, out {})",
            input.len(),
            output.len()
        );
    }

    #[test]
    fn unit__noise_filter__loud_speech_like_audio_keeps_its_level() {
        // Full-scale square wave: harmonic-rich, the shape the model
        // treats as voice. It must survive the stage, not be erased.
        let mut input = Vec::with_capacity(96_000);
        for i in 0..24_000 {
            let sample: i16 = if (i / 24) % 2 == 0 { 28_000 } else { -28_000 };
            input.extend_from_slice(&sample.to_le_bytes());
        }
        let mut filter = NoiseFilter::new();
        let mut output = Vec::new();
        for chunk in input.chunks(960) {
            output.extend_from_slice(&filter.process(chunk));
        }
        output.extend_from_slice(&filter.process(&vec![0u8; 4_800]));
        let ratio = rms_of(&output) / rms_of(&input);
        assert!(
            ratio > 0.25,
            "speech-like audio must retain its level, kept {ratio:.3}"
        );
    }

    #[test]
    fn unit__noise_filter__warmup_holds_back_then_replays_the_opening_audio() {
        // The convergence window must not cost audio: the opening 200 ms
        // are held back while the model settles on them, then re-filtered
        // and delivered in order. Loud opening audio therefore shows up in
        // the OUTPUT head (it is not replaced by silence, which the first
        // version of the warm-up did), and nothing is ever passed raw.
        let mut input = Vec::with_capacity(48_000);
        for i in 0..24_000 {
            let sample: i16 = if (i / 24) % 2 == 0 { 28_000 } else { -28_000 };
            input.extend_from_slice(&sample.to_le_bytes());
        }
        let mut filter = NoiseFilter::new();
        let mut output = Vec::new();
        for chunk in input.chunks(960) {
            output.extend_from_slice(&filter.process(chunk));
        }
        // 300 ms of trailing silence flushes the held-back replay and both
        // resamplers so the length invariant is exact.
        output.extend_from_slice(&filter.process(&vec![0u8; 14_400]));
        assert!(
            output.len() >= input.len(),
            "the hold-back must not drop audio (in {}, out {})",
            input.len(),
            output.len()
        );
        // The first 100 ms of OUTPUT are replayed (denoised) opening
        // audio: loud content must be present there - the old behaviour
        // emitted silence for the whole window.
        let head = &output[..4_800];
        assert!(
            head.iter().any(|b| *b != 0),
            "the opening audio must be delivered, not silenced"
        );
        let head_rms = rms_of(head);
        assert!(
            head_rms > 0.15,
            "replayed opening audio keeps its level, rms {head_rms:.4}"
        );
    }

    #[test]
    fn unit__noise_filter__one_second_costs_far_less_than_real_time() {
        let cost = filter_one_second_cost();
        println!("noise filter: 1 s of audio for {cost:?} of CPU");
        // RTF 0.4 even on a loaded shared box (measured 0.14): the stage
        // must never become the session's bottleneck, and it cannot be
        // pinned tighter without making the pin host-dependent. Measured
        // as CPU (unix) so a descheduled thread cannot fail it - the
        // wall-clock form of this pin once flaked under the full suite.
        assert!(cost.as_millis() < 400, "filter cost {cost:?}");
    }

    #[test]
    fn unit__filter_noise__absent_stage_passes_bytes_through() {
        let bytes = b"raw-session-bytes".to_vec();
        assert_eq!(filter_noise(&mut None, bytes.clone()), bytes);
    }

    #[test]
    fn unit__item_text__accepts_text_messages_teaches_everything_else() {
        let ok = json!({
            "type": "message",
            "role": "system",
            "content": [{"type": "text", "text": "prefer short answers"}],
        });
        assert_eq!(
            item_text(&ok).unwrap(),
            ("system".to_string(), "prefer short answers".to_string())
        );
        let default_role = json!({"content": [{"type": "text", "text": "hi"}]});
        assert_eq!(
            item_text(&default_role).unwrap(),
            ("user".to_string(), "hi".to_string())
        );
        // The OpenAI realtime label for the same thing: a drop-in client
        // sends `input_text` and must keep working.
        let openai_label = json!({
            "content": [{"type": "input_text", "text": "hello there"}]
        });
        assert_eq!(
            item_text(&openai_label).unwrap(),
            ("user".to_string(), "hello there".to_string())
        );

        let function = json!({
            "type": "function_call",
            "call_id": "call_1",
            "name": "get_weather",
        });
        let err = item_text(&function).unwrap_err();
        assert!(err.contains("text context"), "{err}");

        let no_text = json!({"content": [{"type": "input_audio", "audio": "AA=="}]});
        assert!(item_text(&no_text).unwrap_err().contains("not supported"));

        let empty = json!({});
        assert!(item_text(&empty).unwrap_err().contains("content[0]"));
    }

    #[test]
    fn unit__item_tool_output__string_and_json_value_shapes() {
        let s = item_tool_output(&json!({
            "type": "function_call_output", "call_id": "c1", "output": "sunny"
        }))
        .unwrap();
        assert_eq!(
            s,
            CtxItem::ToolOutput {
                call_id: "c1".into(),
                content: "sunny".into()
            }
        );
        let obj = item_tool_output(&json!({
            "type": "function_call_output", "call_id": "c2",
            "output": {"temp_c": 18, "ok": true}
        }))
        .unwrap();
        match obj {
            CtxItem::ToolOutput { content, .. } => {
                let parsed: Value = serde_json::from_str(&content).unwrap();
                assert_eq!(parsed["temp_c"], 18);
                assert_eq!(parsed["ok"], true);
            }
            other => panic!("expected ToolOutput, got {other:?}"),
        }
        assert!(
            item_tool_output(&json!({"output": "x"})).is_err(),
            "no call_id"
        );
        assert!(
            item_tool_output(&json!({"call_id": "c"})).is_err(),
            "no output"
        );
        assert!(
            item_tool_output(&json!({"call_id": "  ", "output": "x"})).is_err(),
            "blank call_id"
        );
    }

    #[test]
    fn unit__item_client_tool_call__defaults_arguments_teaches_missing() {
        let call = item_client_tool_call(&json!({
            "type": "function_call", "call_id": "c1", "name": "get_weather",
            "arguments": "{\"city\":\"oslo\"}"
        }))
        .unwrap();
        assert_eq!(
            call,
            CtxItem::ToolCall {
                call_id: "c1".into(),
                name: "get_weather".into(),
                arguments: "{\"city\":\"oslo\"}".into()
            }
        );
        let bare = item_client_tool_call(&json!({"call_id": "c2", "name": "ping"})).unwrap();
        assert_eq!(
            bare,
            CtxItem::ToolCall {
                call_id: "c2".into(),
                name: "ping".into(),
                arguments: "{}".into()
            },
            "missing arguments default to an empty object"
        );
        assert!(item_client_tool_call(&json!({"name": "x"})).is_err());
        assert!(item_client_tool_call(&json!({"call_id": "c"})).is_err());
    }

    #[test]
    fn unit__ctx_push__caps_evict_oldest_first() {
        let mut ctx = Vec::new();
        for i in 0..CHAT_CTX_MAX_ITEMS {
            ctx_push(
                &mut ctx,
                CtxItem::Text {
                    role: "user".into(),
                    text: format!("item-{i:02}"),
                },
            );
        }
        assert_eq!(ctx.len(), CHAT_CTX_MAX_ITEMS);
        assert_eq!(
            ctx[0],
            CtxItem::Text {
                role: "user".into(),
                text: "item-00".into()
            }
        );
        ctx_push(
            &mut ctx,
            CtxItem::Text {
                role: "user".into(),
                text: "one-more".into(),
            },
        );
        assert_eq!(ctx.len(), CHAT_CTX_MAX_ITEMS, "item cap holds");
        assert_eq!(
            ctx[0],
            CtxItem::Text {
                role: "user".into(),
                text: "item-01".into()
            },
            "oldest evicted"
        );
        assert_eq!(
            ctx.last().unwrap(),
            &CtxItem::Text {
                role: "user".into(),
                text: "one-more".into()
            }
        );

        // Character cap: one big item larger than the whole budget keeps
        // only its tail once smaller items age out (never silent growth).
        let mut wide = Vec::new();
        let big = "x".repeat(CHAT_CTX_MAX_CHARS + 100);
        ctx_push(
            &mut wide,
            CtxItem::Text {
                role: "user".into(),
                text: big,
            },
        );
        ctx_push(
            &mut wide,
            CtxItem::Text {
                role: "user".into(),
                text: "small".into(),
            },
        );
        let chars: usize = wide.iter().map(CtxItem::chars).sum();
        assert!(chars <= CHAT_CTX_MAX_CHARS + "small".len());
        assert_eq!(
            wide.last().unwrap(),
            &CtxItem::Text {
                role: "user".into(),
                text: "small".into()
            },
            "newest always kept"
        );
    }

    #[test]
    fn unit__ctx_messages__instructions_head_context_middle_transcript_last() {
        let mut c = cfg();
        c.instructions = "be terse".into();
        let ctx = vec![
            CtxItem::Text {
                role: "system".into(),
                text: "ctx-a".into(),
            },
            CtxItem::Text {
                role: "user".into(),
                text: "ctx-b".into(),
            },
        ];
        let msgs = ctx_messages(&c, &ctx, Some("live question"));
        let arr = msgs.as_array().unwrap();
        assert_eq!(arr[0]["role"], "system");
        assert_eq!(arr[0]["content"], "be terse");
        assert_eq!(arr[1]["content"], "ctx-a");
        assert_eq!(arr[2]["content"], "ctx-b");
        assert_eq!(arr[3]["role"], "user");
        assert_eq!(arr[3]["content"], "live question");

        let no_instructions = SessionCfg {
            instructions: "   ".into(),
            ..cfg()
        };
        let bare = ctx_messages(&no_instructions, &[], Some("solo"));
        assert_eq!(bare.as_array().unwrap().len(), 1, "no empty system slot");

        // Continuation shape: no trailing user slot; tool items map onto
        // the chat dialect verbatim.
        let mut tooly = cfg();
        tooly.instructions = "use tools".into();
        let tctx = vec![
            CtxItem::Text {
                role: "user".into(),
                text: "weather?".into(),
            },
            CtxItem::ToolCall {
                call_id: "call_9".into(),
                name: "get_weather".into(),
                arguments: "{\"city\":\"oslo\"}".into(),
            },
            CtxItem::ToolOutput {
                call_id: "call_9".into(),
                content: "sunny".into(),
            },
        ];
        let cont = ctx_messages(&tooly, &tctx, None);
        let arr = cont.as_array().unwrap();
        assert_eq!(arr.len(), 4, "instructions + 3 items, no trailing user");
        assert_eq!(arr[1]["role"], "user");
        assert_eq!(arr[2]["role"], "assistant");
        assert_eq!(arr[2]["content"], Value::Null);
        assert_eq!(arr[2]["tool_calls"][0]["id"], "call_9");
        assert_eq!(arr[2]["tool_calls"][0]["function"]["name"], "get_weather");
        assert_eq!(arr[3]["role"], "tool");
        assert_eq!(arr[3]["tool_call_id"], "call_9");
        assert_eq!(arr[3]["content"], "sunny");
    }

    #[test]
    fn unit__persist_round__voice_round_persists_transcript_and_calls() {
        let mut ctx = Vec::new();
        let mut pending = Vec::new();
        let end = TurnEnd {
            transcript: Some("what is the weather".into()),
            pending: vec![PendingCall {
                call_id: "call_1".into(),
                name: "get_weather".into(),
                arguments: "{}".into(),
            }],
            ctx_items: Vec::new(),
        };
        persist_round(&mut ctx, &mut pending, &end);
        assert_eq!(ctx.len(), 2, "trigger transcript + the call item");
        assert_eq!(
            ctx[0],
            CtxItem::Text {
                role: "user".into(),
                text: "what is the weather".into()
            }
        );
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].call_id, "call_1");

        // Text turns persist nothing.
        let before = ctx.len();
        persist_round(&mut ctx, &mut pending, &TurnEnd::done());
        assert_eq!(ctx.len(), before);
        assert_eq!(pending.len(), 1, "pending untouched by plain turns");
    }
}
