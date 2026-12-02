//! `/v1/audio/transcriptions` + `/v1/audio/translations`: three lanes.
//!
//! Decision order:
//! (1) explicit remote intent (`name:model`) always forwards - the user
//!     named a remote;
//! (2) engine-row lane when the model field names a pulled llama.cpp
//!     row: the request rides the child's native
//!     `/v1/audio/transcriptions` (mtmd audio tower), buffered-only,
//!     with the child's `{"type":"transcript.text.done"}` event
//!     normalized to the `OpenAI` `{"text": ...}` shape;
//! (3) local whisper.cpp lane when whisper-server + at least one ggml
//!     model are installed (lazy child, hot model swap);
//! (4) otherwise a teaching error.
//!
//! Multipart is parsed binary-safe: parts split ONLY on the exact random
//! boundary - audio bytes cannot forge one.
//!
//! The local lane REBUILDS the multipart from a verified field
//! whitelist (upstream has no OpenAI-compatible audio route - `/inference`
//! is the whole surface), so transcription/translation ride the same
//! lazy child. `/v1/audio/translations` forces `translate=true` on the
//! rebuilt request; upstream reports `"task": "translate"` back.
//! `timestamp_granularities` is consumed gateway-side: it forces the
//! `verbose_json` shape, turns on the engine's token timing, and the
//! gateway folds token timings into `segments[].words` (engine-derived
//! only - never interpolated).
//!
//! Async: upstream `/inference` is sync-only (no job surface to relay,
//! unlike the sd-server image lane), so `"async": "true"` as a form
//! field runs the same forward inside a spawned task and hands back a
//! gateway-owned job handle - `/v1/audio/jobs/{id}` polls it,
//! `/v1/audio/jobs/{id}/cancel` aborts the wait. Jobs die with the
//! gateway process, the same lifetime truth the image lane attaches to
//! its children.
//!
//! Streaming (F6): upstream has no partial-transcription surface (the
//! server is mutex-serialized batch), so `"stream": "true"` implements
//! progressive decode gateway-side - WAV PCM inputs split into
//! frame-aligned windows decoded sequentially on the same lazy child,
//! one SSE `chunk.completed` per window and a final
//! `transcript.completed`. Zero throughput cost: the child serializes
//! requests anyway, the windows are the same total decode.

use std::collections::HashMap;
use std::sync::Arc;

use axum::Extension;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, Method, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use blazar_runtime::whisper;
use futures::StreamExt as _;

use crate::error_codes::BlazarCode;
use crate::proxy::openai_error;
use crate::remotes::split_remote;
use crate::state::AppState;

/// One parsed multipart part (cloned into async job tasks, which
/// outlive the request that received the bytes).
#[derive(Clone)]
pub(crate) struct Part {
    pub(crate) name: String,
    pub(crate) filename: Option<String>,
    pub(crate) content_type: Option<String>,
    pub(crate) data: Vec<u8>,
}

/// Boundary-aware multipart split (RFC 2046 essentials: `--boundary`
/// delimiters, CRLF-separated part headers, `--boundary--` terminator).
/// Returns None on structural garbage (caller 400s).
pub(crate) fn parse_multipart(body: &[u8], content_type: &str) -> Option<Vec<Part>> {
    let boundary = content_type
        .split(';')
        .map(str::trim)
        .find_map(|p| p.strip_prefix("boundary="))?
        .trim_matches('"');
    let delim = format!("--{boundary}");
    let mut parts = Vec::new();
    let mut pos = 0usize;
    while let Some(rel) = find_sub(&body[pos..], delim.as_bytes()) {
        let mut seg_start = pos + rel + delim.len();
        // Terminator?
        if body[seg_start..].starts_with(b"--") {
            break;
        }
        // Each delimiter is followed by CRLF before part headers.
        if body[seg_start..].starts_with(b"\r\n") {
            seg_start += 2;
        } else if body[seg_start..].starts_with(b"\n") {
            seg_start += 1;
        }
        let Some(hdr_end_rel) = find_sub(&body[seg_start..], b"\r\n\r\n")
            .or_else(|| find_sub(&body[seg_start..], b"\n\n"))
        else {
            break;
        };
        let sep_len = if body[seg_start + hdr_end_rel..].starts_with(b"\r\n\r\n") {
            4
        } else {
            2
        };
        let headers_raw = &body[seg_start..seg_start + hdr_end_rel];
        let data_start = seg_start + hdr_end_rel + sep_len;
        // Data runs to the NEXT delimiter that starts a line (preceded
        // by CRLF/LF) - binary audio containing the boundary bytes
        // mid-line is data, not a separator.
        let Some(next) = find_line_delim(body, data_start, delim.as_bytes()) else {
            break;
        };
        let mut data_end = next;
        if data_end >= 2 && &body[data_end - 2..data_end] == b"\r\n" {
            data_end -= 2;
        } else if data_end >= 1 && body[data_end - 1] == b'\n' {
            data_end -= 1;
        }
        parts.push(parse_part(headers_raw, &body[data_start..data_end])?);
        pos = next;
    }
    Some(parts)
}

/// Next delimiter occurrence that begins a line: preceded by CRLF or LF,
/// or at `from` itself (start of body). Mid-line matches are data.
fn find_line_delim(hay: &[u8], from: usize, delim: &[u8]) -> Option<usize> {
    let mut pos = from;
    while let Some(rel) = find_sub(&hay[pos..], delim) {
        let at = pos + rel;
        let line_start = at == from
            || (at >= 2 && &hay[at - 2..at] == b"\r\n")
            || (at >= 1 && hay[at - 1] == b'\n');
        if line_start {
            return Some(at);
        }
        pos = at + 1;
    }
    None
}

fn parse_part(headers_raw: &[u8], data: &[u8]) -> Option<Part> {
    let headers = String::from_utf8_lossy(headers_raw);
    let mut name = None;
    let mut filename = None;
    let mut content_type = None;
    for line in headers.lines() {
        let lower = line.to_ascii_lowercase();
        if lower.starts_with("content-disposition:") {
            for piece in line.split(';').map(str::trim) {
                if let Some(v) = piece.strip_prefix("name=") {
                    name = Some(v.trim_matches('"').to_string());
                } else if let Some(v) = piece.strip_prefix("filename=") {
                    filename = Some(v.trim_matches('"').to_string());
                }
            }
        } else if let Some(v) = lower.strip_prefix("content-type:") {
            content_type = Some(v.trim().to_string());
        }
    }
    Some(Part {
        name: name?,
        filename,
        content_type,
        data: data.to_vec(),
    })
}

fn find_sub(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || hay.len() < needle.len() {
        return None;
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

fn field(parts: &[Part], key: &str) -> Option<String> {
    parts
        .iter()
        .find(|p| p.name == key && p.filename.is_none())
        .map(|p| String::from_utf8_lossy(&p.data).into_owned())
}

/// whisper-server `/inference` fields we forward, live-verified on
/// master b5130 (probe + binary strings). Everything else a client
/// sends is dropped rather than relayed into an upstream 400 - except
/// `timestamp_granularities`, which is CONSUMED gateway-side (see
/// `granularity_plan`): it forces the `verbose_json` shape and turns on
/// token-level timing, whose output the gateway folds into
/// `segments[].words`.
const FORWARDED_FIELDS: &[&str] = &[
    "response_format",
    "language",
    "temperature",
    "prompt",
    "beam_size",
    "no_timestamps",
    "temperature_inc",
    "best_of",
    "offset_t",
    "offset_n",
    "duration",
    "max_context",
    "max_len",
    "split_on_word",
    "word_thold",
    "entropy_thold",
    "logprob_thold",
    "no_fallback",
    "carry_initial_prompt",
    "detect_language",
    "audio_ctx",
    // Token-level timing and non-speech suppression - form-field names
    // verified in the b5130 binary strings.
    "token_timestamps",
    "suppress_non_speech",
    "suppress_nst",
    // Energy-VAD tuning (Silero; the child boots the VAD model when the
    // gateway is configured with one).
    "vad_simple",
    "vad_threshold",
    "vad_min_speech_duration_ms",
    "vad_min_silence_duration_ms",
    "vad_max_speech_duration_s",
    "vad_speech_pad_ms",
    "vad_samples_overlap",
    // Diarization and verbose-json shaping - live-probed on the b5130
    // child: `diarize=true` labels each segment with its channel's
    // speaker index, `no_language_probabilities=true` drops the
    // language_probabilities/detected_language keys from verbose_json.
    "diarize",
    "no_language_probabilities",
    // `translate` is handled by the caller: the transcriptions route
    // relays it as sent; the translations route owns it (always true).
];

/// Rebuilt `/inference` form fields (pure): whitelisted client fields
/// verbatim, `translate` per the route (`force_translate` overrides any
/// client value - a translations request always translates), and the
/// `response_format=json` default that keeps non-verbose clients on the
/// machine-readable shape (observed live: no default upstream).
fn forwarded_fields(parts: &[Part], force_translate: bool) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for key in FORWARDED_FIELDS {
        if let Some(v) = field(parts, key) {
            out.push(((*key).to_string(), v));
        }
    }
    let translate = if force_translate {
        "true".to_string()
    } else {
        field(parts, "translate").unwrap_or_else(|| "false".to_string())
    };
    out.push(("translate".to_string(), translate));
    if field(parts, "response_format").is_none() {
        out.push(("response_format".to_string(), "json".to_string()));
    }
    out
}

/// Rebuilt fields for the streaming lane: the whitelist minus the knobs
/// that would crop or shift a WINDOW instead of the file (a client's
/// `duration`/`offset_t`/`no_timestamps` mean the whole recording, and
/// timestamps are the payload of every streaming event), with
/// `response_format=verbose_json` forced - segments and per-chunk
/// durations are what the SSE events are built from.
fn forwarded_fields_stream(parts: &[Part], force_translate: bool) -> Vec<(String, String)> {
    const WINDOW_SHAPING: &[&str] = &["response_format", "no_timestamps", "duration", "offset_t"];
    forwarded_fields(parts, force_translate)
        .into_iter()
        .filter(|(k, _)| !WINDOW_SHAPING.contains(&k.as_str()))
        .chain([("response_format".to_string(), "verbose_json".to_string())])
        .collect()
}

/// What the client asked of `timestamp_granularities`. `OpenAI`'s contract
/// only defines `word` and `segment`, and both only ride on
/// `verbose_json` - the gateway enforces exactly that (and derives the
/// `words` arrays itself; see `enrich_verbose_json_with_words`).
#[derive(Debug, Clone, Copy, Default)]
struct Granularity {
    word: bool,
    segment: bool,
}

/// The `diarization_mode` request field: `channel` (the default, and the
/// only mode this gateway offers) is a no-op confirmation; `speaker` is
/// refused with the license reason - no local diarization model with a
/// permissive license has a verified runtime, and pretending otherwise
/// would label channel indices as speakers.
fn parse_diarization_mode(parts: &[Part]) -> Result<(), String> {
    let mut requested: Option<String> = None;
    for p in parts
        .iter()
        .filter(|p| p.name == "diarization_mode" && p.filename.is_none())
    {
        let value = String::from_utf8_lossy(&p.data).trim().to_string();
        if !value.is_empty() {
            requested = Some(value.to_ascii_lowercase());
        }
    }
    match requested.as_deref() {
        None | Some("channel") => Ok(()),
        Some("speaker") => Err(
            "diarization_mode 'speaker' is not offered - no local diarization model with a \
             permissive license has a verified runtime (Sortformer weights are CC-BY-NC-4.0, \
             pyannote weights are gated); the channel mode labels the audio channel \
             (diarization_mode: \"channel\")"
                .to_string(),
        ),
        Some(other) => Err(format!(
            "diarization_mode accepts 'channel' - got {other:?}; 'speaker' is not offered \
             (no permissively-licensed local diarization model has a verified runtime)"
        )),
    }
}

/// Field names a multipart client may carry the granularities in:
/// `OpenAI` SDKs repeat `timestamp_granularities[]` per value; curl users
/// send one `timestamp_granularities` part with comma-separated values.
/// Both parse; values may not mix casings of unknown words.
fn granularity_plan(parts: &[Part]) -> Result<Option<Granularity>, String> {
    let mut raw: Vec<String> = Vec::new();
    for name in ["timestamp_granularities[]", "timestamp_granularities"] {
        for p in parts
            .iter()
            .filter(|p| p.name == name && p.filename.is_none())
        {
            raw.extend(
                String::from_utf8_lossy(&p.data)
                    .split(',')
                    .map(str::trim)
                    .filter(|v| !v.is_empty())
                    .map(ToOwned::to_owned),
            );
        }
    }
    if raw.is_empty() {
        return Ok(None);
    }
    let mut gran = Granularity::default();
    for value in &raw {
        match value.to_ascii_lowercase().as_str() {
            "word" => gran.word = true,
            "segment" => gran.segment = true,
            other => {
                return Err(format!(
                    "timestamp_granularities accepts 'word' or 'segment' - got {other:?}. \
                     Word timings come back as segments[].words on verbose_json (derived \
                     from the engine's token timestamps, never interpolated); segment \
                     timings are always present on verbose_json"
                ));
            }
        }
    }
    // OpenAI's contract: granularities only exist on verbose_json. A
    // client naming another format says two contradictory things -
    // teach instead of silently picking one.
    if let Some(fmt) = field(parts, "response_format")
        && fmt.trim() != "verbose_json"
    {
        return Err(format!(
            "timestamp_granularities requires response_format=verbose_json - request \
             also named {fmt:?}: drop the explicit format (verbose_json is forced) or \
             set it to verbose_json"
        ));
    }
    Ok(Some(gran))
}

/// Apply a granularity plan to the rebuilt field set: `verbose_json`
/// forced (segment/word payloads live on that shape) and word requests
/// turn on the engine's token-level timing.
fn apply_granularity(fields: &mut Vec<(String, String)>, gran: Granularity) {
    set_field(fields, "response_format", "verbose_json");
    if gran.word {
        set_field(fields, "token_timestamps", "true");
    }
}

/// Replace an existing field's value or append it - the rebuilt form
/// must never carry duplicates (upstream reads the first occurrence).
fn set_field(fields: &mut Vec<(String, String)>, key: &str, value: &str) {
    if let Some(slot) = fields.iter_mut().find(|(n, _)| n == key) {
        slot.1 = value.to_string();
    } else {
        fields.push((key.to_string(), value.to_string()));
    }
}

/// `response_format=diarized_json` - a gateway-built format, not an
/// engine one: the child gets `verbose_json` + `diarize=true` and the
/// reply is mapped to the documented diarized shape. Stereo input is
/// what makes the labels meaningful (channel 0 = speaker 0, channel 1 =
/// speaker 1); mono collapses to a single speaker.
fn diarize_requested(parts: &[Part]) -> bool {
    field(parts, "response_format").is_some_and(|f| f.trim() == "diarized_json")
}

/// Engine diarization prefixes segment text with "(speaker N)" - the
/// mapped format carries the label as a field, so the prefix goes.
fn strip_speaker_prefix(text: &str) -> &str {
    let t = text.trim_start();
    let Some(rest) = t.strip_prefix("(speaker ") else {
        return t;
    };
    let Some((_, tail)) = rest.split_once(')') else {
        return t;
    };
    let body = tail.strip_prefix(' ').unwrap_or(tail);
    if body.is_empty() {
        // A bare "(speaker N)" prefix leaves nothing behind.
        return "";
    }
    body
}

/// The `speaker` value the engine may have attached to a segment, kept only
/// when it names a channel: a string of digits (whisper-server's reply) or a
/// bare number. The engine's `?` - it could not pin the segment to exactly
/// one channel - and any other label yield `None`, so the caller omits the
/// field rather than reporting something that is not a channel index.
fn channel_index_label(value: Option<&serde_json::Value>) -> Option<serde_json::Value> {
    match value {
        Some(serde_json::Value::String(label))
            if !label.is_empty() && label.bytes().all(|b| b.is_ascii_digit()) =>
        {
            Some(serde_json::Value::String(label.clone()))
        }
        Some(value @ serde_json::Value::Number(_)) => Some(value.clone()),
        _ => None,
    }
}

/// Map the engine's diarized `verbose_json` to the `diarized_json` reply:
/// `{duration, text, diarization_mode, segments[{id, start, end, text, speaker}]}`.
/// The speaker value is the engine's channel index; a segment the engine
/// left unlabeled, or labeled `?` (it could not pin the segment to one
/// channel), omits the field instead of guessing.
/// `diarization_mode` names what `speaker` means so a client never reads a
/// channel index as an identified person: `"channel"` = the audio channel
/// (0 = left, 1 = right; mono collapses to a single channel).
/// `None` when the body carries no segments array - the caller fails
/// loud rather than relaying a wrong shape under a `diarized_json` name.
fn to_diarized_json(body: &serde_json::Value) -> Option<serde_json::Value> {
    let segments = body.get("segments")?.as_array()?;
    let mut mapped = Vec::with_capacity(segments.len());
    let mut texts: Vec<String> = Vec::with_capacity(segments.len());
    for (idx, seg) in segments.iter().enumerate() {
        let raw = seg
            .get("text")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        let clean = strip_speaker_prefix(raw);
        texts.push(clean.to_string());
        let mut out = serde_json::json!({
            "id": seg.get("id").cloned().unwrap_or(serde_json::json!(idx)),
            "start": seg.get("start").cloned().unwrap_or(serde_json::json!(0.0)),
            "end": seg.get("end").cloned().unwrap_or(serde_json::json!(0.0)),
            "text": clean,
        });
        if let Some(speaker) = channel_index_label(seg.get("speaker")) {
            out["speaker"] = speaker;
        }
        mapped.push(out);
    }
    Some(serde_json::json!({
        "duration": body.get("duration").cloned().unwrap_or(serde_json::json!(0)),
        "text": texts.join(" ").trim().to_string(),
        "diarization_mode": DIARIZATION_MODE_CHANNEL,
        "segments": mapped,
    }))
}

/// The only diarization this gateway builds today: whisper.cpp's
/// `--diarize` stereo split. A speaker-labelled segment therefore names
/// an audio channel, not an identified person - every `diarized_json`
/// reply and the capabilities menu carry this value so the meaning is
/// never implied.
pub const DIARIZATION_MODE_CHANNEL: &str = "channel";

/// `OpenAI` audio params the local whisper lane cannot honor - each gets
/// a teaching 400 that names the nearest supported thing, never a
/// silent drop.
fn unsupported_field_error(parts: &[Part]) -> Option<String> {
    if let Some(v) = field(parts, "include") {
        return Some(format!(
            "include={v:?} is an OpenAI cloud extra (logprobs) the local whisper lane \
             cannot produce - drop it"
        ));
    }
    if let Some(v) = field(parts, "keywords") {
        return Some(format!(
            "keywords={v:?} biases gpt-transcribe on OpenAI's cloud; the local lane \
             takes `prompt` for vocabulary steering instead"
        ));
    }
    None
}

/// `(start, end)` timing off one `verbose_json` token entry. whisper.cpp
/// serves token timing as a `timestamps` pair; upstream units are
/// milliseconds while segment `start`/`end` are seconds (an upstream
/// quirk the caller normalizes against the segment bound).
fn token_times(token: &serde_json::Value) -> Option<(f64, f64)> {
    let ts = token.get("timestamps")?.as_array()?;
    if ts.len() < 2 {
        return None;
    }
    let (s, e) = (ts[0].as_f64()?, ts[1].as_f64()?);
    (e > s).then_some((s, e))
}

/// Group one segment's timed tokens into `OpenAI` `words` entries, using
/// the engine's own word-boundary convention (a token whose text begins
/// with a space or `▁` starts the next word - the `SentencePiece` marker).
/// Times come only from engine tokens: a word missing any token timing
/// is omitted rather than interpolated. Returns the words (empty when
/// nothing derivable).
fn words_from_tokens(
    tokens: &[serde_json::Value],
    seg_window: Option<(f64, f64)>,
) -> Vec<serde_json::Value> {
    let seg_end = seg_window.map(|(_, end)| end);
    let mut words: Vec<serde_json::Value> = Vec::new();
    let mut current: Option<(String, f64, f64)> = None;
    let flush = |current: &mut Option<(String, f64, f64)>, words: &mut Vec<serde_json::Value>| {
        if let Some((text, start, end)) = current.take()
            && !text.is_empty()
        {
            words.push(serde_json::json!({"word": text, "start": start, "end": end}));
        }
    };
    for token in tokens {
        let Some(text) = token.get("text").and_then(serde_json::Value::as_str) else {
            continue;
        };
        let starts_word = text.starts_with(' ') || text.starts_with('▁');
        let piece = text.trim_start_matches([' ', '▁']);
        if starts_word {
            flush(&mut current, &mut words);
        }
        if piece.is_empty() {
            continue; // a bare separator: word already flushed
        }
        match token_times(token) {
            Some((start, end)) => match &mut current {
                Some((word, s, e)) if !starts_word => {
                    word.push_str(piece);
                    *e = end; // word extends through its last timed token
                }
                _ => current = Some((piece.to_string(), start, end)),
            },
            None => {
                if !starts_word && let Some((word, _, _)) = &mut current {
                    word.push_str(piece); // text rides along, timing stays absent
                } else {
                    flush(&mut current, &mut words); // untimed word start: cannot time it honestly
                }
            }
        }
    }
    flush(&mut current, &mut words);
    // Upstream quirk: token `timestamps` are milliseconds while segment
    // bounds are seconds. A word end beyond the segment's own end (plus
    // slack) but sane once divided by 1000 was milliseconds. Segments
    // past ~9 minutes are ambiguous under this rule - verified against
    // the running child in live validation.
    if let Some(seg_end) = seg_end {
        for w in &mut words {
            let end = w["end"].as_f64().unwrap_or(f64::INFINITY);
            let start = w["start"].as_f64().unwrap_or(f64::INFINITY);
            if end > seg_end + 1.5 && start * 0.001 <= seg_end + 1.5 && end * 0.001 <= seg_end + 1.5
            {
                w["start"] = serde_json::json!(start * 0.001);
                w["end"] = serde_json::json!(end * 0.001);
            }
        }
    }
    // whisper.cpp #4046: under the VAD pre-pass the segment bounds are
    // mapped back onto the upload's clock, but token `timestamps` stay
    // on the VAD chunk's own clock (0-based). Tokens that all end before
    // the segment even starts are on that other clock: move them onto
    // the segment (first word at the segment start) and keep every word
    // inside the segment window. Tokens already inside the window, and
    // segments at 0 s, come out exactly as before.
    if let Some((seg_start, seg_end)) = seg_window
        && seg_start > 0.0
        && !words.is_empty()
        && words
            .iter()
            .all(|w| w["end"].as_f64().is_some_and(|end| end <= seg_start))
    {
        let lead = words
            .iter()
            .filter_map(|w| w["start"].as_f64())
            .fold(f64::INFINITY, f64::min);
        for w in &mut words {
            for key in ["start", "end"] {
                if let Some(t) = w[key].as_f64() {
                    w[key] = serde_json::json!((t - lead + seg_start).clamp(seg_start, seg_end));
                }
            }
        }
    }
    words
}

/// Fold token-level timing into `segments[].words` on a `verbose_json`
/// body (in place, only what the engine actually timed - never
/// interpolated). Engine-served `words` arrays pass through untouched.
/// Returns whether any words surfaced.
fn enrich_verbose_json_with_words(body: &mut serde_json::Value) -> bool {
    let Some(segments) = body.get_mut("segments").and_then(|s| s.as_array_mut()) else {
        return false;
    };
    let mut any = false;
    for seg in segments.iter_mut() {
        if seg
            .get("words")
            .and_then(|w| w.as_array())
            .is_some_and(|a| !a.is_empty())
        {
            any = true; // the engine already served word timings
            continue;
        }
        let Some(tokens) = seg.get("tokens").and_then(|t| t.as_array().cloned()) else {
            continue;
        };
        let seg_window = match (
            seg.get("start").and_then(serde_json::Value::as_f64),
            seg.get("end").and_then(serde_json::Value::as_f64),
        ) {
            (Some(start), Some(end)) => Some((start, end)),
            _ => None,
        };
        let words = words_from_tokens(&tokens, seg_window);
        if !words.is_empty() {
            seg["words"] = serde_json::json!(words);
            any = true;
        }
    }
    any
}

/// One wire-encoded SSE frame. `serde_json`'s Display is single-line
/// JSON, so the data field never breaks early.
fn sse_frame(event: &str, data: &serde_json::Value) -> Vec<u8> {
    format!("event: {event}\ndata: {data}\n\n").into_bytes()
}

/// Shift a decoded chunk's segment timestamps onto the source
/// recording's timeline (`start`/`end` are chunk-relative seconds in
/// upstream's `verbose_json`). Non-numeric or missing fields pass through
/// untouched - the event carries what the decoder reported.
#[allow(clippy::cast_precision_loss)] // ms -> s float for JSON segment times
fn rebase_segments(segments: &mut serde_json::Value, offset_ms: u64) {
    let Some(list) = segments.as_array_mut() else {
        return;
    };
    let shift = offset_ms as f64 / 1000.0;
    for seg in list.iter_mut() {
        for key in ["start", "end"] {
            if let Some(v) = seg.get_mut(key).and_then(|v| v.as_f64()) {
                seg[key] = serde_json::json!(v + shift);
            }
        }
    }
}

/// OpenAI-style transcript events for one decoded window: a
/// `transcript.text.delta` frame and a `transcript.text.segment` frame
/// per segment that carries text. Deltas are segment-granular - the
/// engine answers per window, so finer deltas would be interpolation,
/// not transcription. `seg_seq` numbers segments across the whole
/// stream so `segment_id` stays stable from first delta to final
/// summary.
fn window_transcript_events(segments: &serde_json::Value, seg_seq: &mut u64) -> Vec<Vec<u8>> {
    let mut frames = Vec::new();
    let Some(list) = segments.as_array() else {
        return frames;
    };
    for seg in list {
        let Some(text) = seg.get("text").and_then(serde_json::Value::as_str) else {
            continue;
        };
        if text.trim().is_empty() {
            continue;
        }
        let segment_id = format!("seg_{}", *seg_seq);
        *seg_seq += 1;
        frames.push(sse_frame(
            "transcript.text.delta",
            &serde_json::json!({
                "delta": text,
                "segment_id": segment_id,
            }),
        ));
        frames.push(sse_frame(
            "transcript.text.segment",
            &serde_json::json!({
                "segment": seg,
                "segment_id": segment_id,
            }),
        ));
    }
    frames
}

/// A local-lane fault on its way to the wire: the typed code, the
/// engine's own account of it, and the hint a caller can act on.
#[derive(Debug, Clone, PartialEq, Eq)]
struct LaneFault {
    code: BlazarCode,
    message: String,
    hint: &'static str,
}

impl LaneFault {
    fn new(code: BlazarCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            hint: code.remediation(),
        }
    }

    /// A fault whose cause the caller can name precisely: `hint`
    /// replaces the code's own (an empty hint keeps it).
    fn with_hint(code: BlazarCode, message: impl Into<String>, hint: &'static str) -> Self {
        let hint = if hint.is_empty() {
            code.remediation()
        } else {
            hint
        };
        Self {
            code,
            message: message.into(),
            hint,
        }
    }

    /// A whisper boot failure. Every class keeps the 502 the lane always
    /// rendered - only the code gets specific: config the gateway itself
    /// rejected is a bad gateway request, a child that died or never came
    /// up is an engine crash.
    fn boot(fault: &whisper::WhisperBootFault) -> Self {
        let (code, hint) = match fault {
            whisper::WhisperBootFault::Config(_) => (
                BlazarCode::BadGateway,
                "fix or unset the whisper config named in the message; the engine was never started",
            ),
            whisper::WhisperBootFault::Load(_) => (
                BlazarCode::BadGateway,
                "the child keeps serving its loaded model; retry the request",
            ),
            whisper::WhisperBootFault::Spawn(_) => (
                BlazarCode::EngineCrashed,
                "check that the whisper-server binary is executable and the host can allocate a loopback port",
            ),
            whisper::WhisperBootFault::Exited(_) => (
                BlazarCode::EngineCrashed,
                "the whisper-server binary exited at boot; run it by hand from the engine dir, or reinstall with blazar whisper --install",
            ),
            whisper::WhisperBootFault::Timeout(_) => (
                BlazarCode::EngineCrashed,
                "the engine came up too slowly (cold cache, GPU init); retry the request",
            ),
        };
        Self {
            code,
            message: format!("whisper-server: {fault}"),
            hint,
        }
    }

    /// Wire form for a buffered route: the typed error body.
    fn response(&self) -> Response {
        crate::proxy::lane_fault_with_hint(self.code, &self.message, self.hint)
    }

    /// Wire form for a stream that is already open: the SSE `error`
    /// event carries the same code and hint (the HTTP status is 200 by
    /// then, so `status` names the fault's own).
    fn event(&self) -> serde_json::Value {
        serde_json::json!({
            "message": self.message,
            "status": self.code.http(),
            "blazar_code": self.code.as_str(),
            "details": self.hint,
        })
    }
}

fn field_enabled(fields: &[(String, String)], key: &str) -> bool {
    fields.iter().any(|(k, v)| {
        k == key && matches!(v.trim().to_ascii_lowercase().as_str(), "true" | "1" | "on")
    })
}

/// Hint for a whisper child that died while answering. With the VAD
/// pre-pass on, the death matches whisper.cpp #4191 (a crash when the
/// pre-pass finds no speech), so the hint names the knob to drop;
/// without VAD the code's own remediation stands.
fn inference_crash_hint(fields: &[(String, String)]) -> &'static str {
    if field_enabled(fields, "vad_simple") {
        "whisper-server died mid-request with the VAD pre-pass on - matches whisper.cpp #4191 \
         (a crash when the pre-pass finds no speech); unset vad_simple on this request or the \
         whisper VAD knobs in config and retry"
    } else {
        ""
    }
}

/// Refuse a WAVE upload the gateway itself cannot read, before any
/// engine spends a boot on it. Only RIFF/WAVE is inspected: every other
/// container (mp3, flac, ogg, webm) passes to the child's own decoder,
/// which reports its own format errors. A chunk that declares more bytes
/// than the file carries is a truncated upload - upstream decoders trust
/// that size word (whisper-server and the llama.cpp audio tower alike),
/// so this guard is the only check on the path.
fn wav_upload_fault(upload: &[u8]) -> Option<LaneFault> {
    if upload.len() < 12 || !upload.starts_with(b"RIFF") || &upload[8..12] != b"WAVE" {
        return None;
    }
    blazar_core::wav::parse(upload).err().map(|reason| {
        LaneFault::with_hint(
            BlazarCode::Unprocessable,
            format!("audio upload is not a readable WAVE container: {reason}"),
            "re-export the audio as a well-formed WAV - a chunk declares more bytes than the \
             file carries (a truncated upload) - or send the original mp3/flac/ogg and let the \
             engine decode it",
        )
    })
}

/// Upper bound on the PCM produced by decoding one upload. The upload itself
/// is capped by `MAX_BODY_BYTES`; a compressed container that expands past
/// this would burn memory faster than the engine could ever transcribe it,
/// so such audio stays in its original container for the engine's decoder.
const MAX_DECODED_PCM_BYTES: usize = 256 * 1024 * 1024;

/// Wrap interleaved PCM16 samples in the minimal RIFF/WAVE container the
/// window splitter, the channel diarizer and whisper-server all read
/// natively. Rate and channels are the SOURCE audio's - nothing is
/// resampled or mixed, so stereo survives for `--diarize`.
fn pcm16_wav(samples: &[i16], channels: u16, rate: u32) -> Vec<u8> {
    let data_len = samples.len() * 2;
    let block_align = channels.saturating_mul(2);
    let mut out = Vec::with_capacity(44 + data_len);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(u32::try_from(36 + data_len).unwrap_or(u32::MAX)).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * u32::from(block_align)).to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(u32::try_from(data_len).unwrap_or(u32::MAX)).to_le_bytes());
    for s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

/// Decode any container symphonia knows (mp3, flac, ogg/vorbis, m4a/aac,
/// aiff, wav) into a PCM16 WAVE at the source rate and channel count.
/// `None` = cannot decode (unknown format, mid-stream spec change, corrupt
/// beyond skipping, or PCM past `MAX_DECODED_PCM_BYTES`): the caller keeps
/// the original bytes. Corrupt frames are skipped individually - a scratch
/// in one mp3 frame should not cost the whole transcription.
fn decode_audio_container(data: &[u8], filename: Option<&str>) -> Option<Vec<u8>> {
    use symphonia::core::audio::SampleBuffer;
    use symphonia::core::codecs::{CODEC_TYPE_NULL, DecoderOptions};
    use symphonia::core::errors::Error;
    use symphonia::core::formats::FormatOptions;
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;
    use symphonia::core::probe::Hint;

    let mut hint = Hint::new();
    if let Some(name) = filename
        && let Some((_, ext)) = name.rsplit_once('.')
    {
        hint.with_extension(ext);
    }
    // MediaSource is 'static, so the probe reads an owned copy of the
    // upload (one bounded memcpy - the local lane already cloned the part).
    let mss = MediaSourceStream::new(
        Box::new(std::io::Cursor::new(data.to_vec())),
        symphonia::core::io::MediaSourceStreamOptions::default(),
    );
    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .ok()?;
    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)?;
    let track_id = track.id;
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .ok()?;

    let mut samples: Vec<i16> = Vec::new();
    let mut sample_buf: Option<SampleBuffer<i16>> = None;
    let mut pinned: Option<(u32, u16)> = None; // (rate, channels) fixed by the first buffer
    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(Error::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(_) => return None,
        };
        if packet.track_id() != track_id {
            continue;
        }
        let audio_ref = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(Error::DecodeError(_)) => continue, // one bad frame, not a bad file
            Err(_) => return None,
        };
        let spec = *audio_ref.spec();
        if let Some((rate, channels)) = pinned {
            if spec.rate != rate || u16::try_from(spec.channels.count()).ok() != Some(channels) {
                return None; // mid-stream spec change: refuse rather than mix
            }
        } else {
            pinned = Some((spec.rate, u16::try_from(spec.channels.count()).ok()?));
        }
        let buf = sample_buf.get_or_insert_with(|| {
            let duration = audio_ref.capacity() as u64;
            SampleBuffer::<i16>::new(duration, spec)
        });
        buf.copy_interleaved_ref(audio_ref);
        samples.extend_from_slice(buf.samples());
        if samples.len() * 2 > MAX_DECODED_PCM_BYTES {
            tracing::warn!(
                bytes = samples.len() * 2,
                cap = MAX_DECODED_PCM_BYTES,
                "decoded PCM past the lane cap - forwarding the original container instead"
            );
            return None;
        }
    }
    let (rate, channels) = pinned?;
    Some(pcm16_wav(&samples, channels, rate))
}

/// Gateway-side decode for the sample-reading lanes (stream windows,
/// stereo diarization). WAVE arrives untouched (the splitter reads it as
/// is); anything else the decoder understands becomes a PCM16 WAVE at the
/// source rate and channels; anything else stays the original bytes - the
/// engine's own decoder still gets a chance, which is exactly today's
/// behavior for undecodable audio.
fn ensure_lane_wav(data: Vec<u8>, filename: Option<&str>, need: bool) -> Vec<u8> {
    if !need || (data.len() >= 12 && data.starts_with(b"RIFF") && &data[8..12] == b"WAVE") {
        return data;
    }
    if let Some(wav) = decode_audio_container(&data, filename) {
        return wav;
    }
    tracing::warn!(
        "stream/diarize lane could not decode this container - forwarding the original bytes as \
         one window"
    );
    data
}

const COLLAPSED_SEGMENTS_WARNING: &str = "whisper-server split this upload into segments of \
     about 0.1 s: the VAD pre-pass combined with max_len collapses segments (whisper.cpp #4211) \
     - unset max_len or vad_simple for a readable transcript";

/// Names a known engine defect in a successful reply: under the VAD
/// pre-pass combined with a `max_len` cap, whisper-server can split a
/// normal utterance into segments of about 0.1 s (whisper.cpp #4211).
/// The transcript is relayed exactly as the engine produced it - the
/// warning makes the defect observable instead of a silent garble. The
/// two request fields gate every parse, so the common path only scans.
fn collapsed_segment_warning(
    fields: &[(String, String)],
    body: &[u8],
    upload: &[u8],
) -> Option<&'static str> {
    if !field_enabled(fields, "vad_simple") || !fields.iter().any(|(k, _)| k == "max_len") {
        return None;
    }
    // A short upload legitimately yields short segments.
    let upload_secs = blazar_core::wav::parse_lenient(upload)
        .ok()?
        .duration_secs()?;
    if upload_secs <= 1.0 {
        return None;
    }
    let body: serde_json::Value = serde_json::from_slice(body).ok()?;
    let segments = body.get("segments")?.as_array()?;
    if segments.len() < 2 {
        return None;
    }
    let all_tiny = segments.iter().all(|seg| {
        match (
            seg.get("start").and_then(serde_json::Value::as_f64),
            seg.get("end").and_then(serde_json::Value::as_f64),
        ) {
            (Some(start), Some(end)) => end - start <= 0.15,
            _ => false,
        }
    });
    all_tiny.then_some(COLLAPSED_SEGMENTS_WARNING)
}

/// One `/inference` POST against an already-ensured child: rebuilds
/// the multipart from the caller's field set and returns the raw
/// upstream triple. Shared by the sync forward, the async job task,
/// and the streaming lane (one call per progressive window).
async fn inference_post(
    state: &Arc<AppState>,
    port: u16,
    file_bytes: &[u8],
    filename: &str,
    mime: &str,
    fields: &[(String, String)],
) -> Result<(StatusCode, String, Bytes), LaneFault> {
    let mut form = reqwest::multipart::Form::new().part(
        "file",
        reqwest::multipart::Part::bytes(file_bytes.to_vec())
            .file_name(filename.to_string())
            .mime_str(mime)
            .unwrap_or_else(|_| reqwest::multipart::Part::bytes(file_bytes.to_vec())),
    );
    for (key, v) in fields {
        form = form.text(key.clone(), v.clone());
    }
    let url = format!("http://127.0.0.1:{port}/inference");
    let resp = match state.http.post(&url).multipart(form).send().await {
        Ok(r) => r,
        // The child was serving a moment ago: a transport failure now
        // is its death mid-request (upstream #4191 class), not a route
        // problem - the code says so, and the hint names the known
        // trigger when the request carries it.
        Err(e) => {
            return Err(LaneFault::with_hint(
                BlazarCode::EngineCrashed,
                format!("whisper inference: {e:#}"),
                inference_crash_hint(fields),
            ));
        }
    };
    let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let ct = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json")
        .to_string();
    // Body-read failure is a transport fault, not an empty transcript:
    // propagating it keeps every caller of this triple (sync, async job,
    // streaming) from handing the client a success status over no body.
    let bytes = resp.bytes().await.map_err(|e| {
        LaneFault::new(
            BlazarCode::EngineCrashed,
            format!("whisper inference body read: {e}"),
        )
    })?;
    Ok((status, ct, bytes))
}

/// Command that installs the managed VAD model - named by every teaching
/// that stems from no model being available.
pub use whisper::VAD_PULL_COMMAND;

/// The VAD model a whisper child may boot with. The `whisper_vad_model`
/// knob wins when set: a path is taken as given, a bare name is looked
/// up beside the whisper-server binary and then among the managed
/// models. Without the knob the managed Silero model serves once it has
/// been pulled. A knob that resolves to nothing is a teaching error -
/// VAD is an explicit user intent, and silently booting without it
/// would hide the miss.
fn vad_model_path(
    knob: Option<&str>,
    bin: &std::path::Path,
    managed_dir: &std::path::Path,
    managed: Option<std::path::PathBuf>,
) -> Result<Option<std::path::PathBuf>, String> {
    let Some(name) = knob.map(str::trim).filter(|name| !name.is_empty()) else {
        return Ok(managed);
    };
    let mut looked: Vec<std::path::PathBuf> = Vec::new();
    if name.contains(std::path::is_separator) {
        looked.push(std::path::PathBuf::from(name));
    } else {
        if let Some(dir) = bin.parent() {
            looked.push(dir.join(name));
        }
        looked.push(managed_dir.join(name));
    }
    if let Some(found) = looked.iter().find(|candidate| candidate.is_file()) {
        return Ok(Some(found.clone()));
    }
    let looked = looked
        .iter()
        .map(|candidate| candidate.display().to_string())
        .collect::<Vec<_>>()
        .join(", ");
    Err(format!(
        "whisper_vad_model '{name}' not found (looked at {looked}) - pull the managed \
         Silero model with `{VAD_PULL_COMMAND}`, or point the knob at a Silero VAD ggml \
         path; unset the knob to use the managed model"
    ))
}

fn resolve_vad_model(
    state: &AppState,
    bin: &std::path::Path,
) -> Result<Option<std::path::PathBuf>, String> {
    vad_model_path(
        state.cfg().whisper_vad_model.as_deref(),
        bin,
        &whisper::models_dir(&state.dirs),
        whisper::vad_model_file(&state.dirs),
    )
}

/// `vad_simple` on a lane with no VAD model to give the child. The
/// engine would not refuse: it decodes without the pre-pass and answers
/// 200, so the gateway refuses in its place.
fn vad_unavailable_fault() -> LaneFault {
    LaneFault::with_hint(
        BlazarCode::BadRequest,
        "vad_simple needs a VAD model and none is available for this whisper engine - the \
         engine would silently decode without VAD",
        "pull the managed Silero model with: blazar whisper --pull-vad (or set \
         whisper_vad_model to a Silero VAD ggml path), then retry",
    )
}

/// `vad_simple` against a child that holds no VAD model after a restart:
/// this build lacks the `--vad` flags, so no child of it ever takes one.
fn vad_not_on_live_child_fault() -> LaneFault {
    LaneFault::with_hint(
        BlazarCode::BadRequest,
        "this whisper-server does not hold the requested VAD model: a running child keeps \
         the state it was started in, and a build without the --vad flags never takes one",
        "retry once the whisper idle timeout reaps the child (it then boots with the VAD \
         model), or update the whisper engine with: blazar whisper --install",
    )
}

/// One boot attempt against the runtime: the request's inputs with the
/// instance's knobs and extra args.
#[allow(clippy::too_many_arguments)] // same inputs as WhisperRuntime::ensure
async fn boot_whisper(
    state: &AppState,
    size: &str,
    model_path: &std::path::Path,
    bin: &std::path::Path,
    lib_dir: &std::path::Path,
    vad_model: Option<&std::path::Path>,
    knobs: &[String],
    extra: &[String],
) -> Result<whisper::WhisperServe, whisper::WhisperBootFault> {
    state
        .whisper
        .ensure(
            size,
            model_path,
            bin,
            lib_dir,
            std::time::Duration::from_mins(2),
            vad_model,
            knobs,
            extra,
        )
        .await
}

/// Ensure the whisper child for one request. A live child that predates the
/// VAD model (pulled or configured after it started) cannot take the model
/// at runtime - whisper-server reads it at boot only - so a request that
/// needs the pre-pass restarts that child. The restart is the one case a
/// request already in flight on the old child ends as a typed engine fault.
async fn ensure_whisper(
    state: &Arc<AppState>,
    size: &str,
    model_path: &std::path::Path,
    bin: &std::path::Path,
    lib_dir: &std::path::Path,
    vad_model: Option<&std::path::Path>,
    need_vad: bool,
) -> Result<whisper::WhisperServe, LaneFault> {
    let cfg = state.cfg();
    let knobs = whisper::lane_knob_args(&cfg, model_path);
    let empty: [String; 0] = [];
    let extra = cfg.whisper_extra_args.as_deref().unwrap_or(&empty);
    let mut served = boot_whisper(
        state, size, model_path, bin, lib_dir, vad_model, &knobs, extra,
    )
    .await
    .map_err(|fault| LaneFault::boot(&fault))?;
    if need_vad && vad_model.is_some() && !served.vad_model {
        tracing::info!("whisper-server predates the VAD model - restarting it with the model");
        state.whisper.shutdown().await;
        served = boot_whisper(
            state, size, model_path, bin, lib_dir, vad_model, &knobs, extra,
        )
        .await
        .map_err(|fault| LaneFault::boot(&fault))?;
    }
    Ok(served)
}

/// Local lane transport: ensure the lazy child (hot model swap on size
/// change), forward the multipart fields whisper-server understands,
/// and return the raw upstream triple. Shared by the sync path and the
/// async job task - the typed fault is the sync route's exact error
/// surface, so both lanes fail identically.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)] // natural lane surface: state, parts, file, model, translate, stream, gran
async fn forward_local_raw(
    state: &Arc<AppState>,
    parts: &[Part],
    file: &Part,
    size: &str,
    bin: &std::path::Path,
    lib_dir: &std::path::Path,
    force_translate: bool,
    gran: Option<Granularity>,
    diarize: bool,
) -> Result<((StatusCode, String, Bytes), bool, Option<&'static str>), LaneFault> {
    let Some(model_path) = whisper::model_file(&state.dirs, size) else {
        return Err(LaneFault::new(
            BlazarCode::Internal,
            format!("whisper model ggml-{size}.bin vanished"),
        ));
    };
    let vad_model = match resolve_vad_model(state, bin) {
        Ok(v) => v,
        Err(msg) => return Err(LaneFault::new(BlazarCode::BadRequest, msg)),
    };
    let mut fields = forwarded_fields(parts, force_translate);
    // The engine ignores `vad_simple` while it holds no VAD model (a
    // plain decode, HTTP 200) - refuse before a child boots for nothing.
    if vad_model.is_none() && field_enabled(&fields, "vad_simple") {
        return Err(vad_unavailable_fault());
    }
    let served = match ensure_whisper(
        state,
        size,
        &model_path,
        bin,
        lib_dir,
        vad_model.as_deref(),
        field_enabled(&fields, "vad_simple"),
    )
    .await
    {
        Ok(served) => served,
        Err(fault) => return Err(fault),
    };
    // Reached only on a build without the VAD flags: such a binary never
    // takes the model, whatever it is started with.
    if !served.vad_model && field_enabled(&fields, "vad_simple") {
        return Err(vad_not_on_live_child_fault());
    }
    let port = served.port;
    let mime = file
        .content_type
        .clone()
        .unwrap_or_else(|| "application/octet-stream".to_string());
    if let Some(gran) = gran {
        apply_granularity(&mut fields, gran);
    }
    if diarize {
        // diarized_json is gateway-built: the child decodes verbose_json
        // with diarization on, the reply is mapped on the way out.
        set_field(&mut fields, "response_format", "verbose_json");
        set_field(&mut fields, "diarize", "true");
    }
    let triple = inference_post(
        state,
        port,
        &file.data,
        file.filename.as_deref().unwrap_or("audio"),
        &mime,
        &fields,
    )
    .await?;
    // A success body that is known to be unreadable still goes out
    // verbatim - the caller decides - but it never goes out unannounced.
    let warning = match &triple {
        (status, _, bytes) if status.is_success() => {
            collapsed_segment_warning(&fields, bytes, &file.data)
        }
        _ => None,
    };
    let ((status, ct, bytes), words_derived) = match triple {
        (status, _ct, bytes) if diarize && status.is_success() => {
            // diarized_json: map the engine's diarized verbose_json to
            // the documented shape. A success body without a segments
            // array is not mappable - fail loud, never hand back
            // verbose_json under a diarized_json name.
            let parsed: serde_json::Value = match serde_json::from_slice(&bytes) {
                Ok(v) => v,
                Err(_) => {
                    return Err(LaneFault::new(
                        BlazarCode::BadGateway,
                        "whisper-server returned a non-JSON body with diarization on - \
                         cannot build diarized_json",
                    ));
                }
            };
            match to_diarized_json(&parsed) {
                Some(mapped) => match serde_json::to_vec(&mapped) {
                    Ok(out) => (
                        (status, "application/json".to_string(), Bytes::from(out)),
                        false,
                    ),
                    Err(_) => {
                        return Err(LaneFault::new(
                            BlazarCode::BadGateway,
                            "diarized_json serialization failed",
                        ));
                    }
                },
                None => {
                    return Err(LaneFault::new(
                        BlazarCode::BadGateway,
                        "whisper-server returned no segments with diarization on - cannot \
                         build diarized_json",
                    ));
                }
            }
        }
        (status, ct, bytes) if gran.is_some_and(|g| g.word) && status.is_success() => {
            // Word granularity: fold the engine's token timings into
            // segments[].words before the body leaves the gateway. Parse
            // failures leave the body verbatim - the client still gets
            // the engine's own verbose_json.
            let mut v: serde_json::Value = match serde_json::from_slice(&bytes) {
                Ok(v) => v,
                Err(_) => return Ok(((status, ct, bytes), false, warning)),
            };
            let derived = enrich_verbose_json_with_words(&mut v);
            match serde_json::to_vec(&v) {
                Ok(enriched) => ((status, ct, Bytes::from(enriched)), derived),
                Err(_) => ((status, ct, bytes), false),
            }
        }
        other => (other, false),
    };
    Ok(((status, ct, bytes), words_derived, warning))
}

/// Sync local lane: same contract as before the async split - the raw
/// triple rendered as a verbatim passthrough, faults as typed codes with
/// the historical statuses and messages.
#[allow(clippy::too_many_arguments)] // same surface as forward_local_raw
async fn forward_local(
    state: &Arc<AppState>,
    parts: &[Part],
    file: &Part,
    size: &str,
    bin: &std::path::Path,
    lib_dir: &std::path::Path,
    force_translate: bool,
    gran: Option<Granularity>,
    diarize: bool,
) -> Response {
    match forward_local_raw(
        state,
        parts,
        file,
        size,
        bin,
        lib_dir,
        force_translate,
        gran,
        diarize,
    )
    .await
    {
        Ok(((status, ct, bytes), words_derived, warning)) => {
            let mut builder = Response::builder()
                .status(status)
                .header(axum::http::header::CONTENT_TYPE, ct);
            if let Some(warning) = warning {
                tracing::warn!(%warning, "whisper reply relayed with a known engine defect");
                builder = builder.header("x-blazar-warnings", warning);
            }
            // Word granularity reports its own outcome - an unavailable
            // verdict is a capability statement, not a failure.
            if gran.is_some_and(|g| g.word) {
                builder = builder.header(
                    "x-blazar-word-timestamps",
                    if words_derived {
                        "derived"
                    } else {
                        "unavailable"
                    },
                );
            }
            builder
                .body(axum::body::Body::from(bytes))
                .unwrap_or_else(|_| openai_error(500, "response build").into_response())
        }
        Err(fault) => fault.response(),
    }
}

/// Registry ceiling: abandoned handles must not grow the map forever.
/// At the cap the oldest terminal job is evicted first (nobody polls
/// those anymore); if all are live, the oldest overall goes - its task
/// is aborted, the same as an explicit cancel.
const MAX_AUDIO_JOBS: usize = 256;

/// One job's lifecycle. `Queued` exists only between handle reservation
/// and the task's first instruction; `Completed` carries the upstream
/// triple verbatim so the poll response is the sync response, replayed;
/// `Failed` carries the typed fault the sync route would have rendered.
#[derive(Clone)]
enum AudioJobState {
    Queued,
    Running,
    Completed {
        status: u16,
        content_type: String,
        body: Arc<Vec<u8>>,
    },
    Failed {
        message: String,
        blazar_code: BlazarCode,
        hint: String,
    },
    Cancelled,
}

impl AudioJobState {
    fn as_str(&self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Completed { .. } => "completed",
            Self::Failed { .. } => "failed",
            Self::Cancelled => "cancelled",
        }
    }

    fn terminal(&self) -> bool {
        matches!(
            self,
            Self::Completed { .. } | Self::Failed { .. } | Self::Cancelled
        )
    }
}

struct AudioJobEntry {
    state: AudioJobState,
    handle: Option<tokio::task::JoinHandle<()>>,
    seq: u64,
    created_at: u64,
    /// Creating key's name (BLZ-1); `None` = open gateway. Mirrors the
    /// durable row written at submit time.
    owner: Option<String>,
}

/// Gateway-owned async audio jobs. Every method takes the inner lock
/// briefly and never across an await - job tasks re-enter the registry
/// to update their own state, so a held lock would deadlock the lane.
#[derive(Default)]
pub struct AudioJobs {
    inner: std::sync::Mutex<AudioJobStore>,
}

#[derive(Default)]
struct AudioJobStore {
    jobs: HashMap<String, AudioJobEntry>,
    seq: u64,
    boot_nanos: u64,
}

impl AudioJobs {
    /// Jobs not yet terminal (queued or running) - the `/metrics`
    /// activity gauge (audit MM9).
    #[must_use]
    pub fn active_count(&self) -> usize {
        let store = self.inner.lock().expect("audio jobs lock");
        store
            .jobs
            .values()
            .filter(|j| matches!(j.state, AudioJobState::Queued | AudioJobState::Running))
            .count()
    }

    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: std::sync::Mutex::new(AudioJobStore {
                boot_nanos: std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| u64::try_from(d.as_nanos()).unwrap_or(0)),
                ..AudioJobStore::default()
            }),
        }
    }

    /// Reserve a job id and Queued slot. Called just before the task
    /// spawns; `set_handle` attaches the `JoinHandle` right after.
    /// `owner` is the creating key's name (BLZ-1), `None` in open-gateway
    /// mode.
    fn reserve(&self, owner: Option<&str>) -> String {
        let mut store = self.inner.lock().expect("audio jobs lock");
        store.seq += 1;
        let id = format!("aj{}-{}", store.boot_nanos, store.seq);
        let seq = store.seq;
        let created_at = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        if store.jobs.len() >= MAX_AUDIO_JOBS {
            evict_one(&mut store);
        }
        store.jobs.insert(
            id.clone(),
            AudioJobEntry {
                state: AudioJobState::Queued,
                handle: None,
                seq,
                created_at,
                owner: owner.map(str::to_string),
            },
        );
        id
    }

    /// The creating key of a live registry entry. Outer `None` = no such
    /// job in this gateway's memory; inner `None` = open-gateway entry.
    pub fn owner_of(&self, id: &str) -> Option<Option<String>> {
        let store = self.inner.lock().expect("audio jobs lock");
        store.jobs.get(id).map(|e| e.owner.clone())
    }

    fn set_handle(&self, id: &str, handle: tokio::task::JoinHandle<()>) {
        let mut store = self.inner.lock().expect("audio jobs lock");
        if let Some(entry) = store.jobs.get_mut(id) {
            // A cancel that fired before the handle landed already
            // marked the job terminal - keep the handle anyway so a
            // later drop can still abort the straggler.
            entry.handle = Some(handle);
        }
    }

    fn mark_running(&self, id: &str) {
        let mut store = self.inner.lock().expect("audio jobs lock");
        if let Some(entry) = store.jobs.get_mut(id)
            && matches!(entry.state, AudioJobState::Queued)
        {
            entry.state = AudioJobState::Running;
        }
    }

    fn finish(&self, id: &str, status: u16, content_type: &str, body: Vec<u8>) {
        let mut store = self.inner.lock().expect("audio jobs lock");
        if let Some(entry) = store.jobs.get_mut(id)
            && matches!(entry.state, AudioJobState::Queued | AudioJobState::Running)
        {
            entry.state = AudioJobState::Completed {
                status,
                content_type: content_type.to_string(),
                body: Arc::new(body),
            };
        }
    }

    /// Fail a queued/running job with the lane's typed fault, so a
    /// poller learns the same code and hint the sync route would have
    /// rendered.
    fn fail(&self, id: &str, fault: &LaneFault) {
        let mut store = self.inner.lock().expect("audio jobs lock");
        if let Some(entry) = store.jobs.get_mut(id)
            && matches!(entry.state, AudioJobState::Queued | AudioJobState::Running)
        {
            entry.state = AudioJobState::Failed {
                message: fault.message.clone(),
                blazar_code: fault.code,
                hint: fault.hint.to_string(),
            };
        }
    }

    /// Cancel a queued/running job: abort its task, mark Cancelled.
    /// `None` = unknown id; `Some(false)` = already terminal (idempotent
    /// poll-friendly no-op).
    pub(crate) fn cancel(&self, id: &str) -> Option<bool> {
        let handle = {
            let mut store = self.inner.lock().expect("audio jobs lock");
            let entry = store.jobs.get_mut(id)?;
            if entry.state.terminal() {
                return Some(false);
            }
            entry.state = AudioJobState::Cancelled;
            entry.handle.take()
        };
        // Abort outside the lock: abort schedules onto the runtime and
        // can run arbitrary Drop code in the aborted future.
        if let Some(handle) = handle {
            handle.abort();
        }
        Some(true)
    }

    /// Poll payload for `/v1/audio/jobs/{id}`: status plus the upstream
    /// triple on completion (body parsed as JSON when possible, raw
    /// text otherwise - transcription bodies are JSON in practice).
    pub(crate) fn payload(&self, id: &str) -> Option<serde_json::Value> {
        let store = self.inner.lock().expect("audio jobs lock");
        let entry = store.jobs.get(id)?;
        let mut payload = serde_json::json!({
            "id": id,
            "object": "whisper.job",
            "status": entry.state.as_str(),
            "created_at": entry.created_at,
        });
        match &entry.state {
            AudioJobState::Completed {
                status,
                content_type,
                body,
            } => {
                payload["status_code"] = serde_json::json!(status);
                payload["content_type"] = serde_json::json!(content_type);
                payload["result"] = serde_json::from_slice::<serde_json::Value>(body)
                    .unwrap_or_else(|_| {
                        serde_json::Value::String(String::from_utf8_lossy(body).into_owned())
                    });
            }
            AudioJobState::Failed {
                message,
                blazar_code,
                hint,
            } => {
                payload["error"] = serde_json::json!(message);
                payload["blazar_code"] = serde_json::json!(blazar_code.as_str());
                payload["details"] = serde_json::json!(hint);
            }
            _ => {}
        }
        Some(payload)
    }
}

/// Registry eviction: oldest terminal job first; if everything is live,
/// the oldest overall (aborted - an implicit cancel).
fn evict_one(store: &mut AudioJobStore) {
    let victim = store
        .jobs
        .iter()
        .min_by_key(|(_, e)| (u64::from(!e.state.terminal()), e.seq))
        .map(|(id, _)| id.clone());
    if let Some(id) = victim
        && let Some(entry) = store.jobs.remove(&id)
        && let Some(handle) = entry.handle
    {
        handle.abort();
    }
}

/// The gateway-only `async` knob: a plain form field (the audio routes
/// are multipart; images uses the same knob as a JSON field). Honored
/// on the local lane only - a remote forward streams the client's body
/// untouched, remotes keep their own sync contracts.
fn wants_async(parts: &[Part]) -> bool {
    field(parts, "async").is_some_and(|v| {
        let v = v.trim();
        v.eq_ignore_ascii_case("true") || v == "1"
    })
}

/// The `stream` knob (F6): same multipart-field convention as `async`.
/// Progressive SSE transcription on the local lane only - remotes keep
/// whatever contract they have upstream.
fn wants_stream(parts: &[Part]) -> bool {
    field(parts, "stream").is_some_and(|v| {
        let v = v.trim();
        v.eq_ignore_ascii_case("true") || v == "1"
    })
}

/// `stream=true` (F6): progressive transcription over SSE. WAV PCM
/// inputs split into `whisper_stream_chunk_ms` windows (frame-aligned,
/// lossless - see `whisper::split_wav`) decoded sequentially on the
/// same lazy child, so text surfaces every window instead of only when
/// the whole file finishes. Upstream is mutex-serialized batch (no
/// streaming surface exists to relay), so sequential windows cost zero
/// throughput versus one monolithic decode. Events: `chunk.completed`
/// per window (source-relative timestamps), one final
/// `transcript.completed`, `error` for mid-stream failures (once the
/// event stream is open, failures stop being HTTP status codes - every
/// major SSE API behaves the same), and `: keep-alive` comments during
/// long window decodes so proxies do not reap an idle connection.
/// Non-WAV inputs decode once and stream as a single final event: the
/// client contract stays uniform, and the format limitation is named
/// in the capabilities payload.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_lines)] // one streaming transcription relay: parse, rebased SSE, usage
#[allow(clippy::unused_async)] // axum handler shape; body streams via the response
#[allow(clippy::cast_possible_truncation)] // duration seconds -> ms for segment math
#[allow(clippy::cast_sign_loss)] // negative durations are invalid input; clamp-by-cast is acceptable
async fn forward_local_stream(
    state: &Arc<AppState>,
    parts: &[Part],
    file: &Part,
    size: &str,
    bin: &std::path::Path,
    lib_dir: &std::path::Path,
    force_translate: bool,
) -> Response {
    let Some(model_path) = whisper::model_file(&state.dirs, size) else {
        return LaneFault::new(
            BlazarCode::Internal,
            format!("whisper model ggml-{size}.bin vanished"),
        )
        .response();
    };
    let filename = file.filename.clone().unwrap_or_else(|| "audio".to_string());
    let fields = forwarded_fields_stream(parts, force_translate);
    // Emission plan before the stream opens: WAV splits become windows,
    // cut at silence wherever the audio offers it (fixed grid as
    // fallback); anything else is one window carrying the original
    // bytes and mime.
    let windows: Vec<(Vec<u8>, u64, String)> =
        match whisper::split_wav_vad(&file.data, state.cfg().whisper_stream_chunk_ms) {
            Some(split) => split
                .into_iter()
                .map(|c| (c.bytes, c.offset_ms, "audio/wav".to_string()))
                .collect(),
            None => vec![(
                file.data.clone(),
                0,
                file.content_type
                    .clone()
                    .unwrap_or_else(|| "application/octet-stream".to_string()),
            )],
        };
    let (tx, rx) = tokio::sync::mpsc::channel::<Vec<u8>>(4);
    let task_state = Arc::clone(state);
    let bin = bin.to_path_buf();
    let lib_dir = lib_dir.to_path_buf();
    let size = size.to_string();
    tokio::spawn(async move {
        // Cold child boot can take its whole ready timeout - that failure
        // and every later one surface as `error` events, never silence.
        let vad_model = match resolve_vad_model(&task_state, &bin) {
            Ok(v) => v,
            Err(msg) => {
                let frame = sse_frame(
                    "error",
                    &LaneFault::new(BlazarCode::BadRequest, msg).event(),
                );
                let _ = tx.send(frame).await;
                return;
            }
        };
        // Same refusal as the sync lane: the engine ignores `vad_simple`
        // while it holds no VAD model, so the gateway refuses first.
        if vad_model.is_none() && field_enabled(&fields, "vad_simple") {
            let frame = sse_frame("error", &vad_unavailable_fault().event());
            let _ = tx.send(frame).await;
            return;
        }
        let served = match ensure_whisper(
            &task_state,
            &size,
            &model_path,
            &bin,
            &lib_dir,
            vad_model.as_deref(),
            field_enabled(&fields, "vad_simple"),
        )
        .await
        {
            Ok(served) => served,
            Err(fault) => {
                let frame = sse_frame("error", &fault.event());
                let _ = tx.send(frame).await;
                return;
            }
        };
        if !served.vad_model && field_enabled(&fields, "vad_simple") {
            let frame = sse_frame("error", &vad_not_on_live_child_fault().event());
            let _ = tx.send(frame).await;
            return;
        }
        let port = served.port;
        let mut all_segments: Vec<serde_json::Value> = Vec::new();
        let mut texts: Vec<String> = Vec::new();
        let mut duration_ms = 0u64;
        let mut language = serde_json::Value::Null;
        // A window the pre-pass shredded into fragments (whisper.cpp #4211)
        // is named once, on the final event - every window after the first
        // would repeat the same defect.
        let mut warning: Option<&'static str> = None;
        // OpenAI-style transcript events number their segments across the
        // whole stream, so the counter lives outside the window loop.
        let mut seg_seq: u64 = 0;
        for (i, (bytes, offset_ms, mime)) in windows.iter().enumerate() {
            let attempt = inference_post(&task_state, port, bytes, &filename, mime, &fields);
            tokio::pin!(attempt);
            let mut keepalive = tokio::time::interval(std::time::Duration::from_secs(15));
            keepalive.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            let triple = loop {
                tokio::select! {
                    _ = keepalive.tick() => {
                        let _ = tx.send(b": keep-alive\n\n".to_vec()).await;
                    }
                    r = &mut attempt => break r,
                }
            };
            let (status, _ct, body) = match triple {
                Ok(t) => t,
                Err(fault) => {
                    let mut event = fault.event();
                    event["chunk"] = serde_json::json!(i);
                    let frame = sse_frame("error", &event);
                    let _ = tx.send(frame).await;
                    return;
                }
            };
            if !status.is_success() {
                let frame = sse_frame(
                    "error",
                    &serde_json::json!({
                        "message": format!("whisper inference: HTTP {status}"),
                        "status": status.as_u16(),
                        "chunk": i,
                        "body": String::from_utf8_lossy(&body),
                    }),
                );
                let _ = tx.send(frame).await;
                return;
            }
            if warning.is_none() {
                warning = collapsed_segment_warning(&fields, &body, bytes);
            }
            let mut v: serde_json::Value = match serde_json::from_slice(&body) {
                Ok(v) => v,
                Err(e) => {
                    let frame = sse_frame(
                        "error",
                        &serde_json::json!({
                            "message": format!("unparseable verbose_json from child: {e}"),
                            "chunk": i,
                        }),
                    );
                    let _ = tx.send(frame).await;
                    return;
                }
            };
            if let Some(lang) = v.get("language").filter(|l| !l.is_null()) {
                language = lang.clone();
            }
            let text = v
                .get("text")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
                .to_string();
            let mut segments = v
                .get_mut("segments")
                .cloned()
                .unwrap_or_else(|| serde_json::json!([]));
            rebase_segments(&mut segments, *offset_ms);
            if let Some(chunk_secs) = v.get("duration").and_then(serde_json::Value::as_f64) {
                duration_ms = offset_ms.saturating_add((chunk_secs * 1000.0) as u64);
            }
            // Segment-granular transcript events ride in front of the
            // window frame: a client that only knows the OpenAI event
            // names sees a transcript build up without waiting for the
            // container window to finish.
            for frame in window_transcript_events(&segments, &mut seg_seq) {
                if tx.send(frame).await.is_err() {
                    return; // client hung up: stop decoding, discard the rest
                }
            }
            let frame = sse_frame(
                "chunk.completed",
                &serde_json::json!({
                    "index": i,
                    "offset_ms": offset_ms,
                    "text": text,
                    "segments": segments,
                }),
            );
            all_segments.extend(segments.as_array().cloned().unwrap_or_default());
            texts.push(text);
            if tx.send(frame).await.is_err() {
                return; // client hung up: stop decoding, discard the rest
            }
        }
        let mut completed = serde_json::json!({
            "duration_ms": duration_ms,
            "language": language,
            "text": texts.concat(),
            "segments": all_segments,
            "chunks": windows.len(),
        });
        if let Some(warning) = warning {
            tracing::warn!(%warning, "whisper stream relayed with a known engine defect");
            completed["warnings"] = serde_json::json!([warning]);
        }
        let final_event = sse_frame("transcript.completed", &completed);
        let _ = tx.send(final_event).await;
    });
    let body = axum::body::Body::from_stream(
        tokio_stream::wrappers::ReceiverStream::new(rx).map(Ok::<_, std::convert::Infallible>),
    );
    Response::builder()
        .status(200)
        .header(axum::http::header::CONTENT_TYPE, "text/event-stream")
        .header(axum::http::header::CACHE_CONTROL, "no-cache")
        // nginx and friends buffer proxied SSE unless told not to.
        .header("x-accel-buffering", "no")
        .body(body)
        .unwrap_or_else(|_| openai_error(500, "response build").into_response())
}

/// Submit an async job: reserve the handle, spawn the forward task,
/// answer with the gateway-owned job envelope (same shape vocabulary as
/// the images lane's `async` handles). No awaits - the spawned task owns
/// all the waiting.
#[allow(clippy::too_many_arguments)] // mirrors forward_local_raw plus owned parts
fn submit_async(
    state: &Arc<AppState>,
    parts: Vec<Part>,
    file: Part,
    size: String,
    bin: &std::path::Path,
    lib_dir: &std::path::Path,
    force_translate: bool,
    gran: Option<Granularity>,
    diarize: bool,
    owner: Option<&str>,
) -> Response {
    let id = state.audio_jobs.reserve(owner);
    // Durable ledger write-through: the row outlives the gateway, the
    // input artifact makes a resubmit after an abandon possible without
    // re-uploading (bounded - oversized uploads skip the copy, the row
    // still lands).
    let mut request = serde_json::json!({
        "size": size,
        "filename": file.filename,
        "translate": force_translate,
    });
    if let Some(gran) = gran {
        request["timestamp_granularities"] = serde_json::json!({
            "word": gran.word,
            "segment": gran.segment,
        });
    }
    if diarize {
        request["response_format"] = serde_json::json!("diarized_json");
    }
    state.jobs.record_created(
        state,
        &id,
        "audio",
        field(&parts, "model").as_deref(),
        request,
        owner,
    );
    state
        .jobs
        .record_input_artifact(&id, file.filename.as_deref(), &file.data);
    let task_id = id.clone();
    let task_state = Arc::clone(state);
    let bin = bin.to_path_buf();
    let lib_dir = lib_dir.to_path_buf();
    let task = tokio::spawn(async move {
        task_state.audio_jobs.mark_running(&task_id);
        task_state.jobs.record_running(&task_state, &task_id);
        match forward_local_raw(
            &task_state,
            &parts,
            &file,
            &size,
            &bin,
            &lib_dir,
            force_translate,
            gran,
            diarize,
        )
        .await
        {
            Ok(((status, ct, bytes), _words_derived, warning)) => {
                if let Some(warning) = warning {
                    tracing::warn!(%warning, job = %task_id, "whisper job reply carries a known engine defect");
                }
                // Word-derived bodies are already enriched inside
                // forward_local_raw - pollers see the same words the
                // sync lane returns.
                task_state
                    .audio_jobs
                    .finish(&task_id, status.as_u16(), &ct, bytes.to_vec());
                task_state
                    .jobs
                    .record_completed(&task_state, &task_id, &bytes, &ct);
            }
            Err(fault) => {
                task_state.audio_jobs.fail(&task_id, &fault);
                task_state
                    .jobs
                    .record_failed(&task_state, &task_id, &fault.message);
            }
        }
    });
    state.audio_jobs.set_handle(&id, task);
    let created_at = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let body = serde_json::json!({
        "id": id,
        "object": "whisper.job",
        "status": "queued",
        "created_at": created_at,
        "poll_url": format!("/v1/audio/jobs/{id}"),
        "cancel_url": format!("/v1/audio/jobs/{id}/cancel"),
    });
    Response::builder()
        .status(200)
        .header(axum::http::header::CONTENT_TYPE, "application/json")
        .body(axum::body::Body::from(
            serde_json::to_vec(&body).unwrap_or_default(),
        ))
        .unwrap_or_else(|_| openai_error(500, "response build").into_response())
}

/// GET /v1/audio/jobs/{id} - poll a gateway-owned async audio job. The
/// live registry answers while this gateway lives; the durable ledger
/// answers after a restart (completed results and honest failures -
/// in-flight work cannot resume and is swept to `abandoned` at boot).
#[allow(clippy::unused_async)] // axum's Handler trait requires async fns
pub async fn audio_jobs_get(
    State(state): State<Arc<AppState>>,
    axum::extract::Path(job_id): axum::extract::Path<String>,
    key_ext: Option<Extension<crate::keys::KeyCtx>>,
) -> Response {
    if !job_id
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return openai_error(400, "invalid job id");
    }
    // Live registry first, then the durable row - either way the owner
    // gate answers 404 for a foreign key before any payload leaks (BLZ-1).
    if let Some(owner) = state.audio_jobs.owner_of(&job_id) {
        if !crate::keys::owner_allows(
            owner.as_deref(),
            key_ext.as_deref(),
            state.cfg().legacy_open_records,
        ) {
            return openai_error(404, "job not found");
        }
    } else if let Ok(row) = crate::jobs::load_job(&state, &job_id)
        && !crate::keys::owner_allows(
            row.owner.as_deref(),
            key_ext.as_deref(),
            state.cfg().legacy_open_records,
        )
    {
        return openai_error(404, "job not found");
    }
    if let Some(payload) = state.audio_jobs.payload(&job_id) {
        return Response::builder()
            .status(200)
            .header(axum::http::header::CONTENT_TYPE, "application/json")
            .body(axum::body::Body::from(
                serde_json::to_vec(&payload).unwrap_or_default(),
            ))
            .unwrap_or_else(|_| openai_error(500, "response build").into_response());
    }
    // Live registry miss (evicted cap slot or a restarted gateway): the
    // ledger is the afterlife.
    match state.read_store("jobs.lookup", |s| s.get_job(&job_id)) {
        Ok(Some(row)) => axum::Json(crate::jobs::row_payload(&row)).into_response(),
        Ok(None) => openai_error(
            404,
            "job not found - live audio handles are capped and gateway-owned; durable records \
             live at /v1/jobs/{id} (completed results survive restarts)",
        ),
        Err(message) => openai_error(
            503,
            &format!(
                "store could not read job {job_id} ({message}) - retry once the store recovers"
            ),
        ),
    }
}

/// POST /v1/audio/jobs/{id}/cancel - abort a queued/running job. The
/// wait stops immediately; an in-flight upstream inference runs to
/// completion inside the child (whisper-server has no cancel surface -
/// the result is simply discarded). Terminal jobs answer with their
/// final state (idempotent).
#[allow(clippy::unused_async)] // axum's Handler trait requires async fns
pub async fn audio_jobs_cancel(
    State(state): State<Arc<AppState>>,
    axum::extract::Path(job_id): axum::extract::Path<String>,
    key_ext: Option<Extension<crate::keys::KeyCtx>>,
) -> Response {
    if !job_id
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return openai_error(400, "invalid job id");
    }
    // Owner gate before the abort side effect - a foreign key must not
    // cancel (BLZ-1); registry first, durable row as after-restart truth.
    let entry_owner: Option<String> = match state.audio_jobs.owner_of(&job_id) {
        Some(owner) => owner,
        None => match crate::jobs::load_job(&state, &job_id) {
            Ok(row) => row.owner,
            Err(response) => return response,
        },
    };
    if !crate::keys::owner_allows(
        entry_owner.as_deref(),
        key_ext.as_deref(),
        state.cfg().legacy_open_records,
    ) {
        return openai_error(404, "job not found");
    } // cancel() performs the abort side effect (a terminal/unknown job is
    // a no-op); either way the answer is the job's current state - 200
    // with the payload, 404 when no such job exists.
    if state.audio_jobs.cancel(&job_id) == Some(true) {
        state.jobs.record_cancelled(&state, &job_id);
    }
    if let Some(payload) = state.audio_jobs.payload(&job_id) {
        Response::builder()
            .status(200)
            .header(axum::http::header::CONTENT_TYPE, "application/json")
            .body(axum::body::Body::from(
                serde_json::to_vec(&payload).unwrap_or_default(),
            ))
            .unwrap_or_else(|_| openai_error(500, "response build").into_response())
    } else {
        // Registry miss but a ledger row exists (restarted gateway or an
        // evicted cap slot): close an in-flight row - its task died with
        // the old process - and answer from the row.
        match state.read_store("jobs.lookup", |s| s.get_job(&job_id)) {
            Ok(Some(row)) => {
                if matches!(row.state.as_str(), "queued" | "running") {
                    state.jobs.record_cancelled(&state, &job_id);
                }
                match state.read_store("jobs.lookup", |s| s.get_job(&job_id)) {
                    Ok(Some(fresh)) => axum::Json(crate::jobs::row_payload(&fresh)).into_response(),
                    Ok(None) => {
                        openai_error(404, "job not found - durable records live at /v1/jobs/{id}")
                    }
                    Err(message) => openai_error(
                        503,
                        &format!(
                            "store could not read job {job_id} ({message}) - retry once the store recovers"
                        ),
                    ),
                }
            }
            Ok(None) => openai_error(
                404,
                "job not found - live audio handles are capped and gateway-owned; durable records \
                 live at /v1/jobs/{id}",
            ),
            Err(message) => openai_error(
                503,
                &format!(
                    "store could not read job {job_id} ({message}) - retry once the store recovers"
                ),
            ),
        }
    }
}

/// GET /v1/audio/capabilities - the audio lane's gateway-derived menu.
/// Unlike `/v1/images/capabilities` (a relay of the child's sampler
/// menu), whisper-server has no capabilities route, so this reads local
/// truth only: engine presence, pulled models, live child state, and
/// the async/idle knobs. Boots nothing. `deviations` and `diarization`
/// state where the surface departs from `OpenAI`'s, so a client never
/// has to infer the contract from the route names.
#[allow(clippy::too_many_lines)] // one literal JSON menu, not logic
pub async fn audio_capabilities(State(state): State<Arc<AppState>>) -> Response {
    let installed = whisper::server_bin(&state.dirs).is_some();
    let models = whisper::list_models(&state.dirs);
    let child = state
        .whisper
        .status()
        .await
        .map(|(_port, loaded)| serde_json::json!({ "alive": true, "loaded": loaded }));
    let vad_model = whisper::vad_model_file(&state.dirs);
    let vad_configured = state
        .cfg()
        .whisper_vad_model
        .as_deref()
        .is_some_and(|name| !name.trim().is_empty());
    let speech_bin = blazar_runtime::speech::server_bin(&state.dirs);
    let speech_models = blazar_runtime::speech::list_models(&state.dirs);
    let speech_child =
        state.speech.status().await.map(
            |(port, loaded)| serde_json::json!({ "alive": true, "port": port, "loaded": loaded }),
        );
    let body = serde_json::json!({
        "object": "whisper.capabilities",
        "engine": { "kind": "whisper", "installed": installed },
        "models": models,
        "child": child,
        "endpoints": [
            "/v1/audio/transcriptions",
            "/v1/audio/translations",
            "/v1/audio/jobs/{id}",
            "/v1/audio/jobs/{id}/cancel"
        ],
        "async": { "field": "async", "values": ["true", "1"], "local_lane_only": true },
        "stream": {
            "field": "stream",
            "values": ["true", "1"],
            "local_lane_only": true,
            "chunk_ms": state.cfg().whisper_stream_chunk_ms,
            "events": [
                "transcript.text.delta",
                "transcript.text.segment",
                "chunk.completed",
                "transcript.completed",
                "error",
            ],
            "progressive": "wav pcm cuts at the end of a >=100 ms silence run when the \
             audio offers one (fixed grid otherwise; never mid-speech), then emits \
             segment-granular transcript.text.delta/segment events per window; other \
             formats decode as one final event",
            "content_type": "text/event-stream",
        },
        "response_formats": [
            "json",
            "text",
            "srt",
            "verbose_json",
            "vtt",
            "diarized_json",
        ],
        "diarized_json": {
            "input": "stereo (channel 0 = speaker 0, channel 1 = speaker 1); mono collapses \
                      to a single speaker",
            "shape": "{duration, text, diarization_mode, segments[{id, start, end, text, speaker}]} - \
                      speaker is the engine's channel index, segments the engine left unlabeled \
                      or marked ? omit the field",
        },
        "diarization": {
            "modes": [DIARIZATION_MODE_CHANNEL],
            "default": DIARIZATION_MODE_CHANNEL,
            "speaker": "not offered - no permissively-licensed local diarization model \
                        has a verified runtime (Sortformer weights are CC-BY-NC-4.0, \
                        pyannote weights are gated); diarization_mode 'speaker' is \
                        refused with 400",
            "channel": {
                "meaning": "speaker is the audio channel index (0 = left, 1 = right); mono \
                            collapses to a single channel; a segment the engine \
                            cannot pin to one channel carries no speaker - no \
                            speaker-identification model runs",
                "reply_key": "diarization_mode",
            },
        },
        "vad": {
            "model": vad_model.as_ref().map(|_| whisper::VAD_MODEL_FILE),
            "configured": vad_configured,
            "install": if vad_model.is_some() {
                serde_json::Value::Null
            } else {
                serde_json::json!(VAD_PULL_COMMAND)
            },
            "requires": "a VAD model on the child; vad_simple without one is refused with \
                         400 (the engine would silently decode without VAD)",
        },
        "speechcpp": {
            "engine": {
                "kind": "speechcpp",
                "installed": speech_bin.is_some(),
                "install": if speech_bin.is_some() {
                    serde_json::Value::Null
                } else {
                    serde_json::json!(blazar_runtime::speech::SPEECH_INSTALL_COMMAND)
                },
            },
            "models": speech_models,
            "child": speech_child,
            "endpoint": "/v1/audio/transcriptions (model=parakeet-class)",
            "serves": "parakeet-class ASR the whisper.cpp binary cannot load; \
                       WAV input (mp3/flac/ogg/vorbis/m4a/aiff decode in the \
                       gateway); buffered responses only (no stream, async, word \
                       timings or speaker labels on this lane)",
        },
        "timestamp_granularities": {
            "values": ["word", "segment"],
            "requires": "response_format=verbose_json - forced automatically when absent, \
                         400 when the request names another format",
            "words": "segments[].words derived from the engine's token timestamps, never \
                      interpolated - the sync lane reports derived|unavailable via the \
                      x-blazar-word-timestamps header",
            "dtw": {
                "config": "whisper_dtw",
                "effect": "arms the engine's DTW head (--dtw, size derived from the \
                           loaded ggml-<size>.bin) so word timings come from forced \
                           alignment instead of the attention heuristic",
                "derived": "segments[].words are always derived from the engine's \
                           token timestamps - with or without the DTW head",
            },
        },
        "engine_fields": {
            "note": "whisper.cpp /inference knobs relayed verbatim from the request",
            "timing": ["token_timestamps", "split_on_word", "word_thold", "no_timestamps"],
            "vad": [
                "vad_simple", "vad_threshold", "vad_min_speech_duration_ms",
                "vad_min_silence_duration_ms", "vad_max_speech_duration_s",
                "vad_speech_pad_ms", "vad_samples_overlap",
            ],
            "decode": [
                "language", "temperature", "temperature_inc", "prompt", "beam_size", "best_of",
                "entropy_thold", "logprob_thold", "no_fallback", "carry_initial_prompt",
                "detect_language", "audio_ctx", "max_context", "max_len", "offset_t",
                "offset_n", "duration", "suppress_non_speech", "suppress_nst",
                "no_language_probabilities",
            ],
        },
        // Speech generation lives on the same audio plane; the speech
        // lanes describe themselves (tts.rs owns the domain).
        "speech": crate::tts::speech_capabilities(&state),
        // The realtime socket drives those same three lanes in a pipeline.
        "realtime": crate::realtime::realtime_capabilities(),
        "deviations": asr_deviations(),
        "limits": {
            "upload_bytes": crate::MAX_BODY_BYTES,
        },
        "idle_timeout_secs": state.cfg().whisper_idle_secs,
    });
    Response::builder()
        .status(200)
        .header(axum::http::header::CONTENT_TYPE, "application/json")
        .body(axum::body::Body::from(
            serde_json::to_vec(&body).unwrap_or_default(),
        ))
        .unwrap_or_else(|_| openai_error(500, "response build").into_response())
}

/// Where the transcription surface departs from `OpenAI`'s - served under
/// `deviations` in `/v1/audio/capabilities`. Static by construction (no
/// state): every entry names the surface, the field, what `OpenAI` does
/// there, what this gateway does instead, and why.
#[must_use]
pub fn asr_deviations() -> serde_json::Value {
    serde_json::json!([
        {
            "surface": "/v1/audio/transcriptions",
            "field": "response_format=diarized_json",
            "openai": "speaker is a diarized person (gpt-4o-transcribe-diarize with \
                       known_speaker_names / known_speaker_references)",
            "blazar": "speaker is the audio channel index (diarization_mode=channel); stereo \
                       splits into two speakers, mono collapses to one",
            "reason": "whisper.cpp --diarize separates stereo channels; no \
                       speaker-identification model runs",
        },
        {
            "surface": "/v1/audio/transcriptions",
            "field": "stream=true",
            "openai": "transcript.text.delta / transcript.text.segment events from a \
                       streaming transcription model",
            "blazar": "transcript.text.delta + transcript.text.segment per segment of each \
                       window (segment-granular, stable segment_id), plus chunk.completed \
                       per PCM window and transcript.completed; windows cut at silence \
                       ends; local whisper lane only; non-WAVE audio the gateway can \
                       decode (mp3/flac/ogg/vorbis/m4a/aiff) is decoded to PCM16 first",
            "reason": "the engine answers per window (whisper_stream_chunk_ms, decoded \
                       sequentially on one child) - finer deltas would be interpolation, \
                       not transcription",
        },
        {
            "surface": "/v1/audio/transcriptions",
            "field": "diarization_mode",
            "openai": "no such field (diarization rides the model id and \
                       known_speaker_names on gpt-4o-transcribe-diarize)",
            "blazar": "accepted: channel (the truthful default). 'speaker' is refused with \
                       400 - no permissively-licensed local diarization model has a \
                       verified runtime (Sortformer CC-BY-NC-4.0, pyannote gated)",
            "reason": "labeling channel indices as speakers would be a silent lie",
        },
        {
            "surface": "/v1/audio/transcriptions",
            "field": "file",
            "openai": "flac, mp3, mp4, mpeg, mpga, m4a, ogg, wav, webm",
            "blazar": "buffered lanes decode whatever the engine decodes (whisper.cpp: its \
                       bundled miniaudio; llama.cpp: its audio tower); the stream and \
                       diarize lanes decode mp3/flac/ogg/vorbis/m4a/aiff to PCM16 in the \
                       gateway - webm/opus and undecodable bytes stay one window on the \
                       engine's own decoder",
            "reason": "sample-reading paths (window splitting, stereo channel labels) need \
                       PCM; everything else keeps the engine's format coverage",
        },
        {
            "surface": "/v1/audio/jobs/{id}",
            "field": "async",
            "openai": "synchronous request (no job handle is documented)",
            "blazar": "\"async\":\"true\" returns a gateway job handle at once; local whisper \
                       lane only; jobs live in gateway memory and are lost on restart",
            "reason": "gateway-side extension for long uploads; no durable record is kept",
        },
        {
            "surface": "/v1/audio/transcriptions",
            "field": "vad_simple",
            "openai": "no such field (the service segments on its own)",
            "blazar": "relayed to whisper-server; needs a VAD model on the child (blazar \
                       whisper --pull-vad or whisper_vad_model) and is refused with 400 \
                       without one",
            "reason": "whisper-server ignores the field while it holds no VAD model \
                       (observed live): a silent non-VAD decode would masquerade as the \
                       requested pre-pass",
        },
        {
            "surface": "/v1/audio/transcriptions",
            "field": "model",
            "openai": "whisper-1 and hosted transcribe models",
            "blazar": "whisper ggml sizes (blazar whisper --pull <size>), parakeet-class \
                       names on the speech.cpp lane (blazar speech --install + \
                       blazar speech --pull parakeet-tdt-0.6b-v3-q4_k), or a remote \
                       whisper:<model>",
            "reason": "whisper-server carries no parakeet loader (verified on the \
                       pinned build); speech.cpp serves that model class over its own \
                       OpenAI-shaped HTTP surface",
        },
    ])
}

/// Normalize the child's transcription body to the `OpenAI` response
/// shape. llama-server answers one buffered event
/// `{"type":"transcript.text.done","text":...}` (plus usage) - relayed
/// as `{"text": ...}`; a body that already carries a top-level `text`
/// passes through byte-unchanged so a future engine revision that
/// speaks `OpenAI` natively needs zero gateway change (pure function).
fn normalize_engine_transcript(body: &[u8]) -> Result<Vec<u8>, String> {
    let v: serde_json::Value = serde_json::from_slice(body)
        .map_err(|e| format!("engine returned a non-JSON transcription body: {e}"))?;
    if v.get("type").and_then(|t| t.as_str()) == Some("transcript.text.done") {
        let text = v
            .get("text")
            .and_then(|t| t.as_str())
            .ok_or_else(|| "engine transcript event carries no text".to_string())?;
        let wrapped = serde_json::json!({ "text": text });
        return serde_json::to_vec(&wrapped).map_err(|e| format!("serialize transcript: {e}"));
    }
    if v.get("text").is_some() {
        return Ok(body.to_vec());
    }
    Err("engine transcription body carries no text field".to_string())
}

/// Engine-row ASR lane: the model field names a pulled llama.cpp row,
/// so the multipart rides the child's native
/// `/v1/audio/transcriptions` (mtmd audio tower). Buffered-only - the
/// engine endpoint rejected `verbose_json` live (b12020) - so the
/// whisper.cpp lane's stream/async/granularity/diarize surfaces teach
/// here instead of silently degrading. Transcript quality is a
/// model+tower property: conversational audio towers answer
/// conversationally on this endpoint (observed live with Voxtral-Mini);
/// whisper-encoder-class towers are its designed target.
#[allow(clippy::too_many_lines)] // gates, admission, spawn, rebuild, forward, normalize
async fn engine_asr_lane(
    state: &Arc<AppState>,
    key_ext: Option<&Extension<crate::keys::KeyCtx>>,
    row: &blazar_core::store::ModelRow,
    parts: &[Part],
    file: &Part,
    force_translate: bool,
) -> Response {
    if wants_stream(parts) || wants_async(parts) {
        return openai_error(
            400,
            "stream and async are whisper.cpp-lane features - the engine endpoint answers \
             one buffered JSON transcript: drop the flag, or use a ggml whisper model",
        );
    }
    match granularity_plan(parts) {
        Ok(Some(_)) => {
            return openai_error(
                400,
                "timestamp_granularities needs the whisper.cpp lane's verbose_json segments \
                 - the engine endpoint answers plain text: drop the field, or use a ggml \
                 whisper model",
            );
        }
        Err(msg) => return openai_error(400, &msg),
        Ok(None) => {}
    }
    if diarize_requested(parts) {
        return openai_error(
            400,
            "response_format=diarized_json is a whisper.cpp-lane feature - the engine \
             endpoint answers plain text: drop the field, or use a ggml whisper model",
        );
    }
    if row.mmproj_path.is_none() {
        return openai_error(
            400,
            &format!(
                "\"{}\" has no audio-tower sidecar attached - engine transcription runs \
                 through the mmproj audio encoder. Attach one while the model is stopped: \
                 `blazar mmproj {} <mmproj-file>` (audio-capable repos ship it as \
                 mmproj-*.gguf), or use the whisper.cpp lane instead: `blazar whisper \
                 --install` plus a ggml model",
                row.name, row.name
            ),
        );
    }
    // Same admission bracket every gated lane pays: scope on the row
    // name, rpm/tpm/daily, request count (audit MM1 - local compute is
    // not a free lane on an authed gateway).
    if let Err(resp) = state.admit_or_respond(key_ext, &row.name) {
        return *resp;
    }
    // needs_vision attaches the sidecar at spawn (the @vision instance
    // lane is the sidecar-attached instance of a row - here the sidecar
    // is the audio tower). Ordinary interactive eviction economics.
    let (engine, _load_ms) = match crate::proxy::ensure_with_admission(
        state,
        &row.name,
        crate::queue::Priority::Normal,
        crate::workload::classify_for(
            state,
            &row.name,
            crate::workload::WorkloadSurface::Transcription,
            false,
            false,
        ),
        None,
        true, // sidecar-attached instance (audio tower rides mmproj)
        false,
        false,
        false,
    )
    .await
    {
        Ok(ok) => ok,
        Err(resp) => return *resp,
    };
    let started = std::time::Instant::now();
    let fields = forwarded_fields(parts, force_translate);
    let file_bytes = file.data.clone();
    let filename = file.filename.clone().unwrap_or_else(|| "audio".to_string());
    let mime = file
        .content_type
        .clone()
        .unwrap_or_else(|| "application/octet-stream".to_string());
    // Media-class client + rebuilt multipart (whitelisted fields only -
    // a client cannot inject engine flags the whitelist does not name,
    // the same posture as the whisper.cpp lane's rebuild). The form is
    // rebuilt per attempt: send_with_child_retry may respawn and call
    // this closure twice, and a Form is consumed by the send.
    let send = crate::proxy::send_with_child_retry(state, &engine, |eng| {
        let url = format!(
            "{}/v1/audio/transcriptions",
            crate::proxy::child_base(&eng.endpoint)
        );
        let mut form = reqwest::multipart::Form::new().part(
            "file",
            reqwest::multipart::Part::bytes(file_bytes.clone())
                .file_name(filename.clone())
                .mime_str(&mime)
                .unwrap_or_else(|_| reqwest::multipart::Part::bytes(file_bytes.clone())),
        );
        for (key, v) in &fields {
            form = form.text(key.clone(), v.clone());
        }
        crate::proxy::child_auth(
            crate::state::media_child_client(state, &eng.endpoint).post(&url),
            eng,
        )
        .multipart(form)
    })
    .await;
    let resp = match send {
        Ok(r) => r,
        Err(fault) => return fault.openai_response(),
    };
    if !resp.status().is_success() {
        let status = resp.status().as_u16();
        let text: String = resp
            .text()
            .await
            .unwrap_or_default()
            .chars()
            .take(300)
            .collect();
        return openai_error(status, &format!("engine error: {text}"));
    }
    let raw = match resp.bytes().await {
        Ok(b) => b,
        Err(e) => {
            return crate::proxy::lane_fault_with_hint(
                BlazarCode::EngineCrashed,
                &format!("engine transcription body read failed: {e}"),
                "the engine closed the connection mid-response; retry the request, and check the engine child's log if it repeats",
            );
        }
    };
    let normalized = match normalize_engine_transcript(&raw) {
        Ok(b) => b,
        Err(msg) => {
            let head: String = String::from_utf8_lossy(&raw[..raw.len().min(120)]).to_string();
            return crate::proxy::lane_fault_with_hint(
                BlazarCode::BadGateway,
                &format!("{msg}: {head}"),
                "the engine's transcript did not match the shape this lane maps to the OpenAI body; report it with the engine build tag",
            );
        }
    };
    tracing::info!(
        model = %row.name,
        bytes = raw.len(),
        total_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        "engine transcription relayed"
    );
    (
        StatusCode::OK,
        [("content-type", "application/json")],
        normalized,
    )
        .into_response()
}

/// Map a speech.cpp boot fault onto the lane-fault vocabulary: every
/// variant is the child failing to come up, never the caller's input.
fn speech_boot_fault(fault: &blazar_runtime::speech::SpeechBootFault) -> LaneFault {
    use blazar_runtime::speech::SpeechBootFault;
    let hint = match fault {
        SpeechBootFault::Spawn(_) => {
            "check that the speech binary is executable and the host can allocate a loopback port"
        }
        SpeechBootFault::Exited(_) => {
            "the speech binary exited at boot - run `speech serve` by hand from the engine \
             dir, or reinstall with `blazar speech --install`"
        }
        SpeechBootFault::Timeout(_) => {
            "the engine came up too slowly (cold cache, CPU model load); retry the request"
        }
    };
    LaneFault::with_hint(
        BlazarCode::EngineCrashed,
        format!("speech serve: {fault}"),
        hint,
    )
}

/// speech.cpp ASR lane: ensure the lazy `speech serve` child and relay
/// its answer verbatim. The child speaks the `OpenAI` transcription
/// shape, so there is nothing to translate - the gateway's job is the
/// whitelist (exactly the text fields the engine documents; anything
/// else 400s on the child with the engine's own full accepted-field
/// list) and the typed fault map for boot/transport failures.
async fn speech_asr_lane(
    state: &Arc<AppState>,
    parts: &[Part],
    file: &Part,
    requested: &str,
) -> Response {
    let Some((bin, lib_dir)) = blazar_runtime::speech::server_bin(&state.dirs) else {
        return openai_error(
            501,
            "speech engine not installed: `blazar speech --install`, then pull a model \
             with `blazar speech --pull parakeet-tdt-0.6b-v3-q4_k` - the whisper.cpp \
             binary has no loader for parakeet-class models (verified on this build)",
        );
    };
    let Some((model_name, model_path)) =
        blazar_runtime::speech::resolve_model(requested, &state.dirs)
    else {
        return openai_error(
            501,
            "no speech model pulled: `blazar speech --pull parakeet-tdt-0.6b-v3-q4_k` \
             serves parakeet-class requests (the whisper.cpp binary has no loader for \
             them)",
        );
    };
    let served = match state
        .speech
        .ensure(
            &model_name,
            &model_path,
            &bin,
            &lib_dir,
            std::time::Duration::from_secs(120),
        )
        .await
    {
        Ok(served) => served,
        Err(fault) => return speech_boot_fault(&fault).response(),
    };
    // The child reads WAV only (its 400 says so), so the gateway
    // decodes anything it can (mp3/flac/ogg/vorbis/m4a/aiff) to PCM16
    // first - the same `ensure_lane_wav` the whisper stream lane uses.
    // Undecodable bytes ride along and the child's own 400 teaches.
    let upload = ensure_lane_wav(file.data.clone(), file.filename.as_deref(), true);
    // Forward whitelist: the text knobs the engine documents. The
    // `model` field is NOT forwarded - the child serves exactly the
    // model the gateway booted it with (its own name for that model
    // can differ from the catalog name, and the request already chose
    // it); the child's own 400 enumerates everything else it accepts.
    let mut fields: Vec<(String, String)> = Vec::new();
    for key in ["language", "prompt", "response_format"] {
        if let Some(v) = field(parts, key) {
            fields.push((key.to_string(), v));
        }
    }
    let filename = file
        .filename
        .clone()
        .unwrap_or_else(|| "audio.wav".to_string());
    let mime = file
        .content_type
        .clone()
        .unwrap_or_else(|| "audio/wav".to_string());
    let mut form = reqwest::multipart::Form::new().part(
        "file",
        reqwest::multipart::Part::bytes(upload.clone())
            .file_name(filename)
            .mime_str(&mime)
            .unwrap_or_else(|_| reqwest::multipart::Part::bytes(upload.clone())),
    );
    for (key, v) in &fields {
        form = form.text(key.clone(), v.clone());
    }
    let url = format!("http://127.0.0.1:{}/v1/audio/transcriptions", served.port);
    let resp = match state.http.post(&url).multipart(form).send().await {
        Ok(r) => r,
        Err(e) => {
            let fault = LaneFault::with_hint(
                BlazarCode::EngineCrashed,
                format!("speech transcription: {e:#}"),
                "the speech child was serving a moment ago - a transport failure now is \
                 its death mid-request; retry the request to respawn it",
            );
            return fault.response();
        }
    };
    let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let ct = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json")
        .to_string();
    let bytes = match resp.bytes().await {
        Ok(b) => b,
        Err(e) => {
            let fault = LaneFault::new(
                BlazarCode::EngineCrashed,
                format!("speech transcription body read: {e}"),
            );
            return fault.response();
        }
    };
    Response::builder()
        .status(status)
        .header(axum::http::header::CONTENT_TYPE, ct)
        .body(axum::body::Body::from(bytes))
        .unwrap_or_else(|_| openai_error(500, "response build").into_response())
}

#[allow(clippy::too_many_lines)] // handler: parse, teach, gate, three delivery lanes
pub async fn audio_transcriptions(
    State(state): State<Arc<AppState>>,
    key_ext: Option<Extension<crate::keys::KeyCtx>>,
    uri: Uri,
    method: Method,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let content_type = headers
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let Some(parts) = parse_multipart(&body, content_type) else {
        return openai_error(400, "malformed multipart body (no parseable boundary)");
    };
    let Some(file) = parts
        .iter()
        .find(|p| p.name == "file" && p.filename.is_some())
    else {
        return openai_error(400, "missing file part in multipart body");
    };
    let model = field(&parts, "model");
    // A WAVE container the gateway cannot read never reaches an engine:
    // every lane below (remote, llama.cpp row, local child) would decode
    // it from the same bytes.
    if let Some(fault) = wav_upload_fault(&file.data) {
        return fault.response();
    }

    // (1) Explicit remote intent wins: `name:model` never goes local.
    // F11: remote audio lanes pay key admission too (scope + rate +
    // request count) - every other remote lane has since the audit; the
    // token sniffer has nothing to read in whisper JSON (no usage
    // field), so request counts are the charge unit here.
    if let Some(model) = model.as_deref()
        && split_remote(model, &state.cfg()).is_some()
    {
        if let Some(Extension(k)) = &key_ext
            && let Some(entry) = state.keys.entry(&k.name)
            && let Err(rej) = state.keys.admit(&entry, model)
        {
            return rej.to_response();
        }
        return crate::remotes::forward_with_health(
            &state,
            model,
            &method,
            uri.path_and_query().map_or(
                "/v1/audio/transcriptions",
                axum::http::uri::PathAndQuery::as_str,
            ),
            &headers,
            body,
        )
        .await;
    }

    // (2) Engine-row lane: the model names a pulled llama.cpp row, so
    // transcription rides the child's native endpoint (mtmd audio
    // tower). Whisper size names ("base", "whisper-1", ...) never
    // resolve to store rows, so the whisper.cpp lane below is
    // untouched for every input it serves today.
    if let Some(name) = model.as_deref()
        && let Some(row) = state.read_store_or_absent("models.resolve", |s| {
            crate::proxy::resolve_model_checked(s, name).map(crate::proxy::ModelResolution::found)
        })
        && crate::proxy::routed_kind_for(&state, name)
            == Some(blazar_core::engine_kind::EngineKind::LlamaCpp)
    {
        return engine_asr_lane(&state, key_ext.as_ref(), &row, &parts, file, false).await;
    }

    // (3) Local lane: installed binary + pulled ggml model. Name the exact
    // missing half - "lane not installed" when the server binary is the
    // gap, "no model pulled" when the server is fine but transcription
    // has nothing to load (both halves observed live in validation).
    // The lane pays the same admission the remote branch just paid
    // (scope on the whisper size name + rpm/tpm/daily + request charge):
    // local compute is not a free lane on an authed gateway (audit MM1).
    if let Err(resp) =
        state.admit_or_respond(key_ext.as_ref(), model.as_deref().unwrap_or("whisper-1"))
    {
        return *resp;
    }
    let available = whisper::list_models(&state.dirs);
    let requested = model.as_deref().or(Some("whisper-1"));
    let server = whisper::server_bin(&state.dirs);
    let size = server
        .as_ref()
        .and_then(|_| whisper::resolve_model(requested, &available));
    // (3.4) speech.cpp lane: parakeet-class ASR on a lazy `speech
    // serve` child. A name carrying "parakeet", or one that resolves
    // to a pulled speech model, routes here - the whisper.cpp binary
    // has no loader for that model class (verified on this build), so
    // the only other lane is a remote host. Buffered-only: the
    // whisper-lane conveniences (SSE stream, async jobs, word
    // timings, channel diarization) do not exist on this child.
    let speech_hit = requested.is_some_and(|n| {
        n.to_ascii_lowercase().contains("parakeet")
            || blazar_runtime::speech::resolve_model(n, &state.dirs).is_some()
    });
    if speech_hit {
        // Malformed granularities values still 400 the same way; a
        // well-formed one is a capability refusal on this lane.
        let gran_speech = match granularity_plan(&parts) {
            Ok(g) => g,
            Err(msg) => return openai_error(400, &msg),
        };
        if gran_speech.is_some() {
            return openai_error(
                400,
                "timestamp_granularities applies to the whisper verbose_json lanes - the \
                 speech.cpp reply carries segment timings only: drop the field or name a \
                 whisper size",
            );
        }
        if wants_stream(&parts) {
            return openai_error(
                400,
                "stream is a whisper-lane feature - the speech.cpp lane answers one \
                 buffered response: drop stream or name a whisper size",
            );
        }
        if wants_async(&parts) {
            return openai_error(
                400,
                "async is a whisper-lane feature - the speech.cpp lane answers one \
                 buffered response: drop async or name a whisper size",
            );
        }
        if diarize_requested(&parts) {
            return openai_error(
                400,
                "response_format=diarized_json is built from whisper stereo channels - \
                 the speech.cpp lane carries no speaker labels: drop diarize or name a \
                 whisper size",
            );
        }
        return speech_asr_lane(&state, &parts, file, requested.unwrap_or("whisper-1")).await;
    }
    // Request-shape errors precede lane availability: a contradictory
    // stream+async body is 400 even when no engine is installed.
    if wants_stream(&parts) && wants_async(&parts) {
        return openai_error(
            400,
            "stream and async are mutually exclusive: stream returns progressive SSE \
             events, async returns a pollable job handle - pick one",
        );
    }
    if let Some(msg) = unsupported_field_error(&parts) {
        return openai_error(400, &msg);
    }
    if let Err(msg) = parse_diarization_mode(&parts) {
        return openai_error(400, &msg);
    }
    let gran = match granularity_plan(&parts) {
        Ok(g) => g,
        Err(msg) => return openai_error(400, &msg),
    };
    if gran.is_some() && wants_stream(&parts) {
        return openai_error(
            400,
            "timestamp_granularities applies to the buffered lanes - the SSE stream emits \
             its own segment events and has no words surface: drop stream or the \
             granularities field",
        );
    }
    let diarize = diarize_requested(&parts);
    if diarize && wants_stream(&parts) {
        return openai_error(
            400,
            "response_format=diarized_json applies to the buffered lanes - the SSE stream \
             emits its own segment events and carries no speaker labels: drop stream or \
             pick verbose_json",
        );
    }
    if let (Some((bin, lib_dir)), Some(size)) = (&server, size) {
        // The sample-reading lanes (stream windows, stereo diarization) need
        // PCM they can slice; every other lane hands the engine its own
        // decoder. An owned copy here is one bounded memcpy on the local
        // lane only, and the async dispatch below already cloned.
        let mut file = file.clone();
        let stream = wants_stream(&parts);
        if stream || diarize {
            file.data = ensure_lane_wav(file.data, file.filename.as_deref(), true);
        }
        if stream {
            return forward_local_stream(&state, &parts, &file, &size, bin, lib_dir, false).await;
        }
        if wants_async(&parts) {
            let file_part = file;
            return submit_async(
                &state,
                parts,
                file_part,
                size.clone(),
                bin,
                lib_dir,
                false,
                gran,
                diarize,
                key_ext.as_deref().map(|k| k.name.as_str()),
            );
        }
        return forward_local(
            &state, &parts, &file, &size, bin, lib_dir, false, gran, diarize,
        )
        .await;
    }

    // (4) Teaching error: no local lane and no remote intent.
    openai_error(
        501,
        &teaching_detail(
            server.is_some(),
            requested.unwrap_or("whisper-1"),
            &available,
        ),
    )
}

/// `/v1/audio/translations`: same decision order as transcriptions,
/// same lazy child - the only difference is `translate=true` forced on
/// the rebuilt `/inference` request (upstream has no separate route).
#[allow(clippy::too_many_lines)] // mirrors audio_transcriptions plus the translate flag
pub async fn audio_translations(
    State(state): State<Arc<AppState>>,
    key_ext: Option<Extension<crate::keys::KeyCtx>>,
    uri: Uri,
    method: Method,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let content_type = headers
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let Some(parts) = parse_multipart(&body, content_type) else {
        return openai_error(400, "malformed multipart body (no parseable boundary)");
    };
    let Some(file) = parts
        .iter()
        .find(|p| p.name == "file" && p.filename.is_some())
    else {
        return openai_error(400, "missing file part in multipart body");
    };
    let model = field(&parts, "model");
    // A WAVE container the gateway cannot read never reaches an engine:
    // every lane below (remote, llama.cpp row, local child) would decode
    // it from the same bytes.
    if let Some(fault) = wav_upload_fault(&file.data) {
        return fault.response();
    }

    // (1) Explicit remote intent wins (F11 admission, same as
    // transcriptions - request counts are the charge unit here).
    if let Some(model) = model.as_deref()
        && split_remote(model, &state.cfg()).is_some()
    {
        if let Some(Extension(k)) = &key_ext
            && let Some(entry) = state.keys.entry(&k.name)
            && let Err(rej) = state.keys.admit(&entry, model)
        {
            return rej.to_response();
        }
        return crate::remotes::forward_with_health(
            &state,
            model,
            &method,
            uri.path_and_query().map_or(
                "/v1/audio/translations",
                axum::http::uri::PathAndQuery::as_str,
            ),
            &headers,
            body,
        )
        .await;
    }

    // (2) Engine-row lane (same routing as transcriptions; the child
    // endpoint is shared - `translate` rides the rebuilt fields).
    if let Some(name) = model.as_deref()
        && let Some(row) = state.read_store_or_absent("models.resolve", |s| {
            crate::proxy::resolve_model_checked(s, name).map(crate::proxy::ModelResolution::found)
        })
        && crate::proxy::routed_kind_for(&state, name)
            == Some(blazar_core::engine_kind::EngineKind::LlamaCpp)
    {
        return engine_asr_lane(&state, key_ext.as_ref(), &row, &parts, file, true).await;
    }

    // (3) Local lane, forced translation. Same admission as the remote
    // branch and every other gated lane (audit MM1).
    if let Err(resp) =
        state.admit_or_respond(key_ext.as_ref(), model.as_deref().unwrap_or("whisper-1"))
    {
        return *resp;
    }
    let available = whisper::list_models(&state.dirs);
    let requested = model.as_deref().or(Some("whisper-1"));
    let server = whisper::server_bin(&state.dirs);
    let size = server
        .as_ref()
        .and_then(|_| whisper::resolve_model(requested, &available));
    // speech.cpp lane: transcriptions only - the child exposes no
    // translation route, so a parakeet-class name here is a lane
    // mismatch, not a missing model.
    if requested.is_some_and(|n| {
        n.to_ascii_lowercase().contains("parakeet")
            || blazar_runtime::speech::resolve_model(n, &state.dirs).is_some()
    }) {
        return openai_error(
            400,
            "the speech.cpp lane transcribes only - it has no translation route: name a \
             whisper size for /v1/audio/translations, or route a remote host with \
             `whisper:<model>`",
        );
    }
    // Request-shape errors precede lane availability: a contradictory
    // stream+async body is 400 even when no engine is installed.
    if wants_stream(&parts) && wants_async(&parts) {
        return openai_error(
            400,
            "stream and async are mutually exclusive: stream returns progressive SSE \
             events, async returns a pollable job handle - pick one",
        );
    }
    if let Some(msg) = unsupported_field_error(&parts) {
        return openai_error(400, &msg);
    }
    if let Err(msg) = parse_diarization_mode(&parts) {
        return openai_error(400, &msg);
    }
    let gran = match granularity_plan(&parts) {
        Ok(g) => g,
        Err(msg) => return openai_error(400, &msg),
    };
    if gran.is_some() && wants_stream(&parts) {
        return openai_error(
            400,
            "timestamp_granularities applies to the buffered lanes - the SSE stream emits \
             its own segment events and has no words surface: drop stream or the \
             granularities field",
        );
    }
    let diarize = diarize_requested(&parts);
    if diarize && wants_stream(&parts) {
        return openai_error(
            400,
            "response_format=diarized_json applies to the buffered lanes - the SSE stream \
             emits its own segment events and carries no speaker labels: drop stream or \
             pick verbose_json",
        );
    }
    if let (Some((bin, lib_dir)), Some(size)) = (&server, size) {
        // Same decode story as the transcriptions arm: stream windows and
        // stereo diarization read samples, so non-WAVE audio they can use
        // is decoded; every other lane keeps the original bytes.
        let mut file = file.clone();
        let stream = wants_stream(&parts);
        if stream || diarize {
            file.data = ensure_lane_wav(file.data, file.filename.as_deref(), true);
        }
        if stream {
            return forward_local_stream(&state, &parts, &file, &size, bin, lib_dir, true).await;
        }
        if wants_async(&parts) {
            let file_part = file;
            return submit_async(
                &state,
                parts,
                file_part,
                size.clone(),
                bin,
                lib_dir,
                true,
                gran,
                diarize,
                key_ext.as_deref().map(|k| k.name.as_str()),
            );
        }
        return forward_local(
            &state, &parts, &file, &size, bin, lib_dir, true, gran, diarize,
        )
        .await;
    }

    // (4) Teaching error: no local lane and no remote intent.
    openai_error(
        501,
        &teaching_detail(
            server.is_some(),
            requested.unwrap_or("whisper-1"),
            &available,
        ),
    )
}

/// 501 body for a local-lane miss, naming the EXACT missing half (pure,
/// unit-tested): the server binary vs the model payload.
#[must_use]
fn teaching_detail(has_server: bool, requested: &str, available: &[String]) -> String {
    let avail = if available.is_empty() {
        "<none pulled>".to_string()
    } else {
        available.join(", ")
    };
    if requested.to_ascii_lowercase().contains("parakeet") {
        return "parakeet-class models run on the speech.cpp lane, not whisper-server \
             (verified on this build: the whisper.cpp binary has no loader for them): \
             install the engine with `blazar speech --install` and pull a model with \
             `blazar speech --pull parakeet-tdt-0.6b-v3-q4_k`, or route a remote host \
             with `whisper:<model>`."
            .to_string();
    }
    if has_server {
        format!(
            "whisper server installed but no usable model for {requested:?} \
             - pull one: `blazar whisper --pull base`. \
             Available local models: {avail}."
        )
    } else {
        format!(
            "no transcription backend: whisper server not installed \
             (`blazar engine install --kind whisper`; legacy: \
             `blazar whisper --install`) and the request does not name a \
             remote (`whisper:<model>` with a [[remotes]] entry). \
             Available local models: {avail}."
        )
    }
}

#[cfg(test)]
#[allow(non_snake_case)] // suite convention: unit__scenario__expected
mod tests {
    use super::*;

    /// The knob is optional: unset, the managed Silero model serves once
    /// pulled. A bare knob name resolves beside the engine binary first and
    /// then among the managed models; a path is taken as given. A name that
    /// is nowhere is a teaching that names the pull command.
    #[test]
    fn unit__vad_model_path__unset_knob_serves_the_managed_model_and_bare_names_fall_back() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let bin = tmp.path().join("engines/b5907/whisper-bin/whisper-server");
        let managed_dir = tmp.path().join("whisper/models");
        std::fs::create_dir_all(bin.parent().expect("parent")).expect("engine dir");
        std::fs::create_dir_all(&managed_dir).expect("models dir");
        let managed = managed_dir.join(whisper::VAD_MODEL_FILE);
        std::fs::write(&managed, b"ggml-silero").expect("managed model");
        let beside = bin.parent().expect("parent").join("silero-custom.ggml");
        std::fs::write(&beside, b"ggml-custom").expect("custom model");

        assert_eq!(
            vad_model_path(None, &bin, &managed_dir, Some(managed.clone())),
            Ok(Some(managed.clone())),
            "an unset knob serves the managed model"
        );
        assert_eq!(
            vad_model_path(Some("   "), &bin, &managed_dir, None),
            Ok(None),
            "a blank knob is unset; no managed model means no VAD"
        );
        assert_eq!(
            vad_model_path(Some("silero-custom.ggml"), &bin, &managed_dir, None),
            Ok(Some(beside.clone())),
            "a bare name resolves beside the binary first"
        );
        assert_eq!(
            vad_model_path(Some(whisper::VAD_MODEL_FILE), &bin, &managed_dir, None),
            Ok(Some(managed.clone())),
            "and then among the managed models"
        );
        let elsewhere = tmp.path().join("elsewhere/vad.bin");
        std::fs::create_dir_all(elsewhere.parent().expect("parent")).expect("dir");
        std::fs::write(&elsewhere, b"ggml-x").expect("model");
        assert_eq!(
            vad_model_path(
                Some(&elsewhere.display().to_string()),
                &bin,
                &managed_dir,
                None
            ),
            Ok(Some(elsewhere.clone())),
            "a path is taken as given"
        );

        let err = vad_model_path(Some("ggml-missing.bin"), &bin, &managed_dir, None)
            .expect_err("a name that is nowhere is refused");
        assert!(
            err.contains(VAD_PULL_COMMAND),
            "teaching names the pull: {err}"
        );
        assert!(
            err.contains("ggml-missing.bin"),
            "teaching names the knob: {err}"
        );
    }

    /// Both VAD refusals are request-shaped and each carries the way out:
    /// the install command when no model exists, the engine update when the
    /// build cannot take one.
    #[tokio::test]
    async fn unit__vad_faults__refusals_are_bad_requests_naming_the_way_out() {
        let absent = vad_unavailable_fault();
        assert_eq!(absent.code, BlazarCode::BadRequest);
        assert!(absent.message.contains("VAD model"), "{}", absent.message);
        assert!(absent.hint.contains(VAD_PULL_COMMAND), "{}", absent.hint);
        let resp = absent.response();
        assert_eq!(resp.status(), 400);
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .expect("body");
        let event: serde_json::Value = serde_json::from_slice(&body).expect("json");
        assert_eq!(event["error"]["blazar_code"], "BAD_REQUEST", "{event}");
        assert!(
            event["error"]["details"]
                .as_str()
                .is_some_and(|d| d.contains(VAD_PULL_COMMAND)),
            "{event}"
        );

        let old_build = vad_not_on_live_child_fault();
        assert_eq!(old_build.code, BlazarCode::BadRequest);
        assert!(
            old_build.hint.contains("blazar whisper --install"),
            "{}",
            old_build.hint
        );
        let event = old_build.event();
        assert_eq!(event["status"], 400);
        assert_eq!(event["blazar_code"], "BAD_REQUEST", "{event}");
        assert!(
            event["details"].as_str().is_some_and(|d| !d.is_empty()),
            "{event}"
        );
    }

    /// A PCM16LE mono 16 kHz RIFF/WAVE container whose `data` chunk
    /// declares `declared` bytes over exactly `audio`.
    fn wav_container(declared: u32, audio: &[u8]) -> Vec<u8> {
        let mut wav = b"RIFF\xff\xff\xff\xffWAVEfmt ".to_vec();
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&[1, 0, 1, 0, 0x80, 0x3e, 0, 0, 0, 0x7d, 0, 0, 2, 0, 16, 0]);
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&declared.to_le_bytes());
        wav.extend_from_slice(audio);
        wav
    }

    /// A big-endian AIFF carrying `frames` samples of a +/-8000 square wave
    /// (80-sample period) at 16 kHz mono PCM16 - a non-WAVE container the
    /// decode lane can prove itself on without shipping an encoder.
    fn aiff_pcm16(frames: u32) -> Vec<u8> {
        let mut samples = Vec::new();
        for i in 0..frames {
            let level: i16 = if (i / 40) % 2 == 0 { 8000 } else { -8000 };
            samples.extend_from_slice(&level.to_be_bytes());
        }
        // 80-bit IEEE 754 extended for 16000 Hz (sign 0, exponent 0x400C,
        // mantissa 0xFA << 32).
        let rate = [0x40, 0x0C, 0xFA, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];
        let data_len = u32::try_from(samples.len()).expect("test fixture fits a u32");
        let mut aiff = b"FORM".to_vec();
        let comm_and_ssnd = 4 + 8 + 18 + 8 + 8 + data_len;
        aiff.extend_from_slice(&comm_and_ssnd.to_be_bytes());
        aiff.extend_from_slice(b"AIFF");
        aiff.extend_from_slice(b"COMM");
        aiff.extend_from_slice(&18u32.to_be_bytes());
        aiff.extend_from_slice(&1u16.to_be_bytes());
        aiff.extend_from_slice(&frames.to_be_bytes());
        // COMM field order: channels, frames, sampleSize, then the 80-bit
        // extended sample rate.
        aiff.extend_from_slice(&16u16.to_be_bytes());
        aiff.extend_from_slice(&rate);
        aiff.extend_from_slice(b"SSND");
        aiff.extend_from_slice(&(8u32 + data_len).to_be_bytes());
        aiff.extend_from_slice(&0u32.to_be_bytes());
        aiff.extend_from_slice(&0u32.to_be_bytes());
        aiff.extend_from_slice(&samples);
        aiff
    }

    #[test]
    fn unit__pcm16_wav__round_trips_through_the_shared_parser() {
        let samples: Vec<i16> = (0..1600)
            .map(|i| if (i / 40) % 2 == 0 { 8000 } else { -8000 })
            .collect();
        let wav = pcm16_wav(&samples, 1, 16000);
        let header = blazar_core::wav::parse(&wav).expect("the built container parses");
        assert_eq!(header.channels, 1);
        assert_eq!(header.sample_rate, 16000);
        assert_eq!(header.bits_per_sample, 16);
        assert_eq!(header.audio_format, 1);
        assert_eq!(header.data.len(), samples.len() * 2);
        assert_eq!(header.data.start, 44);
        // Byte 0 is sample 0, little-endian: 8000 = 0x1F40.
        assert_eq!(wav[header.data.start], 0x40);
        assert_eq!(wav[header.data.start + 1], 0x1F);
    }

    #[test]
    fn unit__decode_audio_container__aiff_decodes_to_wave_pcm() {
        let aiff = aiff_pcm16(1600);
        let wav = decode_audio_container(&aiff, Some("fixture.aiff"))
            .expect("a well-formed AIFF decodes to a WAVE container");
        let header = blazar_core::wav::parse(&wav).expect("the decoded container parses");
        assert_eq!(header.sample_rate, 16000, "source rate is preserved");
        assert_eq!(header.channels, 1, "source channel count is preserved");
        assert_eq!(header.data.len(), 3200);
        let first = i16::from_le_bytes([wav[header.data.start], wav[header.data.start + 1]]);
        assert_eq!(
            first, 8000,
            "the big-endian source samples arrive as PCM16LE"
        );
    }

    #[test]
    fn unit__decode_audio_container__garbage_and_undecodable_stay_none() {
        assert!(decode_audio_container(b"ID3garbage", Some("song.mp3")).is_none());
        assert!(decode_audio_container(b"", Some("empty.mp3")).is_none());
        assert!(decode_audio_container(b"OggS-not-really", Some("clip.ogg")).is_none());
    }

    #[test]
    fn unit__ensure_lane_wav__passthrough_rules() {
        let aiff = aiff_pcm16(1600);
        // No sample-reading lane: the upload stays in its own container.
        assert_eq!(ensure_lane_wav(aiff.clone(), Some("f.aiff"), false), aiff);
        // WAVE input is never re-wrapped, even when the lane reads samples.
        let wav = wav_container(3200, &[0xAB; 3200]);
        assert_eq!(ensure_lane_wav(wav.clone(), Some("f.wav"), true), wav);
        // A decodable non-WAVE container becomes WAVE for the sample lane.
        let decoded = ensure_lane_wav(aiff.clone(), Some("f.aiff"), true);
        assert!(
            decoded.starts_with(b"RIFF"),
            "the lane receives a WAVE container"
        );
        assert_ne!(decoded, aiff);
        // Undecodable bytes ride along untouched - the engine's own decoder
        // gets the last word.
        let junk = b"ID3garbage".to_vec();
        assert_eq!(ensure_lane_wav(junk.clone(), Some("song.mp3"), true), junk);
    }

    #[tokio::test]
    async fn unit__wav_upload_fault__overrunning_chunk_is_refused_and_other_formats_pass() {
        let corrupt = wav_container(1 << 30, &[0u8; 64]);
        let fault =
            wav_upload_fault(&corrupt).expect("a chunk claiming 1 GiB over 64 bytes is refused");
        assert_eq!(fault.code, BlazarCode::Unprocessable);
        assert!(fault.message.contains("chunk data overruns the container"));
        assert_ne!(
            fault.hint,
            fault.code.remediation(),
            "the hint names the fix"
        );

        let response = fault.response();
        assert_eq!(response.status().as_u16(), 422);
        let body = axum::body::to_bytes(response.into_body(), 1 << 20)
            .await
            .expect("the error body is readable");
        let error = serde_json::from_slice::<serde_json::Value>(&body).expect("JSON body");
        assert_eq!(error["error"]["blazar_code"], "UNPROCESSABLE");
        assert!(
            error["error"]["details"]
                .as_str()
                .is_some_and(|d| d.contains("WAV"))
        );

        // Everything the gateway cannot read is the engine's business.
        let webp = b"RIFF\x24\x00\x00\x00WEBPVP8 \x18\x00\x00\x00\x00\x00";
        for passthrough in [
            &b"ID3\x04\x00\x00\x00\x00\x00\x00"[..],
            &b"fLaC\x00\x00\x00\x22"[..],
            webp.as_slice(),
            &b"OggS\x00\x02"[..],
            &[][..],
            &b"RIFF\x00\x00"[..],
            wav_container(64, &[0u8; 64]).as_slice(),
        ] {
            assert_eq!(
                wav_upload_fault(passthrough),
                None,
                "must pass through: {:?}",
                &passthrough[..passthrough.len().min(12)]
            );
        }
    }

    #[test]
    fn unit__inference_crash_hint__vad_active_names_the_upstream_trigger() {
        let vad = vec![
            ("vad_simple".to_string(), "true".to_string()),
            ("response_format".to_string(), "verbose_json".to_string()),
        ];
        let hint = inference_crash_hint(&vad);
        assert_ne!(hint, "");
        assert!(hint.contains("4191"), "{hint}");
        assert!(hint.contains("vad_simple"), "{hint}");

        assert_eq!(inference_crash_hint(&[]), "");
        assert_eq!(
            inference_crash_hint(&[("vad_simple".into(), "false".into())]),
            ""
        );
        assert_eq!(
            inference_crash_hint(&[("response_format".into(), "json".into())]),
            ""
        );
    }

    #[test]
    fn unit__words_from_tokens__tokens_on_the_vad_clock_are_moved_onto_the_segment() {
        let token = |text: &str, start: f64, end: f64| serde_json::json!({"text": text, "timestamps": [start, end]});
        // Token timestamps count from the VAD segment's own start while
        // the segment bounds sit on the upload timeline.
        let tokens = vec![
            token(" The", 0.0, 320.0),
            token(" cats", 320.0, 640.0),
            token(" sleep", 640.0, 2500.0),
        ];
        let words = words_from_tokens(&tokens, Some((12.0, 14.5)));
        let at = |i: usize, key: &str| words[i][key].as_f64().expect("timed word");
        assert_eq!(words[0]["word"], "The");
        assert_eq!((at(0, "start"), at(0, "end")), (12.0, 12.32));
        assert_eq!((at(1, "start"), at(1, "end")), (12.32, 12.64));
        assert_eq!((at(2, "start"), at(2, "end")), (12.64, 14.5));

        // Tokens already on the segment clock, or a segment at 0 s,
        // come out exactly as before.
        let mapped = vec![
            token(" The", 2000.0, 2320.0),
            token(" cats", 2320.0, 2640.0),
        ];
        let words = words_from_tokens(&mapped, Some((2.0, 4.5)));
        let at = |i: usize, key: &str| words[i][key].as_f64().expect("timed word");
        assert_eq!((at(0, "start"), at(0, "end")), (2.0, 2.32));
        assert_eq!((at(1, "start"), at(1, "end")), (2.32, 2.64));
        let words = words_from_tokens(&tokens, Some((0.0, 2.5)));
        let at = |i: usize, key: &str| words[i][key].as_f64().expect("timed word");
        assert_eq!((at(0, "start"), at(0, "end")), (0.0, 0.32));
        assert_eq!(at(2, "end"), 2.5);
    }

    #[test]
    fn unit__collapsed_segment_warning__burst_of_tiny_segments_under_vad_and_max_len_is_named() {
        let upload = wav_container(64_000, &vec![0u8; 64_000]);
        let vad_and_cap = vec![
            ("vad_simple".to_string(), "true".to_string()),
            ("max_len".to_string(), "10".to_string()),
        ];
        let burst = serde_json::json!({"segments": [
            {"start": 0.0, "end": 0.1},
            {"start": 0.1, "end": 0.2},
            {"start": 0.2, "end": 0.3},
        ]});
        let body = serde_json::to_vec(&burst).expect("serializes");
        let warning = collapsed_segment_warning(&vad_and_cap, &body, &upload)
            .expect("a burst of 0.1 s segments over 2 s of audio is named");
        assert_ne!(warning, "");
        assert!(warning.contains("4211"), "{warning}");
        assert!(warning.contains("max_len"), "{warning}");

        // Every ingredient of the defect must be present.
        let mut no_cap = vad_and_cap.clone();
        no_cap.truncate(1);
        let mut vad_off = vad_and_cap.clone();
        vad_off[0].1 = "false".to_string();
        let normal = serde_json::json!({"segments": [
            {"start": 0.0, "end": 1.9},
            {"start": 1.9, "end": 2.0},
        ]});
        let one = serde_json::json!({"segments": [{"start": 0.0, "end": 0.1}]});
        let not_json = br#"{"text": "hello"}"#;
        let short_upload = wav_container(16_000, &[0u8; 16_000]);
        let burst_body = body.as_slice();
        let normal_body = &serde_json::to_vec(&normal).expect("serializes");
        let one_body = &serde_json::to_vec(&one).expect("serializes");
        for (fields, body, upload) in [
            (no_cap.as_slice(), burst_body, upload.as_slice()),
            (vad_off.as_slice(), burst_body, upload.as_slice()),
            (
                vad_and_cap.as_slice(),
                normal_body.as_slice(),
                upload.as_slice(),
            ),
            (
                vad_and_cap.as_slice(),
                one_body.as_slice(),
                upload.as_slice(),
            ),
            (
                vad_and_cap.as_slice(),
                not_json.as_slice(),
                upload.as_slice(),
            ),
            (vad_and_cap.as_slice(), burst_body, short_upload.as_slice()),
        ] {
            assert_eq!(collapsed_segment_warning(fields, body, upload), None);
        }
    }

    fn body(boundary: &str, parts: &[(&str, &str, &[u8])]) -> (Vec<u8>, String) {
        // (name, filename, data) - data is embedded verbatim between the
        // delimiters, exactly like a real audio part would be.
        let mut b = Vec::new();
        for (name, filename, data) in parts {
            b.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
            b.extend_from_slice(
                format!(
                    "Content-Disposition: form-data; name=\"{name}\"; filename=\"{filename}\"\r\n\
                     Content-Type: application/octet-stream\r\n\r\n"
                )
                .as_bytes(),
            );
            b.extend_from_slice(data);
            b.extend_from_slice(b"\r\n");
        }
        b.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
        let ct = format!("multipart/form-data; boundary={boundary}");
        (b, ct)
    }

    #[test]
    #[allow(non_snake_case)]
    fn unit__normalize_engine_transcript__event_wraps_text_openshape_passes_through() {
        // llama-server b12020 event shape (live-probed with Voxtral):
        // wrapped to the OpenAI {"text": ...} contract, usage dropped
        // (the transcription response carries no usage; request-count
        // charging happens at admission like every audio lane).
        let event =
            br#"{"type":"transcript.text.done","text":"hello world","usage":{"type":"tokens"}}"#;
        let out = normalize_engine_transcript(event).expect("event normalizes");
        let v: serde_json::Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v["text"], "hello world");
        assert!(v.get("usage").is_none() && v.get("type").is_none());

        // A body that already speaks OpenAI passes through byte-unchanged
        // (future engine revisions need zero gateway change).
        let openshape = br#"{"text":"already openai","segments":[]}"#;
        let out = normalize_engine_transcript(openshape).expect("passthrough");
        assert_eq!(out, openshape.to_vec());

        // Missing text, non-JSON, and textless event bodies are engine
        // faults - surfaced, never improvised into an empty transcript.
        assert!(normalize_engine_transcript(br#"{"type":"transcript.text.done"}"#).is_err());
        assert!(normalize_engine_transcript(b"not json").is_err());
        assert!(normalize_engine_transcript(br#"{"other":1}"#).is_err());
    }

    #[test]
    fn unit__parse_multipart__two_parts_with_binary_data() {
        let audio: Vec<u8> = (0..=255u8).cycle().take(1024).collect();
        let (b, ct) = body(
            "XbOuNdArY",
            &[
                ("model", "req.bin", b"whisper-1"),
                ("file", "audio.wav", &audio),
            ],
        );
        let parts = parse_multipart(&b, &ct).expect("parses");
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].name, "model");
        assert_eq!(parts[0].data, b"whisper-1");
        assert_eq!(parts[1].name, "file");
        assert_eq!(parts[1].filename.as_deref(), Some("audio.wav"));
        assert_eq!(
            parts[1].content_type.as_deref(),
            Some("application/octet-stream")
        );
        assert_eq!(parts[1].data, audio);
    }

    #[test]
    fn unit__parse_multipart__fake_boundary_inside_audio_ignored() {
        // Audio bytes that CONTAIN the delimiter string must not split the
        // part: only delimiters at true boundaries count. We craft data
        // with an embedded "--XbOuNdArY" and verify it stays in the data.
        let mut audio = b"RIFFxxxx".to_vec();
        audio.extend_from_slice(b"--XbOuNdArY\r\nContent-Disposition: forged");
        let (b, ct) = body("XbOuNdArY", &[("file", "a.wav", &audio)]);
        let parts = parse_multipart(&b, &ct).expect("parses");
        assert_eq!(parts.len(), 1, "forged boundary must not split");
        assert_eq!(parts[0].data, audio);
    }

    #[test]
    fn unit__parse_multipart__missing_boundary_param_none() {
        let (b, _) = body("XbOuNdArY", &[("file", "a.wav", b"abc")]);
        assert!(parse_multipart(&b, "multipart/form-data").is_none());
        assert!(parse_multipart(&b, "text/plain").is_none());
    }

    #[test]
    fn unit__parse_multipart__empty_file_part_is_data() {
        let (b, ct) = body("XbOuNdArY", &[("file", "a.wav", b"")]);
        let parts = parse_multipart(&b, &ct).expect("parses");
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0].data.len(), 0);
    }

    #[test]
    fn unit__teaching_detail__server_missing_names_install() {
        let d = teaching_detail(false, "whisper-1", &[]);
        assert!(d.contains("whisper server not installed"), "got: {d}");
        assert!(d.contains("`blazar whisper --install`"), "got: {d}");
        assert!(d.contains("<none pulled>"), "got: {d}");
    }

    #[test]
    fn unit__teaching_detail__model_missing_names_pull() {
        let d = teaching_detail(true, "whisper-1", &[]);
        assert!(
            d.contains("server installed but no usable model"),
            "got: {d}"
        );
        assert!(d.contains("`blazar whisper --pull base`"), "got: {d}");
        assert!(
            !d.contains("not installed"),
            "must not claim server missing: {d}"
        );
    }

    #[test]
    fn unit__teaching_detail__with_models_lists_them_and_request() {
        let avail = vec!["base".to_string(), "small".to_string()];
        let d = teaching_detail(true, "large-v3", &avail);
        assert!(d.contains("\"large-v3\""), "got: {d}");
        assert!(d.contains("base, small"), "got: {d}");
    }

    /// Parakeet-class names are not a missing whisper size - the engine has
    /// no loader for them at all (verified: no parakeet surface in the
    /// whisper-server binary or upstream core). The teaching must say that
    /// instead of inviting a `--pull` that can never satisfy the request.
    #[test]
    fn unit__teaching_detail__parakeet_names_teach_the_engine_reality() {
        let avail = vec!["base".to_string()];
        for requested in ["parakeet-tdt-0.6b-v3", "Parakeet"] {
            let d = teaching_detail(true, requested, &avail);
            assert!(d.contains("speech.cpp lane"), "got: {d}");
            assert!(d.contains("blazar speech --install"), "got: {d}");
            assert!(
                !d.contains("no usable model"),
                "must not frame parakeet as a pullable whisper size: {d}"
            );
        }
    }

    /// Form body where `fields` are plain value parts (no filename -
    /// what `field()` matches) plus one file part.
    fn mixed_body(
        boundary: &str,
        fields: &[(&str, &[u8])],
        file: (&str, &[u8]),
    ) -> (Vec<u8>, String) {
        let mut b = Vec::new();
        for (name, data) in fields {
            b.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
            b.extend_from_slice(
                format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
            );
            b.extend_from_slice(data);
            b.extend_from_slice(b"\r\n");
        }
        b.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        b.extend_from_slice(
            format!(
                "Content-Disposition: form-data; name=\"file\"; \
                 filename=\"{}\"\r\n\r\n",
                file.0
            )
            .as_bytes(),
        );
        b.extend_from_slice(file.1);
        b.extend_from_slice(b"\r\n");
        b.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
        let ct = format!("multipart/form-data; boundary={boundary}");
        (b, ct)
    }

    #[test]
    fn unit__forwarded_fields__whitelist_forwards_verified_and_drops_unknowns() {
        // Verified fields ride the rebuilt form; OpenAI-only concepts and
        // the model knob (resolved earlier, upstream has no such field)
        // are dropped; response_format defaults to json; translate
        // defaults to false on the transcriptions route.
        let (b, ct) = mixed_body(
            "XbOuNdArY",
            &[
                ("model", b"whisper-1"),
                ("language", b"en"),
                ("beam_size", b"2"),
                ("timestamp_granularities[]", b"word"),
            ],
            ("audio.wav", b"RIFF"),
        );
        let parts = parse_multipart(&b, &ct).expect("parses");
        let fields = forwarded_fields(&parts, false);
        let get = |k: &str| fields.iter().find(|(n, _)| n == k).map(|(_, v)| v.as_str());
        assert_eq!(get("language"), Some("en"));
        assert_eq!(get("beam_size"), Some("2"));
        assert_eq!(get("response_format"), Some("json"), "default injected");
        assert_eq!(get("translate"), Some("false"), "default injected");
        assert!(
            fields
                .iter()
                .all(|(n, _)| n != "timestamp_granularities[]" && n != "model"),
            "unknowns dropped: {fields:?}"
        );
    }

    #[test]
    fn unit__forwarded_fields__force_translate_overrides_client_value() {
        // The translations route OWNS translate - even an explicit
        // client "false" must not disable it, and a client "true" must
        // not duplicate the part.
        let (b, ct) = mixed_body("XbOuNdArY", &[("translate", b"false")], ("a.wav", b"RIFF"));
        let parts = parse_multipart(&b, &ct).expect("parses");
        let fields = forwarded_fields(&parts, true);
        let translates: Vec<&str> = fields
            .iter()
            .filter(|(n, _)| n == "translate")
            .map(|(_, v)| v.as_str())
            .collect();
        assert_eq!(translates, vec!["true"], "forced + no duplicate");
    }

    #[test]
    fn unit__forwarded_fields__explicit_response_format_wins_over_default() {
        let (b, ct) = mixed_body(
            "XbOuNdArY",
            &[("response_format", b"verbose_json")],
            ("a.wav", b"RIFF"),
        );
        let parts = parse_multipart(&b, &ct).expect("parses");
        let fields = forwarded_fields(&parts, false);
        let n = fields
            .iter()
            .filter(|(name, _)| name == "response_format")
            .count();
        assert_eq!(n, 1, "exactly one response_format: {fields:?}");
        assert!(
            fields.contains(&("response_format".to_string(), "verbose_json".to_string())),
            "client value kept: {fields:?}"
        );
    }

    #[test]
    fn unit__wants_async__accepts_true_and_1_rejects_rest() {
        let mk = |v: &str| mixed_body("XbOuNdArY", &[("async", v.as_bytes())], ("a.wav", b"RIFF"));
        for yes in ["true", "TRUE", "1", " true "] {
            let (b, ct) = mk(yes);
            let parts = parse_multipart(&b, &ct).expect("parses");
            assert!(wants_async(&parts), "{yes:?} must request async");
        }
        for no in ["false", "0", "yes", ""] {
            let (b, ct) = mk(no);
            let parts = parse_multipart(&b, &ct).expect("parses");
            assert!(!wants_async(&parts), "{no:?} must stay sync");
        }
        // Absent field = sync, the default every existing client gets.
        let (b, ct) = mixed_body("XbOuNdArY", &[], ("a.wav", b"RIFF"));
        let parts = parse_multipart(&b, &ct).expect("parses");
        assert!(!wants_async(&parts));
    }

    /// Registry lifecycle: reserve -> running -> completed carries the
    /// upstream triple into the poll payload; fail and cancel are
    /// terminal and idempotent; unknown ids 404 (payload None).
    #[test]
    fn unit__audio_jobs__lifecycle_and_payload_shapes() {
        let jobs = AudioJobs::new();
        let id = jobs.reserve(None);
        assert_eq!(
            jobs.payload(&id).unwrap()["status"],
            "queued",
            "fresh reservation is queued"
        );
        jobs.mark_running(&id);
        assert_eq!(jobs.payload(&id).unwrap()["status"], "running");
        jobs.finish(&id, 200, "application/json", br#"{"text":"hi"}"#.to_vec());
        let done = jobs.payload(&id).unwrap();
        assert_eq!(done["status"], "completed");
        assert_eq!(done["status_code"], 200);
        assert_eq!(done["result"]["text"], "hi", "body parsed as JSON");
        // Terminal stays terminal: late finish/cancel never overwrite.
        jobs.fail(&id, &LaneFault::new(BlazarCode::Internal, "late failure"));
        jobs.cancel(&id);
        assert_eq!(jobs.payload(&id).unwrap()["status"], "completed");

        // Non-JSON body replays as a raw string under "result".
        let id2 = jobs.reserve(None);
        jobs.mark_running(&id2);
        jobs.finish(&id2, 200, "text/plain", b"plain text".to_vec());
        assert_eq!(
            jobs.payload(&id2).unwrap()["result"],
            serde_json::json!("plain text")
        );

        // Failed jobs surface the sync lane's typed fault: same message,
        // same code, same hint.
        let id3 = jobs.reserve(None);
        jobs.mark_running(&id3);
        jobs.fail(
            &id3,
            &LaneFault::new(BlazarCode::EngineCrashed, "whisper-server: boom"),
        );
        let failed = jobs.payload(&id3).unwrap();
        assert_eq!(failed["status"], "failed");
        assert_eq!(failed["error"], "whisper-server: boom");
        assert_eq!(failed["blazar_code"], "ENGINE_CRASHED");
        assert_eq!(failed["details"], BlazarCode::EngineCrashed.remediation());

        // Cancel of a live job flips it to cancelled, second cancel is
        // a no-op, and unknown ids have no payload.
        let id4 = jobs.reserve(None);
        jobs.mark_running(&id4);
        assert_eq!(jobs.cancel(&id4), Some(true));
        assert_eq!(jobs.cancel(&id4), Some(false), "terminal cancel idempotent");
        assert_eq!(jobs.payload(&id4).unwrap()["status"], "cancelled");
        assert!(jobs.payload("aj-nonexistent").is_none());
        assert_eq!(jobs.cancel("aj-nonexistent"), None);
    }

    /// BLZ-1: the registry stamps the reserving key's name; `owner_of`
    /// distinguishes `no such job` (outer `None`) from an `open-gateway
    /// job` (inner `None`) so the handler gate never confuses the two.
    #[test]
    fn unit__audio_jobs__owner_stamp_and_lookup() {
        let jobs = AudioJobs::new();
        let open = jobs.reserve(None);
        let keyed = jobs.reserve(Some("alpha"));
        assert_eq!(jobs.owner_of(&open), Some(None), "open-gateway job");
        assert_eq!(
            jobs.owner_of(&keyed),
            Some(Some("alpha".into())),
            "key-scoped job"
        );
        assert_eq!(jobs.owner_of("aj-nonexistent"), None, "no such job");
    }

    /// At the cap the registry evicts the oldest TERMINAL job first and
    /// keeps live ones; ids stay unique across evictions.
    #[test]
    fn unit__audio_jobs__eviction_oldest_terminal_first() {
        let jobs = AudioJobs::new();
        // One live job reserved early, then a wave of terminal jobs past
        // the cap - the early live one must survive every eviction.
        let live = jobs.reserve(None);
        jobs.mark_running(&live);
        let mut first_terminal = String::new();
        for i in 0..=MAX_AUDIO_JOBS {
            let id = jobs.reserve(None);
            if i == 0 {
                first_terminal = id.clone();
            }
            jobs.finish(&id, 200, "application/json", Vec::new());
        }
        assert!(
            jobs.payload(&live).is_some(),
            "live job must not be evicted while terminal victims exist"
        );
        assert!(
            jobs.payload(&first_terminal).is_none(),
            "oldest terminal job is the eviction victim"
        );
    }

    /// Audit MM9: `active_count` is the /metrics footprint of the local
    /// audio lane - queued+running only; every terminal state (or
    /// eviction) stops counting.
    #[test]
    fn unit__audio_jobs__active_count_tracks_live_only() {
        let jobs = AudioJobs::new();
        assert_eq!(jobs.active_count(), 0, "empty registry");
        let a = jobs.reserve(None);
        assert_eq!(jobs.active_count(), 1, "queued counts as active");
        jobs.mark_running(&a);
        assert_eq!(jobs.active_count(), 1, "running still one active");
        let b = jobs.reserve(None);
        jobs.mark_running(&b);
        assert_eq!(jobs.active_count(), 2, "second live job counted");
        jobs.finish(&a, 200, "application/json", Vec::new());
        assert_eq!(jobs.active_count(), 1, "completed drops out");
        jobs.fail(&b, &LaneFault::new(BlazarCode::Internal, "boom"));
        assert_eq!(jobs.active_count(), 0, "failed drops out");
        // Cancelled path too.
        let c = jobs.reserve(None);
        jobs.cancel(&c);
        assert_eq!(jobs.active_count(), 0, "cancelled drops out");
    }

    #[test]
    fn unit__wants_stream__accepts_true_and_1_rejects_rest() {
        let mk = |v: &str| mixed_body("XbOuNdArY", &[("stream", v.as_bytes())], ("a.wav", b"RIFF"));
        for yes in ["true", "TRUE", "1", " true "] {
            let (b, ct) = mk(yes);
            let parts = parse_multipart(&b, &ct).expect("parses");
            assert!(wants_stream(&parts), "{yes:?} must request streaming");
        }
        for no in ["false", "0", "yes", ""] {
            let (b, ct) = mk(no);
            let parts = parse_multipart(&b, &ct).expect("parses");
            assert!(!wants_stream(&parts), "{no:?} must stay non-streaming");
        }
        // Absent field = the batch default every existing client gets.
        let (b, ct) = mixed_body("XbOuNdArY", &[], ("a.wav", b"RIFF"));
        let parts = parse_multipart(&b, &ct).expect("parses");
        assert!(!wants_stream(&parts), "absent field must not stream");
    }

    #[test]
    fn unit__forwarded_fields_stream__forces_verbose_json_and_drops_decode_shifting_fields() {
        // The progressive lane decodes each window at its own offset, so
        // client response_format and window-shaping fields (duration,
        // offset_t, no_timestamps) must be dropped and verbose_json forced;
        // language and other verified knobs still ride.
        let (b, ct) = mixed_body(
            "XbOuNdArY",
            &[
                ("response_format", b"srt"),
                ("no_timestamps", b"true"),
                ("duration", b"5"),
                ("offset_t", b"1"),
                ("language", b"en"),
                ("beam_size", b"2"),
            ],
            ("a.wav", b"RIFF"),
        );
        let parts = parse_multipart(&b, &ct).expect("parses");
        let fields = forwarded_fields_stream(&parts, false);
        let get = |k: &str| fields.iter().find(|(n, _)| n == k).map(|(_, v)| v.as_str());
        assert_eq!(get("response_format"), Some("verbose_json"), "forced");
        assert_eq!(get("language"), Some("en"), "verified knob kept");
        assert_eq!(get("beam_size"), Some("2"), "verified knob kept");
        assert_eq!(get("translate"), Some("false"), "default injected");
        assert!(
            fields
                .iter()
                .all(|(n, _)| n != "no_timestamps" && n != "duration" && n != "offset_t"),
            "window-shaping fields dropped: {fields:?}"
        );
        let n = fields
            .iter()
            .filter(|(name, _)| name == "response_format")
            .count();
        assert_eq!(n, 1, "no duplicate response_format: {fields:?}");
    }

    #[test]
    fn unit__sse_frame__wire_format() {
        let mut v = serde_json::json!({"a": 1});
        let frame = sse_frame("chunk.completed", &v);
        assert_eq!(
            String::from_utf8_lossy(&frame),
            "event: chunk.completed\ndata: {\"a\":1}\n\n"
        );
        // Event names with dots and empty payloads both stay well-formed.
        v = serde_json::json!({});
        let frame = sse_frame("transcript.completed", &v);
        assert_eq!(
            String::from_utf8_lossy(&frame),
            "event: transcript.completed\ndata: {}\n\n"
        );
    }

    #[test]
    fn unit__rebase_segments__adds_offset_to_start_and_end() {
        // Production hands the extracted `segments` array, not the doc.
        let mut segments = serde_json::json!([
            {"id": 0, "start": 0.0, "end": 1.5, "text": "a"},
            {"id": 1, "start": 1.5, "end": 3.0, "text": "b"},
            {"id": 2, "start": "not-a-number", "end": null, "text": "c"}
        ]);
        rebase_segments(&mut segments, 6000);
        let segs = segments.as_array().expect("segments");
        assert_eq!(segs[0]["start"].as_f64(), Some(6.0));
        assert_eq!(segs[0]["end"].as_f64(), Some(7.5));
        assert_eq!(segs[1]["start"].as_f64(), Some(7.5));
        assert_eq!(segs[1]["end"].as_f64(), Some(9.0));
        // Non-numeric times pass through untouched rather than panicking.
        assert_eq!(segs[2]["start"].as_str(), Some("not-a-number"));
        assert!(segs[2]["end"].is_null());
    }

    #[test]
    fn unit__forwarded_fields__vad_and_token_fields_ride() {
        // The b5130-verified engine knobs must reach the rebuilt form
        // verbatim - VAD tuning and token timing are request-side
        // whisper.cpp fields, not gateway concepts.
        let (b, ct) = mixed_body(
            "XbOuNdArY",
            &[
                ("token_timestamps", b"true"),
                ("vad_threshold", b"0.4"),
                ("vad_min_silence_duration_ms", b"200"),
                ("suppress_non_speech", b"true"),
            ],
            ("a.wav", b"RIFF"),
        );
        let parts = parse_multipart(&b, &ct).expect("parses");
        let fields = forwarded_fields(&parts, false);
        let get = |k: &str| fields.iter().find(|(n, _)| n == k).map(|(_, v)| v.as_str());
        assert_eq!(get("token_timestamps"), Some("true"));
        assert_eq!(get("vad_threshold"), Some("0.4"));
        assert_eq!(get("vad_min_silence_duration_ms"), Some("200"));
        assert_eq!(get("suppress_non_speech"), Some("true"));
    }

    #[test]
    fn unit__granularity_plan__array_parts_commas_and_case() {
        // OpenAI SDK style (repeated [] parts), curl style (one
        // comma-separated part), and case-insensitive values all parse
        // to the same plan; absent field is None.
        let (b, ct) = mixed_body(
            "XbOuNdArY",
            &[
                ("timestamp_granularities[]", b"word"),
                ("timestamp_granularities[]", b"SEGMENT"),
            ],
            ("a.wav", b"RIFF"),
        );
        let parts = parse_multipart(&b, &ct).expect("parses");
        let gran = granularity_plan(&parts).expect("ok").expect("some");
        assert!(gran.word && gran.segment);

        let (b, ct) = mixed_body(
            "XbOuNdArY",
            &[("timestamp_granularities", b"word, segment")],
            ("a.wav", b"RIFF"),
        );
        let parts = parse_multipart(&b, &ct).expect("parses");
        let gran = granularity_plan(&parts).expect("ok").expect("some");
        assert!(gran.word && gran.segment);

        let (b, ct) = mixed_body("XbOuNdArY", &[], ("a.wav", b"RIFF"));
        let parts = parse_multipart(&b, &ct).expect("parses");
        assert!(granularity_plan(&parts).expect("ok").is_none());
    }

    #[test]
    fn unit__granularity_plan__unknown_value_and_format_conflict() {
        let (b, ct) = mixed_body(
            "XbOuNdArY",
            &[("timestamp_granularities[]", b"syllable")],
            ("a.wav", b"RIFF"),
        );
        let parts = parse_multipart(&b, &ct).expect("parses");
        let err = granularity_plan(&parts).expect_err("unknown value rejected");
        assert!(err.contains("'word' or 'segment'"), "got: {err}");
        assert!(err.contains("syllable"), "got: {err}");

        // Granularities only exist on verbose_json - an explicit other
        // format is a contradiction, taught, not silently resolved.
        let (b, ct) = mixed_body(
            "XbOuNdArY",
            &[
                ("timestamp_granularities[]", b"word"),
                ("response_format", b"srt"),
            ],
            ("a.wav", b"RIFF"),
        );
        let parts = parse_multipart(&b, &ct).expect("parses");
        let err = granularity_plan(&parts).expect_err("conflict rejected");
        assert!(err.contains("verbose_json"), "got: {err}");

        // Explicit verbose_json + word: fine.
        let (b, ct) = mixed_body(
            "XbOuNdArY",
            &[
                ("timestamp_granularities[]", b"word"),
                ("response_format", b"verbose_json"),
            ],
            ("a.wav", b"RIFF"),
        );
        let parts = parse_multipart(&b, &ct).expect("parses");
        let gran = granularity_plan(&parts).expect("ok").expect("some");
        assert!(gran.word && !gran.segment);
    }

    #[test]
    fn unit__parse_diarization_mode__channel_is_a_no_op_and_speaker_is_refused() {
        // Absent: the default, no opinion to check.
        let (b, ct) = mixed_body("XbOuNdArY", &[], ("a.wav", b"RIFF"));
        let parts = parse_multipart(&b, &ct).expect("parses");
        parse_diarization_mode(&parts).expect("absent is the channel default");

        // channel: same.
        let (b, ct) = mixed_body(
            "XbOuNdArY",
            &[("diarization_mode", b"channel")],
            ("a.wav", b"RIFF"),
        );
        let parts = parse_multipart(&b, &ct).expect("parses");
        parse_diarization_mode(&parts).expect("channel accepted");

        // speaker: refused, and the teaching names the licenses.
        let (b, ct) = mixed_body(
            "XbOuNdArY",
            &[("diarization_mode", b"speaker")],
            ("a.wav", b"RIFF"),
        );
        let parts = parse_multipart(&b, &ct).expect("parses");
        let err = parse_diarization_mode(&parts).expect_err("speaker refused");
        assert!(err.contains("not offered"), "got: {err}");
        assert!(err.contains("CC-BY-NC-4.0"), "got: {err}");

        // Anything else: taught, listing what is accepted.
        let (b, ct) = mixed_body(
            "XbOuNdArY",
            &[("diarization_mode", b"neural")],
            ("a.wav", b"RIFF"),
        );
        let parts = parse_multipart(&b, &ct).expect("parses");
        let err = parse_diarization_mode(&parts).expect_err("junk rejected");
        assert!(err.contains("accepts 'channel'"), "got: {err}");
        assert!(err.contains("neural"), "got: {err}");
    }

    #[test]
    fn unit__window_transcript_events__delta_and_segment_per_speaking_segment() {
        let segments = serde_json::json!([
            {"id": 0, "start": 0.0, "end": 1.2, "text": " The quick"},
            {"id": 1, "start": 1.2, "end": 2.4, "text": ""},
            {"id": 2, "start": 2.4, "end": 3.1, "text": " fox."},
        ]);
        let mut seq = 0u64;
        let frames = window_transcript_events(&segments, &mut seq);
        // Two speaking segments -> two frames each; the empty one is
        // skipped, and the ids stay stable across windows.
        assert_eq!(frames.len(), 4);
        let joined = String::from_utf8_lossy(&frames.concat()).to_string();
        assert!(joined.contains("event: transcript.text.delta"));
        assert!(joined.contains("event: transcript.text.segment"));
        assert!(joined.contains("\"segment_id\":\"seg_0\""));
        assert!(joined.contains("\"segment_id\":\"seg_1\""));
        // The counter numbers SPEAKING segments: the empty middle segment
        // never takes an id of its own.
        assert!(joined.contains("\"delta\":\" The quick\""));
        assert!(joined.contains("\"segment\":{"));
        // The counter moved by exactly the speaking segments.
        assert_eq!(seq, 2);
        let second = window_transcript_events(&segments, &mut seq);
        assert!(String::from_utf8_lossy(&second.concat()).contains("\"segment_id\":\"seg_2\""));

        // Nothing to say: no frames, no counter movement.
        let mut seq = 7u64;
        assert_eq!(
            window_transcript_events(&serde_json::json!([]), &mut seq),
            [] as [std::vec::Vec<u8>; 0]
        );
        assert_eq!(seq, 7);
    }

    #[test]
    fn unit__apply_granularity__forces_verbose_json_and_token_timing() {
        fn get<'a>(k: &'a str, fields: &'a [(String, String)]) -> Option<&'a str> {
            fields.iter().find(|(n, _)| n == k).map(|(_, v)| v.as_str())
        }
        // From the forwarded_fields defaults (json injected): word
        // granularity flips the format to verbose_json and turns on
        // token timing; segment-only leaves token_timestamps alone; a
        // client token_timestamps value is overridden (word timing is
        // the point of the request).
        let (b, ct) = mixed_body("XbOuNdArY", &[], ("a.wav", b"RIFF"));
        let parts = parse_multipart(&b, &ct).expect("parses");
        let mut fields = forwarded_fields(&parts, false);
        apply_granularity(
            &mut fields,
            Granularity {
                word: true,
                segment: false,
            },
        );
        assert_eq!(get("response_format", &fields), Some("verbose_json"));
        assert_eq!(get("token_timestamps", &fields), Some("true"));
        // Exactly one of each key - duplicates would shift meaning
        // upstream (first occurrence wins).
        for key in ["response_format", "token_timestamps"] {
            let n = fields.iter().filter(|(n, _)| n == key).count();
            assert_eq!(n, 1, "{key} duplicated: {fields:?}");
        }

        let mut fields = forwarded_fields(&parts, false);
        apply_granularity(
            &mut fields,
            Granularity {
                word: false,
                segment: true,
            },
        );
        assert_eq!(get("response_format", &fields), Some("verbose_json"));
        assert_eq!(get("token_timestamps", &fields), None);
    }

    #[test]
    fn unit__unsupported_field_error__include_keywords_only() {
        let mk = |name: &str, value: &[u8]| {
            let (b, ct) = mixed_body("XbOuNdArY", &[(name, value)], ("a.wav", b"RIFF"));
            parse_multipart(&b, &ct).expect("parses")
        };
        let err = unsupported_field_error(&mk("include", b"logprobs")).expect("teaches");
        assert!(
            err.contains("include") && err.contains("logprobs"),
            "got: {err}"
        );

        let err = unsupported_field_error(&mk("keywords", b"whisper")).expect("teaches");
        assert!(
            err.contains("keywords") && err.contains("`prompt`"),
            "got: {err}"
        );

        // The supported vocabulary stays silent - diarized_json included
        // since W9 (gateway-built on the engine's live-probed diarize
        // field; mono input collapses to one speaker).
        for fmt in [
            "json",
            "text",
            "srt",
            "verbose_json",
            "vtt",
            "diarized_json",
        ] {
            let parts = mk("response_format", fmt.as_bytes());
            assert!(unsupported_field_error(&parts).is_none(), "{fmt} must pass");
        }
        let (b, ct) = mixed_body("XbOuNdArY", &[], ("a.wav", b"RIFF"));
        let parts = parse_multipart(&b, &ct).expect("parses");
        assert!(unsupported_field_error(&parts).is_none());
    }

    #[test]
    fn unit__to_diarized_json__strips_prefixes_labels_and_joins_text() {
        // Live-probed engine shape (b5130, stereo fixture): diarize
        // labels each segment with the channel's speaker index and
        // prefixes its text with "(speaker N)".
        let body = serde_json::json!({
            "task": "transcribe",
            "language": "en",
            "duration": 7.9,
            "text": "(speaker 0) Hello there. (speaker 1) Hi back.",
            "segments": [
                {"id": 0, "start": 0.0, "end": 3.4, "text": " (speaker 0) Hello there.",
                 "speaker": 0, "no_speech_prob": 0.1},
                {"id": 1, "start": 5.0, "end": 7.9, "text": "(speaker 1) Hi back.",
                 "speaker": 1, "no_speech_prob": 0.2},
            ],
        });
        let mapped = to_diarized_json(&body).expect("maps");
        assert_eq!(mapped["duration"], 7.9);
        assert_eq!(mapped["text"], "Hello there. Hi back.");
        let segs = mapped["segments"].as_array().expect("segments");
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0]["text"], "Hello there.");
        assert_eq!(segs[0]["speaker"], 0);
        assert_eq!(segs[1]["text"], "Hi back.");
        assert_eq!(segs[1]["speaker"], 1);
        assert!(
            segs[0].get("no_speech_prob").is_none(),
            "engine-only keys are dropped from the mapped shape"
        );

        // Unlabeled segment (mono or engine fallback): the field is
        // omitted, never guessed.
        let mono = serde_json::json!({
            "duration": 1.0,
            "segments": [{"id": 0, "start": 0.0, "end": 1.0, "text": "just words"}],
        });
        let mapped = to_diarized_json(&mono).expect("maps");
        assert!(mapped["segments"][0].get("speaker").is_none());
        assert_eq!(mapped["text"], "just words");

        // Bare "(speaker 0)" prefix with no text after it.
        assert_eq!(strip_speaker_prefix("(speaker 0)"), "");
        // No prefix at all.
        assert_eq!(strip_speaker_prefix("  plain"), "plain");

        // No segments array -> None (caller fails loud, 502).
        assert!(to_diarized_json(&serde_json::json!({"text": "x"})).is_none());
    }

    #[test]
    fn unit__to_diarized_json__carries_the_channel_diarization_mode() {
        let stereo = serde_json::json!({
            "duration": 2.5,
            "segments": [
                {"id": 0, "start": 0.0, "end": 1.2, "text": "[SPEAKER_0] hello"},
                {"id": 1, "start": 1.2, "end": 2.5, "text": "[SPEAKER_1] hi"},
            ],
        });
        let out = to_diarized_json(&stereo).expect("a segments array maps");
        assert_eq!(out["diarization_mode"], DIARIZATION_MODE_CHANNEL);
        assert_eq!(out["diarization_mode"], "channel");
        // The mode is a property of the builder, not of the input: mono
        // (one channel, nothing to split) reports it just the same.
        let mono = serde_json::json!({"segments": [
            {"id": 0, "start": 0.0, "end": 0.4, "text": "solo"}
        ]});
        let out = to_diarized_json(&mono).expect("mono maps");
        assert_eq!(out["diarization_mode"], "channel");
        assert!(out["segments"][0].get("speaker").is_none());
    }

    /// Every boot class lands on the code the lane promises - config the
    /// gateway itself rejected and a refused hot swap stay the lane's
    /// 502 `BAD_GATEWAY`, a child that died or never came up is an
    /// `ENGINE_CRASH` - and no class reaches the wire without a hint a caller can
    /// act on, on the buffered body and the SSE event alike.
    #[test]
    fn unit__lane_fault__boot_classes_map_to_specific_codes_with_hints() {
        use whisper::WhisperBootFault as F;
        let cases = [
            (F::Config("bad flag".into()), BlazarCode::BadGateway, 502),
            (F::Load("HTTP 500".into()), BlazarCode::BadGateway, 502),
            (F::Spawn("no exec".into()), BlazarCode::EngineCrashed, 502),
            (F::Exited("status 3".into()), BlazarCode::EngineCrashed, 502),
            (F::Timeout("20 s".into()), BlazarCode::EngineCrashed, 502),
        ];
        for (fault, code, http) in cases {
            let lane = LaneFault::boot(&fault);
            assert_eq!(lane.code, code, "{fault}");
            assert_eq!(
                lane.code.http(),
                http,
                "{fault}: the status the lane always rendered"
            );
            assert_ne!(lane.hint, "", "{fault}: a hint for the caller");
            let engine_text = fault.to_string();
            assert!(
                lane.message == format!("whisper-server: {engine_text}"),
                "the engine's own account rides along: {}",
                lane.message
            );
            let event = lane.event();
            assert_eq!(event["status"], http);
            assert_eq!(event["blazar_code"], code.as_str());
            assert_eq!(event["details"], lane.hint);
            assert_eq!(event["message"], lane.message.as_str());
        }
        // A fault built straight from a code is never hint-less either:
        // it carries the code's own remediation.
        let plain = LaneFault::new(BlazarCode::Internal, "model vanished");
        assert_eq!(plain.hint, BlazarCode::Internal.remediation());
        assert_ne!(plain.hint, "");
    }

    #[test]
    fn unit__to_diarized_json__unattributed_speaker_label_is_omitted() {
        // whisper.cpp answers "?" when it cannot pin a segment to exactly one
        // channel (identical channels, say). The reply documents `speaker` as
        // a channel index, so the question mark must not ride as one.
        let body = serde_json::json!({"duration": 2.0, "segments": [
            {"id": 0, "start": 0.0, "end": 1.0, "text": "both", "speaker": "?"},
            {"id": 1, "start": 1.0, "end": 2.0, "text": "right", "speaker": "1"},
            {"id": 2, "start": 2.0, "end": 2.0, "text": "num", "speaker": 0},
        ]});
        let out = to_diarized_json(&body).expect("a segments array maps");
        assert!(
            out["segments"][0].get("speaker").is_none(),
            "? leaked as a speaker: {:?}",
            out["segments"][0]
        );
        assert_eq!(out["segments"][1]["speaker"], "1");
        assert_eq!(out["segments"][2]["speaker"], 0);
    }

    #[test]
    fn unit__forwarded_fields__diarize_and_no_language_probabilities_ride() {
        let (b, ct) = mixed_body(
            "XbOuNdArY",
            &[
                ("diarize", b"true"),
                ("no_language_probabilities", b"true"),
                ("tinydiarize", b"true"), // unprobed on the child: stays out
                ("dtw", b"tiny"),         // no observable effect: stays out
            ],
            ("a.wav", b"RIFF"),
        );
        let parts = parse_multipart(&b, &ct).expect("parses");
        let fields = forwarded_fields(&parts, false);
        let get = |k: &str| fields.iter().find(|(n, _)| n == k).map(|(_, v)| v.as_str());
        assert_eq!(get("diarize"), Some("true"));
        assert_eq!(get("no_language_probabilities"), Some("true"));
        assert!(fields.iter().all(|(n, _)| n != "tinydiarize" && n != "dtw"));
    }

    #[test]
    fn unit__enrich_verbose_json_with_words__groups_tokens_by_leading_marker() {
        // whisper.cpp token timings arrive in MILLISECONDS while segment
        // bounds are seconds - the normalization against the segment
        // end converts (0,320)/(320,640) into 0.0/0.32/0.64. The
        // SentencePiece marker (▁) starts a new word; unmarked tokens
        // append to the current word ("▁cat" + "s" -> "cats").
        let mut body = serde_json::json!({
            "text": "The cats",
            "segments": [{
                "id": 0, "start": 0.0, "end": 0.64, "text": " The cats",
                "tokens": [
                    {"text": "The", "timestamps": [0, 320]},
                    {"text": "▁cat", "timestamps": [320, 560]},
                    {"text": "s", "timestamps": [560, 640]}
                ]
            }]
        });
        assert!(enrich_verbose_json_with_words(&mut body));
        let words = body["segments"][0]["words"].as_array().expect("words");
        assert_eq!(words.len(), 2, "got: {words:?}");
        assert_eq!(words[0]["word"], "The");
        assert_eq!(words[0]["start"].as_f64(), Some(0.0));
        assert_eq!(words[0]["end"].as_f64(), Some(0.32));
        assert_eq!(words[1]["word"], "cats");
        assert_eq!(words[1]["start"].as_f64(), Some(0.32));
        assert_eq!(words[1]["end"].as_f64(), Some(0.64));
    }

    #[test]
    fn unit__enrich_verbose_json_with_words__seconds_units_and_missing_cases() {
        // Token timings already in seconds pass through untouched (no
        // spurious /1000): end 1.1 is within the segment bound.
        let mut body = serde_json::json!({
            "segments": [{
                "id": 0, "start": 0.0, "end": 1.2,
                "tokens": [
                    {"text": "▁hello", "timestamps": [0.0, 0.5]},
                    {"text": "▁world", "timestamps": [0.5, 1.1]}
                ]
            }]
        });
        assert!(enrich_verbose_json_with_words(&mut body));
        let words = body["segments"][0]["words"].as_array().expect("words");
        assert_eq!(words[0]["word"], "hello");
        assert_eq!(words[0]["end"].as_f64(), Some(0.5));
        assert_eq!(words[1]["word"], "world");
        assert_eq!(words[1]["start"].as_f64(), Some(0.5));

        // Engine-served words pass through untouched.
        let mut body = serde_json::json!({
            "segments": [{
                "id": 0, "start": 0.0, "end": 1.0,
                "words": [{"word": "kept", "start": 0.0, "end": 1.0}],
                "tokens": [{"text": "▁other", "timestamps": [0, 1000]}]
            }]
        });
        assert!(enrich_verbose_json_with_words(&mut body));
        let words = body["segments"][0]["words"].as_array().expect("words");
        assert_eq!(words.len(), 1);
        assert_eq!(words[0]["word"], "kept");

        // No timing anywhere: nothing derived (false), body unchanged -
        // never interpolated.
        let mut body = serde_json::json!({
            "segments": [{
                "id": 0, "start": 0.0, "end": 1.0,
                "tokens": [{"text": "▁untimed"}]
            }]
        });
        assert!(!enrich_verbose_json_with_words(&mut body));
        assert!(
            body["segments"][0].get("words").is_none(),
            "no fabricated words"
        );

        // No segments array at all: false, no panic.
        let mut body = serde_json::json!({"text": "bare"});
        assert!(!enrich_verbose_json_with_words(&mut body));
    }
}
