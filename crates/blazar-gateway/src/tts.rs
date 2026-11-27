//! POST `/v1/audio/speech` + GET `/v1/audio/voices` - `OpenAI` TTS
//! shape on two local lanes.
//!
//! Piper lane: `model` IS the piper voice id (honest mapping:
//! `en_US-amy-medium`), `response_format` speaks WAV (buffered, the
//! default - a documented deviation: `OpenAI` defaults to mp3),
//! `pcm`/`pcm16` (raw s16le PCM streamed sentence-by-sentence so
//! time-to-first-audio scales with the first sentence instead of the
//! whole document), and the lossy family mp3/opus/aac/flac (WAV
//! transcoded through the system ffmpeg). `speed` maps to piper's
//! inverse length scale; `speaker`, `noise_scale`, `noise_w`,
//! `sentence_silence` ride as documented native extensions.
//!
//! Engine lane: a `model` that resolves to a llama.cpp-routed store row
//! (Qwen3-TTS-class speech GGUFs) posts the child's native `/tts` and
//! answers on the same WAV/PCM/lossy format surface. `voice`, `lang`,
//! and `speaker_ref_b64` pass through as engine-native knobs.
//! Remote intent (`name:model`) forwards like every other lane.

use axum::body::Bytes;
use axum::extract::{Extension, Query, State};
use axum::http::{HeaderMap, Method, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;

use crate::proxy::openai_error;
use crate::remotes::split_remote;
use crate::state::AppState;

// One shared TTS input ceiling, owned by the piper lane (both lanes
// validate identically; the route checks first so clients get a 400
// before any spawn).
use blazar_runtime::piper::MAX_INPUT_CHARS;

/// Lossy egress containers, transcoded from piper's WAV through the
/// system ffmpeg. Muxer, codec, bitrate flags, and content type are
/// gateway-fixed per format: the client picks a container by name, never
/// raw ffmpeg argv.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LossyFormat {
    Mp3,
    Opus,
    Aac,
    Flac,
}

impl LossyFormat {
    /// (ffmpeg muxer, codec, extra output flags, HTTP content type).
    /// Bitrates sit at transparent-for-speech points for piper's
    /// 22.05 kHz mono; flac is lossless so it takes no rate flags.
    #[must_use]
    fn parts(
        self,
    ) -> (
        &'static str,
        &'static str,
        &'static [&'static str],
        &'static str,
    ) {
        match self {
            Self::Mp3 => ("mp3", "libmp3lame", &["-b:a", "128k"], "audio/mpeg"),
            Self::Opus => ("ogg", "libopus", &["-b:a", "64k"], "audio/ogg"),
            Self::Aac => ("adts", "aac", &["-b:a", "128k"], "audio/aac"),
            Self::Flac => ("flac", "flac", &[], "audio/flac"),
        }
    }
}

/// Egress container for one speech request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpeechFormat {
    Wav,
    Pcm,
    Lossy(LossyFormat),
}

/// Parse `response_format` per the `OpenAI` TTS surface plus the pcm16
/// alias. Errors carry the full supported list so a wrong pick teaches.
fn parse_speech_format(raw: Option<&str>) -> Result<SpeechFormat, String> {
    match raw {
        None | Some("wav") => Ok(SpeechFormat::Wav),
        Some("pcm" | "pcm16") => Ok(SpeechFormat::Pcm),
        Some("mp3") => Ok(SpeechFormat::Lossy(LossyFormat::Mp3)),
        Some("opus") => Ok(SpeechFormat::Lossy(LossyFormat::Opus)),
        Some("aac") => Ok(SpeechFormat::Lossy(LossyFormat::Aac)),
        Some("flac") => Ok(SpeechFormat::Lossy(LossyFormat::Flac)),
        Some(other) => Err(format!(
            "response_format {other:?} is not supported on the local lane - supported: \
             \"wav\" (default), \"pcm\"/\"pcm16\" (raw streamed s16le), and \"mp3\", \
             \"opus\", \"aac\", \"flac\" (transcoded via the system ffmpeg)"
        )),
    }
}

/// Egress lane combining `response_format` with the optional `stream`
/// flag. PCM always streams - it is the raw streaming format, byte-stable
/// with the pre-flag contract - so the flag only upgrades the lossy
/// family from a buffered transcode to a streaming one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamLane {
    /// Whole-body synthesis then one reply (today's default lanes).
    Buffered,
    /// Raw s16le streamed per sentence (the historical PCM lane).
    PcmStream,
    /// One persistent ffmpeg fed raw PCM per sentence, container bytes
    /// streamed as they are muxed.
    LossyStream(LossyFormat),
}

/// Decide the egress lane. `stream: true` + `wav` teaches: a RIFF header
/// needs total lengths up front, so a wav cannot stream mid-audio.
fn stream_lane(format: SpeechFormat, stream: bool) -> Result<StreamLane, String> {
    match (format, stream) {
        (SpeechFormat::Pcm, _) => Ok(StreamLane::PcmStream),
        (_, false) => Ok(StreamLane::Buffered),
        (SpeechFormat::Wav, true) => Err(
            "streaming wav is not supported - a WAV header needs total lengths up front; \
             use \"pcm\" (raw s16le) or a lossy format (\"mp3\", \"opus\", \"aac\", \
             \"flac\"), or drop \"stream\" for the buffered wav"
                .to_string(),
        ),
        (SpeechFormat::Lossy(f), true) => Ok(StreamLane::LossyStream(f)),
    }
}

/// Parse the tuning knobs off the speech body: `OpenAI` `speed` plus the
/// native piper extensions (`speaker`, `noise_scale`, `noise_w`,
/// `sentence_silence`). Ranges mirror the runtime's checks so bad values
/// die as a 400 before any spawn; `instructions` teaches because piper
/// voices are fixed personalities, not steerable ones.
fn parse_native_options(req: &Value) -> Result<blazar_runtime::piper::SpeakOptions, String> {
    let mut opts = blazar_runtime::piper::SpeakOptions::default();
    if let Some(raw) = req.get("instructions")
        && !raw.is_null()
    {
        return Err(
            "instructions is not supported - piper voices are fixed personalities with no \
             style steering; pick a different voice (model) instead"
                .to_string(),
        );
    }
    match req.get("speed").and_then(Value::as_f64) {
        None => {}
        Some(s) if (0.25..=4.0).contains(&s) => opts.speed = Some(s),
        Some(s) => return Err(format!("speed {s} out of range (0.25..=4.0)")),
    }
    if let Some(raw) = req.get("speaker")
        && !raw.is_null()
    {
        match raw.as_u64() {
            Some(s) => opts.speaker = Some(s),
            None => return Err("speaker must be a non-negative integer".to_string()),
        }
    }
    for (field, slot) in [
        ("noise_scale", &mut opts.noise_scale),
        ("noise_w", &mut opts.noise_w),
    ] {
        match req.get(field).and_then(Value::as_f64) {
            None => {}
            Some(v) if (0.0..=2.0).contains(&v) => *slot = Some(v),
            Some(v) => return Err(format!("{field} {v} out of range (0.0..=2.0)")),
        }
    }
    match req.get("sentence_silence").and_then(Value::as_f64) {
        None => {}
        Some(v) if (0.0..=10.0).contains(&v) => opts.sentence_silence = Some(v),
        Some(v) => {
            return Err(format!(
                "sentence_silence {v} out of range (0.0..=10.0 seconds)"
            ));
        }
    }
    Ok(opts)
}

/// ffmpeg argv after the program name: WAV on stdin -> the requested
/// container on stdout. Enum-derived only - no client string reaches
/// the process.
#[must_use]
fn ffmpeg_argv(format: LossyFormat) -> Vec<String> {
    let (muxer, codec, extra, _) = format.parts();
    let mut argv: Vec<String> = [
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "wav",
        "-i",
        "pipe:0",
    ]
    .iter()
    .map(|s| (*s).to_string())
    .collect();
    argv.extend(extra.iter().map(|s| (*s).to_string()));
    argv.extend(
        ["-c:a", codec, "-f", muxer, "pipe:1"]
            .iter()
            .map(|s| (*s).to_string()),
    );
    argv
}

/// ffmpeg argv for the STREAMING transcode lane: raw s16le mono PCM on
/// stdin -> the requested container on stdout. `-ar`/`-ac` pin the input
/// shape to the voice's own sample rate so piper's raw bytes need no WAV
/// header. Enum-derived only - no client string reaches the process.
#[must_use]
fn ffmpeg_stream_argv(format: LossyFormat, sample_rate: u32) -> Vec<String> {
    let (muxer, codec, extra, _) = format.parts();
    let mut argv: Vec<String> = ["-hide_banner", "-loglevel", "error", "-f", "s16le", "-ar"]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    argv.push(sample_rate.to_string());
    argv.extend(
        ["-ac", "1", "-i", "pipe:0"]
            .iter()
            .map(|s| (*s).to_string()),
    );
    argv.extend(extra.iter().map(|s| (*s).to_string()));
    argv.extend(
        ["-c:a", codec, "-f", muxer, "pipe:1"]
            .iter()
            .map(|s| (*s).to_string()),
    );
    argv
}

/// Raw-PCM twin of the WAV peak limiter: scales an s16le sample slice's
/// peak down to [`PEAK_CEILING`] when (and only when) it exceeds it.
/// Quiet audio stays byte-identical; an odd trailing byte (not a whole
/// sample) is left in place untouched.
fn limit_pcm16_peak(pcm: &mut [u8]) {
    let scale = {
        let mut peak: f32 = 0.0;
        for pair in pcm.as_chunks::<2>().0 {
            let s = f32::from(i16::from_le_bytes(*pair));
            peak = peak.max(s.abs());
        }
        if peak <= PEAK_CEILING * 32_768.0 {
            return; // within the ceiling (or silence): byte-identical
        }
        PEAK_CEILING * 32_768.0 / peak
    };
    for pair in pcm.as_chunks_mut::<2>().0 {
        // scaled output never leaves i16 range: ceiling < 1.0 and round+clamp
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let s = (f32::from(i16::from_le_bytes(*pair)) * scale)
            .round()
            .clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16;
        pair.copy_from_slice(&s.to_le_bytes());
    }
}

/// Teaching for a missing ffmpeg, shared by the buffered and streaming
/// transcode lanes so the story stays identical.
const FFMPEG_ABSENT_TEACH: &str = "ffmpeg is not on PATH - mp3/opus/aac/flac transcode \
     through the system ffmpeg; \"wav\" (default) and \"pcm\" need none. Install \
     ffmpeg or switch response_format";

/// Hard ceiling for one transcode. Synthesis itself is already bounded
/// by the piper timeout; this only guards a wedged ffmpeg.
const FFMPEG_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);

/// Transcode WAV bytes to a lossy container through the system ffmpeg.
/// A missing binary maps to the teaching 400 (deliberately NOT cached:
/// installing ffmpeg later just works on the next request), a non-zero
/// exit is 502 with the stderr tail, a hang is 504 with the child
/// killed by `kill_on_drop` under the timeout.
#[allow(clippy::result_large_err)] // axum Response is the lane's error currency
async fn transcode(wav: Vec<u8>, format: LossyFormat) -> Result<Vec<u8>, Response> {
    use tokio::io::AsyncWriteExt;
    let mut cmd = tokio::process::Command::new("ffmpeg");
    cmd.args(ffmpeg_argv(format))
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(openai_error(400, FFMPEG_ABSENT_TEACH));
        }
        Err(e) => return Err(openai_error(502, &format!("ffmpeg spawn failed: {e}"))),
    };
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(&wav).await;
        let _ = stdin.shutdown().await;
    }
    match tokio::time::timeout(FFMPEG_TIMEOUT, child.wait_with_output()).await {
        Ok(Ok(out)) if out.status.success() => Ok(out.stdout),
        Ok(Ok(out)) => {
            let tail = String::from_utf8_lossy(&out.stderr);
            let tail = tail.lines().last().unwrap_or("").trim();
            Err(openai_error(
                502,
                &format!(
                    "ffmpeg exited {}{}",
                    out.status,
                    if tail.is_empty() {
                        String::new()
                    } else {
                        format!(": {tail}")
                    }
                ),
            ))
        }
        Ok(Err(e)) => Err(openai_error(502, &format!("ffmpeg wait failed: {e}"))),
        Err(_) => Err(openai_error(
            504,
            &format!(
                "ffmpeg transcode timed out after {} s",
                FFMPEG_TIMEOUT.as_secs()
            ),
        )),
    }
}

// One handler owns the buffered-WAV vs streamed-PCM split end to end;
// extracting sub-fns would separate the format decision from the
// admission/path checks it guards.
#[allow(clippy::too_many_lines)]
pub async fn audio_speech(
    State(state): State<Arc<AppState>>,
    key_ext: Option<Extension<crate::keys::KeyCtx>>,
    uri: Uri,
    method: Method,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let req: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return openai_error(400, &format!("body is not valid JSON: {e}")),
    };
    let Some(voice) = req.get("model").and_then(Value::as_str) else {
        return openai_error(
            400,
            "missing required field: model (a piper voice id, e.g. en_US-amy-medium)",
        );
    };
    let Some(text) = req.get("input").and_then(Value::as_str) else {
        return openai_error(400, "missing required field: input");
    };
    if text.trim().is_empty() {
        return openai_error(400, "input must be non-empty text");
    }
    if text.chars().count() > MAX_INPUT_CHARS {
        return openai_error(
            400,
            &format!(
                "input is {} chars (max {MAX_INPUT_CHARS}) - split long documents",
                text.chars().count()
            ),
        );
    }
    let format = match parse_speech_format(req.get("response_format").and_then(Value::as_str)) {
        Ok(f) => f,
        Err(msg) => return openai_error(400, &msg),
    };
    let opts = match parse_native_options(&req) {
        Ok(o) => o,
        Err(msg) => return openai_error(400, &msg),
    };
    let stream = match req.get("stream") {
        None | Some(Value::Null) => false,
        Some(v) => match v.as_bool() {
            Some(b) => b,
            None => return openai_error(400, "stream must be a boolean (true | false)"),
        },
    };

    // Remote intent wins: `name:model` never goes local.
    if split_remote(voice, &state.cfg()).is_some() {
        if let Some(Extension(k)) = &key_ext
            && let Some(entry) = state.keys.entry(&k.name)
            && let Err(rej) = state.keys.admit(&entry, voice)
        {
            return rej.to_response();
        }
        return crate::remotes::forward_with_health(
            &state,
            voice,
            &method,
            uri.path_and_query()
                .map_or("/v1/audio/speech", axum::http::uri::PathAndQuery::as_str),
            &headers,
            body,
        )
        .await;
    }

    // Engine lane: a model field that resolves to a llama.cpp-routed
    // store row is speech-model intent, not a piper voice id. A resolve
    // miss (the piper-voice case) or any other lane falls through to
    // the piper paths below byte-identically.
    if let Some(row) = state.read_store_or_absent("models.resolve", |s| {
        crate::proxy::resolve_model_checked(s, voice).map(crate::proxy::ModelResolution::found)
    }) && crate::proxy::routed_kind_for(&state, voice)
        == Some(blazar_core::engine_kind::EngineKind::LlamaCpp)
    {
        // Collision guard: a piper voice id is protocol-shaped
        // (`<locale>-<name>-<quality>`), so a store row with that exact
        // name would silently shadow voice synthesis through the engine
        // lane (or shadow the row through piper, depending on dispatch
        // order). Either silent winner is a guess the caller never made -
        // refuse with both readings named. Voice ids keep their
        // protocol shape; the model row is the side that must rename.
        if blazar_runtime::piper::parse_voice_id(voice).is_some() {
            return openai_error(
                400,
                &format!(
                    "\"{voice}\" is both a piper voice id and a pulled llama.cpp model row - \
                     rename the model row (voice ids keep their protocol shape) or pull the \
                     model under a different name"
                ),
            );
        }
        return llamacpp_tts_lane(&state, key_ext.as_ref(), &row, &req, text, format, stream).await;
    }

    // Kokoro lane: `model` "kokoro" (the default voice) or a kokoro
    // voice id (`af_sarah`) with the lane installed. Shape-gated BEFORE
    // the piper paths: piper ids (`en_US-amy-medium`) never match the
    // kokoro grammar, and an absent lane falls through to piper
    // byte-identically. Lane presence rides the cached `with_store`
    // handle - no fresh SQLite open on the TTS hot path.
    let kokoro_installed = state
        .with_store(blazar_runtime::kokoro::lane_row_at)
        .is_some_and(|row| row.is_some());
    if voice == "kokoro" || (kokoro_installed && blazar_runtime::kokoro::looks_like_voice(voice)) {
        return kokoro_speech(&state, key_ext.as_ref(), voice, text, format, stream, &opts).await;
    }

    // Piper-only lane resolution: the wav+stream refusal below teaches
    // piper streaming semantics, so it must fire only on the piper path -
    // the engine lane above owns stream handling for llama.cpp rows.
    let lane = match stream_lane(format, stream) {
        Ok(l) => l,
        Err(msg) => return openai_error(400, &msg),
    };

    // Local lane - same admission the remote branch just paid (audit
    // MM1): scope on the voice id (this lane's "model") + rpm/tpm/daily
    // + request charge. Local synthesis is not a free lane.
    if let Err(resp) = state.admit_or_respond(key_ext.as_ref(), voice) {
        return *resp;
    }

    // Local lane. WAV: one buffered synthesis (existing contract). PCM:
    // synthesize the first sentence eagerly - a missing voice or lane
    // still maps to its teaching status before any bytes flow - then
    // stream the rest so time-to-first-audio tracks the first sentence,
    // not the whole document.
    if matches!(lane, StreamLane::PcmStream) {
        let chunks = split_streaming_chunks(text);
        let first = blazar_runtime::piper::synthesize(
            &state.dirs,
            voice,
            &chunks[0],
            opts,
            std::time::Duration::from_secs(120),
        )
        .await;
        let first_wav = match first {
            Ok(w) => w,
            Err(e) => return tts_error(&e),
        };
        let first_wav = limit_wav_peak(first_wav);
        let layout = match locate_pcm16(&first_wav) {
            Ok(l) => l,
            Err(reason) => {
                tracing::warn!("speech PCM stream: first chunk unusable: {reason}");
                return openai_error(500, "piper produced a malformed WAV container");
            }
        };
        let first_pcm = first_wav[layout.data.clone()].to_vec();

        let (tx, rx) = tokio::sync::mpsc::channel::<Result<axum::body::Bytes, std::io::Error>>(4);
        let _ = tx.send(Ok(Bytes::from(first_pcm))).await;
        let dirs = state.dirs.clone();
        let voice = voice.to_string();
        let rest = chunks[1..].to_vec();
        tokio::spawn(async move {
            for chunk in &rest {
                match blazar_runtime::piper::synthesize(
                    &dirs,
                    &voice,
                    chunk,
                    opts,
                    std::time::Duration::from_secs(120),
                )
                .await
                {
                    Ok(raw) => {
                        // Peak limiting is per chunk: streaming cannot
                        // look ahead, so each chunk is independently held
                        // under the same -1 dBFS ceiling.
                        let wav = limit_wav_peak(raw);
                        match locate_pcm16(&wav) {
                            Ok(l) => {
                                if tx
                                    .send(Ok(Bytes::from(wav[l.data.clone()].to_vec())))
                                    .await
                                    .is_err()
                                {
                                    return; // client went away
                                }
                            }
                            Err(reason) => {
                                tracing::warn!("speech PCM stream: chunk dropped ({reason})");
                                return;
                            }
                        }
                    }
                    Err(e) => {
                        // Headers are already committed to 200; the honest
                        // failure mode for a mid-stream synthesis error is
                        // a truncated stream plus a server-side log.
                        tracing::warn!("speech PCM stream ended early: {e:#}");
                        return;
                    }
                }
            }
        });

        let header_val = format!(
            "s16le;rate={};channels={};bits={}",
            layout.sample_rate, layout.channels, layout.bits
        );
        return Response::builder()
            .status(StatusCode::OK)
            .header(axum::http::header::CONTENT_TYPE, "audio/pcm")
            .header("x-blazar-pcm-format", header_val)
            .body(axum::body::Body::from_stream(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            ))
            .unwrap_or_else(|_| openai_error(500, "response build").into_response());
    }

    // Streaming lossy ("stream": true + mp3/opus/aac/flac): one persistent
    // ffmpeg fed raw s16le per sentence, so time-to-first-audio tracks the
    // first sentence for the lossy family too - the posture the PCM lane
    // has always had. The voice's own sample rate pins ffmpeg's input
    // shape; unreadable voice config teaches instead of guessing.
    if let StreamLane::LossyStream(lossy) = lane {
        let Some(sample_rate) = blazar_runtime::piper::voice_sample_rate(&state.dirs, voice) else {
            return openai_error(
                400,
                "voice config is unreadable (missing or malformed .onnx.json) - the \
                 streaming transcode needs the voice's sample_rate; retry without \
                 \"stream\": true (the buffered lane reads it from the WAV header)",
            );
        };
        let chunks = split_streaming_chunks(text);
        // Eager first chunk: admission, install and pull teachings all map
        // to their honest status BEFORE any bytes flow.
        let mut first_pcm = match blazar_runtime::piper::synthesize_raw(
            &state.dirs,
            voice,
            &chunks[0],
            opts,
            std::time::Duration::from_secs(120),
        )
        .await
        {
            Ok(p) => p,
            Err(e) => return tts_error(&e),
        };
        limit_pcm16_peak(&mut first_pcm);

        let mut cmd = tokio::process::Command::new("ffmpeg");
        cmd.args(ffmpeg_stream_argv(lossy, sample_rate))
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true);
        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return openai_error(400, FFMPEG_ABSENT_TEACH);
            }
            Err(e) => return openai_error(502, &format!("ffmpeg spawn failed: {e}")),
        };
        // Stdio::piped() guarantees both handles exist at spawn.
        let mut stdin = child.stdin.take().expect("piped stdin");
        let stdout = child.stdout.take().expect("piped stdout");

        let (tx, rx) = tokio::sync::mpsc::channel::<Result<axum::body::Bytes, std::io::Error>>(4);
        // Drain flag: the reader sets it when the client goes away (send
        // fails) or ffmpeg's output closes, so the feeder never blocks
        // forever writing a pipe nobody reads.
        let (drained_tx, mut drained_rx) = tokio::sync::watch::channel(false);
        tokio::spawn(async move {
            use tokio::io::AsyncReadExt;
            let mut stdout = stdout;
            let mut buf = vec![0u8; 16 * 1024];
            loop {
                match stdout.read(&mut buf).await {
                    Ok(0) => {
                        let _ = drained_tx.send(true);
                        return;
                    }
                    Ok(n) => {
                        if tx
                            .send(Ok(Bytes::copy_from_slice(&buf[..n])))
                            .await
                            .is_err()
                        {
                            let _ = drained_tx.send(true);
                            return; // client went away
                        }
                    }
                    Err(e) => {
                        let _ = tx.send(Err(e)).await;
                        let _ = drained_tx.send(true);
                        return;
                    }
                }
            }
        });
        let dirs = state.dirs.clone();
        let voice_owned = voice.to_string();
        let rest = chunks[1..].to_vec();
        tokio::spawn(async move {
            use tokio::io::AsyncWriteExt;
            // Synthesize the remaining sentences while the first bytes are
            // already flowing; peak limiting is per chunk, same as the PCM
            // stream lane (streaming cannot look ahead).
            let mut pieces: Vec<Vec<u8>> = Vec::with_capacity(rest.len() + 1);
            pieces.push(first_pcm);
            for chunk in &rest {
                match blazar_runtime::piper::synthesize_raw(
                    &dirs,
                    &voice_owned,
                    chunk,
                    opts,
                    std::time::Duration::from_secs(120),
                )
                .await
                {
                    Ok(mut pcm) => {
                        limit_pcm16_peak(&mut pcm);
                        pieces.push(pcm);
                    }
                    Err(e) => {
                        // Headers are committed to 200: the honest failure
                        // is a truncated stream plus a server-side log.
                        tracing::warn!("speech lossy stream ended early: {e:#}");
                        break;
                    }
                }
            }
            let mut aborted = false;
            for pcm in pieces {
                tokio::select! {
                    _ = drained_rx.changed() => {
                        aborted = true;
                        break;
                    }
                    r = stdin.write_all(&pcm) => {
                        if r.is_err() {
                            aborted = true; // ffmpeg went away (EPIPE)
                            break;
                        }
                    }
                }
            }
            let _ = stdin.shutdown().await;
            drop(stdin);
            if aborted {
                // Nobody consumes ffmpeg's output anymore: kill rather
                // than wait on a pipe that will never drain.
                let _ = child.kill().await;
                return;
            }
            match child.wait().await {
                Ok(status) if status.success() => {}
                Ok(status) => {
                    tracing::warn!(
                        "speech lossy stream: ffmpeg exited {status} - stream truncated"
                    );
                }
                Err(e) => tracing::warn!("speech lossy stream: ffmpeg wait failed: {e}"),
            }
        });

        let (_, _, _, content_type) = lossy.parts();
        return Response::builder()
            .status(StatusCode::OK)
            .header(axum::http::header::CONTENT_TYPE, content_type)
            .body(axum::body::Body::from_stream(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            ))
            .unwrap_or_else(|_| openai_error(500, "response build").into_response());
    }

    // Local lane: the runtime error carries the exact teaching (install
    // vs pull vs voice list) - pass it through with the right status.
    let wav = match blazar_runtime::piper::synthesize(
        &state.dirs,
        voice,
        text,
        opts,
        std::time::Duration::from_secs(120),
    )
    .await
    {
        Ok(w) => limit_wav_peak(w),
        Err(e) => return tts_error(&e),
    };
    match format {
        SpeechFormat::Wav | SpeechFormat::Pcm => Response::builder()
            .status(StatusCode::OK)
            .header(axum::http::header::CONTENT_TYPE, "audio/wav")
            .body(axum::body::Body::from(wav))
            .unwrap_or_else(|_| openai_error(500, "response build").into_response()),
        // Lossy containers are inherently buffered: transcode the whole
        // WAV once, then serve bytes. PCM remains the streaming format.
        SpeechFormat::Lossy(lossy) => {
            let (_, _, _, content_type) = lossy.parts();
            match transcode(wav, lossy).await {
                Ok(bytes) => Response::builder()
                    .status(StatusCode::OK)
                    .header(axum::http::header::CONTENT_TYPE, content_type)
                    .body(axum::body::Body::from(bytes))
                    .unwrap_or_else(|_| openai_error(500, "response build").into_response()),
                Err(resp) => resp,
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Engine /tts lane (llama.cpp speech models)
// ---------------------------------------------------------------------------

/// `stream` teaching for the engine lane: llama.cpp `/tts` synthesizes
/// the whole utterance before its first byte - streaming is a piper
/// lane feature, not something the child can honor.
const TTS_ENGINE_STREAM_TEACH: &str = "\"stream\": true is a piper-lane feature - \
     llama.cpp /tts synthesizes the whole utterance before the first byte. \
     Drop \"stream\" (or switch to a piper voice id) for engine speech models";

/// Piper-native knob teaching for the engine lane: refusing beats
/// silently dropping a knob the caller asked for by name.
const TTS_ENGINE_PIPER_OPTS_TEACH: &str = "speed/speaker/noise_scale/noise_w/\
     sentence_silence/instructions are piper-voice knobs - engine speech models \
     take voice/lang/speaker_ref_b64";

/// Cached-modality fast teach: a live child has advertised this row's
/// output modalities and `audio` is not among them - the row is not a
/// speech model, so refuse before any spawn. An UNCACHED row proceeds
/// honestly: the child's own `/tts` error surfaces if it was wrong.
#[must_use]
fn engine_tts_gate(name: &str, modalities: Option<&Vec<String>>) -> Option<String> {
    let list = modalities?;
    if list.iter().any(|m| m == "audio") {
        return None;
    }
    Some(format!(
        "\"{name}\" does not advertise audio output (cached modalities: [{list:?}]) - \
         it is not a speech-synthesis model. A piper voice id (see /v1/audio/voices) \
         or a Qwen3-TTS-class GGUF serves /v1/audio/speech"
    ))
}

/// True when the request carries any piper-native knob - the engine
/// lane cannot honor them and must say so instead of ignoring them.
#[must_use]
fn engine_tts_has_piper_opts(req: &Value) -> bool {
    [
        "speed",
        "speaker",
        "noise_scale",
        "noise_w",
        "sentence_silence",
        "instructions",
    ]
    .iter()
    .any(|k| req.get(*k).is_some_and(|v| !v.is_null()))
}

/// Request -> child `/tts` body. `input` is the gateway-validated text;
/// `voice`, `lang`, and `speaker_ref_b64` are engine-native knobs passed
/// through verbatim. Everything else (model, `response_format`, stream)
/// is a gateway concept the child would reject or ignore.
#[must_use]
fn engine_tts_child_body(req: &Value, text: &str) -> Value {
    let mut body = serde_json::Map::new();
    body.insert("input".to_string(), Value::String(text.to_string()));
    for knob in ["voice", "lang", "speaker_ref_b64"] {
        if let Some(v) = req.get(knob) {
            body.insert(knob.to_string(), v.clone());
        }
    }
    Value::Object(body)
}

/// Engine `/tts` lane: one buffered POST to a llama.cpp child's native
/// speech endpoint, answered on the same WAV/PCM/lossy surface the
/// piper lane serves. Gates run cheapest-first, each refusing with
/// teaching BEFORE any spawn: stream shape, piper-only knobs, cached
/// modality teach, codec sidecar. The child's WAV container is
/// validated (not trusted) so garbage can never egress as audio.
#[allow(clippy::too_many_lines)] // one cohesive gated lane, mirrors audio_speech
async fn llamacpp_tts_lane(
    state: &Arc<AppState>,
    key_ext: Option<&axum::Extension<crate::keys::KeyCtx>>,
    row: &blazar_core::store::ModelRow,
    req: &Value,
    text: &str,
    format: SpeechFormat,
    stream: bool,
) -> Response {
    if stream {
        return openai_error(400, TTS_ENGINE_STREAM_TEACH);
    }
    if engine_tts_has_piper_opts(req) {
        return openai_error(400, TTS_ENGINE_PIPER_OPTS_TEACH);
    }
    let cached_modalities =
        state.read_store_or_absent("models.modalities", |s| s.model_modalities(&row.name));
    if let Some(teach) = engine_tts_gate(&row.name, cached_modalities.as_ref()) {
        return openai_error(400, &teach);
    }
    // The speech codec rides the same sidecar slot vision projectors
    // use (Qwen3-TTS ships it as mmproj-*.gguf): no sidecar, no
    // synthesis. Refused here with speech-specific teaching instead of
    // letting the `needs_vision` ensure below answer with the vision
    // wording.
    if row.mmproj_path.is_none() {
        return openai_error(
            400,
            &format!(
                "\"{}\" has no audio-codec sidecar attached - engine speech models synthesize \
             through their mmproj codec. Attach one while the model is stopped: \
             `blazar mmproj {} <mmproj-file>` (the model repo ships it as mmproj-*.gguf)",
                row.name, row.name
            ),
        );
    }
    // Same admission bracket the piper lane pays: scope on the row
    // name, rpm/tpm/daily, request charge. Engine synthesis is not a
    // free lane either (audit MM1).
    if let Err(resp) = state.admit_or_respond(key_ext, &row.name) {
        return *resp;
    }
    // needs_vision attaches the sidecar at spawn (the @vision instance
    // lane is the sidecar-attached instance of a row - for speech
    // models the sidecar is the audio codec). Ordinary interactive
    // eviction economics otherwise.
    let (engine, _load_ms) = match crate::proxy::ensure_with_admission(
        state,
        &row.name,
        crate::queue::Priority::Normal,
        crate::workload::classify_for(
            state,
            &row.name,
            crate::workload::WorkloadSurface::SpeechSynthesis,
            false,
            false,
        ),
        None,
        true, // sidecar-attached instance (audio codec rides mmproj)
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
    let child_body = engine_tts_child_body(req, text);
    // Media-class client: one buffered synthesis can legitimately run
    // for minutes - the loopback socket, not a client deadline, is the
    // liveness bound (same posture as the image renders).
    let send = crate::proxy::send_with_child_retry(state, &engine, |eng| {
        let url = format!("{}/tts", crate::proxy::child_base(&eng.endpoint));
        crate::proxy::child_auth(
            crate::state::media_child_client(state, &eng.endpoint)
                .post(&url)
                .header("content-type", "application/json"),
            eng,
        )
        .body(serde_json::to_vec(&child_body).unwrap_or_default())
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
        Err(e) => return openai_error(502, &format!("engine /tts body read failed: {e}")),
    };
    // Validate the container, never trust the content type: a child
    // error page masquerading as audio/wav must not egress as audio.
    if raw.len() < 12 || &raw[0..4] != b"RIFF" || &raw[8..12] != b"WAVE" {
        let head: String = String::from_utf8_lossy(&raw[..raw.len().min(120)]).to_string();
        return openai_error(502, &format!("engine /tts returned a non-WAV body: {head}"));
    }
    let wav = limit_wav_peak(raw.to_vec());
    tracing::info!(
        model = %row.name,
        bytes = wav.len(),
        total_ms = started.elapsed().as_millis(),
        "engine /tts speech synthesized"
    );
    match format {
        SpeechFormat::Wav => Response::builder()
            .status(StatusCode::OK)
            .header(axum::http::header::CONTENT_TYPE, "audio/wav")
            .body(axum::body::Body::from(wav))
            .unwrap_or_else(|_| openai_error(500, "response build").into_response()),
        // Buffered raw s16le: the child synthesizes whole-utterance, so
        // the stream posture of the piper pcm lane is not available -
        // the header carries the exact byte layout instead.
        SpeechFormat::Pcm => match locate_pcm16(&wav) {
            Ok(l) => {
                let header_val = format!(
                    "s16le;rate={};channels={};bits={}",
                    l.sample_rate, l.channels, l.bits
                );
                Response::builder()
                    .status(StatusCode::OK)
                    .header(axum::http::header::CONTENT_TYPE, "audio/pcm")
                    .header("x-blazar-pcm-format", header_val)
                    .body(axum::body::Body::from(wav[l.data.clone()].to_vec()))
                    .unwrap_or_else(|_| openai_error(500, "response build").into_response())
            }
            Err(reason) => {
                openai_error(502, &format!("engine /tts WAV is not 16-bit PCM: {reason}"))
            }
        },
        SpeechFormat::Lossy(lossy) => {
            let (_, _, _, content_type) = lossy.parts();
            match transcode(wav, lossy).await {
                Ok(bytes) => Response::builder()
                    .status(StatusCode::OK)
                    .header(axum::http::header::CONTENT_TYPE, content_type)
                    .body(axum::body::Body::from(bytes))
                    .unwrap_or_else(|_| openai_error(500, "response build").into_response()),
                Err(resp) => resp,
            }
        }
    }
}

/// One voice row in the voices listing: piper ids
/// (`<locale>-<name>-<quality>`) split into their parts for client-side
/// filtering and display; unparsable ids still list with null parts.
fn voice_row(id: &str, installed: bool, bytes: Option<u64>) -> Value {
    let parts = blazar_runtime::piper::parse_voice_id(id);
    let (language, name, quality) = match parts {
        Some((l, n, q)) => (Value::from(l), Value::from(n), Value::from(q)),
        None => (Value::Null, Value::Null, Value::Null),
    };
    let mut row = serde_json::json!({
        "object": "voice",
        "id": id,
        "language": language,
        "name": name,
        "quality": quality,
        "installed": installed,
    });
    if let Some(b) = bytes {
        row["bytes"] = Value::from(b);
    }
    row
}

/// Remote catalog rows kept per search response - enough to choose a
/// voice without dumping the whole multi-thousand-voice tree.
const VOICES_SEARCH_CAP: usize = 50;
/// Remote search query cap; the catalog match is a plain substring, so
/// long queries are pure payload.
const VOICES_QUERY_MAX_CHARS: usize = 100;
/// Wall clock for one catalog walk (paginated tree API over every
/// language directory).
const VOICES_SEARCH_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(20);

/// Speech section of `/v1/audio/capabilities`: both lanes the speech
/// endpoint serves, their install state, and their lane-specific knobs.
/// Read-only, boots nothing (same contract as the rest of that
/// endpoint).
#[must_use]
pub fn speech_capabilities(state: &AppState) -> Value {
    let piper_installed = blazar_runtime::piper::server_bin(&state.dirs).is_some();
    let llamacpp = state
        .read_store_or_absent("engines.active", blazar_core::Store::active_engine)
        .is_some_and(|row| row.kind == blazar_core::engine_kind::EngineKind::LlamaCpp);
    // Same cached-handle lane presence check the speech dispatch uses.
    let kokoro_installed = state
        .with_store(blazar_runtime::kokoro::lane_row_at)
        .is_some_and(|row| row.is_some());
    serde_json::json!({
        "endpoint": "/v1/audio/speech",
        "voices_endpoint": "/v1/audio/voices",
        "response_formats": ["wav", "pcm", "pcm16", "mp3", "opus", "aac", "flac"],
        "lanes": {
            "piper": {
                "model": "piper voice id (e.g. en_US-amy-medium)",
                "installed": piper_installed,
                "stream": "pcm and lossy formats stream per sentence",
                "knobs": ["speed", "speaker", "noise_scale", "noise_w", "sentence_silence"],
            },
            "engine": {
                "model": "store row on the llama.cpp lane (e.g. a qwen3-tts GGUF)",
                "available": llamacpp,
                "child_endpoint": "/tts (llama-server native)",
                "requires": "speech-capable model row + its audio-codec mmproj sidecar \
                             (blazar mmproj <model> <file>)",
                "stream": false,
                "knobs": ["voice", "lang", "speaker_ref_b64"],
                "voices": "predefined packs (e.g. pocket-tts) list theirs at /v1/audio/voices once resident",
            },
            "kokoro": {
                "model": "kokoro voice id (e.g. af_sarah) or \"kokoro\" for the default voice",
                "installed": kokoro_installed,
                "stream": false,
                "response_format": "wav only (buffered)",
                "knobs": ["speed"],
                "install": "blazar engine install --kind kokoro",
                "voices": "listed at /v1/audio/voices (kokoro section) once the lane is resident",
            },
        },
    })
}

/// Kokoro lane of `/v1/audio/speech`: buffered WAV (the lane child's
/// native egress). Streaming and lossy containers teach toward the
/// piper lane until this lane grows its own transcode path; the
/// piper-native knobs teach the same way. `speed` rides through.
async fn kokoro_speech(
    state: &Arc<AppState>,
    key_ext: Option<&Extension<crate::keys::KeyCtx>>,
    voice: &str,
    text: &str,
    format: SpeechFormat,
    stream: bool,
    opts: &blazar_runtime::piper::SpeakOptions,
) -> Response {
    if !matches!(format, SpeechFormat::Wav) || stream {
        return openai_error(
            400,
            "kokoro voices speak buffered wav only - drop \"stream\" and use the default \
             response_format; streaming and mp3/opus/aac/flac ride the piper voices instead",
        );
    }
    if opts.speaker.is_some()
        || opts.noise_scale.is_some()
        || opts.noise_w.is_some()
        || opts.sentence_silence.is_some()
    {
        return openai_error(
            400,
            "speaker/noise_scale/noise_w/sentence_silence are piper-only knobs - kokoro \
             takes \"speed\" and a voice (model) like af_sarah (or \"kokoro\" for the default)",
        );
    }
    // Workload accounting: the kokoro child admits lazily (no engine
    // spawn up front), so the descriptor bump lives at entry like every
    // other single-admission handler.
    crate::workload::note_for(
        state,
        voice,
        crate::workload::WorkloadSurface::SpeechSynthesis,
        false,
        false,
    );

    // Same admission the piper lane pays (audit MM1): scope on the
    // voice id + rpm/tpm/daily + request charge.
    if let Err(resp) = state.admit_or_respond(key_ext, voice) {
        return *resp;
    }
    // Lane resolution through the cached store handle; the split
    // teaches the two failure classes differently (never-installed vs
    // registered-but-broken).
    let kokoro_row = state
        .with_store(blazar_runtime::kokoro::lane_row_at)
        .flatten();
    let Some(shim) = kokoro_row
        .as_ref()
        .and_then(|row| blazar_runtime::kokoro::shim_for_row(row, &state.dirs))
    else {
        if kokoro_row.is_none() {
            return openai_error(
                503,
                &format!(
                    "kokoro lane is not installed - install it: blazar engine install {} \
                     --kind kokoro (neural voices, CPU)",
                    blazar_runtime::engine::kokoro_install::KOKORO_DEFAULT_MODEL
                ),
            );
        }
        return openai_error(
            503,
            &format!(
                "kokoro lane is registered but its shim is missing - reinstall: \
                 blazar engine install {} --kind kokoro",
                blazar_runtime::engine::kokoro_install::KOKORO_DEFAULT_MODEL
            ),
        );
    };
    // kokoro's speed knob accepts f32; the request-level f64 clamp
    // (0.25..=4.0) already ran in parse_native_options, so the narrow
    // cast loses nothing but the sub-f32 tail.
    #[allow(clippy::cast_possible_truncation)]
    let speed = opts.speed.unwrap_or(1.0) as f32;
    match state.kokoro.synthesize(&shim, text, voice, speed).await {
        Ok(wav) => {
            // No -1 dBFS limiter here, unlike the piper egress paths:
            // kokoro's ONNX head already emits peak-bounded float
            // samples (<= 1.0), so the int16 cast cannot clip.
            Response::builder()
                .status(StatusCode::OK)
                .header(axum::http::header::CONTENT_TYPE, "audio/wav")
                .body(axum::body::Body::from(wav))
                .unwrap_or_else(|_| openai_error(500, "response build").into_response())
        }
        Err(e) => {
            let msg = format!("{e:#}");
            // The lane's own voice contract violations surface as its
            // 400 body ("Voice ... not found in available voices") -
            // teach with the voices pointer instead of a faceless 500.
            if msg.contains("not found in available voices") {
                openai_error(
                    400,
                    &format!(
                        "{msg} - list the lane's voices: GET /v1/audio/voices (kokoro section) \
                         or synthesize with \"model\": \"kokoro\" for the default voice"
                    ),
                )
            } else {
                openai_error(503, &msg)
            }
        }
    }
}

/// GET `/v1/audio/voices` - installed piper voices, the voice packs
/// advertised by any resident speech-capable engine child, plus an
/// optional `?search=` probe of the upstream `rhasspy/piper-voices`
/// catalog (results capped, marked with installed state). Boots
/// nothing. A failed search keeps the installed list and surfaces the
/// error as `search_error` instead of failing the endpoint.
#[allow(clippy::implicit_hasher)] // axum Query extractor fixes the map type
pub async fn voices(
    State(state): State<Arc<AppState>>,
    Query(params): Query<HashMap<String, String>>,
) -> Response {
    let installed = blazar_runtime::piper::list_voices(&state.dirs);
    let mut body = serde_json::json!({
        "object": "list",
        "data": installed
            .iter()
            .map(|id| voice_row(id, true, None))
            .collect::<Vec<_>>(),
    });
    if let Some(query) = params
        .get("search")
        .map(|s| s.trim())
        .filter(|q| !q.is_empty())
    {
        if query.chars().count() > VOICES_QUERY_MAX_CHARS {
            return openai_error(
                400,
                &format!("search query is capped at {VOICES_QUERY_MAX_CHARS} characters"),
            );
        }
        let search = async {
            let hf = blazar_runtime::hf::HfClient::new(std::env::var("HF_TOKEN").ok())?;
            blazar_runtime::piper::search_voices(&hf, query).await
        };
        match tokio::time::timeout(VOICES_SEARCH_TIMEOUT, search).await {
            Ok(Ok(remote)) => {
                let count = remote.len();
                let rows: Vec<Value> = remote
                    .into_iter()
                    .take(VOICES_SEARCH_CAP)
                    .map(|v| {
                        let installed_here = installed.contains(&v.id);
                        voice_row(&v.id, installed_here, Some(v.bytes))
                    })
                    .collect();
                body["search"] = serde_json::json!({
                    "query": query,
                    "count": count,
                    "truncated": count > rows.len(),
                    "results": rows,
                });
            }
            Ok(Err(e)) => {
                body["search_error"] = Value::String(format!("{e:#}"));
            }
            Err(_) => {
                body["search_error"] = Value::String(format!(
                    "voice search timed out after {} s",
                    VOICES_SEARCH_TIMEOUT.as_secs()
                ));
            }
        }
    }
    body["engines"] = serde_json::json!(engine_voices(&state).await);
    // Kokoro section: only when the lane is installed. Listing stays
    // boots-nothing like the rest of the endpoint - the authoritative
    // voice list comes from a resident child; a cold lane shows the
    // default-voice pointer instead of a stale embedded list.
    let kokoro_lane_present = state
        .with_store(blazar_runtime::kokoro::lane_row_at)
        .is_some_and(|row| row.is_some());
    if kokoro_lane_present {
        let voices = state.kokoro.voices_if_resident().await;
        body["kokoro"] = serde_json::json!({
            "installed": true,
            "voices": voices,
            "default_voice": "af_heart",
            "note": "voice list enumerates once a child is resident (synthesize once, or \
                     use \"model\": \"kokoro\" for the default voice); the lane validates \
                     names authoritatively at synthesis"
        });
    }
    (
        StatusCode::OK,
        [(axum::http::header::CONTENT_TYPE, "application/json")],
        body.to_string(),
    )
        .into_response()
}

/// Voice-discovery cache: engine name -> (`fetched_at`, normalized voice
/// ids). Mirrors the sdcpp child-capabilities TTL cache - `/props` is
/// only asked while the answer is fresh-less, and never to boot a
/// child. Empty lists are cached too, so speech children without
/// predefined voices (e.g. qwen3-tts base) do not get re-probed on
/// every call.
const ENGINE_VOICES_TTL: std::time::Duration = std::time::Duration::from_secs(600);
type EngineVoices = HashMap<String, (std::time::Instant, Vec<String>)>;
static ENGINE_VOICES_CACHE: std::sync::LazyLock<std::sync::RwLock<EngineVoices>> =
    std::sync::LazyLock::new(|| std::sync::RwLock::new(HashMap::new()));

/// Drop entries whose TTL has lapsed so the map stays bounded by the
/// speech-capable models actually seen recently, not by every model ever
/// probed. Called under the write lock on each cache fill - expired reads
/// already re-probe, this reclaims what they leave behind.
fn prune_expired(cache: &mut EngineVoices) {
    cache.retain(|_, (at, _)| at.elapsed() < ENGINE_VOICES_TTL);
}

/// `GET /props` on llama-server advertises `voices` for speech models
/// (pocket-tts packs predefined voices into the mmproj sidecar,
/// upstream PR #31429). The upstream field is a bare id list today;
/// objects carrying an `id` or `name` are accepted defensively so a
/// shape drift degrades to the same list instead of an error, and any
/// other shape yields an empty list (the honest no-predefined-voices
/// answer).
fn normalize_props_voices(props: &Value) -> Vec<String> {
    let Some(list) = props.get("voices").and_then(Value::as_array) else {
        return Vec::new();
    };
    list.iter()
        .filter_map(|v| match v {
            Value::String(s) => Some(s.clone()),
            Value::Object(_) => v
                .get("id")
                .or_else(|| v.get("name"))
                .and_then(Value::as_str)
                .map(str::to_string),
            _ => None,
        })
        .collect()
}

/// Voice ids advertised by resident speech-capable llama.cpp children,
/// read from their `GET /props`. Discovery only asks children that are
/// ALREADY resident (speech-generation arch or audio-advertised
/// modality cache) - this endpoint never boots a model, and an empty
/// `engines` list is the honest answer when no speech child is up. A
/// child that fails the props probe is left uncached so the next call
/// retries it once it has warmed.
async fn engine_voices(state: &AppState) -> Vec<Value> {
    let mut out = Vec::new();
    for eng in state.sup.live_http_endpoints() {
        if eng.kind != blazar_core::engine_kind::EngineKind::LlamaCpp {
            continue;
        }
        // Instance keys carry lane suffixes (model@vision, model#2) - the
        // store only knows the bare model name.
        let model = blazar_runtime::supervisor::model_of_key(&eng.key).to_string();
        let speech = state
            .read_store_or_absent("models.get", |s| s.get_model(&model))
            .is_some_and(|row| {
                row.arch
                    .as_deref()
                    .is_some_and(blazar_core::profile::speech_generation_arch)
                    || state
                        .read_store_or_absent("models.modalities", |s| s.model_modalities(&model))
                        .is_some_and(|m| m.iter().any(|x| x == "audio"))
            });
        if !speech {
            tracing::debug!(key = %eng.key, "voices: skip non-speech child");
            continue;
        }
        if let Some(ids) = ENGINE_VOICES_CACHE
            .read()
            .ok()
            .and_then(|c| c.get(&model).cloned())
            .and_then(|(at, ids)| (at.elapsed() < ENGINE_VOICES_TTL).then_some(ids))
        {
            if !ids.is_empty() {
                out.push(serde_json::json!({ "model": model, "voices": ids }));
            }
            continue;
        }
        let send = crate::proxy::send_with_child_retry(state, &eng, |e| {
            let url = format!("{}/props", crate::proxy::child_base(&e.endpoint));
            crate::proxy::child_auth(
                crate::state::media_child_client(state, &e.endpoint).get(url),
                e,
            )
        });
        match send.await {
            Ok(resp) if resp.status().is_success() => match resp.json::<Value>().await {
                Ok(props) => {
                    let ids = normalize_props_voices(&props);
                    if let Ok(mut cache) = ENGINE_VOICES_CACHE.write() {
                        prune_expired(&mut cache);
                        cache.insert(model.clone(), (std::time::Instant::now(), ids.clone()));
                    }
                    if !ids.is_empty() {
                        out.push(serde_json::json!({ "model": model, "voices": ids }));
                    }
                }
                // Observability: a resident speech child whose /props cannot
                // be parsed must say why instead of silently vanishing.
                Err(e) => {
                    tracing::warn!(key = %eng.key, error = %e, "voices: child /props body was not JSON");
                }
            },
            Ok(resp) => {
                tracing::warn!(key = %eng.key, status = resp.status().as_u16(), "voices: child /props probe non-2xx");
            }
            Err(e) => {
                tracing::warn!(key = %eng.key, error = %e, "voices: child /props probe failed");
            }
        }
    }
    out
}

/// Map a piper synthesis error to its teaching response (404 for a
/// missing lane/voice, 400 otherwise). Shared by the buffered WAV path
/// and the PCM stream's eager first chunk.
fn tts_error(e: &anyhow::Error) -> Response {
    let msg = format!("{e:#}");
    let status = if msg.contains("not installed") || msg.contains("is not pulled") {
        StatusCode::NOT_FOUND
    } else {
        StatusCode::BAD_REQUEST
    };
    openai_error(status.as_u16(), &msg)
}

/// Piper normalises synthesis to full scale: every WAV peaks at exactly
/// 0 dBFS, one sample away from clipping under any downstream gain. The
/// egress scales such peaks down to this ceiling (-1 dBFS) instead of
/// touching synthesis - quiet audio stays byte-identical because the
/// scale only applies when the peak would exceed it.
const PEAK_CEILING: f32 = 0.891_250_9; // 10^(-1/20)

/// Scale a PCM16LE WAV's peak down to [`PEAK_CEILING`] when (and only
/// when) it exceeds it. Anything unexpected in the container is passed
/// through untouched with a warn log - honest, scope-bounded egress.
pub(crate) fn limit_wav_peak(mut wav: Vec<u8>) -> Vec<u8> {
    match limit_wav_peak_in_place(&mut wav) {
        Ok(()) => wav,
        Err(reason) => {
            tracing::warn!("speech WAV left unmodified by peak limiter: {reason}");
            wav
        }
    }
}

/// A located PCM16LE payload inside a RIFF/WAVE container.
struct WavLayout {
    channels: u16,
    sample_rate: u32,
    bits: u16,
    /// Byte range of the `data` chunk body inside the container.
    data: std::ops::Range<usize>,
}

/// Chunk-walk a RIFF/WAVE container to its PCM16LE data payload.
/// Chunks between fmt and data (LIST and friends) are stepped over by
/// declared size without being interpreted. Shared by the peak limiter
/// and the PCM stream extractor so both agree on one parser.
fn locate_pcm16(wav: &[u8]) -> Result<WavLayout, String> {
    let read_u16 = |b: &[u8], off: usize| u16::from_le_bytes([b[off], b[off + 1]]);
    if wav.len() < 12 || &wav[0..4] != b"RIFF" || &wav[8..12] != b"WAVE" {
        return Err("not a RIFF/WAVE container".to_string());
    }
    let mut fmt: Option<(u16, u16, u32, u16)> = None; // (format, channels, rate, bits)
    let mut data: Option<std::ops::Range<usize>> = None;
    let mut pos = 12;
    while pos + 8 <= wav.len() {
        let id = &wav[pos..pos + 4];
        let size =
            u32::from_le_bytes([wav[pos + 4], wav[pos + 5], wav[pos + 6], wav[pos + 7]]) as usize;
        let body = pos + 8;
        if body + size > wav.len() {
            return Err(format!(
                "chunk {} overruns the container",
                String::from_utf8_lossy(id)
            ));
        }
        match id {
            b"fmt " if size >= 16 => {
                fmt = Some((
                    read_u16(wav, body),
                    read_u16(wav, body + 2),
                    u32::from_le_bytes([
                        wav[body + 4],
                        wav[body + 5],
                        wav[body + 6],
                        wav[body + 7],
                    ]),
                    read_u16(wav, body + 14),
                ));
            }
            b"data" => data = Some(body..body + size),
            _ => {}
        }
        pos = body + size + (size & 1); // chunks are word-aligned
    }
    let (Some((audio_format, channels, sample_rate, bits)), Some(data)) = (fmt, data) else {
        return Err("missing fmt or data chunk".to_string());
    };
    if (audio_format, bits) != (1, 16) {
        return Err(format!("not PCM16LE (format {audio_format}, {bits} bits)"));
    }
    if data.len() % 2 != 0 {
        return Err("odd-length PCM16 data chunk".to_string());
    }
    Ok(WavLayout {
        channels,
        sample_rate,
        bits,
        data,
    })
}

/// Sentence chunking for the PCM stream. Sentences end at `.`, `!`, `?`,
/// `...` or a newline ONLY when followed by whitespace or end-of-text (so
/// decimals like `3.14` and abbreviations stay intact), then group into
/// chunks of at least [`STREAM_MIN_CHUNK_CHARS`] so piper is not spawned
/// per word, hard-splitting anything over [`STREAM_MAX_CHUNK_CHARS`] so
/// no single sentence can dominate time-to-first-audio.
const STREAM_MIN_CHUNK_CHARS: usize = 120;
const STREAM_MAX_CHUNK_CHARS: usize = 600;

fn split_streaming_chunks(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let terminator = |c: char| matches!(c, '.' | '!' | '?' | '\u{2026}' | '\n');
    let mut sentences: Vec<String> = Vec::new();
    let mut cur = String::new();
    for (i, &c) in chars.iter().enumerate() {
        cur.push(c);
        let at_end = i + 1 == chars.len();
        if terminator(c) && (at_end || chars[i + 1].is_whitespace()) {
            sentences.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        sentences.push(cur);
    }

    let mut chunks: Vec<String> = Vec::new();
    let mut pending = String::new();
    for sentence in sentences {
        if sentence.chars().count() > STREAM_MAX_CHUNK_CHARS {
            if !pending.is_empty() {
                chunks.push(std::mem::take(&mut pending));
            }
            // Oversized sentence: fall back to clause breaks, then hard
            // slices, so chunk sizes stay bounded.
            let mut piece = String::new();
            for clause in sentence.split_inclusive([';', ':', ',']) {
                if piece.chars().count() + clause.chars().count() > STREAM_MAX_CHUNK_CHARS
                    && !piece.is_empty()
                {
                    chunks.push(std::mem::take(&mut piece));
                }
                piece.push_str(clause);
                while piece.chars().count() > STREAM_MAX_CHUNK_CHARS {
                    let mut take = STREAM_MAX_CHUNK_CHARS;
                    while !piece.is_char_boundary(take) {
                        take -= 1;
                    }
                    chunks.push(piece[..take].to_string());
                    piece = piece[take..].to_string();
                }
            }
            if !piece.is_empty() {
                chunks.push(piece);
            }
            continue;
        }
        pending.push_str(&sentence);
        if pending.chars().count() >= STREAM_MIN_CHUNK_CHARS {
            chunks.push(std::mem::take(&mut pending));
        }
    }
    if !pending.trim().is_empty() {
        chunks.push(pending);
    }
    // Input is validated non-empty; a whitespace-only edge must still
    // produce one synthesizable chunk, never an empty vec.
    if chunks.is_empty() {
        chunks.push(text.to_string());
    }
    chunks
}

fn limit_wav_peak_in_place(wav: &mut [u8]) -> Result<(), String> {
    let layout = locate_pcm16(wav)?;
    let data_off = layout.data.start;
    let data_len = layout.data.len();
    let samples: Vec<i16> = wav[data_off..data_off + data_len]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| i16::from_le_bytes(*c))
        .collect();
    let peak = samples.iter().fold(0i16, |a, &s| a.max(s.abs()));
    let target = PEAK_CEILING * f32::from(i16::MAX);
    if f32::from(peak) <= target {
        return Ok(()); // quiet audio: byte-identical egress
    }
    let scale = target / f32::from(peak);
    for (slot, s) in wav[data_off..data_off + data_len]
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(samples)
    {
        // Float rounding back to i16 is intentional here: `as` saturates,
        // so the ceiling can never overshoot into clip.
        #[allow(clippy::cast_possible_truncation)]
        let scaled = (f32::from(s) * scale).round() as i16;
        slot.copy_from_slice(&scaled.to_le_bytes());
    }
    Ok(())
}

#[cfg(test)]
#[allow(non_snake_case)]
mod tests {
    use super::*;

    #[test]
    fn unit__prune_expired__reclaims_lapsed_entries_keeps_fresh() {
        let mut cache: EngineVoices = HashMap::new();
        let stale_at = std::time::Instant::now()
            .checked_sub(ENGINE_VOICES_TTL + std::time::Duration::from_secs(1))
            .expect("clock arithmetic");
        cache.insert("gone".into(), (stale_at, vec![]));
        cache.insert(
            "kept".into(),
            (std::time::Instant::now(), vec!["v1".into()]),
        );
        prune_expired(&mut cache);
        assert!(
            !cache.contains_key("gone"),
            "expired entry must be reclaimed"
        );
        assert_eq!(
            cache.get("kept").map(|(_, ids)| ids.as_slice()),
            Some(["v1".to_string()].as_slice()),
            "fresh entry survives the sweep"
        );
        assert_eq!(cache.len(), 1);
    }

    /// Minimal PCM16LE WAV builder; extra chunks are inserted verbatim
    /// between fmt and data like real piper output (LIST INFO tags).
    /// Test sizes are tiny by construction, so length casts cannot truncate.
    #[allow(clippy::cast_possible_truncation)]
    fn wav_bytes(samples: &[i16], mid_chunk: Option<(&[u8], &[u8])>) -> Vec<u8> {
        let mut w = Vec::new();
        let data: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        let fmt = {
            let mut f = Vec::new();
            f.extend_from_slice(&1u16.to_le_bytes()); // PCM
            f.extend_from_slice(&1u16.to_le_bytes()); // mono
            f.extend_from_slice(&22_050u32.to_le_bytes());
            f.extend_from_slice(&44_100u32.to_le_bytes()); // byte rate
            f.extend_from_slice(&2u16.to_le_bytes()); // block align
            f.extend_from_slice(&16u16.to_le_bytes()); // bits
            f
        };
        w.extend_from_slice(b"RIFF");
        let riff_len =
            4 + (8 + fmt.len()) + mid_chunk.map_or(0, |(_, d)| 8 + d.len()) + 8 + data.len();
        w.extend_from_slice(&(riff_len as u32).to_le_bytes());
        w.extend_from_slice(b"WAVE");
        w.extend_from_slice(b"fmt ");
        w.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
        w.extend_from_slice(&fmt);
        if let Some((id, payload)) = mid_chunk {
            w.extend_from_slice(id);
            w.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            w.extend_from_slice(payload);
            if payload.len() % 2 == 1 {
                w.push(0); // RIFF chunks are word-aligned
            }
        }
        w.extend_from_slice(b"data");
        w.extend_from_slice(&(data.len() as u32).to_le_bytes());
        w.extend_from_slice(&data);
        w
    }

    /// Chunk-walk to the PCM samples; mirrors the walker under test.
    fn pcm_samples(wav: &[u8]) -> Vec<i16> {
        let mut pos = 12;
        loop {
            let size = u32::from_le_bytes([wav[pos + 4], wav[pos + 5], wav[pos + 6], wav[pos + 7]])
                as usize;
            if &wav[pos..pos + 4] == b"data" {
                return wav[pos + 8..pos + 8 + size]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| i16::from_le_bytes(*c))
                    .collect();
            }
            pos += 8 + size + (size & 1);
        }
    }

    fn peak_of(wav: &[u8]) -> i16 {
        pcm_samples(wav).iter().fold(0i16, |a, s| a.max(s.abs()))
    }

    #[test]
    fn unit__parse_speech_format__openai_surface_pcm16_alias_and_teaching() {
        assert_eq!(parse_speech_format(None), Ok(SpeechFormat::Wav));
        assert_eq!(parse_speech_format(Some("wav")), Ok(SpeechFormat::Wav));
        // OpenAI's pcm16 names the same raw s16le lane as pcm.
        assert_eq!(parse_speech_format(Some("pcm")), Ok(SpeechFormat::Pcm));
        assert_eq!(parse_speech_format(Some("pcm16")), Ok(SpeechFormat::Pcm));
        assert_eq!(
            parse_speech_format(Some("mp3")),
            Ok(SpeechFormat::Lossy(LossyFormat::Mp3))
        );
        assert_eq!(
            parse_speech_format(Some("flac")),
            Ok(SpeechFormat::Lossy(LossyFormat::Flac))
        );
        // Wrong picks teach the whole supported surface.
        let err = parse_speech_format(Some("wma")).unwrap_err();
        assert!(err.contains("wav"), "teaching lists wav: {err}");
        assert!(err.contains("pcm16"), "teaching lists the alias: {err}");
        assert!(
            err.contains("flac"),
            "teaching lists the lossy family: {err}"
        );
    }

    #[test]
    fn unit__engine_tts_gate__cached_without_audio_teaches_uncached_proceeds() {
        let teach = engine_tts_gate("qwen3-tts", Some(&vec!["text".to_string()])).expect("teaches");
        assert!(teach.contains("qwen3-tts"), "names the model: {teach}");
        assert!(teach.contains("audio"), "names the modality: {teach}");
        // A cached audio modality proceeds.
        assert!(engine_tts_gate("m", Some(&vec!["text".into(), "audio".into()])).is_none());
        // An uncached row proceeds honestly - the child error surfaces.
        assert!(engine_tts_gate("m", None).is_none());
    }

    #[test]
    fn unit__engine_tts_child_body__input_plus_native_knobs_only() {
        let req = serde_json::json!({
            "model": "qwen3-tts", "input": "ignored", "response_format": "wav",
            "stream": false, "voice": "female", "lang": "en",
            "speaker_ref_b64": "QUJD", "speed": 1.5,
        });
        let body = engine_tts_child_body(&req, "spoken text");
        assert_eq!(body["input"], "spoken text");
        assert_eq!(body["voice"], "female");
        assert_eq!(body["lang"], "en");
        assert_eq!(body["speaker_ref_b64"], "QUJD");
        assert!(body.get("model").is_none(), "model is a gateway concept");
        assert!(body.get("speed").is_none(), "piper knobs never ride");
        assert!(body.get("response_format").is_none());
    }

    #[test]
    fn unit__normalize_props_voices__strings_and_id_name_objects_empty_otherwise() {
        let strings = serde_json::json!({"voices": ["sean", "bob"]});
        assert_eq!(normalize_props_voices(&strings), vec!["sean", "bob"]);
        let objects = serde_json::json!({"voices": [
            {"id": "sean"}, {"name": "bob"}, {"other": true},
        ]});
        assert_eq!(normalize_props_voices(&objects), vec!["sean", "bob"]);
        let mixed = serde_json::json!({"voices": ["sean", {"id": "bob"}, 7, null]});
        assert_eq!(normalize_props_voices(&mixed), vec!["sean", "bob"]);
        assert_eq!(
            normalize_props_voices(&serde_json::json!({})),
            [] as [std::string::String; 0]
        );
        assert!(
            normalize_props_voices(&serde_json::json!({"voices": "sean"})).is_empty(),
            "non-array shape degrades to the no-predefined-voices answer"
        );
    }

    #[test]
    fn unit__engine_tts_has_piper_opts__detects_every_piper_knob() {
        for k in [
            "speed",
            "speaker",
            "noise_scale",
            "noise_w",
            "sentence_silence",
            "instructions",
        ] {
            let req = serde_json::json!({ k: 1 });
            assert!(engine_tts_has_piper_opts(&req), "{k} flagged");
        }
        assert!(!engine_tts_has_piper_opts(
            &serde_json::json!({"voice": "female"})
        ));
        // A null knob is an absent knob (JSON null = unset convention).
        assert!(!engine_tts_has_piper_opts(
            &serde_json::json!({"speed": null})
        ));
    }

    #[test]
    fn unit__ffmpeg_argv__gateway_fixed_enum_only() {
        // mp3: bitrate flag then codec/muxer, mp3 container on stdout.
        assert_eq!(
            ffmpeg_argv(LossyFormat::Mp3),
            vec![
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "wav",
                "-i",
                "pipe:0",
                "-b:a",
                "128k",
                "-c:a",
                "libmp3lame",
                "-f",
                "mp3",
                "pipe:1",
            ]
        );
        // flac is lossless: no rate flags at all.
        let flac = ffmpeg_argv(LossyFormat::Flac);
        assert!(!flac.contains(&"-b:a".to_string()));
        assert_eq!(flac[flac.len() - 3..], vec!["-f", "flac", "pipe:1"]);
    }

    #[test]
    fn unit__parse_native_options__ranges_and_teachings() {
        let base = serde_json::json!({
            "model": "en_US-amy-medium",
            "input": "hi",
        });
        let opts = parse_native_options(&base).expect("plain body parses");
        assert_eq!(opts, blazar_runtime::piper::SpeakOptions::default());

        let full = serde_json::json!({
            "speed": 2.0, "speaker": 2, "noise_scale": 0.7,
            "noise_w": 0.9, "sentence_silence": 0.5,
        });
        let opts = parse_native_options(&full).expect("full native body parses");
        assert_eq!(opts.speaker, Some(2));
        assert_eq!(opts.sentence_silence, Some(0.5));

        // OpenAI's instructions field teaches honestly: piper voices are
        // fixed, style is not steerable.
        let err =
            parse_native_options(&serde_json::json!({"instructions": "whisper"})).unwrap_err();
        assert!(err.contains("piper"), "teaching names the engine: {err}");

        assert!(
            parse_native_options(&serde_json::json!({"speaker": 1.5})).is_err(),
            "fractional speaker indices reject"
        );
        assert!(
            parse_native_options(&serde_json::json!({"noise_scale": 3.0})).is_err(),
            "noise_scale above the envelope rejects"
        );
        assert!(
            parse_native_options(&serde_json::json!({"sentence_silence": 30.0})).is_err(),
            "pathological sentence_silence rejects"
        );
        assert!(
            parse_native_options(&serde_json::json!({"speed": 5.0})).is_err(),
            "speed keeps the OpenAI range"
        );
    }

    #[test]
    fn unit__voice_row__splits_locale_name_quality_and_survives_odd_ids() {
        let row = voice_row("en_US-amy-medium", true, None);
        assert_eq!(row["id"], "en_US-amy-medium");
        assert_eq!(row["language"], "en_US");
        assert_eq!(row["name"], "amy");
        assert_eq!(row["quality"], "medium");
        assert_eq!(row["installed"], true);
        // Catalog rows carry their download size.
        let remote = voice_row("de_DE-karlsson-low", false, Some(22_000_000));
        assert_eq!(remote["bytes"], 22_000_000);
        // An unparsable id still lists (null parts), never drops.
        let odd = voice_row("custom", true, None);
        assert_eq!(odd["id"], "custom");
        assert_eq!(odd["language"], serde_json::Value::Null);
    }

    #[test]
    fn unit__limit_wav_peak__full_scale_wav_scaled_to_minus_1dbfs_rms_proportional() {
        // Half the samples ride the rail: piper's normalize-to-peak shape.
        let samples: Vec<i16> = (0..2000)
            .map(|i| {
                if i % 2 == 0 {
                    i16::MAX
                } else {
                    (i % 100) as i16 * 60
                }
            })
            .collect();
        let wav = wav_bytes(&samples, Some((b"LIST", b"INFOblazar-test")));
        let scaled = limit_wav_peak(wav.clone());
        let peak = f32::from(peak_of(&scaled));
        // -1 dBFS as a LITERAL, deliberately not PEAK_CEILING: pinning
        // the ceiling against its own constant is circular and let a
        // mutation of the constant to 1.0 pass green (audit MM11).
        // 10^(-1/20) = 0.8912509...
        let target = 0.891_250_9_f32 * f32::from(i16::MAX);
        assert!(
            (target - peak).abs() <= 1.0,
            "peak {peak} vs target {target}"
        );
        // Proportional scale: sample 60*99 must map by the same factor.
        // Test math is bounded well inside i16; the round-back cast truncates by design.
        #[allow(clippy::cast_possible_truncation)]
        let expect = ((60.0 * 99.0) * (target / f32::from(i16::MAX))).round() as i16;
        let got = pcm_samples(&scaled)[samples.len() - 1];
        assert!(
            (expect - got).abs() <= 2,
            "rms shape changed: {got} vs {expect}"
        );
        assert!(scaled.len() == wav.len(), "container must not resize");
    }

    #[test]
    fn unit__limit_wav_peak__quiet_wav_byte_identical() {
        let samples: Vec<i16> = (0..512).map(|i| ((i % 97) as i16 - 48) * 100).collect();
        let wav = wav_bytes(&samples, None);
        let out = limit_wav_peak(wav.clone());
        assert_eq!(out, wav, "quiet audio must egress byte-identical");
    }

    #[test]
    fn unit__limit_wav_peak__garbage_passthrough() {
        let garbage = vec![0xFF; 64];
        assert_eq!(limit_wav_peak(garbage.clone()), garbage);
    }

    #[test]
    fn unit__limit_wav_peak__non_pcm16_passthrough() {
        let mut wav = wav_bytes(&[1000, -1000], None);
        // Flip the format code to float (3): out of limiter scope.
        wav[20] = 3;
        wav[21] = 0;
        assert_eq!(limit_wav_peak(wav.clone()), wav);
    }

    #[test]
    fn unit__split_streaming_chunks__groups_sentences_and_keeps_decimals() {
        // Short text: all sentences group into ONE chunk (no piper-spam).
        let one = "One. Two words. Three short sentences here.";
        assert_eq!(split_streaming_chunks(one).len(), 1);

        // Decimal points and mid-word dots never terminate a sentence:
        // `3.14` stays glued to its sentence.
        let dec = "Pi is 3.14 rounded. It is not 2.71 at all.";
        let chunks = split_streaming_chunks(dec);
        assert_eq!(chunks.len(), 1, "short decimal text stays one chunk");
        assert!(chunks[0].contains("3.14"));

        // Two long sentences (each >= MIN on its own): one chunk each.
        let s1 = format!("Alpha {}. ", "sentence body words ".repeat(10));
        let s2 = format!("Beta {}. ", "other body words here ".repeat(10));
        assert!(s1.chars().count() >= STREAM_MIN_CHUNK_CHARS);
        let chunks = split_streaming_chunks(&format!("{s1} {s2}"));
        assert_eq!(chunks.len(), 2, "each >=MIN sentence is its own chunk");
        assert!(chunks[0].starts_with("Alpha"));
        assert!(chunks[1].trim_start().starts_with("Beta"));
    }

    #[test]
    fn unit__split_streaming_chunks__oversized_sentence_hard_split_bounded() {
        // No terminator at all: hard slices, each within the cap.
        let blob: String = "w".repeat(1_500);
        let chunks = split_streaming_chunks(&blob);
        assert!(chunks.len() >= 3, "1500 chars must not be one chunk");
        assert!(
            chunks
                .iter()
                .all(|c| c.chars().count() <= STREAM_MAX_CHUNK_CHARS),
            "every chunk must be bounded"
        );
        assert_eq!(chunks.concat(), blob, "hard split must be lossless");
        assert!(chunks.iter().all(|c| !c.is_empty()));
    }

    #[test]
    fn unit__stream_lane__matrix_and_wav_teaching() {
        // No flag: every format stays on the buffered lanes (BP0).
        assert_eq!(
            stream_lane(SpeechFormat::Wav, false),
            Ok(StreamLane::Buffered)
        );
        assert_eq!(
            stream_lane(SpeechFormat::Lossy(LossyFormat::Mp3), false),
            Ok(StreamLane::Buffered)
        );
        // PCM always streams - flag or not (the pre-flag contract).
        assert_eq!(
            stream_lane(SpeechFormat::Pcm, false),
            Ok(StreamLane::PcmStream)
        );
        assert_eq!(
            stream_lane(SpeechFormat::Pcm, true),
            Ok(StreamLane::PcmStream)
        );
        // The flag upgrades the lossy family to a streaming transcode.
        assert_eq!(
            stream_lane(SpeechFormat::Lossy(LossyFormat::Opus), true),
            Ok(StreamLane::LossyStream(LossyFormat::Opus))
        );
        // wav + stream teaches (RIFF header needs lengths up front).
        let err = stream_lane(SpeechFormat::Wav, true).expect_err("teaches");
        assert!(err.contains("streaming wav is not supported"));
        assert!(err.contains("\"pcm\""));
    }

    #[test]
    fn unit__ffmpeg_stream_argv__s16le_pipe_and_codec_flags() {
        let mp3 = ffmpeg_stream_argv(LossyFormat::Mp3, 22_050);
        assert_eq!(
            mp3,
            vec![
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "s16le",
                "-ar",
                "22050",
                "-ac",
                "1",
                "-i",
                "pipe:0",
                "-b:a",
                "128k",
                "-c:a",
                "libmp3lame",
                "-f",
                "mp3",
                "pipe:1",
            ]
        );
        // FLAC: lossless, no bitrate flag, muxer tail intact.
        let flac = ffmpeg_stream_argv(LossyFormat::Flac, 16_000);
        assert!(!flac.contains(&"-b:a".to_string()));
        assert_eq!(&flac[flac.len() - 3..], &["-f", "flac", "pipe:1"]);
        assert!(flac.contains(&"16000".to_string()));
    }

    #[test]
    fn unit__limit_pcm16_peak__ceiling_only_when_exceeded() {
        // Quiet audio: byte-identical passthrough.
        let quiet: Vec<u8> = [1000i16, -1000, 5]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let mut pcm = quiet.clone();
        limit_pcm16_peak(&mut pcm);
        assert_eq!(pcm, quiet, "quiet PCM must stay byte-identical");

        // Full-scale audio: scaled under the -1 dBFS ceiling, and an odd
        // trailing byte (not a whole sample) is preserved untouched.
        let mut loud: Vec<u8> = [i16::MAX, i16::MIN, 16_000]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        loud.push(0xAB);
        let mut pcm = loud.clone();
        limit_pcm16_peak(&mut pcm);
        let scaled: Vec<i16> = pcm[..pcm.len() - 1]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| i16::from_le_bytes(*p))
            .collect();
        let peak = scaled.iter().map(|s| s.abs()).max().unwrap();
        assert!(peak <= 29_206, "peak {peak} must sit at/below the ceiling");
        assert!(peak > 29_000, "loud audio scales TO the ceiling, not below");
        assert_eq!(pcm[pcm.len() - 1], 0xAB, "odd tail byte kept");
    }

    #[test]
    fn unit__locate_pcm16__reports_layout_and_steps_mid_chunks() {
        let samples = [100i16, -200, 300];
        let wav = wav_bytes(&samples, Some((b"LIST", b"INFOmid-chunk")));
        let layout = locate_pcm16(&wav).expect("valid piper-shaped WAV");
        assert_eq!(layout.channels, 1);
        assert_eq!(layout.sample_rate, 22_050);
        assert_eq!(layout.bits, 16);
        let expect: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        assert_eq!(&wav[layout.data.clone()], &expect[..]);
        // Garbage is rejected, not guessed at.
        assert!(locate_pcm16(&[0xFF; 64]).is_err());
    }
}
