//! /v1/realtime WebSocket session contract at the GATEWAY boundary over
//! the real router + supervisor + stub-llama-server children. The voice
//! stages (whisper STT, piper TTS) are exercised through their real
//! in-process lanes: with no whisper engine installed the turn must fail
//! with the teaching transcription error - never a silent drop - and the
//! socket must stay usable for the next utterance.
#![allow(non_snake_case)] // scenario__behavior naming
#![allow(clippy::similar_names)] // ws / ws2 stream handles

mod support;

use std::time::Duration;

use futures::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::StatusCode;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, connect_async};

type Ws = WebSocketStream<MaybeTlsStream<tokio::net::TcpStream>>;

/// Recv the next JSON event, bounding each wait so a dropped frame fails
/// the test instead of hanging the suite.
async fn next_ev(ws: &mut Ws, what: &str) -> Value {
    let frame = tokio::time::timeout(Duration::from_secs(20), ws.next())
        .await
        .expect("recv timeout");
    let frame = frame.unwrap_or_else(|| panic!("stream ended while waiting for {what}"));
    let frame = frame.unwrap_or_else(|e| panic!("ws error while waiting for {what}: {e}"));
    let Message::Text(t) = frame else {
        panic!("expected text frame for {what}, got {frame:?}");
    };
    serde_json::from_str(&t).unwrap_or_else(|e| panic!("{what} is not JSON ({t}): {e}"))
}

async fn send_ev(ws: &mut Ws, ev: Value) {
    let text = ev.to_string();
    ws.send(Message::Text(text.into()))
        .await
        .expect("send event");
}

/// Minimal standard base64 (test-side only; the lane has its own).
fn b64(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for c in data.chunks(3) {
        let b = [c[0], *c.get(1).unwrap_or(&0), *c.get(2).unwrap_or(&0)];
        let n = u32::from(b[0]) << 16 | u32::from(b[1]) << 8 | u32::from(b[2]);
        out.push(T[(n >> 18) as usize & 63] as char);
        out.push(T[(n >> 12) as usize & 63] as char);
        out.push(if c.len() > 1 {
            T[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if c.len() > 2 {
            T[n as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

async fn connect_realtime(port_base: &str, query: &str) -> Ws {
    let url = format!("ws://{port_base}/v1/realtime{query}");
    let shown = url.clone();
    let mut req = url
        .into_client_request()
        .unwrap_or_else(|e| panic!("build request {shown}: {e}"));
    // The realtime lane sits behind the same key admission as every HTTP
    // lane - ride the unscoped admin key from the test config.
    req.headers_mut().insert(
        "authorization",
        "Bearer plm_admin".parse().expect("bearer header value"),
    );
    let (ws, _resp) = connect_async(req)
        .await
        .unwrap_or_else(|e| panic!("connect {shown}: {e}"));
    ws
}

#[tokio::test]
async fn realtime__missing_model_param__rejected_before_upgrade() {
    let server = support::start(support::config_with_keys()).await;
    // A proper WS upgrade WITH no ?model= must surface the lane's 400
    // (the teaching message names the missing parameter) - the handshake
    // never completes.
    let mut req = format!("ws://{}/v1/realtime", base_port(&server.base))
        .into_client_request()
        .unwrap();
    req.headers_mut().insert(
        "authorization",
        "Bearer plm_admin".parse().expect("bearer header value"),
    );
    let err = connect_async(req)
        .await
        .expect_err("must reject without model");
    match err {
        tokio_tungstenite::tungstenite::Error::Http(resp) => {
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        }
        other => panic!("expected HTTP rejection, got {other:?}"),
    }
}

#[tokio::test]
async fn realtime__session_lifecycle__created_update_items_clear_unknown() {
    let server = support::start(support::config_with_keys()).await;
    let mut ws = connect_realtime(&base_port(&server.base), "?model=m1").await;

    // Birth event carries the negotiated session shape.
    let created = next_ev(&mut ws, "session.created").await;
    assert_eq!(created["type"], "session.created");
    assert_eq!(created["session"]["model"], "m1");
    assert_eq!(created["session"]["voice"], "en_US-amy-medium");
    assert_eq!(created["session"]["stt_model"], "whisper-1");
    assert!(
        created["session"]["id"]
            .as_str()
            .is_some_and(|i| i.starts_with("rt")),
        "session id should carry the rt prefix: {}",
        created["session"]["id"]
    );

    // session.update round-trips the negotiated config.
    send_ev(
        &mut ws,
        json!({
            "type": "session.update",
            "session": {"voice": "en_US-ryan-high", "instructions": "Be terse."}
        }),
    )
    .await;
    let updated = next_ev(&mut ws, "session.updated").await;
    assert_eq!(updated["type"], "session.updated");
    assert_eq!(updated["session"]["voice"], "en_US-ryan-high");
    assert_eq!(updated["session"]["instructions"], "Be terse.");

    // A text conversation item joins the context and is echoed with a
    // server-assigned id.
    send_ev(
        &mut ws,
        json!({
            "type": "conversation.item.create",
            "item": {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "Prior answer."}]
            }
        }),
    )
    .await;
    let item = next_ev(&mut ws, "conversation.item.created").await;
    assert_eq!(item["type"], "conversation.item.created");
    assert_eq!(item["item"]["id"], "item_1");
    assert_eq!(item["item"]["object"], "realtime.item");
    assert_eq!(item["item"]["content"][0]["text"], "Prior answer.");

    // Buffer clear acknowledges.
    send_ev(&mut ws, json!({"type": "input_audio_buffer.clear"})).await;
    let cleared = next_ev(&mut ws, "input_audio_buffer.cleared").await;
    assert_eq!(cleared["type"], "input_audio_buffer.cleared");

    // Unknown events are taught, not dropped.
    send_ev(&mut ws, json!({"type": "rate_limit.check"})).await;
    let unknown = next_ev(&mut ws, "unknown_event error").await;
    assert_eq!(unknown["type"], "error");
    assert_eq!(unknown["error"]["type"], "unknown_event");
    assert!(
        unknown["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("rate_limit.check")),
        "error should name the rejected event: {unknown}"
    );

    // Idle response.cancel teaches the mid-turn contract.
    send_ev(&mut ws, json!({"type": "response.cancel"})).await;
    let idle = next_ev(&mut ws, "idle cancel error").await;
    assert_eq!(idle["error"]["type"], "invalid_request");
    assert!(
        idle["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("no response in flight")),
        "{idle}"
    );

    ws.close(None).await.ok();
}

#[tokio::test]
async fn realtime__commit_empty_buffer__invalid_request() {
    let server = support::start(support::config_with_keys()).await;
    let mut ws = connect_realtime(&base_port(&server.base), "?model=m1").await;
    let _ = next_ev(&mut ws, "session.created").await;

    send_ev(&mut ws, json!({"type": "input_audio_buffer.commit"})).await;
    let err = next_ev(&mut ws, "empty-commit error").await;
    assert_eq!(err["type"], "error");
    assert_eq!(err["error"]["type"], "invalid_request");
    assert!(
        err["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("empty audio buffer")),
        "{err}"
    );

    // response.create is the alias for commit - same guard.
    send_ev(&mut ws, json!({"type": "response.create"})).await;
    let alias = next_ev(&mut ws, "empty response.create error").await;
    assert_eq!(alias["error"]["type"], "invalid_request");
}

#[tokio::test]
async fn realtime__junk_audio_turn__transcription_failed_and_socket_survives() {
    let server = support::start(support::config_with_keys()).await;
    let mut ws = connect_realtime(&base_port(&server.base), "?model=m1").await;
    let _ = next_ev(&mut ws, "session.created").await;

    // Malformed base64 is a one-frame client bug: taught as
    // invalid_request WITHOUT killing the session (context survives).
    send_ev(
        &mut ws,
        json!({"type": "input_audio_buffer.append", "audio": "!!not-base64!!"}),
    )
    .await;
    let bad = next_ev(&mut ws, "bad base64 error").await;
    assert_eq!(bad["type"], "error");
    assert_eq!(bad["error"]["type"], "invalid_request");
    assert!(
        bad["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("not base64")),
        "{bad}"
    );

    // Valid base64 silence, committed: the whisper lane is absent in this
    // harness, so the turn must emit the structured transcription failure
    // events and keep the session usable.
    let silence = vec![0u8; 4096];
    send_ev(
        &mut ws,
        json!({"type": "input_audio_buffer.append", "audio": b64(&silence)}),
    )
    .await;
    send_ev(&mut ws, json!({"type": "input_audio_buffer.commit"})).await;

    let failed = next_ev(&mut ws, "input_audio_transcription.failed").await;
    assert_eq!(failed["type"], "input_audio_transcription.failed");
    assert_eq!(failed["error"]["code"], "transcription_failed");
    assert!(
        failed["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("whisper lane")),
        "teaching message should point at the whisper lane: {failed}"
    );
    let dup = next_ev(&mut ws, "error transcription_failed").await;
    assert_eq!(dup["error"]["type"], "transcription_failed");

    // The socket survived the failed turn: a fresh clear still acks.
    send_ev(&mut ws, json!({"type": "input_audio_buffer.clear"})).await;
    let cleared = next_ev(&mut ws, "post-failure cleared").await;
    assert_eq!(cleared["type"], "input_audio_buffer.cleared");

    ws.close(None).await.ok();
}

/// One 20 ms PCM16 frame of loud alternating square wave (RMS far above
/// the energy gate) - the detector's speech fixture.
fn loud_frame() -> Vec<u8> {
    (0..480)
        .map(|i| if i % 2 == 0 { 32000i16 } else { -32000i16 })
        .flat_map(i16::to_le_bytes)
        .collect()
}

#[tokio::test]
async fn realtime__server_vad__speech_committed_auto_response_and_events() {
    let server = support::start(support::config_with_keys()).await;
    let mut ws = connect_realtime(&base_port(&server.base), "?model=m1").await;
    let _ = next_ev(&mut ws, "session.created").await;

    // Arm the detector: fast silence, generous prefix.
    send_ev(
        &mut ws,
        json!({"type": "session.update", "session": {"turn_detection": {
            "type": "server_vad", "threshold": 0.8,
            "silence_duration_ms": 200, "prefix_padding_ms": 300,
        }}}),
    )
    .await;
    let updated = next_ev(&mut ws, "session.updated").await;
    assert_eq!(updated["session"]["turn_detection"]["type"], "server_vad");

    // Silence, then speech, then silence: exactly one start/stop pair and
    // a commit that launches a turn on its own.
    send_ev(
        &mut ws,
        json!({"type": "input_audio_buffer.append", "audio": b64(&vec![0u8; 24000])}),
    )
    .await;
    let speech: Vec<u8> = loud_frame().into_iter().cycle().take(960 * 20).collect();
    send_ev(
        &mut ws,
        json!({"type": "input_audio_buffer.append", "audio": b64(&speech)}),
    )
    .await;
    let started = next_ev(&mut ws, "speech_started").await;
    assert_eq!(started["type"], "input_audio_buffer.speech_started");
    assert!(
        started.get("audio_start_ms").is_some_and(Value::is_number),
        "start carries its offset: {started}"
    );

    send_ev(
        &mut ws,
        json!({"type": "input_audio_buffer.append", "audio": b64(&vec![0u8; 33600])}),
    )
    .await;
    let stopped = next_ev(&mut ws, "speech_stopped").await;
    assert_eq!(stopped["type"], "input_audio_buffer.speech_stopped");
    let committed = next_ev(&mut ws, "speech_committed").await;
    assert_eq!(committed["type"], "input_audio_buffer.speech_committed");

    // create_response defaults on: the utterance turned into a turn with
    // no client commit. No whisper in this harness, so the turn teaches.
    let failed = next_ev(&mut ws, "auto turn transcription failure").await;
    assert_eq!(failed["type"], "input_audio_transcription.failed");
    let _ = next_ev(&mut ws, "failed-turn error echo").await;

    // The socket stays usable after the auto turn.
    send_ev(&mut ws, json!({"type": "input_audio_buffer.clear"})).await;
    let cleared = next_ev(&mut ws, "post-turn cleared").await;
    assert_eq!(cleared["type"], "input_audio_buffer.cleared");

    ws.close(None).await.ok();
}

#[tokio::test]
async fn realtime__server_vad__speech_during_a_turn_is_detected_and_the_socket_survives() {
    let server = support::start(support::config_with_keys()).await;
    let mut ws = connect_realtime(&base_port(&server.base), "?model=m1").await;
    let _ = next_ev(&mut ws, "session.created").await;

    send_ev(
        &mut ws,
        json!({"type": "session.update", "session": {
            "turn_detection": {"type": "server_vad", "threshold": 0.8,
                               "silence_duration_ms": 200},
        }}),
    )
    .await;
    let _ = next_ev(&mut ws, "session.updated").await;

    // Seed context so an empty-buffer response.create runs a text turn.
    send_ev(
        &mut ws,
        json!({"type": "conversation.item.create",
               "item": {"type": "message", "role": "user",
                        "content": [{"type": "text", "text": "hello"}]}}),
    )
    .await;
    let _ = next_ev(&mut ws, "item.created").await;

    // Start the turn and speak "over" it: the start event must arrive
    // while (or right after) the turn runs, and barge-in (cancel) either
    // cuts the turn (response.cancelled) or it completes first
    // (response.done) - both prove the mid-turn detector path.
    send_ev(&mut ws, json!({"type": "response.create"})).await;
    let speech: Vec<u8> = loud_frame().into_iter().cycle().take(960 * 30).collect();
    send_ev(
        &mut ws,
        json!({"type": "input_audio_buffer.append", "audio": b64(&speech)}),
    )
    .await;

    let mut saw_start = false;
    let mut terminal = None;
    for _ in 0..12 {
        let ev = next_ev(&mut ws, "turn events").await;
        match ev["type"].as_str().unwrap_or_default() {
            "input_audio_buffer.speech_started" => saw_start = true,
            "response.done" | "response.cancelled" => {
                terminal = Some(ev["type"].as_str().unwrap_or_default().to_string());
                break;
            }
            _ => {}
        }
    }
    assert!(saw_start, "speech during a turn must be detected");
    let terminal = terminal.expect("the turn must reach a terminal event");
    assert!(
        terminal == "response.done" || terminal == "response.cancelled",
        "unexpected terminal: {terminal}"
    );

    ws.close(None).await.ok();
}

/// The barge-in knob, `false` arm: speech that starts while a text turn
/// is mid-generation must NOT cancel it (`interrupt_response: false`
/// says the running response finishes; the new utterance waits for its
/// own turn). The stub chat child parks the marked generation for a
/// fixed busy window (`STUB_HANG_BUSY_*`), so the mid-turn overlap is
/// deterministic rather than a spawn-timing race.
#[tokio::test]
async fn realtime__interrupt_response_false__speech_mid_turn_runs_to_done_and_queues() {
    let server = support::start_env(
        support::config_with_keys(),
        &[
            ("STUB_HANG_BUSY_ON", "busy-window-marker"),
            ("STUB_HANG_BUSY_MS", "3000"),
        ],
    )
    .await;
    let mut ws = connect_realtime(&base_port(&server.base), "?model=m1").await;
    let _ = next_ev(&mut ws, "session.created").await;

    send_ev(
        &mut ws,
        json!({"type": "session.update", "session": {
            "turn_detection": {"type": "server_vad", "threshold": 0.8,
                               "silence_duration_ms": 200,
                               "interrupt_response": false},
        }}),
    )
    .await;
    let updated = next_ev(&mut ws, "session.updated").await;
    assert_eq!(
        updated["session"]["turn_detection"]["interrupt_response"], false,
        "the knob must round-trip: {updated}"
    );

    // The parked text turn hangs on this marker.
    send_ev(
        &mut ws,
        json!({"type": "conversation.item.create",
               "item": {"type": "message", "role": "user",
                        "content": [{"type": "text", "text": "busy-window-marker"}]}}),
    )
    .await;
    let _ = next_ev(&mut ws, "item.created").await;

    // Text turn in flight, then speech over it plus trailing silence so
    // the detector commits a full utterance while the turn still runs.
    send_ev(&mut ws, json!({"type": "response.create"})).await;
    let speech: Vec<u8> = loud_frame().into_iter().cycle().take(960 * 30).collect();
    send_ev(
        &mut ws,
        json!({"type": "input_audio_buffer.append", "audio": b64(&speech)}),
    )
    .await;
    send_ev(
        &mut ws,
        json!({"type": "input_audio_buffer.append", "audio": b64(&vec![0u8; 33600])}),
    )
    .await;

    let mut saw_start = false;
    let mut text_done = None;
    let mut queued_turn_ran = false;
    let mut cancelled = false;
    for _ in 0..16 {
        let ev = next_ev(&mut ws, "turn events").await;
        match ev["type"].as_str().unwrap_or_default() {
            "input_audio_buffer.speech_started" => saw_start = true,
            "response.cancelled" => cancelled = true,
            "response.done" if text_done.is_none() => text_done = Some(ev),
            // No whisper engine in this harness: the queued utterance's
            // own turn reaches STT and teaches - that IS the turn running.
            "input_audio_transcription.failed" => queued_turn_ran = true,
            _ => {}
        }
        if text_done.is_some() && queued_turn_ran {
            break;
        }
    }
    assert!(saw_start, "mid-turn speech must be detected");
    assert!(
        !cancelled,
        "interrupt_response: false must not cancel the running turn"
    );
    assert!(
        text_done.is_some(),
        "the parked text turn must complete with response.done"
    );
    assert!(
        queued_turn_ran,
        "the committed utterance must run as its own turn after the running one"
    );
    ws.close(None).await.ok();
}

/// The barge-in knob, default (`true`) arm: speech starting mid-turn
/// cancels the in-flight response - `response.cancelled` - and the
/// committed utterance still gets its own turn afterwards. The busy
/// window makes the overlap deterministic.
#[tokio::test]
async fn realtime__interrupt_response_default__barge_in_cancels_the_running_turn() {
    let server = support::start_env(
        support::config_with_keys(),
        &[
            ("STUB_HANG_BUSY_ON", "busy-window-marker"),
            ("STUB_HANG_BUSY_MS", "3000"),
        ],
    )
    .await;
    let mut ws = connect_realtime(&base_port(&server.base), "?model=m1").await;
    let _ = next_ev(&mut ws, "session.created").await;

    // No interrupt_response field: the documented default is true.
    send_ev(
        &mut ws,
        json!({"type": "session.update", "session": {
            "turn_detection": {"type": "server_vad", "threshold": 0.8,
                               "silence_duration_ms": 200},
        }}),
    )
    .await;
    let updated = next_ev(&mut ws, "session.updated").await;
    assert_eq!(
        updated["session"]["turn_detection"]["interrupt_response"], true,
        "the default must be true: {updated}"
    );

    send_ev(
        &mut ws,
        json!({"type": "conversation.item.create",
               "item": {"type": "message", "role": "user",
                        "content": [{"type": "text", "text": "busy-window-marker"}]}}),
    )
    .await;
    let _ = next_ev(&mut ws, "item.created").await;

    send_ev(&mut ws, json!({"type": "response.create"})).await;
    let speech: Vec<u8> = loud_frame().into_iter().cycle().take(960 * 30).collect();
    send_ev(
        &mut ws,
        json!({"type": "input_audio_buffer.append", "audio": b64(&speech)}),
    )
    .await;
    send_ev(
        &mut ws,
        json!({"type": "input_audio_buffer.append", "audio": b64(&vec![0u8; 33600])}),
    )
    .await;

    let mut saw_start = false;
    let mut cancelled = false;
    let mut queued_turn_ran = false;
    for _ in 0..16 {
        let ev = next_ev(&mut ws, "turn events").await;
        match ev["type"].as_str().unwrap_or_default() {
            "input_audio_buffer.speech_started" => saw_start = true,
            "response.cancelled" => cancelled = true,
            "input_audio_transcription.failed" => queued_turn_ran = true,
            _ => {}
        }
        if cancelled && queued_turn_ran {
            break;
        }
    }
    assert!(saw_start, "mid-turn speech must be detected");
    assert!(
        cancelled,
        "the default barge-in must cancel the running turn (response.cancelled)"
    );
    assert!(
        queued_turn_ran,
        "the committed utterance must still run as its own turn after the cancel"
    );
    ws.close(None).await.ok();
}

#[tokio::test]
async fn realtime__g711_ulaw_and_output_clear__acknowledged() {
    let server = support::start(support::config_with_keys()).await;
    let mut ws = connect_realtime(&base_port(&server.base), "?model=m1").await;
    let _ = next_ev(&mut ws, "session.created").await;

    // Telephony codec: ulaw bytes arrive decoded, so a committed turn
    // runs on PCM (transcription is attempted, not a decode error).
    send_ev(
        &mut ws,
        json!({"type": "session.update", "session": {"input_audio_format": "g711_ulaw"}}),
    )
    .await;
    let updated = next_ev(&mut ws, "session.updated").await;
    assert_eq!(updated["session"]["input_audio_format"], "g711_ulaw");

    send_ev(
        &mut ws,
        json!({"type": "input_audio_buffer.append", "audio": b64(&vec![0xFFu8; 2400])}),
    )
    .await;
    send_ev(&mut ws, json!({"type": "input_audio_buffer.commit"})).await;
    let failed = next_ev(&mut ws, "decoded ulaw turn transcription failure").await;
    assert_eq!(
        failed["type"], "input_audio_transcription.failed",
        "the ulaw payload reached the whisper stage as PCM: {failed}"
    );
    let _ = next_ev(&mut ws, "failed-turn error echo").await;

    // The output-buffer clear contract: acked, no server queue.
    send_ev(&mut ws, json!({"type": "output_audio_buffer.clear"})).await;
    let cleared = next_ev(&mut ws, "output cleared").await;
    assert_eq!(cleared["type"], "output_audio_buffer.cleared");

    ws.close(None).await.ok();
}

/// Two seconds of deterministic white noise at ±8000 amplitude. The seed
/// picks one fixed realization: its raw frame RMS (~0.141) clears the
/// 0.85-threshold energy gate on every frame, while the denoised stream
/// (measured mean ~0.065, 0 of 105 frames over the gate) stays below it.
/// rnnoise attenuation is realization-dependent (measured -4..-6.7 dB on
/// broadband noise), so this pin proves the WIRING - the identical bytes
/// flip the detector verdict only when the denoise stage is armed.
fn noise_pcm(secs: usize) -> Vec<u8> {
    let mut state: u32 = 0x1234_5678;
    let mut out = Vec::with_capacity(secs * 48_000);
    for _ in 0..secs * 24_000 {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        // Modulo output is 0..=16_000, so -8000..=8000 always fits i16.
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let v = (((state >> 16) % 16_001) as i32 - 8000) as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[tokio::test]
async fn realtime__noise_reduction__moves_the_vad_verdict_on_identical_noise() {
    let server = support::start(support::config_with_keys()).await;

    // Control: no denoise stage. The same noise must RAISE speech_started -
    // this side fails if the fixture stops clearing the gate raw.
    let mut ws = connect_realtime(&base_port(&server.base), "?model=m1").await;
    let _ = next_ev(&mut ws, "control session.created").await;
    send_ev(
        &mut ws,
        json!({"type": "session.update", "session": {
            "turn_detection": {
                "type": "server_vad", "threshold": 0.85,
                "silence_duration_ms": 200, "prefix_padding_ms": 300,
                "create_response": false,
            },
        }}),
    )
    .await;
    let _ = next_ev(&mut ws, "control session.updated").await;
    send_ev(
        &mut ws,
        json!({"type": "input_audio_buffer.append", "audio": b64(&noise_pcm(2))}),
    )
    .await;
    let started = next_ev(&mut ws, "unarmed noise must raise speech_started").await;
    assert_eq!(started["type"], "input_audio_buffer.speech_started");
    ws.close(None).await.ok();

    // Armed: denoise the identical bytes. No speech_started may be queued -
    // the next frame after commit is the committed turn's own transcription
    // failure.
    let mut ws = connect_realtime(&base_port(&server.base), "?model=m1").await;
    let _ = next_ev(&mut ws, "armed session.created").await;
    send_ev(
        &mut ws,
        json!({"type": "session.update", "session": {
            "input_audio_noise_reduction": {"type": "near_field"},
            "turn_detection": {
                "type": "server_vad", "threshold": 0.85,
                "silence_duration_ms": 200, "prefix_padding_ms": 300,
            },
        }}),
    )
    .await;
    let updated = next_ev(&mut ws, "armed session.updated").await;
    assert_eq!(
        updated["session"]["input_audio_noise_reduction"]["type"],
        "near_field"
    );

    send_ev(
        &mut ws,
        json!({"type": "input_audio_buffer.append", "audio": b64(&noise_pcm(2))}),
    )
    .await;
    send_ev(&mut ws, json!({"type": "input_audio_buffer.commit"})).await;

    let failed = next_ev(&mut ws, "denoised noise turn transcription failure").await;
    assert_eq!(
        failed["type"], "input_audio_transcription.failed",
        "no speech_started may precede the committed turn: {failed}"
    );
    let _ = next_ev(&mut ws, "failed-turn error echo").await;

    send_ev(&mut ws, json!({"type": "input_audio_buffer.clear"})).await;
    let cleared = next_ev(&mut ws, "post-turn cleared").await;
    assert_eq!(cleared["type"], "input_audio_buffer.cleared");

    ws.close(None).await.ok();
}

/// `http://127.0.0.1:PORT` -> `127.0.0.1:PORT` for ws:// URL assembly.
fn base_port(base: &str) -> String {
    base.trim_start_matches("http://").to_string()
}

/// Read events until `response.audio_transcript.done` (deltas pass
/// through); returns the final transcript text.
async fn wait_transcript_done(ws: &mut Ws, what: &str) -> String {
    loop {
        let ev = next_ev(ws, what).await;
        if ev["type"] == "response.audio_transcript.done" {
            return ev["transcript"].as_str().unwrap_or_default().to_string();
        }
        assert_eq!(
            ev["type"], "response.audio_transcript.delta",
            "unexpected event while waiting for the transcript: {ev}"
        );
    }
}

/// After the transcript: audio deltas to `response.audio.done`, or the
/// taught tts failure (piper is absent in this harness - the transcript
/// was already delivered, so both tails are a pass).
async fn expect_audio_or_tts_error(ws: &mut Ws) {
    loop {
        let ev = next_ev(ws, "audio tail").await;
        match ev["type"].as_str().unwrap_or_default() {
            "response.audio.delta" => {}
            "response.audio.done" => return,
            "error" if ev["error"]["type"] == "tts_failed" => return,
            other => panic!("unexpected tail event '{other}': {ev}"),
        }
    }
}

#[tokio::test]
async fn realtime__tool_loop__call_outstanding_output_then_text_answer() {
    let server = support::start_env(support::config_with_keys(), &[("STUB_TOOL_CALL", "1")]).await;
    let mut ws = connect_realtime(&base_port(&server.base), "?model=m1").await;
    let _ = next_ev(&mut ws, "session.created").await;

    // Arm tools + tool_choice; the echo carries the converted chat shape.
    send_ev(
        &mut ws,
        json!({
            "type": "session.update",
            "session": {
                "tools": [{
                    "type": "function",
                    "name": "get_weather",
                    "description": "lookup weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
                }],
                "tool_choice": "auto"
            }
        }),
    )
    .await;
    let updated = next_ev(&mut ws, "session.updated").await;
    assert_eq!(
        updated["session"]["tools"][0]["function"]["name"],
        "get_weather"
    );
    assert_eq!(updated["session"]["tool_choice"], "auto");

    // Typed context + response.create (no audio) drives a continuation
    // turn; the stub answers with a function call.
    send_ev(
        &mut ws,
        json!({
            "type": "conversation.item.create",
            "item": {"type": "message", "role": "user",
                     "content": [{"type": "text", "text": "weather in paris?"}]}
        }),
    )
    .await;
    let item = next_ev(&mut ws, "item.created").await;
    assert_eq!(item["item"]["id"], "item_1");

    send_ev(&mut ws, json!({"type": "response.create"})).await;
    let added = next_ev(&mut ws, "output_item.added").await;
    assert_eq!(added["type"], "response.output_item.added", "{added}");
    assert_eq!(added["item"]["type"], "function_call");
    assert_eq!(added["item"]["name"], "get_weather");
    assert!(
        added["item"]["arguments"]
            .as_str()
            .is_some_and(|a| a.contains("paris")),
        "stub echo should carry its fixed arguments: {added}"
    );
    let call_id = added["item"]["call_id"].as_str().unwrap().to_string();
    assert_ne!(call_id, "");

    let args_done = next_ev(&mut ws, "function_call_arguments.done").await;
    assert_eq!(args_done["type"], "response.function_call_arguments.done");
    assert_eq!(args_done["call_id"].as_str().unwrap(), call_id);
    assert_eq!(args_done["name"], "get_weather");

    let done = next_ev(&mut ws, "response.done").await;
    assert_eq!(done["type"], "response.done");
    let output = done["response"]["output"].as_array().unwrap();
    assert_eq!(output.len(), 1, "one function_call item: {done}");
    assert_eq!(output[0]["type"], "function_call");
    assert_eq!(output[0]["call_id"].as_str().unwrap(), call_id);

    // Continuing before answering is a taught error naming the call.
    send_ev(&mut ws, json!({"type": "response.create"})).await;
    let outstanding = next_ev(&mut ws, "outstanding error").await;
    assert_eq!(outstanding["error"]["type"], "invalid_request");
    assert!(
        outstanding["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains(&call_id)),
        "error should name the outstanding call: {outstanding}"
    );

    // Return the output (JSON value, not a string) and continue: the
    // model now answers in text.
    send_ev(
        &mut ws,
        json!({
            "type": "conversation.item.create",
            "item": {"type": "function_call_output", "call_id": call_id,
                     "output": {"temp_c": 18}}
        }),
    )
    .await;
    let output_item = next_ev(&mut ws, "output item.created").await;
    assert_eq!(output_item["item"]["type"], "function_call_output");

    send_ev(&mut ws, json!({"type": "response.create"})).await;
    let transcript = wait_transcript_done(&mut ws, "continuation transcript").await;
    assert!(
        transcript.contains("stub:"),
        "stub text reply: {transcript}"
    );
    expect_audio_or_tts_error(&mut ws).await;
    // The continuation turn completes: response.done carries the reply.
    let cont_done = next_ev(&mut ws, "continuation response.done").await;
    assert_eq!(cont_done["type"], "response.done");

    ws.close(None).await.ok();
}

/// The full realtime MCP round: session.update `mcp` injects the
/// server's catalog as `mcp__<server>__<tool>`, the stub model calls it,
/// and the GATEWAY executes the call against the live registry and
/// feeds the output back itself - the client observes the call events
/// but never provides an output, and the final transcript reflects the
/// executed tool text ("echoed").
#[tokio::test]
#[cfg(unix)]
async fn realtime__mcp_round__gateway_executes_the_call_and_answers() {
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
    let mut cfg = support::config_with_keys();
    cfg.mcp = vec![McpServer {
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
    }];
    let server = support::start_env(
        cfg,
        &[
            ("STUB_TOOL_CALL", "1"),
            ("STUB_TOOL_CALL_NAME", "mcp__rtstub__echo"),
            ("STUB_REFLECT_TOOL", "1"),
        ],
    )
    .await;
    let mut ws = connect_realtime(&base_port(&server.base), "?model=m1").await;
    let _ = next_ev(&mut ws, "session.created").await;

    // The selector resolves NOW: the injected tool rides the echo.
    send_ev(
        &mut ws,
        json!({"type": "session.update", "session": {"mcp": "rtstub"}}),
    )
    .await;
    let updated = next_ev(&mut ws, "session.updated").await;
    assert_eq!(updated["session"]["mcp"], "rtstub");
    let tools = updated["session"]["tools"].as_array().unwrap();
    assert!(
        tools
            .iter()
            .any(|t| t.pointer("/function/name").and_then(Value::as_str)
                == Some("mcp__rtstub__echo")),
        "injected catalog tool visible in the session echo: {updated}"
    );

    send_ev(
        &mut ws,
        json!({
            "type": "conversation.item.create",
            "item": {"type": "message", "role": "user",
                     "content": [{"type": "text", "text": "use the echo tool"}]}
        }),
    )
    .await;
    let _ = next_ev(&mut ws, "item.created").await;

    // The model calls the MCP tool; the client OBSERVES the call round.
    send_ev(&mut ws, json!({"type": "response.create"})).await;
    let added = next_ev(&mut ws, "output_item.added").await;
    assert_eq!(added["item"]["type"], "function_call");
    assert_eq!(added["item"]["name"], "mcp__rtstub__echo");
    let args_done = next_ev(&mut ws, "function_call_arguments.done").await;
    assert_eq!(args_done["name"], "mcp__rtstub__echo");
    let done = next_ev(&mut ws, "response.done").await;
    assert!(
        done["response"]["output"][0]["name"].as_str() == Some("mcp__rtstub__echo"),
        "the mcp call rides response.done: {done}"
    );

    // The gateway executed the call itself: no outstanding-call error,
    // the next round answers in text reflecting the tool output.
    let transcript = wait_transcript_done(&mut ws, "mcp-reflected transcript").await;
    assert!(
        transcript.contains("echoed"),
        "reflects the executed output: {transcript}"
    );
    expect_audio_or_tts_error(&mut ws).await;
    // The text round's own terminal: response.done with the reply.
    let round_done = next_ev(&mut ws, "mcp round response.done").await;
    assert_eq!(round_done["type"], "response.done");

    // An unknown selector teaches and leaves the session usable.
    send_ev(
        &mut ws,
        json!({"type": "session.update", "session": {"mcp": "nope"}}),
    )
    .await;
    let err = next_ev(&mut ws, "unknown server error").await;
    assert_eq!(err["error"]["type"], "invalid_request");
    assert!(
        err["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("'nope' is not configured")),
        "{err}"
    );

    ws.close(None).await.ok();
    server.state.mcp.shutdown_all().await;
    server.state.sup.shutdown_all().await.unwrap();
}

#[tokio::test]
async fn realtime__session_update_tools__validated_and_echoed() {
    let server = support::start(support::config_with_keys()).await;
    let mut ws = connect_realtime(&base_port(&server.base), "?model=m1").await;
    let created = next_ev(&mut ws, "session.created").await;
    assert_eq!(
        created["session"]["tools"],
        json!([]),
        "birth echo arms no tools"
    );

    // Non-function tools are taught, not dropped.
    send_ev(
        &mut ws,
        json!({"type": "session.update",
               "session": {"tools": [{"type": "custom", "name": "x"}]}}),
    )
    .await;
    let custom = next_ev(&mut ws, "custom tool error").await;
    assert_eq!(custom["error"]["type"], "invalid_request");
    assert!(
        custom["error"]["message"]
            .as_str()
            .unwrap()
            .contains("function")
    );

    // Count ceiling.
    let too_many: Vec<Value> = (0..17)
        .map(|i| json!({"type": "function", "name": format!("t{i}")}))
        .collect();
    send_ev(
        &mut ws,
        json!({"type": "session.update", "session": {"tools": too_many}}),
    )
    .await;
    let ceiling = next_ev(&mut ws, "tool count error").await;
    assert_eq!(ceiling["error"]["type"], "invalid_request");
    assert!(
        ceiling["error"]["message"]
            .as_str()
            .unwrap()
            .contains("ceiling")
    );

    // Serialized-size ceiling.
    send_ev(
        &mut ws,
        json!({"type": "session.update",
               "session": {"tools": [{"type": "function", "name": "t",
                                       "description": "x".repeat(64 * 1024)}]}}),
    )
    .await;
    let huge = next_ev(&mut ws, "tool size error").await;
    assert_eq!(huge["error"]["type"], "invalid_request");
    assert!(huge["error"]["message"].as_str().unwrap().contains("bytes"));

    // tool_choice modes are validated too.
    send_ev(
        &mut ws,
        json!({"type": "session.update", "session": {"tool_choice": "banana"}}),
    )
    .await;
    let choice = next_ev(&mut ws, "tool_choice error").await;
    assert_eq!(choice["error"]["type"], "invalid_request");
    assert!(
        choice["error"]["message"]
            .as_str()
            .unwrap()
            .contains("tool_choice")
    );

    // A valid arm still lands after all the teaching.
    send_ev(
        &mut ws,
        json!({"type": "session.update",
               "session": {"tools": [{"type": "function", "name": "ok"}]}}),
    )
    .await;
    let ok = next_ev(&mut ws, "valid session.updated").await;
    assert_eq!(ok["session"]["tools"][0]["function"]["name"], "ok");

    ws.close(None).await.ok();
}

#[tokio::test]
async fn realtime__text_continuation__response_create_without_audio() {
    // No tools, no STUB_TOOL_CALL: remembered text context alone drives a
    // continuation turn (the response.create empty-buffer relaxation).
    let server = support::start(support::config_with_keys()).await;
    let mut ws = connect_realtime(&base_port(&server.base), "?model=m1").await;
    let _ = next_ev(&mut ws, "session.created").await;

    send_ev(
        &mut ws,
        json!({
            "type": "conversation.item.create",
            "item": {"type": "message", "role": "user",
                     "content": [{"type": "text", "text": "hello there"}]}
        }),
    )
    .await;
    let _ = next_ev(&mut ws, "item.created").await;

    send_ev(&mut ws, json!({"type": "response.create"})).await;
    let transcript = wait_transcript_done(&mut ws, "continuation transcript").await;
    assert!(
        transcript.contains("stub:"),
        "stub text reply: {transcript}"
    );
    expect_audio_or_tts_error(&mut ws).await;

    // A completed text turn is terminal: response.done carries the
    // assistant message even when the TTS stage failed (the transcript
    // was already delivered). Clients can wait on this event alone.
    let done = next_ev(&mut ws, "response.done").await;
    assert_eq!(done["type"], "response.done");
    let text = done["response"]["output"][0]["content"][0]["text"]
        .as_str()
        .unwrap_or_default();
    assert!(
        text.contains("stub:"),
        "response.done carries the reply: {done}"
    );

    ws.close(None).await.ok();
}
