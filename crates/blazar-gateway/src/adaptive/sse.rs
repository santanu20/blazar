//! The `OpenAI` streaming envelope for one adaptive answer (v3 §3): a
//! strategy that needs the complete answer buffers internally, and the
//! finished answer is then delivered as one well-formed SSE stream -
//! the same chunk sequence an engine would have sent. The receipts
//! ride as real response headers, set before the first byte (the
//! answer is already complete when the streaming begins), never inside
//! the chunks.

use serde_json::Value;

/// The terminal sentinel every `OpenAI` stream ends with.
const DONE: &str = "data: [DONE]\n\n";

/// Render one buffered chat completion as the `OpenAI` SSE byte stream:
/// a role chunk, one content chunk per line of the answer, the finish
/// chunk carrying the winner's `finish_reason`, the usage chunk when
/// the caller asked for one through `stream_options.include_usage`,
/// and `[DONE]`. The id, model and created fields echo the buffered
/// answer so the stream names the completion it came from.
pub(crate) fn render(body: &Value, include_usage: bool) -> axum::body::Bytes {
    let id = body
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or("chatcmpl-adaptive");
    let model = body.get("model").and_then(Value::as_str).unwrap_or("");
    let created = body
        .get("created")
        .and_then(Value::as_u64)
        .unwrap_or_default();
    let message = body
        .pointer("/choices/0/message")
        .cloned()
        .unwrap_or_else(|| serde_json::json!({}));
    let finish = body
        .pointer("/choices/0/finish_reason")
        .and_then(Value::as_str)
        .unwrap_or("stop");
    let mut out = String::new();
    // The role frame every engine opens its stream with.
    out.push_str(&chunk_line(
        id,
        model,
        created,
        &serde_json::json!({"role": "assistant"}),
        None,
    ));
    // Preserved reasoning text precedes the content the way engines
    // deliver it.
    if let Some(reasoning) = message.get("reasoning_content").and_then(Value::as_str) {
        out.push_str(&chunk_line(
            id,
            model,
            created,
            &serde_json::json!({"reasoning_content": reasoning}),
            None,
        ));
    }
    // One chunk per line keeps newlines byte-faithful while the stream
    // is still growing.
    for line in content_lines(message.get("content")) {
        out.push_str(&chunk_line(
            id,
            model,
            created,
            &serde_json::json!({"content": line}),
            None,
        ));
    }
    // A tool-call handoff rides as one indexed delta per call, so a
    // client's accumulator slots them without a preamble.
    if let Some(calls) = message.get("tool_calls").and_then(Value::as_array) {
        for (index, call) in calls.iter().enumerate() {
            let mut delta = call.clone();
            delta["index"] = Value::from(u64::try_from(index).unwrap_or(0));
            out.push_str(&chunk_line(
                id,
                model,
                created,
                &serde_json::json!({"tool_calls": [delta]}),
                None,
            ));
        }
    }
    out.push_str(&chunk_line(
        id,
        model,
        created,
        &serde_json::json!({}),
        Some(finish),
    ));
    // The usage chunk is protocol-optional and the controller's summed
    // usage may legitimately be absent (no round reported one); the
    // stream never invents numbers.
    if include_usage && body.get("usage").is_some_and(Value::is_object) {
        out.push_str(&usage_line(
            id,
            model,
            created,
            body.get("usage").unwrap_or(&Value::Null),
        ));
    }
    out.push_str(DONE);
    axum::body::Bytes::from(out)
}

/// The identity of a live stream: the id, model and created fields the
/// client has already seen, so a tail rendered later continues the same
/// completion instead of starting a new one.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct StreamIdentity<'a> {
    pub(crate) id: Option<&'a str>,
    pub(crate) model: Option<&'a str>,
    pub(crate) created: Option<u64>,
}

/// Render the tail of a repaired stream: the content chunks, the finish
/// chunk, the usage chunk and `[DONE]`, with no role frame - the first
/// attempt's stream already opened the turn, so the repair continues it
/// rather than starting a new one. Byte-compatible with [`render`] from
/// the first content frame onward. The stream's own identity wins over
/// the repair round's: the client is mid-completion, and a tail that
/// suddenly names another completion id breaks client-side accumulation.
pub(crate) fn render_tail(
    body: &Value,
    stream: StreamIdentity<'_>,
    include_usage: bool,
) -> axum::body::Bytes {
    let id = stream
        .id
        .or_else(|| body.get("id").and_then(Value::as_str))
        .unwrap_or("chatcmpl-adaptive");
    let model = stream
        .model
        .or_else(|| body.get("model").and_then(Value::as_str))
        .unwrap_or("");
    let created = stream
        .created
        .or_else(|| body.get("created").and_then(Value::as_u64))
        .unwrap_or_default();
    let message = body
        .pointer("/choices/0/message")
        .cloned()
        .unwrap_or_else(|| serde_json::json!({}));
    let finish = body
        .pointer("/choices/0/finish_reason")
        .and_then(Value::as_str)
        .unwrap_or("stop");
    let mut out = String::new();
    // No role frame: the held stream already delivered one.
    if let Some(reasoning) = message.get("reasoning_content").and_then(Value::as_str) {
        out.push_str(&chunk_line(
            id,
            model,
            created,
            &serde_json::json!({"reasoning_content": reasoning}),
            None,
        ));
    }
    for line in content_lines(message.get("content")) {
        out.push_str(&chunk_line(
            id,
            model,
            created,
            &serde_json::json!({"content": line}),
            None,
        ));
    }
    if let Some(calls) = message.get("tool_calls").and_then(Value::as_array) {
        for (index, call) in calls.iter().enumerate() {
            let mut delta = call.clone();
            delta["index"] = Value::from(u64::try_from(index).unwrap_or(0));
            out.push_str(&chunk_line(
                id,
                model,
                created,
                &serde_json::json!({"tool_calls": [delta]}),
                None,
            ));
        }
    }
    out.push_str(&chunk_line(
        id,
        model,
        created,
        &serde_json::json!({}),
        Some(finish),
    ));
    if include_usage && body.get("usage").is_some_and(Value::is_object) {
        out.push_str(&usage_line(
            id,
            model,
            created,
            body.get("usage").unwrap_or(&Value::Null),
        ));
    }
    out.push_str(DONE);
    axum::body::Bytes::from(out)
}

/// Close a stream that was cut before its engine finished it: one frame
/// carrying the finish reason, then `[DONE]`, under the stream's own
/// identity. No usage frame rides along - the cut attempt never
/// reported one, and the stream never invents numbers.
pub(crate) fn render_close(stream: StreamIdentity<'_>, finish: &str) -> axum::body::Bytes {
    let id = stream.id.unwrap_or("chatcmpl-adaptive");
    let model = stream.model.unwrap_or("");
    let created = stream.created.unwrap_or_default();
    let mut out = chunk_line(id, model, created, &serde_json::json!({}), Some(finish));
    out.push_str(DONE);
    axum::body::Bytes::from(out)
}

/// Re-render one buffered adaptive response as the `OpenAI` SSE stream
/// the caller asked for: status and headers are kept - the receipts
/// were already stamped, before the first byte - and the body is
/// swapped for the rendered stream. A non-2xx status or a body that is
/// not JSON passes through untouched: an error is an error before any
/// stream byte exists, and an unparseable 200 has nothing honest to
/// stream (its receipt already says `invalid_response`).
pub(crate) async fn as_stream(
    response: axum::response::Response,
    include_usage: bool,
) -> axum::response::Response {
    let (parts, body) = response.into_parts();
    let bytes =
        match axum::body::to_bytes(body, super::transport::MAX_ADAPTIVE_RESPONSE_BYTES).await {
            Ok(bytes) => bytes,
            Err(error) => {
                return super::error(
                    axum::http::StatusCode::BAD_GATEWAY,
                    "the adaptive answer could not be read back for streaming",
                    &format!("stage=render: {error}"),
                );
            }
        };
    if !parts.status.is_success() {
        // An error is an error before any stream byte exists: the
        // buffered status, headers and body stand exactly as they
        // were.
        return axum::http::Response::from_parts(parts, axum::body::Body::from(bytes));
    }
    match serde_json::from_slice::<Value>(&bytes) {
        Ok(body) => rebuild(parts, render(&body, include_usage)),
        // An unparseable 200 has nothing honest to stream; its receipt
        // already says `invalid_response`.
        Err(_) => axum::http::Response::from_parts(parts, axum::body::Body::from(bytes)),
    }
}

/// Reassemble the response around the swapped body: SSE framing
/// replaces the buffered content type, and a stale content length
/// would lie about the new body.
fn rebuild(
    mut parts: axum::http::response::Parts,
    body: axum::body::Bytes,
) -> axum::response::Response {
    parts.headers.remove(axum::http::header::CONTENT_LENGTH);
    parts.headers.remove(axum::http::header::CONTENT_TYPE);
    parts.headers.insert(
        axum::http::header::CONTENT_TYPE,
        "text/event-stream"
            .parse()
            .expect("the SSE content type is a constant, valid header value"),
    );
    parts.headers.insert(
        axum::http::header::CACHE_CONTROL,
        "no-cache"
            .parse()
            .expect("the no-cache directive is a constant, valid header value"),
    );
    axum::http::Response::from_parts(parts, axum::body::Body::from(body))
}

/// One `data:` frame carrying a choice delta, with the finish reason
/// left null until the terminal frame.
fn chunk_line(id: &str, model: &str, created: u64, delta: &Value, finish: Option<&str>) -> String {
    let payload = serde_json::json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    });
    format!("data: {payload}\n\n")
}

/// The usage-only frame: empty choices, the summed usage.
fn usage_line(id: &str, model: &str, created: u64, usage: &Value) -> String {
    let payload = serde_json::json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [],
        "usage": usage,
    });
    format!("data: {payload}\n\n")
}

/// The answer text as one string per line, newline kept with its line;
/// an empty answer yields no content chunks at all.
fn content_lines(content: Option<&Value>) -> Vec<String> {
    let Some(text) = content.and_then(Value::as_str) else {
        return Vec::new();
    };
    if text.is_empty() {
        return Vec::new();
    }
    text.split_inclusive('\n').map(str::to_string).collect()
}

#[cfg(test)]
mod tests {
    #![allow(non_snake_case)] // suite convention: unit__scenario__expected

    use super::*;
    use serde_json::json;

    fn completion(content: &str) -> Value {
        json!({
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 7,
            "model": "m1",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        })
    }

    fn frames(bytes: &axum::body::Bytes) -> Vec<String> {
        let text = String::from_utf8(bytes.to_vec()).expect("the stream is UTF-8");
        text.split("\n\n")
            .filter(|frame| !frame.is_empty())
            .filter_map(|frame| frame.strip_prefix("data: "))
            .map(str::to_string)
            .collect()
    }

    #[test]
    fn unit__render__streams_role_content_finish_usage_then_done() {
        let rendered = frames(&render(&completion("one line"), true));
        assert_eq!(rendered.len(), 5, "{rendered:?}");
        let role: Value = serde_json::from_str(&rendered[0]).expect("role frame is JSON");
        assert_eq!(role["object"], json!("chat.completion.chunk"));
        assert_eq!(role["model"], json!("m1"));
        assert_eq!(role["choices"][0]["delta"]["role"], json!("assistant"));
        assert_eq!(role["choices"][0]["finish_reason"], serde_json::Value::Null);
        let content: Value = serde_json::from_str(&rendered[1]).expect("content frame is JSON");
        assert_eq!(content["choices"][0]["delta"]["content"], json!("one line"));
        let finish: Value = serde_json::from_str(&rendered[2]).expect("finish frame is JSON");
        assert_eq!(finish["choices"][0]["delta"], json!({}));
        assert_eq!(finish["choices"][0]["finish_reason"], json!("stop"));
        let usage: Value = serde_json::from_str(&rendered[3]).expect("usage frame is JSON");
        assert_eq!(usage["choices"], json!([]));
        assert_eq!(usage["usage"]["total_tokens"], json!(5));
        assert_eq!(rendered[4], "[DONE]");
    }

    #[test]
    fn unit__render__the_usage_frame_only_when_asked_for() {
        assert_eq!(frames(&render(&completion("x"), false)).len(), 4);
        // Asking without any usage in the body invents nothing either.
        let mut bare = completion("x");
        bare.as_object_mut().expect("object").remove("usage");
        assert_eq!(frames(&render(&bare, true)).len(), 4);
    }

    #[test]
    fn unit__render__multiline_content_keeps_every_newline() {
        let rendered = frames(&render(&completion("alpha\nbeta\n"), false));
        let joined: String = rendered[1..3]
            .iter()
            .map(|frame| {
                serde_json::from_str::<Value>(frame)
                    .expect("content frame is JSON")["choices"][0]["delta"]["content"]
                    .as_str()
                    .expect("text")
                    .to_string()
            })
            .collect();
        assert_eq!(joined, "alpha\nbeta\n");
        // An empty answer streams no content chunk at all.
        assert_eq!(frames(&render(&completion(""), false)).len(), 3);
    }

    #[test]
    fn unit__render__echoes_the_winners_identity_and_finish_reason() {
        let mut body = completion("{\"city\": \"Oslo\"}");
        body["id"] = json!("chatcmpl-winner");
        body["created"] = json!(42);
        body["choices"][0]["finish_reason"] = json!("length");
        let rendered = frames(&render(&body, false));
        let first: Value = serde_json::from_str(&rendered[0]).expect("frame is JSON");
        assert_eq!(first["id"], json!("chatcmpl-winner"));
        assert_eq!(first["created"], json!(42));
        let finish: Value = serde_json::from_str(&rendered[2]).expect("frame is JSON");
        assert_eq!(finish["choices"][0]["finish_reason"], json!("length"));
    }

    #[test]
    fn unit__render__streams_a_tool_call_handoff_and_reasoning() {
        let mut body = completion("");
        body["choices"][0]["message"] = json!({
            "role": "assistant",
            "content": "",
            "reasoning_content": "thinking it through",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
            ],
        });
        body["choices"][0]["finish_reason"] = json!("tool_calls");
        let rendered = frames(&render(&body, false));
        assert_eq!(rendered.len(), 5, "{rendered:?}");
        let reasoning: Value = serde_json::from_str(&rendered[1]).expect("frame is JSON");
        assert_eq!(
            reasoning["choices"][0]["delta"]["reasoning_content"],
            json!("thinking it through")
        );
        let tool_call: Value = serde_json::from_str(&rendered[2]).expect("frame is JSON");
        assert_eq!(
            tool_call["choices"][0]["delta"]["tool_calls"][0]["index"],
            json!(0)
        );
        assert_eq!(
            tool_call["choices"][0]["delta"]["tool_calls"][0]["function"]["name"],
            json!("lookup")
        );
        let finish: Value = serde_json::from_str(&rendered[3]).expect("frame is JSON");
        assert_eq!(finish["choices"][0]["finish_reason"], json!("tool_calls"));
    }

    #[test]
    fn unit__render_tail__continues_the_live_stream_identity() {
        let mut body = completion("the answer");
        body["id"] = json!("chatcmpl-repair");
        body["created"] = json!(99);
        let stream = StreamIdentity {
            id: Some("chatcmpl-first"),
            model: Some("m-first"),
            created: Some(11),
        };
        // The body carries a usage block, so the usage chunk is the third frame.
        let rendered = frames(&render_tail(&body, stream, true));
        assert_eq!(rendered.len(), 4, "{rendered:?}");
        let (done, chunks) = rendered.split_last().expect("the tail is not empty");
        assert_eq!(done, "[DONE]");
        for frame in chunks {
            let parsed: Value = serde_json::from_str(frame).expect("frame is JSON");
            assert_eq!(parsed["id"], json!("chatcmpl-first"));
            assert_eq!(parsed["model"], json!("m-first"));
            assert_eq!(parsed["created"], json!(11));
        }
        // Without a live identity the repair round's own fields stand in.
        let fallback = frames(&render_tail(&body, StreamIdentity::default(), false));
        let first: Value = serde_json::from_str(&fallback[0]).expect("frame is JSON");
        assert_eq!(first["id"], json!("chatcmpl-repair"));
        assert_eq!(first["created"], json!(99));
    }

    #[test]
    fn unit__render_close__finishes_under_the_stream_identity_without_usage() {
        let stream = StreamIdentity {
            id: Some("chatcmpl-cut"),
            model: Some("m1"),
            created: Some(5),
        };
        let rendered = frames(&render_close(stream, "length"));
        assert_eq!(rendered.len(), 2, "{rendered:?}");
        let finish: Value = serde_json::from_str(&rendered[0]).expect("frame is JSON");
        assert_eq!(finish["id"], json!("chatcmpl-cut"));
        assert_eq!(finish["choices"][0]["delta"], json!({}));
        assert_eq!(finish["choices"][0]["finish_reason"], json!("length"));
        assert!(finish.get("usage").is_none());
        assert_eq!(rendered[1], "[DONE]");
    }

    #[tokio::test]
    async fn unit__as_stream__swaps_a_buffered_answer_and_keeps_headers() {
        let response = axum::http::Response::builder()
            .status(200)
            .header("content-type", "application/json")
            .header("x-blazar-adaptive-result", "mode=deep stop=consensus")
            .body(axum::body::Body::from(
                serde_json::to_vec(&completion("streamed")).expect("serializes"),
            ))
            .expect("constant headers are valid");
        let swapped = as_stream(response, true).await;
        assert_eq!(swapped.status(), axum::http::StatusCode::OK);
        let content_type = swapped
            .headers()
            .get("content-type")
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default();
        assert_eq!(content_type, "text/event-stream");
        assert!(
            swapped
                .headers()
                .get("x-blazar-adaptive-result")
                .is_some_and(|value| value == "mode=deep stop=consensus")
        );
        let bytes = axum::body::to_bytes(swapped.into_body(), 65536)
            .await
            .expect("stream body reads");
        let text = String::from_utf8(bytes.to_vec()).expect("UTF-8");
        assert!(text.ends_with("data: [DONE]\n\n"));
        assert!(!text.contains("mode=deep"), "receipts never ride in chunks");
    }

    #[tokio::test]
    async fn unit__as_stream__an_error_response_passes_through_unchanged() {
        let body = axum::body::Bytes::from_static(br#"{"error":{"message":"upstream down"}}"#);
        let response = axum::http::Response::builder()
            .status(502)
            .header("content-type", "application/json")
            .body(axum::body::Body::from(body.clone()))
            .expect("constant headers are valid");
        let passed = as_stream(response, true).await;
        assert_eq!(passed.status(), axum::http::StatusCode::BAD_GATEWAY);
        let content_type = passed
            .headers()
            .get("content-type")
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default();
        assert_eq!(content_type, "application/json");
        let bytes = axum::body::to_bytes(passed.into_body(), 65536)
            .await
            .expect("body reads");
        assert_eq!(bytes, body);
    }
}
