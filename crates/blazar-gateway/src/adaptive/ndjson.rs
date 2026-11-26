//! The ollama streaming envelope for one adaptive answer (v3 §3, the
//! ollama lane): a strategy that needs the complete answer buffers
//! internally, and the finished answer is then delivered as one
//! well-formed NDJSON stream - the same line sequence an engine would
//! have sent. The receipts ride as real response headers, set before
//! the first byte (the answer is already complete when the streaming
//! begins), never inside the lines.

use serde_json::Value;

use crate::translate as tr;

/// Render one buffered chat completion as the ollama NDJSON byte
/// stream: one line per line of the answer (the message shape is the
/// translator's, so tool calls arrive in the ollama dialect with parsed
/// arguments and reasoning rides the `thinking` field), then the final
/// line carrying the winner's `finish_reason`, the controller's summed
/// usage and the gateway-measured wall.
pub(crate) fn render(model: &str, body: &Value, total_ns: Option<u64>) -> axum::body::Bytes {
    // The buffered ollama response carries the message in the
    // translator's shape (tool calls dialect-correct, reasoning mapped,
    // counts from the summed usage), so the stream re-uses it instead
    // of re-deriving each field.
    let ollama = tr::openai_chat_to_ollama(model, body);
    let message = ollama
        .get("message")
        .cloned()
        .unwrap_or_else(|| serde_json::json!({"role": "assistant", "content": ""}));
    let mut out = String::new();
    // Reasoning precedes the content the way engines deliver it.
    if let Some(thinking) = message.get("thinking").and_then(Value::as_str)
        && !thinking.is_empty()
    {
        out.push_str(&line(&serde_json::json!({
            "model": model,
            "created_at": tr::iso_now(),
            "message": {"role": "assistant", "thinking": thinking},
            "done": false,
        })));
    }
    // One line per line keeps newlines byte-faithful while the stream is
    // still growing; an empty answer streams no content line at all.
    if let Some(text) = message.get("content").and_then(Value::as_str) {
        for text in text.split_inclusive('\n') {
            if text.is_empty() {
                continue;
            }
            out.push_str(&line(&serde_json::json!({
                "model": model,
                "created_at": tr::iso_now(),
                "message": {"role": "assistant", "content": text},
                "done": false,
            })));
        }
    }
    // A tool-call handoff rides as one line with every complete call -
    // the dialect ollama-native streams emit and clients replay.
    if let Some(calls) = message.get("tool_calls").and_then(Value::as_array)
        && !calls.is_empty()
    {
        out.push_str(&line(&serde_json::json!({
            "model": model,
            "created_at": tr::iso_now(),
            "message": {"role": "assistant", "tool_calls": calls},
            "done": false,
        })));
    }
    let finish = body
        .pointer("/choices/0/finish_reason")
        .and_then(Value::as_str);
    let final_chunk = tr::ollama_final_chunk(model, body.get("usage"), finish, None, total_ns);
    out.push_str(&line(&final_chunk));
    axum::body::Bytes::from(out)
}

/// One NDJSON frame: the JSON value plus its newline.
fn line(value: &Value) -> String {
    let mut out = value.to_string();
    out.push('\n');
    out
}

/// Re-render one buffered adaptive answer as the ollama NDJSON stream
/// the caller asked for: status and headers are kept - the receipts
/// were already stamped, before the first byte - and the body is
/// swapped for the rendered stream. A non-2xx status or a body that is
/// not JSON passes through untouched: an error is an error before any
/// stream byte exists, and an unparseable 200 has nothing honest to
/// stream (its receipt already says `invalid_response`).
pub(crate) async fn as_ndjson(
    child: reqwest::Response,
    model: &str,
    began: std::time::Instant,
) -> axum::response::Response {
    let status = child.status();
    let headers = child.headers().clone();
    let bytes = match child.bytes().await {
        Ok(bytes) => bytes,
        Err(error) => {
            return super::error(
                axum::http::StatusCode::BAD_GATEWAY,
                "the adaptive answer could not be read back for streaming",
                &format!("stage=render: {error}"),
            );
        }
    };
    let rendered = if status.is_success() {
        serde_json::from_slice::<Value>(&bytes).ok().map(|body| {
            let total_ns = u64::try_from(began.elapsed().as_nanos()).unwrap_or(u64::MAX);
            render(model, &body, Some(total_ns))
        })
    } else {
        None
    };
    let mut builder = axum::http::Response::builder().status(
        axum::http::StatusCode::from_u16(status.as_u16())
            .unwrap_or(axum::http::StatusCode::BAD_GATEWAY),
    );
    for (name, value) in &headers {
        // A stale content length would lie about the swapped body, and
        // the buffered content type is replaced by the stream's.
        if name == reqwest::header::CONTENT_LENGTH || name == reqwest::header::CONTENT_TYPE {
            continue;
        }
        builder = builder.header(name, value);
    }
    match rendered {
        Some(body) => builder
            .header("content-type", "application/x-ndjson")
            .body(axum::body::Body::from(body)),
        None => builder
            .header("content-type", "application/json")
            .body(axum::body::Body::from(bytes)),
    }
    .unwrap_or_else(|_| {
        // Constant status and content-type values: unreachable barring a
        // header-value bug, which would fail for every request.
        axum::response::Response::new(axum::body::Body::empty())
    })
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
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        })
    }

    fn frames(bytes: &axum::body::Bytes) -> Vec<Value> {
        String::from_utf8(bytes.to_vec())
            .expect("the stream is UTF-8")
            .lines()
            .filter(|line| !line.is_empty())
            .map(|line| serde_json::from_str(line).expect("every line is JSON"))
            .collect()
    }

    #[test]
    fn unit__render__streams_content_lines_then_the_final_counts() {
        let rendered = frames(&render("m1", &completion("60 minutes"), Some(1_500)));
        assert_eq!(rendered.len(), 2, "{rendered:?}");
        assert_eq!(rendered[0]["model"], json!("m1"));
        assert_eq!(rendered[0]["done"], json!(false));
        assert_eq!(rendered[0]["message"]["role"], json!("assistant"));
        assert_eq!(rendered[0]["message"]["content"], json!("60 minutes"));
        let final_line = &rendered[1];
        assert_eq!(final_line["done"], json!(true));
        assert_eq!(final_line["done_reason"], json!("stop"));
        assert_eq!(final_line["prompt_eval_count"], json!(10));
        assert_eq!(final_line["eval_count"], json!(5));
        assert_eq!(final_line["total_duration"], json!(1_500));
    }

    #[test]
    fn unit__render__multiline_content_keeps_every_newline() {
        let rendered = frames(&render("m1", &completion("alpha\nbeta\n"), None));
        let joined: String = rendered[..2]
            .iter()
            .map(|frame| frame["message"]["content"].as_str().unwrap_or_default())
            .collect();
        assert_eq!(joined, "alpha\nbeta\n");
        // An empty answer streams no content line: only the final one.
        assert_eq!(frames(&render("m1", &completion(""), None)).len(), 1);
    }

    #[test]
    fn unit__render__streams_thinking_then_a_tool_call_handoff() {
        let mut body = completion("");
        body["choices"][0]["message"] = json!({
            "role": "assistant",
            "content": "",
            "reasoning_content": "thinking it through",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{\"q\": 1}"}}
            ],
        });
        body["choices"][0]["finish_reason"] = json!("tool_calls");
        let rendered = frames(&render("m1", &body, None));
        assert_eq!(rendered.len(), 3, "{rendered:?}");
        assert_eq!(
            rendered[0]["message"]["thinking"],
            json!("thinking it through")
        );
        let call = &rendered[1]["message"]["tool_calls"][0];
        assert_eq!(call["function"]["name"], json!("lookup"));
        assert_eq!(
            call["function"]["arguments"],
            json!({"q": 1}),
            "arguments arrive parsed, the ollama dialect"
        );
        assert_eq!(rendered[2]["done_reason"], json!("tool_calls"));
    }

    #[tokio::test]
    async fn unit__as_ndjson__swaps_a_buffered_answer_and_keeps_the_receipts() {
        // `as_ndjson` consumes the controller's child response, whose
        // buffered body is `Bytes` (see `transport::rebuild_response`)
        // - the only shape `reqwest::Response` builds from.
        let http_response = axum::http::Response::builder()
            .status(200)
            .header("content-type", "application/json")
            .header("x-blazar-adaptive-result", "mode=deep stop=consensus")
            .body(axum::body::Bytes::from(
                serde_json::to_vec(&completion("streamed")).expect("serializes"),
            ))
            .expect("constant headers are valid");
        let swapped = as_ndjson(
            reqwest::Response::from(http_response),
            "m1",
            std::time::Instant::now(),
        )
        .await;
        assert_eq!(swapped.status(), axum::http::StatusCode::OK);
        let content_type = swapped
            .headers()
            .get("content-type")
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default();
        assert_eq!(content_type, "application/x-ndjson");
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
        assert!(
            text.ends_with("}\n"),
            "every line is newline-terminated: {text}"
        );
        assert!(!text.contains("mode=deep"), "receipts never ride in lines");
    }

    #[tokio::test]
    async fn unit__as_ndjson__an_error_response_passes_through_unchanged() {
        let body = axum::body::Bytes::from_static(br#"{"error":"upstream down"}"#);
        let http_response = axum::http::Response::builder()
            .status(502)
            .header("content-type", "application/json")
            .body(body.clone())
            .expect("constant headers are valid");
        let passed = as_ndjson(
            reqwest::Response::from(http_response),
            "m1",
            std::time::Instant::now(),
        )
        .await;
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
