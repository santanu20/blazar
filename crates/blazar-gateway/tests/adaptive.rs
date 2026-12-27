//! End-to-end coverage for the adaptive controller on the `OpenAI`
//! chat lane: a scripted OpenAI-compatible remote for the remote lane,
//! the stub engine for the local lane, and verifier/PRM stubs for the
//! trusted checks. Every scenario pins the receipt vocabulary the
//! controller owns (stops, selection, agreement) and the call counts
//! the budget allowed.

#![allow(non_snake_case)] // suite convention: e2e__scenario__expected

mod support;

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use support::{client, config_with_keys, start, start_env, with_remote};

/// One scripted reply: a status line and a JSON body. `park` models an
/// upstream that accepts the request and never answers, so a
/// deadline-bounded caller times out first. `hold_open` models a stream
/// that delivers its frames and then stalls: the body stays open for the
/// given time and closes without a terminal frame afterwards.
#[derive(Clone)]
struct Reply {
    status: &'static str,
    body: String,
    park: Option<Duration>,
    hold_open: Option<Duration>,
    /// An answer that quotes the tool result the model was just given.
    quote_tool_result: Option<&'static str>,
}

impl Reply {
    fn completion(content: &str) -> Self {
        Self {
            status: "200 OK",
            body: json!({
                "id": "chatcmpl-scripted",
                "object": "chat.completion",
                "created": 1,
                "model": "m1",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "logprobs": null,
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
            })
            .to_string(),
            park: None,
            hold_open: None,
            quote_tool_result: None,
        }
    }

    /// A reply that answers `answer` and backs it with the first line of
    /// the last tool result in the request, as a model that grounds its
    /// answer does. The body is written when the request arrives.
    fn quoting_tool_result(answer: &'static str) -> Self {
        Self {
            quote_tool_result: Some(answer),
            ..Self::completion("")
        }
    }
    fn json(status: &'static str, body: String) -> Self {
        Self {
            status,
            body,
            park: None,
            hold_open: None,
            quote_tool_result: None,
        }
    }

    /// A completion whose reasoning used up the whole token budget: no
    /// answer, `finish_reason: length`.
    fn exhausted(reasoning: &str) -> Self {
        Self {
            status: "200 OK",
            body: json!({
                "id": "chatcmpl-scripted",
                "object": "chat.completion",
                "created": 1,
                "model": "m1",
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": reasoning
                    },
                    "logprobs": null,
                    "finish_reason": "length"
                }],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
            })
            .to_string(),
            park: None,
            hold_open: None,
            quote_tool_result: None,
        }
    }

    /// An answer the token limit cut short, but that still says something.
    fn cut_off(content: &str) -> Self {
        Self {
            status: "200 OK",
            body: json!({
                "id": "chatcmpl-scripted",
                "object": "chat.completion",
                "created": 1,
                "model": "m1",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "logprobs": null,
                    "finish_reason": "length"
                }],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
            })
            .to_string(),
            park: None,
            hold_open: None,
            quote_tool_result: None,
        }
    }

    /// A buffered completion from a thinking model: the message carries
    /// its reasoning beside the answer.
    fn thinking_completion(reasoning: &str, content: &str) -> Self {
        Self {
            status: "200 OK",
            body: json!({
                "id": "chatcmpl-scripted",
                "object": "chat.completion",
                "created": 1,
                "model": "m1",
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": content,
                        "reasoning_content": reasoning
                    },
                    "logprobs": null,
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
            })
            .to_string(),
            park: None,
            hold_open: None,
            quote_tool_result: None,
        }
    }

    /// A streamed completion from a thinking model that reasons, then
    /// answers, then stops cleanly: a healthy first attempt.
    fn thinking_stream(reasoning: &str, content: &str) -> Self {
        let frame = |delta: &str, finish: &str| {
            format!(
                "{{\"id\":\"chatcmpl-scripted\",\"object\":\"chat.completion.chunk\",\
                 \"created\":1,\"model\":\"m1\",\"choices\":[{{\"index\":0,\
                 \"delta\":{delta},\"finish_reason\":{finish}}}]}}"
            )
        };
        Self {
            status: "200 OK",
            body: format!(
                "data: {}\n\ndata: {}\n\ndata: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
                frame("{\"role\":\"assistant\"}", "null"),
                frame(&json!({"reasoning_content": reasoning}).to_string(), "null"),
                frame(&json!({"content": content}).to_string(), "null"),
                frame("{}", "\"stop\""),
            ),
            park: None,
            hold_open: None,
            quote_tool_result: None,
        }
    }

    /// An upstream that never answers: the connection parks far beyond
    /// any deadline the test sets.
    fn parked() -> Self {
        Self {
            status: "200 OK",
            body: String::new(),
            park: Some(Duration::from_secs(3600)),
            hold_open: None,
            quote_tool_result: None,
        }
    }

    /// A stream of the given deltas: the turn opens, every delta follows
    /// in its own frame, and the stream ends with the given finish reason
    /// or - without one - stalls before any terminal frame, for `hold`.
    fn stream_of(deltas: &[Value], finish: Option<&str>, hold: Option<Duration>) -> Self {
        let frame = |delta: &str, finish: &str| {
            format!(
                "{{\"id\":\"chatcmpl-scripted\",\"object\":\"chat.completion.chunk\",\
                 \"created\":1,\"model\":\"m1\",\"choices\":[{{\"index\":0,\
                 \"delta\":{delta},\"finish_reason\":{finish}}}]}}"
            )
        };
        let mut body = format!("data: {}\n\n", frame("{\"role\":\"assistant\"}", "null"));
        for delta in deltas {
            let delta = frame(&delta.to_string(), "null");
            body.push_str("data: ");
            body.push_str(&delta);
            body.push_str("\n\n");
        }
        if let Some(finish) = finish {
            body.push_str("data: ");
            body.push_str(&frame("{}", &json!(finish).to_string()));
            body.push_str("\n\ndata: [DONE]\n\n");
        }
        Self {
            status: "200 OK",
            body,
            park: None,
            hold_open: hold,
            quote_tool_result: None,
        }
    }

    /// A rambling streaming reply: the model opens the turn, thinks out
    /// loud, and is cut off by the token limit without ever answering -
    /// the streaming twin of the empty finish=length completion. The
    /// gateway's tail recovery must hold this stream's terminal frames
    /// and repair the non-answer.
    fn rambling_stream() -> Self {
        let frame = |delta: &str, finish: &str| {
            format!(
                "{{\"id\":\"chatcmpl-scripted\",\"object\":\"chat.completion.chunk\",\
                 \"created\":1,\"model\":\"m1\",\"choices\":[{{\"index\":0,\
                 \"delta\":{delta},\"finish_reason\":{finish}}}]}}"
            )
        };
        Self {
            status: "200 OK",
            body: format!(
                "data: {}\n\ndata: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
                frame("{\"role\":\"assistant\"}", "null"),
                frame(
                    "{\"reasoning_content\":\"let me think about this at length\"}",
                    "null"
                ),
                frame("{}", "\"length\""),
            ),
            park: None,
            hold_open: None,
            quote_tool_result: None,
        }
    }

    /// A stream that showed part of an answer and then ran out of tokens:
    /// what the caller saw is rendered, so the tail is not repairable.
    fn truncated_stream(shown: &str) -> Self {
        let frame = |delta: &str, finish: &str| {
            format!(
                "{{\"id\":\"chatcmpl-scripted\",\"object\":\"chat.completion.chunk\",\
                 \"created\":1,\"model\":\"m1\",\"choices\":[{{\"index\":0,\
                 \"delta\":{delta},\"finish_reason\":{finish}}}]}}"
            )
        };
        Self {
            status: "200 OK",
            body: format!(
                "data: {}\n\ndata: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
                frame("{\"role\":\"assistant\"}", "null"),
                frame(&json!({"content": shown}).to_string(), "null"),
                frame("{}", "\"length\""),
            ),
            park: None,
            hold_open: None,
            quote_tool_result: None,
        }
    }
}

/// A scripted OpenAI-compatible (or evaluator) HTTP server: every POST
/// is answered with `script[i]` (the last entry repeats), every GET
/// with a model listing, and every request body is recorded.
struct ScriptedHttp {
    base: String,
    addr: SocketAddr,
    requests: Arc<Mutex<Vec<Value>>>,
    stop: Arc<AtomicBool>,
}

impl ScriptedHttp {
    fn calls(&self) -> usize {
        self.requests.lock().unwrap().len()
    }

    fn request(&self, index: usize) -> Value {
        self.requests.lock().unwrap()[index].clone()
    }
}

impl Drop for ScriptedHttp {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        // Wake the accept loop so it observes the flag and exits.
        let _ = TcpStream::connect(self.addr);
    }
}

fn serve_scripted(
    listener: &TcpListener,
    script: &Arc<Vec<Reply>>,
    requests: &Arc<Mutex<Vec<Value>>>,
    stop: &Arc<AtomicBool>,
) {
    for stream in listener.incoming() {
        if stop.load(Ordering::SeqCst) {
            return;
        }
        let Ok(stream) = stream else { continue };
        let script = Arc::clone(script);
        let requests = Arc::clone(requests);
        std::thread::spawn(move || {
            if let Err(error) = serve_scripted_connection(stream, &script, &requests) {
                eprintln!("scripted server connection error: {error}");
            }
        });
    }
}

fn serve_scripted_connection(
    stream: TcpStream,
    script: &[Reply],
    requests: &Arc<Mutex<Vec<Value>>>,
) -> std::io::Result<()> {
    let mut writer = stream.try_clone()?;
    let mut reader = BufReader::new(stream);
    loop {
        let mut request_line = String::new();
        if reader.read_line(&mut request_line)? == 0 {
            return Ok(());
        }
        let mut content_length = 0_usize;
        loop {
            let mut header_line = String::new();
            if reader.read_line(&mut header_line)? == 0 {
                return Ok(());
            }
            let header_line = header_line.trim_end();
            if header_line.is_empty() {
                break;
            }
            if let Some((name, value)) = header_line.split_once(':')
                && name.trim().eq_ignore_ascii_case("content-length")
            {
                content_length = value.trim().parse().unwrap_or(0);
            }
        }
        let mut body = vec![0_u8; content_length];
        reader.read_exact(&mut body)?;
        let mut parts = request_line.split_whitespace();
        let method = parts.next().unwrap_or("").to_string();
        let path = parts.next().unwrap_or("/").to_string();
        let reply = route_scripted(&method, &path, &body, script, requests);
        // The request is recorded before the park, so a parked round
        // still counts as spent; the connection thread dies when the
        // process does.
        if let Some(park) = reply.park {
            std::thread::sleep(park);
        }
        write_reply(&mut writer, &reply)?;
        // A held-open reply declared one empty line more than it wrote.
        // The gateway is expected to hang up on a stalled stream, so a
        // failed finish is that reply's normal ending, not an error.
        if let Some(hold) = reply.hold_open {
            std::thread::sleep(hold);
            if write!(writer, "\n\n").is_ok() {
                let _ = writer.shutdown(Shutdown::Write);
            }
            return Ok(());
        }
    }
}

fn route_scripted(
    method: &str,
    path: &str,
    body: &[u8],
    script: &[Reply],
    requests: &Arc<Mutex<Vec<Value>>>,
) -> Reply {
    if method == "GET" {
        return Reply::json(
            "200 OK",
            json!({"object": "list", "data": [{"id": "m1", "object": "model"}]}).to_string(),
        );
    }
    if method != "POST" || !path.ends_with("/chat/completions") {
        // Evaluator endpoints (verifier, PRM) answer their own script.
        let index = {
            let mut record = requests.lock().unwrap();
            let index = record.len();
            if let Ok(parsed) = serde_json::from_slice::<Value>(body) {
                record.push(parsed);
            }
            index
        };
        let reply = script
            .get(index)
            .or_else(|| script.last())
            .cloned()
            .unwrap_or(Reply::json("500 Internal Server Error", String::new()));
        return reply;
    }
    let Ok(parsed) = serde_json::from_slice::<Value>(body) else {
        return Reply::json(
            "400 Bad Request",
            json!({"error": {"message": "body is not JSON"}}).to_string(),
        );
    };
    let index = {
        let mut record = requests.lock().unwrap();
        let index = record.len();
        record.push(parsed.clone());
        index
    };
    let reply = script
        .get(index)
        .or_else(|| script.last())
        .cloned()
        .unwrap_or_else(|| Reply::completion(""));
    match reply.quote_tool_result {
        Some(answer) => Reply::completion(&quoted_tool_result(answer, &parsed)),
        None => reply,
    }
}

/// `Answer:` and `Evidence:` lines for `answer`, the evidence being the
/// first line of the last tool result in `request`.
fn quoted_tool_result(answer: &str, request: &Value) -> String {
    let quote = request["messages"]
        .as_array()
        .and_then(|messages| {
            messages
                .iter()
                .rev()
                .find(|message| message["role"] == "tool")
                .and_then(|message| message["content"].as_str())
        })
        .and_then(|content| content.lines().find(|line| !line.trim().is_empty()))
        .unwrap_or("the request carried no tool result");
    format!("Answer: {answer}\nEvidence: {quote}")
}

fn write_reply(writer: &mut TcpStream, reply: &Reply) -> std::io::Result<()> {
    // A body that opens with an SSE frame is a stream: the content type
    // must say so, or the gateway treats the reply as buffered JSON. A
    // held-open stream declares the empty line that closes it only after
    // the hold, so its body never reads as complete while it stalls.
    let content_type = if reply.body.starts_with("data:") {
        "text/event-stream"
    } else {
        "application/json"
    };
    let declared = reply.body.len() + usize::from(reply.hold_open.is_some()) * 2;
    // A reply that hangs up after its hold must say so: a keep-alive
    // promise the server then breaks races the client's next request
    // onto a connection that is already closing.
    let connection = if reply.hold_open.is_some() {
        "close"
    } else {
        "keep-alive"
    };
    write!(
        writer,
        "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: {}\r\n\r\n{}",
        reply.status, content_type, declared, connection, reply.body
    )
}

fn spawn_scripted(script: Vec<Reply>) -> ScriptedHttp {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let requests = Arc::new(Mutex::new(Vec::new()));
    let stop = Arc::new(AtomicBool::new(false));
    let thread_requests = Arc::clone(&requests);
    let thread_stop = Arc::clone(&stop);
    let thread_script = Arc::new(script);
    std::thread::Builder::new()
        .name("scripted-remote".into())
        .spawn(move || {
            serve_scripted(&listener, &thread_script, &thread_requests, &thread_stop);
        })
        .unwrap();
    ScriptedHttp {
        base: format!("http://{addr}"),
        addr,
        requests,
        stop,
    }
}

struct Outcome {
    status: reqwest::StatusCode,
    body: Value,
    receipt: String,
    search: String,
}

impl Outcome {
    fn content(&self) -> String {
        self.body
            .pointer("/choices/0/message/content")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string()
    }
}

async fn chat(base: &str, request: &Value, extra_headers: &[(&str, &str)]) -> Outcome {
    let mut call = client()
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth("plm_admin")
        .json(request);
    for (name, value) in extra_headers {
        call = call.header(*name, *value);
    }
    let response = call.send().await.unwrap();
    let status = response.status();
    let headers = response.headers().clone();
    let body: Value = response.json().await.unwrap();
    let header = |name: &str| {
        headers
            .get(name)
            .and_then(|value| value.to_str().ok())
            .unwrap_or("")
            .to_string()
    };
    Outcome {
        status,
        body,
        receipt: header("x-blazar-adaptive-result"),
        search: header("x-blazar-adaptive-search"),
    }
}

/// One streamed reply: the raw body text plus its `data:` payloads in
/// order (`[DONE]` included as the final payload).
struct StreamOutcome {
    status: reqwest::StatusCode,
    content_type: String,
    receipt: String,
    events: Vec<String>,
    raw: String,
}

impl StreamOutcome {
    /// The answer text reassembled from the content deltas.
    fn content(&self) -> String {
        self.events
            .iter()
            .filter_map(|event| serde_json::from_str::<Value>(event).ok())
            .filter_map(|payload| {
                payload
                    .pointer("/choices/0/delta/content")
                    .and_then(Value::as_str)
                    .map(str::to_string)
            })
            .collect()
    }
}

async fn chat_stream(base: &str, request: &Value, extra_headers: &[(&str, &str)]) -> StreamOutcome {
    let mut call = client()
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth("plm_admin")
        .json(request);
    for (name, value) in extra_headers {
        call = call.header(*name, *value);
    }
    let response = call.send().await.unwrap();
    let status = response.status();
    let headers = response.headers().clone();
    let raw = response.text().await.unwrap();
    let content_type = headers
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .unwrap_or("")
        .to_string();
    let receipt = headers
        .get("x-blazar-adaptive-result")
        .and_then(|value| value.to_str().ok())
        .unwrap_or("")
        .to_string();
    let events = raw
        .split("\n\n")
        .filter(|frame| !frame.is_empty())
        .filter_map(|frame| frame.strip_prefix("data: "))
        .map(str::to_string)
        .collect();
    StreamOutcome {
        status,
        content_type,
        receipt,
        events,
        raw,
    }
}

/// One ollama `/api/chat` reply: status, content type, the receipt
/// headers, and the raw body text - JSON for buffered answers, NDJSON
/// lines for streams, whichever the lane answered with.
struct OllamaOutcome {
    status: reqwest::StatusCode,
    content_type: String,
    receipt: String,
    search: String,
    raw: String,
}

impl OllamaOutcome {
    /// The parsed NDJSON frames of a streamed answer.
    fn frames(&self) -> Vec<Value> {
        self.raw
            .lines()
            .filter(|line| !line.is_empty())
            .map(|line| serde_json::from_str(line).expect("every stream line is JSON"))
            .collect()
    }

    /// The assistant text: the NDJSON content frames joined, or the
    /// buffered JSON body's `message.content`.
    fn content(&self) -> String {
        if self.content_type.contains("ndjson") {
            self.frames()
                .iter()
                .filter(|frame| frame["done"] == json!(false))
                .filter_map(|frame| frame["message"]["content"].as_str().map(str::to_string))
                .collect()
        } else {
            serde_json::from_str::<Value>(&self.raw).expect("the buffered body is JSON")["message"]
                ["content"]
                .as_str()
                .unwrap_or_default()
                .to_string()
        }
    }
}

async fn ollama_chat(base: &str, request: &Value, extra_headers: &[(&str, &str)]) -> OllamaOutcome {
    let mut call = client()
        .post(format!("{base}/api/chat"))
        .bearer_auth("plm_admin")
        .json(request);
    for (name, value) in extra_headers {
        call = call.header(*name, *value);
    }
    let response = call.send().await.unwrap();
    let status = response.status();
    let headers = response.headers().clone();
    let raw = response.text().await.unwrap();
    let header = |name: &str| {
        headers
            .get(name)
            .and_then(|value| value.to_str().ok())
            .unwrap_or("")
            .to_string()
    };
    OllamaOutcome {
        status,
        content_type: header("content-type"),
        receipt: header("x-blazar-adaptive-result"),
        search: header("x-blazar-adaptive-search"),
        raw,
    }
}

/// One anthropic `/v1/messages` reply: status, the receipt headers, and
/// the parsed anthropic-dialect body.
struct AnthropicOutcome {
    status: reqwest::StatusCode,
    receipt: String,
    search: String,
    body: Value,
}

async fn anthropic_messages(
    base: &str,
    request: &Value,
    extra_headers: &[(&str, &str)],
) -> AnthropicOutcome {
    let mut call = client()
        .post(format!("{base}/v1/messages"))
        .bearer_auth("plm_admin")
        .json(request);
    for (name, value) in extra_headers {
        call = call.header(*name, *value);
    }
    let response = call.send().await.unwrap();
    let status = response.status();
    let headers = response.headers().clone();
    let body = response.json().await.unwrap();
    let header = |name: &str| {
        headers
            .get(name)
            .and_then(|value| value.to_str().ok())
            .unwrap_or("")
            .to_string()
    };
    AnthropicOutcome {
        status,
        receipt: header("x-blazar-adaptive-result"),
        search: header("x-blazar-adaptive-search"),
        body,
    }
}

fn plain_request(prompt: &str) -> Value {
    json!({
        "model": "far:m1",
        "stream": false,
        "messages": [{"role": "user", "content": prompt}],
    })
}

fn schema_request(prompt: &str) -> Value {
    json!({
        "model": "far:m1",
        "stream": false,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "city", "schema": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            }}
        },
        "messages": [{"role": "user", "content": prompt}],
    })
}

fn last_user_message(request: &Value) -> String {
    request["messages"]
        .as_array()
        .and_then(|messages| {
            messages
                .iter()
                .rev()
                .find(|message| message["role"] == "user")
                .and_then(|message| message["content"].as_str())
        })
        .unwrap_or("")
        .to_string()
}

fn auto_config() -> blazar_core::Config {
    let mut cfg = config_with_keys();
    cfg.adaptive.mode = Some(blazar_core::AdaptiveMode::Auto);
    cfg
}

fn deep_config() -> blazar_core::Config {
    let mut cfg = config_with_keys();
    cfg.adaptive.mode = Some(blazar_core::AdaptiveMode::Deep);
    cfg
}

const UNIT_PROMPT: &str = "What is the capital of France?";

/// 1. Default (unset) config and no header on a remote lane: the unset
/// switch resolves to off for remotes, so one upstream call, no receipt
/// headers - the legacy path, byte for byte.
#[tokio::test]
async fn e2e__adaptive_unset_config_remote_lane_without_header_is_byte_identical_legacy() {
    let remote = spawn_scripted(vec![Reply::completion("60 minutes")]);
    let cfg = with_remote(config_with_keys(), "far", &remote.base);
    let ts = start(cfg).await;
    let outcome = chat(&ts.base, &plain_request(UNIT_PROMPT), &[]).await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert_eq!(remote.calls(), 1, "one upstream call, nothing else");
    assert_eq!(outcome.content(), "60 minutes");
    assert!(
        outcome.receipt.is_empty(),
        "no receipt header on the legacy path: {}",
        outcome.receipt
    );
    assert_eq!(outcome.search, String::new());
}

/// 1b. The local lane default: an unset config and no header resolve to
/// `auto`, so the controller runs, a passing stub answer costs exactly
/// one call, and the receipt names the mode it ran under.
#[tokio::test]
async fn e2e__adaptive_unset_config_local_lane_defaults_to_auto() {
    let ts = start(config_with_keys()).await;
    let request = json!({
        "model": "m1",
        "stream": false,
        "messages": [{"role": "user", "content": UNIT_PROMPT}]
    });
    let outcome = chat(&ts.base, &request, &[]).await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert_eq!(outcome.content(), format!("stub:m1:{UNIT_PROMPT}"));
    for expected in ["mode=auto", "calls=1", "stop=first_pass"] {
        assert!(
            outcome.receipt.contains(expected),
            "receipt must contain {expected}: {}",
            outcome.receipt
        );
    }
}

/// 1c. An explicit `off` opts the local lane back out of the default:
/// one call, no receipt - the legacy path, byte for byte.
#[tokio::test]
async fn e2e__adaptive_explicit_off_config_local_lane_stays_legacy() {
    let mut cfg = config_with_keys();
    cfg.adaptive.mode = Some(blazar_core::AdaptiveMode::Off);
    let ts = start(cfg).await;
    let request = json!({
        "model": "m1",
        "stream": false,
        "messages": [{"role": "user", "content": UNIT_PROMPT}]
    });
    let outcome = chat(&ts.base, &request, &[]).await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert_eq!(outcome.content(), format!("stub:m1:{UNIT_PROMPT}"));
    assert!(
        outcome.receipt.is_empty(),
        "an explicit off keeps the legacy path receiptless: {}",
        outcome.receipt
    );
}

/// 1d. The header still wins over the resolved default: header `off` on
/// a local lane (whose unset default is `auto`) keeps the legacy path.
#[tokio::test]
async fn e2e__adaptive_header_off_wins_over_the_local_auto_default() {
    let ts = start(config_with_keys()).await;
    let request = json!({
        "model": "m1",
        "stream": false,
        "messages": [{"role": "user", "content": UNIT_PROMPT}]
    });
    let outcome = chat(&ts.base, &request, &[("x-blazar-adaptive", "off")]).await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert_eq!(outcome.content(), format!("stub:m1:{UNIT_PROMPT}"));
    assert!(
        outcome.receipt.is_empty(),
        "header off must override the local auto default: {}",
        outcome.receipt
    );
}

/// Precedence (v3 §1): the header overrides the config switch in both
/// directions.
#[tokio::test]
async fn e2e__adaptive_header_wins_over_the_config_switch() {
    // Config off, header auto: the controller runs.
    let remote = spawn_scripted(vec![Reply::completion("60 minutes")]);
    let cfg = with_remote(config_with_keys(), "far", &remote.base);
    let ts = start(cfg).await;
    let outcome = chat(
        &ts.base,
        &plain_request(UNIT_PROMPT),
        &[("x-blazar-adaptive", "auto")],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert_eq!(remote.calls(), 1);
    assert!(outcome.receipt.contains("mode=auto"), "{}", outcome.receipt);
    assert!(
        outcome.receipt.contains("stop=first_pass"),
        "{}",
        outcome.receipt
    );

    // Config auto, header off: the legacy path.
    let remote = spawn_scripted(vec![Reply::completion("60 minutes")]);
    let cfg = with_remote(auto_config(), "far", &remote.base);
    let ts = start(cfg).await;
    let outcome = chat(
        &ts.base,
        &plain_request(UNIT_PROMPT),
        &[("x-blazar-adaptive", "off")],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert_eq!(remote.calls(), 1);
    assert!(outcome.receipt.is_empty(), "{}", outcome.receipt);
}

/// 2. Config `auto`, no trusted check, the unit-conversion prompt: one
/// call, the request body unchanged, the answer returned as-is.
#[tokio::test]
async fn e2e__auto_without_a_trusted_check_returns_the_first_answer_unchanged() {
    let remote = spawn_scripted(vec![Reply::completion("60 minutes")]);
    let cfg = with_remote(auto_config(), "far", &remote.base);
    let ts = start(cfg).await;
    let request = plain_request(UNIT_PROMPT);
    let outcome = chat(&ts.base, &request, &[]).await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert_eq!(
        remote.calls(),
        1,
        "no check may judge or replace the answer"
    );
    assert_eq!(outcome.content(), "60 minutes");
    let upstream = remote.request(0);
    assert_eq!(
        upstream["messages"], request["messages"],
        "the first attempt is forwarded as the caller wrote it"
    );
    assert!(outcome.receipt.contains("mode=auto"), "{}", outcome.receipt);
    assert!(
        outcome.receipt.contains("checks=contract,steps"),
        "{}",
        outcome.receipt
    );
    assert!(
        outcome.receipt.contains("stop=first_pass"),
        "{}",
        outcome.receipt
    );
}

/// 3. Schema request, first answer violates, the repair passes: two
/// calls, the repair request quotes the violation detail, the receipt
/// says repaired.
#[tokio::test]
async fn e2e__schema_violation_is_repaired_once_with_the_detail_quoted() {
    let remote = spawn_scripted(vec![
        Reply::completion("not json at all"),
        Reply::completion(r#"{"city": "Oslo"}"#),
    ]);
    let cfg = with_remote(auto_config(), "far", &remote.base);
    let ts = start(cfg).await;
    let outcome = chat(&ts.base, &schema_request("Name one city."), &[]).await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert_eq!(remote.calls(), 2, "one attempt plus one targeted repair");
    assert_eq!(outcome.content(), r#"{"city": "Oslo"}"#);
    let repair_turn = last_user_message(&remote.request(1));
    assert!(
        repair_turn.contains("response is not valid JSON"),
        "the repair request quotes the violation detail: {repair_turn}"
    );
    assert!(
        !repair_turn.contains("not json at all"),
        "the repair turn never contains an answer: {repair_turn}"
    );
    for expected in [
        "mode=auto",
        "route=direct>repair",
        "route_reason=trusted_check",
        "checks=schema,contract,steps",
        "calls=2",
        "stage=repair",
        "selection=repair",
        "stop=repaired",
    ] {
        assert!(
            outcome.receipt.contains(expected),
            "receipt must contain {expected}: {}",
            outcome.receipt
        );
    }
    // One outcome per adaptive request lands in the runtime's
    // statistics (the stats endpoint's own pins are below).
    let snapshot = ts
        .state
        .adaptive_runtime
        .snapshot()
        .expect("statistics are readable");
    assert_eq!(snapshot.len(), 1, "one (model, family) pair recorded");
    assert_eq!(snapshot[0].model, "far:m1");
    assert_eq!(snapshot[0].task_family, "schema");
    assert_eq!(snapshot[0].stats.requests, 1);
    assert!(
        snapshot[0].stats.first_pass < 0.01,
        "the first attempt failed the schema check: {}",
        snapshot[0].stats.first_pass
    );
    assert!((snapshot[0].stats.repairs - 1.0).abs() < 1e-9);
    assert!(snapshot[0].stats.repair_gained >= 0.99);
}

/// 3b. Code checker: the first answer fences Python that crashes, the
/// repair round quotes the traceback tail, the second answer runs
/// clean. Where the host has no python3 the check abstains and the
/// first attempt stands - asserted, not skipped.
#[tokio::test]
async fn e2e__steps__a_looping_reasoning_answer_is_not_the_winner() {
    // A schema-valid answer wrapped in reasoning that spins on one
    // step: the answer-side checks pass, the chain does not, so the
    // direct attempt and the repair both fail the steps check and the
    // think round's clean answer is the one that ships.
    let dir = tempfile::tempdir().unwrap();
    let looped = dir.path().join("loop.json");
    std::fs::write(
        &looped,
        r#"{"content": "{\"city\":\"Paris\"}",
            "reasoning_content": "So I check the map legend first. So I check the map legend first. So I check the map legend first. Then I read the capital off the marked point."}"#,
    )
    .unwrap();
    let clean = dir.path().join("clean.txt");
    std::fs::write(&clean, "{\"city\":\"Paris\"}").unwrap();
    let ts = start_env(
        auto_config(),
        &[
            ("STUB_LOOP_ON", "loop-token"),
            ("STUB_LOOP_FILE", looped.to_str().unwrap()),
            ("STUB_THINK_PASS_FILE", clean.to_str().unwrap()),
            ("STUB_EMPTY", "1"),
        ],
    )
    .await;
    let request = json!({
        "model": "m1",
        "stream": false,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "city",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {"city": {"type": "string", "enum": ["Paris"]}},
                    "required": ["city"],
                    "additionalProperties": false
                }
            }
        },
        "messages": [{"role": "user", "content": "What is the capital of France? loop-token"}]
    });
    let outcome = chat(&ts.base, &request, &[("x-blazar-adaptive", "auto")]).await;
    ts.state.sup.shutdown_all().await.unwrap();

    assert_eq!(outcome.status, reqwest::StatusCode::OK, "{}", outcome.body);
    assert_eq!(outcome.content(), "{\"city\":\"Paris\"}");
    for expected in [
        "calls=3",
        "route=direct>repair>think",
        "checks=schema,contract,steps",
        "stage=think",
        "selection=think",
        "stop=think",
    ] {
        assert!(
            outcome.receipt.contains(expected),
            "receipt must contain {expected}: {}",
            outcome.receipt
        );
    }
}

/// 3b. A computable arithmetic ask: the wrong number fails the
/// deterministic check, the repair round quotes the computed value,
/// and the corrected answer is returned with the check named in the
/// receipt. No model judgment sits in the loop - the expectation is
/// computed from the task itself.
#[tokio::test]
async fn e2e__wrong_arithmetic_answer_is_repaired_with_the_computed_value() {
    let remote = spawn_scripted(vec![
        Reply::completion("336412"),
        Reply::completion("335412"),
    ]);
    let cfg = with_remote(auto_config(), "far", &remote.base);
    let ts = start(cfg).await;
    let outcome = chat(
        &ts.base,
        &json!({
            "model": "far:m1",
            "stream": false,
            "messages": [{
                "role": "user",
                "content": "Compute 847 * 396. Reply with only the final number."
            }],
        }),
        &[],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert_eq!(remote.calls(), 2, "one attempt plus one targeted repair");
    assert_eq!(outcome.content(), "335412");
    let repair_turn = last_user_message(&remote.request(1));
    assert!(
        repair_turn.contains("336412"),
        "the repair request quotes the wrong number: {repair_turn}"
    );
    assert!(
        repair_turn.contains("847*396 = 335412") || repair_turn.contains("847 * 396 = 335412"),
        "the repair request quotes the computed value: {repair_turn}"
    );
    for expected in [
        "mode=auto",
        "route=direct>repair",
        "route_reason=trusted_check",
        "checks=contract,steps,arithmetic",
        "calls=2",
        "stage=repair",
        "selection=repair",
        "stop=repaired",
    ] {
        assert!(
            outcome.receipt.contains(expected),
            "receipt must contain {expected}: {}",
            outcome.receipt
        );
    }
}

#[tokio::test]
async fn e2e__code_checker__a_crashing_block_is_repaired_once_with_the_tail_quoted() {
    let python3 = std::process::Command::new("python3")
        .arg("-I")
        .arg("-B")
        .arg("-c")
        .arg("pass")
        .output()
        .is_ok_and(|probe| probe.status.success());
    let remote = spawn_scripted(vec![
        Reply::completion("Here it is:\n```python\nraise ValueError('the units are wrong')\n```"),
        Reply::completion("Fixed:\n```python\nprint(42)\n```"),
    ]);
    let mut cfg = auto_config();
    cfg.code_checker = Some(blazar_core::CodeCheckerConfig::default());
    let cfg = with_remote(cfg, "far", &remote.base);
    let ts = start(cfg).await;
    let outcome = chat(&ts.base, &plain_request("Write a Python one-liner."), &[]).await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    if python3 {
        assert_eq!(remote.calls(), 2, "one attempt plus one targeted repair");
        assert_eq!(outcome.content(), "Fixed:\n```python\nprint(42)\n```");
        let repair_turn = last_user_message(&remote.request(1));
        assert!(
            repair_turn.contains("python block 1"),
            "the repair request quotes the failing block: {repair_turn}"
        );
        assert!(
            repair_turn.contains("the units are wrong"),
            "the repair request quotes the traceback tail: {repair_turn}"
        );
        for expected in [
            "mode=auto",
            "route=direct>repair",
            "route_reason=trusted_check",
            "checks=contract,steps,code",
            "calls=2",
            "stage=repair",
            "selection=repair",
            "stop=repaired",
        ] {
            assert!(
                outcome.receipt.contains(expected),
                "receipt must contain {expected}: {}",
                outcome.receipt
            );
        }
        let snapshot = ts
            .state
            .adaptive_runtime
            .snapshot()
            .expect("statistics are readable");
        let pair = snapshot
            .iter()
            .find(|pair| pair.model == "far:m1" && pair.task_family == "code")
            .expect("the code-checker family records its own pair");
        assert!((pair.stats.repairs - 1.0).abs() < 1e-9);
    } else {
        assert_eq!(remote.calls(), 1, "an abstained check never repairs");
        assert!(
            outcome.receipt.contains("route=direct"),
            "no repair without a verdict: {}",
            outcome.receipt
        );
    }
}

/// 4. Schema request, the repair fails, the parallel resample: a
/// passing sample wins.
#[tokio::test]
async fn e2e__failed_repair_resamples_until_a_sample_passes() {
    let remote = spawn_scripted(vec![
        Reply::completion("not json"),
        Reply::completion("still not json"),
        Reply::completion(r#"{"city": "Oslo"}"#),
        Reply::completion("not json"),
        Reply::completion("not json"),
        Reply::completion("not json"),
    ]);
    let cfg = with_remote(auto_config(), "far", &remote.base);
    let ts = start(cfg).await;
    let outcome = chat(&ts.base, &schema_request("Name one city."), &[]).await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert_eq!(outcome.content(), r#"{"city": "Oslo"}"#);
    assert!(
        outcome.receipt.contains("stop=resampled"),
        "{}",
        outcome.receipt
    );
    assert!(
        outcome.receipt.contains("selection=sample_"),
        "{}",
        outcome.receipt
    );
    assert!(
        outcome.receipt.contains("route=direct>repair>parallel"),
        "{}",
        outcome.receipt
    );
    // Default ceilings: one attempt, one repair, one burst of four.
    assert!(outcome.receipt.contains("calls=6"), "{}", outcome.receipt);
}

/// 5. Deep, no check: the first two attempts are non-answers, the vote
/// rescues them with a plurality, agreement=2/4, never verified.
#[tokio::test]
async fn e2e__deep_consensus_plurality_replaces_the_first_answer() {
    let remote = spawn_scripted(vec![
        Reply::completion(""),
        Reply::completion(""),
        Reply::completion("60 minutes"),
        Reply::completion("60 minutes"),
    ]);
    let cfg = with_remote(deep_config(), "far", &remote.base);
    let ts = start(cfg).await;
    let outcome = chat(
        &ts.base,
        &plain_request(UNIT_PROMPT),
        &[(
            "x-blazar-adaptive-budget",
            "max_calls=4;max_parallel=3;deadline_ms=5000",
        )],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert_eq!(outcome.content(), "60 minutes", "the plurality answer wins");
    assert_eq!(remote.calls(), 4, "direct, repair, and the vote's samples");
    for expected in [
        "mode=deep",
        "route=direct>repair>parallel",
        "selection=consensus",
        "agreement=2/4",
        "stop=consensus",
    ] {
        assert!(
            outcome.receipt.contains(expected),
            "receipt must contain {expected}: {}",
            outcome.receipt
        );
    }
    assert!(
        !outcome.receipt.contains("verified"),
        "consensus is never verified: {}",
        outcome.receipt
    );
    assert_eq!(
        remote.request(1).pointer("/chat_template_kwargs"),
        None,
        "a remote retry is a plain re-ask: no template toggle is invented"
    );
}

/// 6. Deep, no check: the rescue finds no plurality either, so the
/// first attempt is kept with `stop=no_consensus`. Every sample is a
/// cut-off answer: it fails the contract (so the rescue runs) but
/// still says something (so it can be returned).
#[tokio::test]
async fn e2e__deep_consensus_split_keeps_the_first_sample() {
    let remote = spawn_scripted(vec![
        Reply::cut_off("first answer"),
        Reply::cut_off("second answer"),
        Reply::cut_off("third answer"),
        Reply::cut_off("fourth answer"),
    ]);
    let cfg = with_remote(deep_config(), "far", &remote.base);
    let ts = start(cfg).await;
    let outcome = chat(
        &ts.base,
        &plain_request("Pick a number."),
        &[(
            "x-blazar-adaptive-budget",
            "max_calls=4;max_parallel=3;deadline_ms=5000",
        )],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert_eq!(
        outcome.content(),
        "first answer",
        "the split vote keeps the first attempt"
    );
    assert_eq!(remote.calls(), 4);
    for expected in [
        "selection=first_attempt",
        "agreement=1/4",
        "stop=no_consensus",
    ] {
        assert!(
            outcome.receipt.contains(expected),
            "receipt must contain {expected}: {}",
            outcome.receipt
        );
    }
}

/// 6b. The same split vote over a blank first attempt: nothing was
/// answered, so the kept sample is an error, never an empty 200.
#[tokio::test]
async fn e2e__deep_consensus_split_on_a_blank_first_sample_is_an_error() {
    let remote = spawn_scripted(vec![
        Reply::completion(""),
        Reply::completion(""),
        Reply::completion("second answer"),
        Reply::completion("third answer"),
    ]);
    let cfg = with_remote(deep_config(), "far", &remote.base);
    let ts = start(cfg).await;
    let outcome = chat(
        &ts.base,
        &plain_request("Pick a number."),
        &[(
            "x-blazar-adaptive-budget",
            "max_calls=4;max_parallel=3;deadline_ms=5000",
        )],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::BAD_GATEWAY);
    assert_eq!(remote.calls(), 4, "the vote still ran to its ceiling");
    let details = outcome.body["error"]["details"]
        .as_str()
        .unwrap_or_default();
    assert!(
        details.contains("stop=no_consensus") && details.contains("selection=first_attempt"),
        "the error names the settled stop and selection: {details}"
    );
}

/// 7. The budget header tightens the plan; an invalid header is a 400.
#[tokio::test]
async fn e2e__budget_header_tightens_the_plan_and_invalid_is_a_400() {
    // max_calls=2: the repair runs, the resample cannot.
    let remote = spawn_scripted(vec![
        Reply::completion("not json"),
        Reply::completion("still not json"),
    ]);
    let cfg = with_remote(auto_config(), "far", &remote.base);
    let ts = start(cfg).await;
    let outcome = chat(
        &ts.base,
        &schema_request("Name one city."),
        &[(
            "x-blazar-adaptive-budget",
            "max_calls=2;max_parallel=2;deadline_ms=5000",
        )],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert_eq!(remote.calls(), 2, "the tightened budget bound the calls");
    assert!(outcome.receipt.contains("calls=2"), "{}", outcome.receipt);
    assert!(
        outcome.receipt.contains("budget_source=header"),
        "{}",
        outcome.receipt
    );

    // An invalid header is a 400 in the lane's error shape.
    let remote = spawn_scripted(vec![Reply::completion("60 minutes")]);
    let cfg = with_remote(auto_config(), "far", &remote.base);
    let ts = start(cfg).await;
    let outcome = chat(
        &ts.base,
        &plain_request(UNIT_PROMPT),
        &[("x-blazar-adaptive-budget", "max_calls=0")],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::BAD_REQUEST);
    assert_eq!(remote.calls(), 0, "refused before any model call");
    let message = outcome.body["error"]["message"]
        .as_str()
        .or_else(|| outcome.body["error"].as_str())
        .unwrap_or_default();
    assert!(
        message.contains("max_calls must be in 1..=32"),
        "the 400 teaches the accepted grammar: {message}"
    );
}

/// 8. The verifier stub fails with feedback, then passes after the
/// repair: the feedback becomes the repair prompt text.
#[tokio::test]
async fn e2e__verifier_feedback_drives_the_repair() {
    let verifier = spawn_scripted(vec![
        Reply::json(
            "200 OK",
            json!({"verdict": "fail", "feedback": "the answer is in the wrong units; answer in seconds"})
                .to_string(),
        ),
        Reply::json("200 OK", json!({"verdict": "pass"}).to_string()),
    ]);
    let remote = spawn_scripted(vec![
        Reply::completion("60 minutes"),
        Reply::completion("3600 seconds"),
    ]);
    let mut cfg = auto_config();
    cfg.reasoning_verifier = Some(blazar_core::ReasoningVerifierConfig {
        url: format!("{}/score", verifier.base),
        ..blazar_core::ReasoningVerifierConfig::default()
    });
    let cfg = with_remote(cfg, "far", &remote.base);
    let ts = start(cfg).await;
    let outcome = chat(&ts.base, &plain_request(UNIT_PROMPT), &[]).await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert_eq!(remote.calls(), 2, "the verifier failed the first answer");
    assert_eq!(verifier.calls(), 2, "the verifier judged both answers");
    assert_eq!(outcome.content(), "3600 seconds");

    // The verifier egress: protocol, task text, answer.
    let first = verifier.request(0);
    assert_eq!(first["protocol"], json!("blazar-answer-verifier-v1"));
    assert_eq!(first["task"], json!(UNIT_PROMPT));
    assert_eq!(first["answer"], json!("60 minutes"));

    // The feedback is the repair prompt text, and the repaired answer
    // passes.
    let repair_turn = last_user_message(&remote.request(1));
    assert!(
        repair_turn.contains("the answer is in the wrong units; answer in seconds"),
        "the repair turn quotes the verifier feedback: {repair_turn}"
    );
    for expected in [
        "checks=contract,steps,verifier",
        "calls=2",
        "stage=repair",
        "selection=repair",
        "stop=repaired",
    ] {
        assert!(
            outcome.receipt.contains(expected),
            "receipt must contain {expected}: {}",
            outcome.receipt
        );
    }
}

/// 9. The PRM stub fails three times: the breaker opens with one
/// warning, the search aborts back to the ladder.
#[tokio::test]
async fn e2e__prm_breaker_opens_and_the_search_aborts_to_the_ladder() {
    let prm = spawn_scripted(vec![Reply::json(
        "500 Internal Server Error",
        String::new(),
    )]);
    let remote = spawn_scripted(vec![
        Reply::completion("not json"),
        Reply::completion("still not json"),
        Reply::completion("more not json"),
        Reply::completion("even more not json"),
        Reply::completion("not json again"),
        // The one search expansion: three proposed branches.
        Reply::completion(
            &json!({"branches": [
                {"step": "recall the schema", "prior": 0.5, "final_answer": null},
                {"step": "check the format", "prior": 0.4, "final_answer": null},
                {"step": "write the object", "prior": 0.3, "final_answer": null},
            ]})
            .to_string(),
        ),
    ]);
    let mut cfg = deep_config();
    cfg.reasoning_prm = Some(blazar_core::ReasoningPrmConfig {
        url: format!("{}/score", prm.base),
        calibration_id: Some("math-prm-test".into()),
        timeout_ms: 500,
        ..blazar_core::ReasoningPrmConfig::default()
    });
    let cfg = with_remote(cfg, "far", &remote.base);
    let ts = start(cfg).await;
    let outcome = chat(&ts.base, &schema_request("Name one city."), &[]).await;
    ts.state.sup.shutdown_all().await.unwrap();

    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    // The ladder's answer stands: the schema kept failing, so the first
    // response is what the run returns.
    assert_eq!(outcome.content(), "not json");
    assert_eq!(
        remote.calls(),
        6,
        "direct, repair, a burst of three, one search expansion"
    );
    // The breaker opened on the PRM endpoint with exactly one state
    // change - the one warn.
    let endpoint = format!("{}/score", prm.base);
    let breaker = ts
        .state
        .adaptive_runtime
        .eval()
        .breaker(&endpoint)
        .expect("the PRM endpoint has a breaker entry");
    assert_eq!(breaker.state, "open");
    assert_eq!(breaker.state_changes, 1, "one warn per state change");
    assert!(breaker.failures >= 3);
    assert!(
        outcome.receipt.contains("stop=search_aborted"),
        "{}",
        outcome.receipt
    );
    assert!(
        outcome
            .receipt
            .contains("route=direct>repair>parallel>search"),
        "{}",
        outcome.receipt
    );
    assert!(
        outcome.search.contains("stop=search_aborted"),
        "the search receipt says why: {}",
        outcome.search
    );
}

/// 10. Search never joins under the `off` policy, not even with a
/// pinned PRM configured.
#[tokio::test]
async fn e2e__search_stays_off_under_the_off_policy() {
    let prm = spawn_scripted(vec![Reply::json(
        "200 OK",
        json!({"score": 0.9, "uncertainty": 0.1, "calibration_id": "math-prm-test"}).to_string(),
    )]);
    let remote = spawn_scripted(vec![
        Reply::completion("not json"),
        Reply::completion("still not json"),
        Reply::completion("more not json"),
        Reply::completion("even more not json"),
        Reply::completion("not json again"),
        Reply::completion("not json at all"),
    ]);
    let mut cfg = deep_config();
    cfg.adaptive.reasoning_search = blazar_core::SearchPolicy::Off;
    cfg.reasoning_prm = Some(blazar_core::ReasoningPrmConfig {
        url: format!("{}/score", prm.base),
        calibration_id: Some("math-prm-test".into()),
        timeout_ms: 500,
        ..blazar_core::ReasoningPrmConfig::default()
    });
    let cfg = with_remote(cfg, "far", &remote.base);
    let ts = start(cfg).await;
    let outcome = chat(&ts.base, &schema_request("Name one city."), &[]).await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert_eq!(remote.calls(), 6, "the ladder ran, the search did not");
    assert!(
        outcome.search.is_empty(),
        "no search header when the stage never ran"
    );
    assert!(
        outcome.receipt.contains("route=direct>repair>parallel"),
        "{}",
        outcome.receipt
    );
    assert!(
        !outcome.receipt.contains("search"),
        "no search stage in the route: {}",
        outcome.receipt
    );
    assert_eq!(prm.calls(), 0, "the PRM was never consulted");
}

/// A script whose every ladder round answers nothing and whose search
/// expansions each propose one final answer. The ladder spends five of
/// the seven calls; the search keeps the other two for itself.
fn ladder_empty_then_search_answers() -> Vec<Reply> {
    let mut script: Vec<Reply> = (0..5).map(|_| Reply::completion("")).collect();
    script.push(Reply::completion(
        &json!({"branches": [{"step": "write the number", "prior": 0.9, "final_answer": "3600"}]})
            .to_string(),
    ));
    script
}

/// 10b. Under the default `auto` policy a calibrated PRM is a value
/// signal on its own: a deep request with no schema and no verifier,
/// whose every ladder round came back empty, is settled by the search
/// stage with the PRM-ranked answer, and the stats record the gain.
#[tokio::test]
async fn e2e__auto_search_ranks_a_plain_request_with_a_calibrated_prm() {
    let prm = spawn_scripted(vec![Reply::json(
        "200 OK",
        json!({"score": 0.9, "uncertainty": 0.1, "calibration_id": "math-prm-test"}).to_string(),
    )]);
    let remote = spawn_scripted(ladder_empty_then_search_answers());
    let mut cfg = deep_config();
    cfg.reasoning_prm = Some(blazar_core::ReasoningPrmConfig {
        url: format!("{}/score", prm.base),
        calibration_id: Some("math-prm-test".into()),
        timeout_ms: 500,
        ..blazar_core::ReasoningPrmConfig::default()
    });
    let cfg = with_remote(cfg, "far", &remote.base);
    let ts = start(cfg).await;
    let outcome = chat(
        &ts.base,
        &plain_request("A stick is 3 m long. How long is it in millimetres?"),
        &[],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();

    assert_eq!(outcome.status, reqwest::StatusCode::OK, "{}", outcome.body);
    assert_eq!(
        outcome.content(),
        "3600",
        "receipt={} search={} calls={}",
        outcome.receipt,
        outcome.search,
        remote.calls()
    );
    assert!(
        outcome.receipt.contains("selection=search"),
        "{}",
        outcome.receipt
    );
    assert!(
        outcome.search.contains("algorithm=prefix_puct"),
        "search receipt: {}",
        outcome.search
    );
    assert!(
        outcome.search.contains("prm_calibrated_nodes="),
        "the PRM scored the nodes: {}",
        outcome.search
    );
    assert!(
        outcome.search.contains("prm_calls="),
        "the receipt counts the PRM estimate calls: {}",
        outcome.search
    );
    assert!(prm.calls() >= 1, "the PRM was consulted");
    assert_eq!(
        remote.calls(),
        6,
        "the ladder spends five calls and the search one: {}",
        outcome.receipt
    );
    assert!(
        outcome.search.contains("expansions=1")
            && outcome.search.contains("stop=no_expandable_state"),
        "the one expansion proposes a terminal branch, so nothing is left to expand: {}",
        outcome.search
    );
    let pairs = stats_pairs(&ts.base).await;
    assert_eq!(pairs.len(), 1, "one pair: {pairs:?}");
    assert_eq!(pairs[0]["search_runs"], json!(1));
    assert_eq!(
        pairs[0]["search_gain"],
        json!(1.0),
        "the search's answer is the answer"
    );
}

/// 10c. The `on` policy is the operator's explicit choice: the search
/// joins a deep ladder with no value signal at all and still settles
/// the request on a proposed answer.
#[tokio::test]
async fn e2e__on_policy_searches_without_any_value_signal() {
    let remote = spawn_scripted(ladder_empty_then_search_answers());
    let mut cfg = deep_config();
    cfg.adaptive.reasoning_search = blazar_core::SearchPolicy::On;
    let cfg = with_remote(cfg, "far", &remote.base);
    let ts = start(cfg).await;
    let outcome = chat(
        &ts.base,
        &plain_request("A stick is 3 m long. How long is it in millimetres?"),
        &[],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();

    assert_eq!(outcome.status, reqwest::StatusCode::OK, "{}", outcome.body);
    assert_eq!(
        outcome.content(),
        "3600",
        "receipt={} search={} calls={}",
        outcome.receipt,
        outcome.search,
        remote.calls()
    );
    assert!(
        outcome.receipt.contains("selection=search"),
        "{}",
        outcome.receipt
    );
    assert!(
        outcome.search.contains("algorithm=prefix_puct"),
        "search receipt: {}",
        outcome.search
    );
    assert_eq!(
        remote.calls(),
        6,
        "the ladder spends five calls and the search one: {}",
        outcome.receipt
    );
    assert!(
        outcome.search.contains("expansions=1")
            && outcome.search.contains("stop=no_expandable_state"),
        "the one expansion proposes a terminal branch, so nothing is left to expand: {}",
        outcome.search
    );
}

/// 10d. Two branches that reach the same final answer through different
/// parents corroborate each other: the search backs the reward, stops
/// before the call budget runs out, and names the stop. Behind an
/// all-empty ladder the vote always spends the budget less the search
/// reserve of two calls, so the root expansion has to carry one of the
/// two terminals and the next round's single leaf the other; the
/// concurrent round is covered by the tree-level pins.
#[tokio::test]
async fn e2e__independent_branches_with_the_same_answer_stop_the_search() {
    let branches = |steps: &[(&str, f64, Option<&str>)]| {
        let text = json!({
            "branches": steps
                .iter()
                .map(|(step, prior, answer)| json!({
                    "step": step,
                    "prior": prior,
                    "final_answer": answer,
                }))
                .collect::<Vec<_>>(),
        })
        .to_string();
        Reply::completion(&text)
    };
    let mut replies = vec![Reply::completion(""); 5];
    replies.push(branches(&[
        ("multiply by one thousand", 0.8, None),
        ("convert and scale", 0.9, Some("3600")),
    ]));
    replies.push(branches(&[("scale by 1000", 0.9, Some("3600"))]));
    let remote = spawn_scripted(replies);
    let mut cfg = deep_config();
    cfg.adaptive.reasoning_search = blazar_core::SearchPolicy::On;
    let cfg = with_remote(cfg, "far", &remote.base);
    let ts = start(cfg).await;
    let outcome = chat(
        &ts.base,
        &plain_request("A stick is 3 m long. How long is it in millimetres?"),
        &[(
            "x-blazar-adaptive-budget",
            "max_calls=7;max_parallel=4;deadline_ms=5000",
        )],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();

    assert_eq!(outcome.status, reqwest::StatusCode::OK, "{}", outcome.body);
    assert_eq!(
        outcome.content(),
        "3600",
        "receipt={} search={} calls={}",
        outcome.receipt,
        outcome.search,
        remote.calls()
    );
    assert!(
        outcome.receipt.contains("selection=search"),
        "{}",
        outcome.receipt
    );
    assert!(
        outcome.search.contains("expansions=2")
            && outcome.search.contains("parallel=1")
            && outcome.search.contains("corroborated=2")
            && outcome.search.contains("stop=corroborated_answer"),
        "two independent branches settled the answer: {}",
        outcome.search
    );
    assert_eq!(
        remote.calls(),
        7,
        "the ladder spends five calls and the search stops after two: {}",
        outcome.receipt
    );
}

/// The referee: a passing answer to a reasoning-like prompt still gets
/// one vote when nothing can vouch for it. Two agreeing samples
/// corroborate it and the run settles on the first answer.
#[tokio::test]
async fn e2e__deep_referee_confirms_a_passing_reasoning_answer_with_one_sample() {
    let remote = spawn_scripted(vec![
        Reply::completion("60 minutes"),
        Reply::completion("60 minutes"),
    ]);
    let cfg = with_remote(deep_config(), "far", &remote.base);
    let ts = start(cfg).await;
    let outcome = chat(
        &ts.base,
        &plain_request(UNIT_PROMPT),
        &[(
            "x-blazar-adaptive-budget",
            "max_calls=4;max_parallel=3;deadline_ms=5000",
        )],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert_eq!(outcome.content(), "60 minutes", "the first answer stands");
    assert_eq!(remote.calls(), 2, "the attempt and the one vote");
    for expected in ["stop=consensus", "agreement=2/2"] {
        assert!(
            outcome.receipt.contains(expected),
            "receipt must contain {expected}: {}",
            outcome.receipt
        );
    }
}

/// A referee vote that splits hands the still-passing answer to the
/// search: the request is the uncertain one the search was drawn for.
#[tokio::test]
async fn e2e__deep_referee_split_hands_a_passing_answer_to_the_search() {
    let expansion =
        json!({"branches": [{"step": "sixty sixty-second minutes", "prior": 0.9, "final_answer": "60 minutes"}]})
            .to_string();
    let remote = spawn_scripted(vec![
        Reply::completion("60 minutes"),
        Reply::completion("1 hour"),
        Reply::completion("3600 seconds"),
        Reply::completion("1 hour"),
        Reply::completion("3600 seconds"),
        Reply::completion(&expansion),
        Reply::completion(&expansion),
    ]);
    let mut cfg = deep_config();
    cfg.adaptive.reasoning_search = blazar_core::SearchPolicy::On;
    let cfg = with_remote(cfg, "far", &remote.base);
    let ts = start(cfg).await;
    let outcome = chat(
        &ts.base,
        &plain_request(UNIT_PROMPT),
        &[(
            "x-blazar-adaptive-budget",
            "max_calls=7;max_parallel=4;deadline_ms=5000",
        )],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert!(
        !outcome.search.is_empty(),
        "the search must run after a split referee vote: {} | {}",
        outcome.receipt,
        outcome.search
    );
    assert!(
        outcome.receipt.contains("parallel>search"),
        "route must hand the vote to the search: {}",
        outcome.receipt
    );
    assert_eq!(
        remote.calls(),
        6,
        "five calls vote, the sixth expands a lone terminal branch and closes the frontier"
    );
}

/// A code answer has no consensus key, so the referee has nothing to
/// agree with: it settles at the first attempt instead of splitting a
/// vote over text that never matches line for line. Live receipt
/// 2026-11-28: a binary-search task that passed its test in the plain
/// lane lost it once its vote split 0/5 and the search took over.
#[tokio::test]
async fn e2e__deep_referee_skips_an_answer_without_a_consensus_key() {
    let remote = spawn_scripted(vec![Reply::completion(
        "```python\ndef solve():\n    return 1\n```",
    )]);
    let cfg = with_remote(deep_config(), "far", &remote.base);
    let ts = start(cfg).await;
    let outcome = chat(
        &ts.base,
        &plain_request(UNIT_PROMPT),
        &[(
            "x-blazar-adaptive-budget",
            "max_calls=7;max_parallel=4;deadline_ms=5000",
        )],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert_eq!(
        remote.calls(),
        1,
        "no vote without a key: {}",
        outcome.receipt
    );
    assert!(
        outcome.receipt.contains("stop=first_pass"),
        "{}",
        outcome.receipt
    );
}

/// 11. Usage is the sum over calls.
#[tokio::test]
async fn e2e__usage_is_the_sum_over_every_call() {
    let remote = spawn_scripted(vec![
        Reply::completion("not json"),
        Reply::completion(r#"{"city": "Oslo"}"#),
    ]);
    let cfg = with_remote(auto_config(), "far", &remote.base);
    let ts = start(cfg).await;
    let outcome = chat(&ts.base, &schema_request("Name one city."), &[]).await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(remote.calls(), 2);
    // Each scripted round reports prompt 10 / completion 5.
    assert_eq!(outcome.body["usage"]["prompt_tokens"], json!(20));
    assert_eq!(outcome.body["usage"]["completion_tokens"], json!(10));
    assert_eq!(outcome.body["usage"]["total_tokens"], json!(30));
}

/// A scripted completion with the usage and the llama-server `timings`
/// the cost ledger reads.
fn costed_reply(
    content: &str,
    prompt_tokens: u64,
    completion_tokens: u64,
    prompt_ms: f64,
    predicted_ms: f64,
) -> Reply {
    Reply::json(
        "200 OK",
        json!({
            "id": "chatcmpl-scripted",
            "object": "chat.completion",
            "created": 1,
            "model": "m1",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "logprobs": null,
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
            "timings": {"prompt_ms": prompt_ms, "predicted_ms": predicted_ms}
        })
        .to_string(),
    )
}

/// A remote lane has no local slots, queue or first-token sample to
/// read. Its receipt says the admission was not applicable instead of
/// printing a green verdict that nothing measured.
#[tokio::test]
async fn e2e__a_remote_lane_reports_its_admission_as_not_applicable() {
    let remote = spawn_scripted(vec![Reply::completion(r#"{"city": "Oslo"}"#)]);
    let cfg = with_remote(auto_config(), "far", &remote.base);
    let ts = start(cfg).await;
    let outcome = chat(&ts.base, &schema_request("Name one city."), &[]).await;
    ts.state.sup.shutdown_all().await.unwrap();

    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert!(
        outcome.receipt.contains(" admission=n/a "),
        "{}",
        outcome.receipt
    );
    assert!(
        !outcome.receipt.contains("admission=green"),
        "{}",
        outcome.receipt
    );
}

/// 11b. The receipt carries a cost ledger: every stage is charged its
/// own wall time and the tokens its rounds reported, the engine time
/// sums the rounds whose engine reported timings, and the run states
/// whether the lane stands behind its answer. The pair's statistics
/// total the same cost, so the cost per accepted answer can be read off
/// the stats endpoint.
#[tokio::test]
async fn e2e__receipt_ledgers_each_stage_with_its_own_time_tokens_and_engine_time() {
    // Each round reports its own usage. First attempt: 100/7 tokens,
    // 12.4 + 3.2 = 15.6 ms of engine time. Repair: 30/2 tokens, 14 ms.
    let remote = spawn_scripted(vec![
        costed_reply("not json", 100, 7, 12.4, 3.2),
        costed_reply(r#"{"city": "Oslo"}"#, 30, 2, 8.0, 6.0),
    ]);
    let cfg = with_remote(auto_config(), "far", &remote.base);
    let ts = start(cfg).await;
    let outcome = chat(&ts.base, &schema_request("Name one city."), &[]).await;
    ts.state.sup.shutdown_all().await.unwrap();

    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert_eq!(remote.calls(), 2);
    let receipt = &outcome.receipt;
    for expected in [
        "calls=2",
        "route=direct>repair",
        "stop=repaired",
        "accepted=yes",
    ] {
        assert!(
            receipt.contains(expected),
            "{receipt} must contain {expected}"
        );
    }
    let stages = receipt
        .split_whitespace()
        .find(|field| field.starts_with("stages="))
        .unwrap_or_else(|| panic!("no stage ledger: {receipt}"));
    let stages: Vec<&str> = stages.trim_start_matches("stages=").split(',').collect();
    assert_eq!(stages.len(), 2, "{stages:?}");
    assert!(
        stages[0].starts_with("first:") && stages[0].ends_with("/100/7"),
        "{}",
        stages[0]
    );
    assert!(
        stages[1].starts_with("repair:") && stages[1].ends_with("/30/2"),
        "{receipt}"
    );
    // 16 ms (15.6 rounded) + 14 ms.
    assert!(receipt.contains(" engine_ms=30 "), "{receipt}");
    // The client-visible usage stays the returned answer's own.
    assert_eq!(outcome.body["usage"]["prompt_tokens"], json!(130));
    assert_eq!(outcome.body["usage"]["completion_tokens"], json!(9));

    let pairs = stats_pairs(&ts.base).await;
    let pair = pairs
        .iter()
        .find(|pair| pair["model"] == "far:m1" && pair["task_family"] == "schema")
        .unwrap_or_else(|| panic!("no pair for far:m1/schema: {pairs:?}"));
    for (key, expected) in [
        ("requests", 1),
        ("calls", 2),
        ("accepted", 1),
        ("prompt_tokens", 130),
        ("completion_tokens", 9),
        ("engine_ms", 30),
    ] {
        assert_eq!(pair[key], json!(expected), "{key} of {pair}");
    }
    // The repair round alone is priced apart, at its own tokens and
    // engine time; the first attempt is every request's cost, not a stage.
    let repair = &pair["stage_spend"]["repair"];
    for (key, expected) in [
        ("runs", 1),
        ("prompt_tokens", 30),
        ("completion_tokens", 2),
        ("engine_ms", 14),
    ] {
        assert_eq!(repair[key], json!(expected), "{key} of {repair}");
    }
    assert!(
        repair["wall_ms"].is_u64(),
        "the repair's wall time is counted: {repair}"
    );
    assert_eq!(pair["stage_spend"]["think"]["runs"], json!(0));
}

/// 11c. A run the lane cannot stand behind is not an accepted answer,
/// though its cost is still totalled: the receipt says so, and the
/// pair's accepted count stays at zero while every round the ladder
/// spent - the first attempt, the repair and the sampling burst - is
/// counted exactly once.
#[tokio::test]
async fn e2e__a_run_that_never_passes_is_costed_but_not_accepted() {
    let remote = spawn_scripted(vec![Reply::completion("not json")]);
    let cfg = with_remote(auto_config(), "far", &remote.base);
    let ts = start(cfg).await;
    let outcome = chat(&ts.base, &schema_request("Name one city."), &[]).await;
    ts.state.sup.shutdown_all().await.unwrap();

    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    let rounds = remote.calls();
    assert!(
        rounds >= 2,
        "the repair at least ran: {rounds} rounds, receipt {}",
        outcome.receipt
    );
    let receipt = &outcome.receipt;
    assert!(receipt.contains("accepted=no"), "{receipt}");
    assert!(
        receipt.contains(&format!(" calls={rounds} ")),
        "the receipt counts every round: {receipt}"
    );
    // The scripted rounds report usage but no timings: tokens are
    // totalled, engine time is absent rather than zero.
    assert!(!receipt.contains("engine_ms="), "{receipt}");

    let pairs = stats_pairs(&ts.base).await;
    let pair = pairs
        .iter()
        .find(|pair| pair["model"] == "far:m1" && pair["task_family"] == "schema")
        .unwrap_or_else(|| panic!("no pair for far:m1/schema: {pairs:?}"));
    // Each scripted round reports 10 prompt / 5 completion tokens.
    let rounds_u64 = u64::try_from(rounds).unwrap();
    for (key, expected) in [
        ("requests", json!(1)),
        ("calls", json!(rounds_u64)),
        ("accepted", json!(0)),
        ("prompt_tokens", json!(10 * rounds_u64)),
        ("completion_tokens", json!(5 * rounds_u64)),
        ("engine_ms", json!(0)),
    ] {
        assert_eq!(pair[key], expected, "{key} of {pair}");
    }
}

/// 12. Best-of-N keeps its own lane: the adaptive header and the
/// best-of knob coexist, best-of refusing on the byte-faithful chat
/// lane exactly as before (its working lanes are covered by the
/// existing suites, which this run keeps green unmodified).
#[tokio::test]
async fn e2e__best_of_is_refused_on_the_chat_lane_as_before() {
    // The refusal sits behind the remote branch: it fires for locally
    // resolved models.
    let cfg = config_with_keys();
    let ts = start(cfg).await;
    let mut request = json!({
        "model": "m1",
        "stream": false,
        "best_of": 2,
        "messages": [{"role": "user", "content": UNIT_PROMPT}],
    });
    request["best_of"] = json!(2);
    let outcome = chat(&ts.base, &request, &[("x-blazar-adaptive", "auto")]).await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(
        outcome.status,
        reqwest::StatusCode::BAD_REQUEST,
        "best_of is not available on /v1/chat/completions"
    );
}

/// Lifecycle: the upstream hangs past the deadline - a 504, the
/// in-flight guard released (the next request is admitted and
/// succeeds), and nothing left running.
#[tokio::test]
async fn e2e__deadline_504s_a_hanging_upstream_and_the_next_request_succeeds() {
    // The local lane holds the InFlightGuard for the whole adaptive
    // request; a stub child parked on a marker token models the hang.
    let hang_file = std::env::temp_dir().join(format!("adaptive-hang-{}.once", std::process::id()));
    let cfg = blazar_core::Config {
        child_header_timeout_secs: 1,
        adaptive: blazar_core::AdaptiveConfig {
            mode: Some(blazar_core::AdaptiveMode::Auto),
            deadline_secs: 1,
            ..blazar_core::AdaptiveConfig::default()
        },
        ..config_with_keys()
    };
    let ts = start_env(
        cfg,
        &[
            ("STUB_HANG_ON", "hang-token-42"),
            (
                "STUB_HANG_ONCE_FILE",
                hang_file.to_str().unwrap_or_default(),
            ),
        ],
    )
    .await;
    let began = std::time::Instant::now();
    let outcome = chat(
        &ts.base,
        &json!({
            "model": "m1",
            "stream": false,
            "messages": [{"role": "user", "content": "hang-token-42"}],
        }),
        &[],
    )
    .await;
    let elapsed = began.elapsed();
    assert_eq!(
        outcome.status,
        reqwest::StatusCode::GATEWAY_TIMEOUT,
        "the deadline returns a 504, got {} in {elapsed:?}",
        outcome.status
    );
    assert!(
        elapsed < Duration::from_secs(30),
        "bounded by the deadline, took {elapsed:?}"
    );
    // The guard is released: a second request is admitted and succeeds
    // on the respawned child.
    let second = chat(
        &ts.base,
        &json!({
            "model": "m1",
            "stream": false,
            "messages": [{"role": "user", "content": "plain follow-up"}],
        }),
        &[],
    )
    .await;
    assert_eq!(
        second.status,
        reqwest::StatusCode::OK,
        "the second request must succeed after the failure"
    );
    let _ = std::fs::remove_file(&hang_file);
    ts.state.sup.shutdown_all().await.unwrap();
}

/// 13. Streaming under `deep` on the remote lane: the controller runs
/// the consensus vote, and the finished answer is delivered as a
/// well-formed SSE stream with the receipt as a real response header -
/// never inside the chunks.
#[tokio::test]
async fn e2e__streaming_deep_delivers_a_well_formed_sse_stream_with_the_receipt_as_a_header() {
    // The first attempt and the repair come back empty, so the rescue-only
    // consensus vote runs and its plurality answer wins.
    let remote = spawn_scripted(vec![
        Reply::completion(""),
        Reply::completion(""),
        Reply::completion("60 minutes"),
        Reply::completion("60 minutes"),
    ]);
    let cfg = with_remote(deep_config(), "far", &remote.base);
    let ts = start(cfg).await;
    let mut request = plain_request(UNIT_PROMPT);
    request["stream"] = json!(true);
    request["stream_options"] = json!({"include_usage": true});
    let outcome = chat_stream(
        &ts.base,
        &request,
        &[(
            "x-blazar-adaptive-budget",
            "max_calls=4;max_parallel=3;deadline_ms=5000",
        )],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert!(
        outcome.content_type.starts_with("text/event-stream"),
        "content type: {}",
        outcome.content_type
    );
    // Chunk sequence: role, content, finish, usage, [DONE].
    assert_eq!(outcome.events.len(), 5, "{:?}", outcome.events);
    let role: Value = serde_json::from_str(&outcome.events[0]).expect("role frame is JSON");
    assert_eq!(role["object"], json!("chat.completion.chunk"));
    assert_eq!(role["model"], json!("m1"));
    assert_eq!(role["choices"][0]["delta"]["role"], json!("assistant"));
    assert_eq!(role["choices"][0]["finish_reason"], serde_json::Value::Null);
    let content: Value = serde_json::from_str(&outcome.events[1]).expect("content frame is JSON");
    assert_eq!(
        content["choices"][0]["delta"]["content"],
        json!("60 minutes")
    );
    let finish: Value = serde_json::from_str(&outcome.events[2]).expect("finish frame is JSON");
    assert_eq!(finish["choices"][0]["delta"], json!({}));
    assert_eq!(finish["choices"][0]["finish_reason"], json!("stop"));
    let usage: Value = serde_json::from_str(&outcome.events[3]).expect("usage frame is JSON");
    assert_eq!(usage["choices"], json!([]));
    // Four rounds of prompt 10 / completion 5, summed by the controller.
    assert_eq!(usage["usage"]["prompt_tokens"], json!(40));
    assert_eq!(usage["usage"]["completion_tokens"], json!(20));
    assert_eq!(usage["usage"]["total_tokens"], json!(60));
    assert_eq!(outcome.events[4], "[DONE]");
    assert_eq!(outcome.content(), "60 minutes", "the plurality answer wins");
    for expected in [
        "mode=deep",
        "route=direct>repair>parallel",
        "selection=consensus",
        "agreement=2/4",
        "stop=consensus",
        "calls=4",
    ] {
        assert!(
            outcome.receipt.contains(expected),
            "receipt must contain {expected}: {}",
            outcome.receipt
        );
    }
    // The receipts never ride inside the chunks.
    assert!(
        !outcome.raw.contains("x-blazar-adaptive"),
        "receipt leaked into the stream: {}",
        outcome.raw
    );
    assert!(!outcome.raw.contains("mode=deep"), "{}", outcome.raw);
}

/// 14. Streaming under `auto` with no trusted check on the remote lane:
/// a Direct-only plan keeps the legacy forward - no receipt, the
/// upstream's own answer relayed unchanged, stream flag untouched.
#[tokio::test]
async fn e2e__streaming_auto_direct_only_keeps_the_legacy_remote_answer() {
    let remote = spawn_scripted(vec![Reply::completion("60 minutes")]);
    let cfg = with_remote(auto_config(), "far", &remote.base);
    let ts = start(cfg).await;
    let mut request = plain_request(UNIT_PROMPT);
    request["stream"] = json!(true);
    let outcome = chat_stream(&ts.base, &request, &[("x-blazar-adaptive", "auto")]).await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert!(
        outcome.receipt.is_empty(),
        "no receipt on the legacy streaming path: {}",
        outcome.receipt
    );
    // The legacy forward relays the upstream's own answer shape: the
    // scripted remote answers a buffered completion, so the caller
    // gets exactly that JSON body, not a synthesized stream.
    assert!(
        outcome.content_type.starts_with("application/json"),
        "content type: {}",
        outcome.content_type
    );
    assert_eq!(remote.calls(), 1, "one upstream call, nothing else");
    assert_eq!(
        remote.request(0)["stream"],
        json!(true),
        "the forward keeps stream:true untouched"
    );
    let body: Value =
        serde_json::from_str(&outcome.raw).expect("the relayed body is the upstream JSON");
    assert_eq!(
        body["choices"][0]["message"]["content"],
        json!("60 minutes")
    );
}

/// A streaming tail that the recovery touched ends with an SSE comment
/// receipt after [DONE]: headers precede the body, so a post-hoc receipt
/// cannot ride one, and `OpenAI` clients ignore comment lines.
fn assert_receipt_comment_after_done(outcome: &StreamOutcome, expected: &[&str]) {
    assert!(
        outcome.receipt.is_empty(),
        "no receipt header on the streaming tail-recovery path: {}",
        outcome.receipt
    );
    let done_at = outcome.raw.find("[DONE]").expect("[DONE] in the stream");
    let receipt_at = outcome
        .raw
        .find(": x-blazar-adaptive-result")
        .expect("the receipt comment in the stream");
    assert!(
        receipt_at > done_at,
        "the receipt comment follows [DONE]: {}",
        outcome.raw
    );
    for fragment in expected {
        assert!(
            outcome.raw.contains(fragment),
            "the receipt comment must contain {fragment}: {}",
            outcome.raw
        );
    }
}

/// 14c. The optimistic tail-check lane, opted in: a streamed request
/// under a trusted check alone keeps the lane's own stream instead of
/// the buffered synthesized one. The role and reasoning frames are the
/// caller's the moment they exist; the answer is held from its first
/// content token and judged at the stream's end. Here the held answer
/// violates the request's schema, so one buffered repair round
/// replaces it in the tail and the receipt rides an SSE comment after
/// [DONE] naming the checks that judged it.
#[tokio::test]
async fn e2e__optimistic_stream__a_failed_check_repairs_the_held_answer_in_the_tail() {
    let remote = spawn_scripted(vec![
        Reply::thinking_stream("reasoning it through", "Paris"),
        Reply::completion("{\"city\":\"Paris\"}"),
    ]);
    let mut cfg = with_remote(auto_config(), "far", &remote.base);
    cfg.adaptive.optimistic_stream = true;
    let ts = start(cfg).await;
    let mut request = schema_request("Name one city.");
    request["stream"] = json!(true);
    let outcome = chat_stream(
        &ts.base,
        &request,
        &[
            ("x-blazar-adaptive", "auto"),
            (
                "x-blazar-adaptive-budget",
                "max_calls=4;max_parallel=3;deadline_ms=30000",
            ),
        ],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert!(
        outcome.content_type.starts_with("text/event-stream"),
        "content type: {}",
        outcome.content_type
    );
    assert_eq!(
        outcome.content(),
        "{\"city\":\"Paris\"}",
        "the repaired answer"
    );
    assert!(
        outcome.raw.contains("reasoning it through"),
        "the reasoning streams live under the optimistic lane: {}",
        outcome.raw
    );
    assert!(
        !outcome.raw.contains("\"content\":\"Paris\""),
        "the failed held answer never reaches the caller: {}",
        outcome.raw
    );
    assert!(
        outcome.raw.contains("\"finish_reason\":\"stop\""),
        "the caller sees the repaired terminal frame: {}",
        outcome.raw
    );
    assert_receipt_comment_after_done(
        &outcome,
        &[
            "mode=auto",
            "route=direct>repair",
            "checks=schema,contract,steps",
            "calls=2",
            "stage=repair",
            "selection=repair",
            "stop=repaired",
        ],
    );
}

/// 14d. The optimistic lane on a passing answer: the held bytes are
/// released verbatim - same frames, same timing, no receipt comment,
/// because nothing was repaired and no check failed.
#[tokio::test]
async fn e2e__optimistic_stream__a_passing_check_releases_the_held_bytes_verbatim() {
    let remote = spawn_scripted(vec![Reply::thinking_stream(
        "sure of this one",
        "{\"city\":\"Paris\"}",
    )]);
    let mut cfg = with_remote(auto_config(), "far", &remote.base);
    cfg.adaptive.optimistic_stream = true;
    let ts = start(cfg).await;
    let mut request = schema_request("Name one city.");
    request["stream"] = json!(true);
    let outcome = chat_stream(
        &ts.base,
        &request,
        &[
            ("x-blazar-adaptive", "auto"),
            (
                "x-blazar-adaptive-budget",
                "max_calls=4;max_parallel=3;deadline_ms=30000",
            ),
        ],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert_eq!(outcome.content(), "{\"city\":\"Paris\"}");
    assert!(
        outcome.raw.contains("sure of this one"),
        "the reasoning streams live: {}",
        outcome.raw
    );
    assert!(
        outcome
            .raw
            .contains("\"content\":\"{\\\"city\\\":\\\"Paris\\\"}\""),
        "the passing answer's own frames are released verbatim: {}",
        outcome.raw
    );
    assert!(
        !outcome.raw.contains("x-blazar-adaptive-result"),
        "a passing optimistic stream carries no receipt: {}",
        outcome.raw
    );
    assert_eq!(
        outcome.events.last(),
        Some(&"[DONE]".to_string()),
        "the stream terminates: {:?}",
        outcome.events
    );
}

/// 14a. Streaming under `auto` with no trusted check on the remote lane:
/// the first stream rambles - it opens the turn, thinks, and is cut off
/// by the token limit without answering. The gateway forwards the
/// already-seen reasoning chunks untouched, holds the tail, repairs the
/// non-answer with one buffered round, appends the repaired answer as
/// new chunks with a corrected finish reason, and closes the stream with
/// the receipt as an SSE comment after [DONE].
#[tokio::test]
async fn e2e__streaming_auto_repairs_a_rambling_first_attempt_in_the_tail() {
    let remote = spawn_scripted(vec![Reply::rambling_stream(), Reply::completion("111")]);
    let cfg = with_remote(auto_config(), "far", &remote.base);
    let ts = start(cfg).await;
    let mut request = plain_request("why is the sky blue?");
    request["stream"] = json!(true);
    let outcome = chat_stream(
        &ts.base,
        &request,
        &[
            ("x-blazar-adaptive", "auto"),
            (
                "x-blazar-adaptive-budget",
                "max_calls=4;max_parallel=3;deadline_ms=30000",
            ),
        ],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert!(
        outcome.content_type.starts_with("text/event-stream"),
        "content type: {}",
        outcome.content_type
    );
    assert!(
        outcome.raw.contains("let me think about this at length"),
        "the ramble's pre-terminal chunks pass through byte-faithfully: {}",
        outcome.raw
    );
    assert_eq!(outcome.content(), "111", "the tail is the repaired answer");
    assert!(
        !outcome.raw.contains("\"finish_reason\":\"length\""),
        "the ramble's held terminal frame never reaches the caller: {}",
        outcome.raw
    );
    assert!(
        outcome.raw.contains("\"finish_reason\":\"stop\""),
        "the caller sees the repaired terminal frame: {}",
        outcome.raw
    );
    assert_eq!(
        outcome.events.last(),
        Some(&"[DONE]".to_string()),
        "the stream terminates: {:?}",
        outcome.events
    );
    // Headers precede the body, so a post-hoc receipt cannot ride one:
    // it rides an SSE comment after [DONE], which OpenAI clients ignore.
    assert_receipt_comment_after_done(
        &outcome,
        &[
            "mode=auto",
            "route=direct>repair",
            "route_reason=no_trusted_check,repair_after_contract_failure",
            "checks=contract,steps",
            "calls=2",
            "selection=repair",
            "stages=repair:",
            "accepted=yes",
            "stop=repaired",
        ],
    );
    assert_eq!(remote.calls(), 2, "the first attempt plus one repair");
    assert_eq!(
        remote.request(0)["stream"],
        json!(true),
        "the first attempt forwards the caller's stream flag untouched"
    );
    assert_eq!(
        remote.request(1)["stream"],
        json!(false),
        "the repair round is buffered"
    );
    let repair_round = remote.request(1);
    let repair_prompt = repair_round["messages"]
        .as_array()
        .expect("the repair round carries messages")
        .last()
        .expect("the repair round appends its instruction")["content"]
        .as_str()
        .expect("the instruction is text");
    assert!(
        repair_prompt.contains("objective response-contract check"),
        "the repair quotes the failed check: {repair_prompt}"
    );
    assert_eq!(
        repair_round.pointer("/chat_template_kwargs"),
        None,
        "a remote retry is a plain re-ask: no template toggle is invented"
    );
}

/// 14b. A stream that showed part of an answer before it ran out of tokens
/// is the caller's to keep: the gateway releases the held tail untouched,
/// spends nothing on a repair, and leaves no receipt behind.
#[tokio::test]
async fn e2e__streaming_auto_releases_a_partially_shown_answer_untouched() {
    let remote = spawn_scripted(vec![Reply::truncated_stream("1"), Reply::completion("111")]);
    let cfg = with_remote(auto_config(), "far", &remote.base);
    let ts = start(cfg).await;
    let mut request = plain_request("why is the sky blue?");
    request["stream"] = json!(true);
    let out = chat_stream(&ts.base, &request, &[("x-blazar-adaptive", "auto")]).await;

    assert_eq!(out.status, 200);
    assert_eq!(out.content_type, "text/event-stream");
    assert_eq!(
        out.content(),
        "1",
        "the shown tokens are what the caller keeps"
    );
    assert!(
        out.raw.contains("\"finish_reason\":\"length\""),
        "the original terminal frame is released: {}",
        out.raw
    );
    assert!(
        !out.raw.contains("x-blazar-adaptive-result"),
        "an untouched tail leaves no receipt: {}",
        out.raw
    );
    assert_eq!(out.events.last().map(String::as_str), Some("[DONE]"));
    assert_eq!(remote.calls(), 1, "a shown answer is never repaired");
}

/// 15. A streaming request that needs repair: two upstream calls, both
/// buffered, and the streamed answer is the repaired one.
#[tokio::test]
async fn e2e__streaming_schema_repair_streams_the_repaired_answer() {
    let remote = spawn_scripted(vec![
        Reply::completion("not json at all"),
        Reply::completion(r#"{"city": "Oslo"}"#),
    ]);
    let cfg = with_remote(auto_config(), "far", &remote.base);
    let ts = start(cfg).await;
    let mut request = schema_request("Name one city.");
    request["stream"] = json!(true);
    let outcome = chat_stream(&ts.base, &request, &[]).await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert!(
        outcome.content_type.starts_with("text/event-stream"),
        "content type: {}",
        outcome.content_type
    );
    assert_eq!(
        outcome.content(),
        r#"{"city": "Oslo"}"#,
        "the streamed answer is the repaired one"
    );
    assert_eq!(remote.calls(), 2, "one attempt plus one targeted repair");
    assert_eq!(
        outcome.events.last(),
        Some(&"[DONE]".to_string()),
        "the stream terminates: {:?}",
        outcome.events
    );
    // The controller mediates buffered rounds: the upstream never saw
    // stream:true.
    for call in 0..2 {
        assert_eq!(
            remote.request(call)["stream"],
            json!(false),
            "child round {call} was buffered"
        );
    }
    for expected in [
        "mode=auto",
        "route=direct>repair",
        "stop=repaired",
        "selection=repair",
        "calls=2",
    ] {
        assert!(
            outcome.receipt.contains(expected),
            "receipt must contain {expected}: {}",
            outcome.receipt
        );
    }
}

/// 16. Deadline mid-repair on a streaming request: the best answer so
/// far streams out with the honest stop value.
#[tokio::test]
async fn e2e__streaming_deadline_mid_repair_streams_the_best_answer_so_far() {
    let remote = spawn_scripted(vec![
        Reply::completion("not json at all"),
        // The repair round never answers.
        Reply::parked(),
    ]);
    let cfg = with_remote(auto_config(), "far", &remote.base);
    let ts = start(cfg).await;
    let mut request = schema_request("Name one city.");
    request["stream"] = json!(true);
    let began = std::time::Instant::now();
    let outcome = chat_stream(
        &ts.base,
        &request,
        &[(
            "x-blazar-adaptive-budget",
            "max_calls=3;max_parallel=2;deadline_ms=1000",
        )],
    )
    .await;
    let elapsed = began.elapsed();
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(
        outcome.status,
        reqwest::StatusCode::OK,
        "a mid-run deadline still streams the best answer, in {elapsed:?}"
    );
    assert!(
        outcome.content_type.starts_with("text/event-stream"),
        "content type: {}",
        outcome.content_type
    );
    assert_eq!(
        outcome.content(),
        "not json at all",
        "the best answer so far is the first attempt"
    );
    assert_eq!(
        remote.calls(),
        2,
        "the first attempt plus the parked repair attempt"
    );
    for expected in ["stop=deadline", "selection=first_attempt"] {
        assert!(
            outcome.receipt.contains(expected),
            "the stop value is honest: {}",
            outcome.receipt
        );
    }
    assert!(
        elapsed < Duration::from_secs(30),
        "bounded by the deadline, took {elapsed:?}"
    );
}

/// 17. Budget exhaustion mid-run on a streaming request: the same
/// honest delivery - the best answer, `stop=budget`.
#[tokio::test]
async fn e2e__streaming_budget_exhaustion_streams_the_best_answer() {
    let remote = spawn_scripted(vec![
        Reply::completion("not json"),
        Reply::completion("still not json"),
    ]);
    let cfg = with_remote(auto_config(), "far", &remote.base);
    let ts = start(cfg).await;
    let mut request = schema_request("Name one city.");
    request["stream"] = json!(true);
    let outcome = chat_stream(
        &ts.base,
        &request,
        &[(
            "x-blazar-adaptive-budget",
            "max_calls=2;max_parallel=2;deadline_ms=5000",
        )],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert_eq!(
        outcome.content(),
        "not json",
        "the first answer stands when the budget runs out"
    );
    assert_eq!(remote.calls(), 2, "the tightened budget bound the calls");
    assert!(
        outcome.receipt.contains("stop=budget"),
        "the stop value is honest: {}",
        outcome.receipt
    );
}

/// 18. The local lane: streaming under `deep` enters the controller (the
/// plan is not Direct-only), and a passing stub answer needs no rescue -
/// the vote never runs and the receipt says the first attempt stands.
#[tokio::test]
async fn e2e__streaming_local_deep_enters_the_controller_and_streams_sse() {
    let ts = start(deep_config()).await;
    let request = json!({
        "model": "m1",
        "stream": true,
        "stream_options": {"include_usage": true},
        "messages": [{"role": "user", "content": "hello stream"}],
    });
    let outcome = chat_stream(&ts.base, &request, &[]).await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert!(
        outcome.content_type.starts_with("text/event-stream"),
        "content type: {}",
        outcome.content_type
    );
    assert_eq!(outcome.content(), "stub:m1:hello stream");
    assert_eq!(
        outcome.events.last(),
        Some(&"[DONE]".to_string()),
        "the stream terminates: {:?}",
        outcome.events
    );
    // The passing stub answer needs no rescue: one call, first attempt kept.
    for expected in ["mode=deep", "route=direct", "calls=1", "stop=first_pass"] {
        assert!(
            outcome.receipt.contains(expected),
            "receipt must contain {expected}: {}",
            outcome.receipt
        );
    }
    assert!(
        !outcome.raw.contains("x-blazar-adaptive"),
        "{}",
        outcome.raw
    );
}

/// 19. The local lane legacy pin: streaming under `auto` (a Direct-only
/// plan) is byte-identical to streaming without the header - same
/// chunks, same framing, no receipt.
#[tokio::test]
async fn e2e__streaming_local_auto_direct_only_is_byte_identical_legacy() {
    let ts = start(auto_config()).await;
    let request = json!({
        "model": "m1",
        "stream": true,
        "messages": [{"role": "user", "content": "legacy stream baseline"}],
    });
    let baseline = chat_stream(&ts.base, &request, &[]).await;
    let adaptive = chat_stream(&ts.base, &request, &[("x-blazar-adaptive", "auto")]).await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(baseline.status, reqwest::StatusCode::OK);
    assert!(
        baseline.content_type.starts_with("text/event-stream"),
        "content type: {}",
        baseline.content_type
    );
    assert!(
        baseline.raw.ends_with("data: [DONE]\n\n"),
        "the stub's own stream terminates: {}",
        baseline.raw
    );
    // Byte-identical body: same chunks, same order, no synthesized
    // framing and no receipt.
    assert_eq!(
        baseline.raw, adaptive.raw,
        "a Direct-only plan must not change one byte of the legacy stream"
    );
    assert_eq!(baseline.receipt, String::new());
    assert_eq!(adaptive.receipt, String::new());
}

/// 19a. A Direct-only stream still files its cost: the usage frame the
/// stub sends behind its finish reason (the caller asked for one) lands
/// in the pair's token totals, though no stage ledger exists for a
/// stream the lane itself framed.
#[tokio::test]
async fn e2e__streaming_direct_only_files_the_usage_frame_in_the_pair_totals() {
    let ts = start(auto_config()).await;
    let request = json!({
        "model": "m1",
        "stream": true,
        "stream_options": {"include_usage": true},
        "messages": [{"role": "user", "content": "a plain streamed answer"}],
    });
    let outcome = chat_stream(&ts.base, &request, &[("x-blazar-adaptive", "auto")]).await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert_eq!(outcome.content(), "stub:m1:a plain streamed answer");

    let pairs = stats_pairs(&ts.base).await;
    let pair = pairs
        .iter()
        .find(|pair| pair["model"] == "m1" && pair["task_family"] == "chat")
        .expect("the streamed request is filed under its pair");
    assert_eq!(pair["requests"], json!(1), "{pair}");
    assert_eq!(pair["calls"], json!(1), "{pair}");
    assert_eq!(pair["accepted"], json!(1), "{pair}");
    let prompt = pair["prompt_tokens"]
        .as_u64()
        .expect("prompt_tokens is a count");
    let completion = pair["completion_tokens"]
        .as_u64()
        .expect("completion_tokens is a count");
    assert!(
        prompt > 0,
        "the usage frame behind the finish reason is read: {pair}"
    );
    assert!(
        completion > 0,
        "the usage frame behind the finish reason is read: {pair}"
    );
    assert_eq!(
        pair["engine_ms"],
        json!(0),
        "a stream reports no engine time"
    );
}

/// 20. The stats endpoint: pairs and evaluator breakers as JSON, under
/// the `/api` family's key policy (admin reads, a scoped inference key
/// is refused, a missing key is a 401 from the shared middleware).
#[tokio::test]
async fn e2e__stats_endpoint_serves_pairs_and_breakers_under_the_key_policy() {
    let verifier = spawn_scripted(vec![Reply::json(
        "500 Internal Server Error",
        String::new(),
    )]);
    let remote = spawn_scripted(vec![Reply::completion("60 minutes")]);
    let mut cfg = auto_config();
    cfg.reasoning_verifier = Some(blazar_core::ReasoningVerifierConfig {
        url: format!("{}/score", verifier.base),
        ..blazar_core::ReasoningVerifierConfig::default()
    });
    let cfg = with_remote(cfg, "far", &remote.base);
    let ts = start(cfg).await;
    // One adaptive request: the contract passes, the verifier abstains
    // (its endpoint answered 500), and the pair + the breaker entry
    // both land in the runtime.
    let outcome = chat(&ts.base, &plain_request(UNIT_PROMPT), &[]).await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert_eq!(verifier.calls(), 1);

    let admin = client()
        .get(format!("{}/api/adaptive/stats", ts.base))
        .bearer_auth("plm_admin")
        .send()
        .await
        .unwrap();
    assert_eq!(admin.status(), reqwest::StatusCode::OK);
    let stats: Value = admin.json().await.unwrap();
    assert_eq!(stats["object"], json!("blazar.adaptive.stats"));
    let pairs = stats["pairs"].as_array().expect("pairs is a list");
    assert_eq!(pairs.len(), 1, "one (model, family) pair: {stats}");
    assert_eq!(pairs[0]["model"], json!("far:m1"));
    // A plain request guarded only by the (abstaining) verifier lands
    // under the `verifier` family: the D1 vocabulary split gives
    // verifier-guarded pairs their own statistics, so their gain never
    // rides the schema pairs' numbers.
    assert_eq!(pairs[0]["task_family"], json!("verifier"));
    assert_eq!(pairs[0]["requests"], json!(1));
    assert_eq!(pairs[0]["first_pass"], json!(1.0));
    assert_eq!(pairs[0]["gain"], json!(0.0), "nothing rescued the answer");
    let breakers = stats["breakers"]
        .as_object()
        .expect("breakers is an object");
    let endpoint = format!("{}/score", verifier.base);
    let breaker = breakers
        .get(&endpoint)
        .unwrap_or_else(|| panic!("breaker entry for {endpoint}: {stats}"));
    assert_eq!(breaker["state"], json!("closed"));
    assert_eq!(breaker["failures"], json!(1));

    // A model-scoped key is control-plane refused; a missing key is the
    // middleware's 401.
    let scoped = client()
        .get(format!("{}/api/adaptive/stats", ts.base))
        .bearer_auth("plm_ci")
        .send()
        .await
        .unwrap();
    assert_eq!(scoped.status(), reqwest::StatusCode::FORBIDDEN);
    let unauthenticated = client()
        .get(format!("{}/api/adaptive/stats", ts.base))
        .send()
        .await
        .unwrap();
    assert_eq!(unauthenticated.status(), reqwest::StatusCode::UNAUTHORIZED);
}

/// 20a. The learned reasoning length is measured where the answer is
/// delivered: a buffered first attempt reports the reasoning its message
/// carries, a streamed one the reasoning its deltas showed, and the
/// stats endpoint serves the averages for the pair.
#[tokio::test]
async fn e2e__stats_measure_the_reasoning_length_of_passing_first_attempts() {
    let remote = spawn_scripted(vec![
        Reply::thinking_completion("plan briefly", "42"),
        Reply::thinking_stream("a longer plan", "42"),
    ]);
    let cfg = with_remote(auto_config(), "far", &remote.base);
    let ts = start(cfg).await;
    let buffered = chat(&ts.base, &plain_request(UNIT_PROMPT), &[]).await;
    let mut streamed = plain_request(UNIT_PROMPT);
    streamed["stream"] = json!(true);
    let streamed = chat_stream(&ts.base, &streamed, &[("x-blazar-adaptive", "auto")]).await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(buffered.status, reqwest::StatusCode::OK);
    assert_eq!(buffered.content(), "42");
    assert_eq!(streamed.status, reqwest::StatusCode::OK);
    assert_eq!(streamed.content(), "42");
    assert!(
        streamed.receipt.is_empty(),
        "a passing stream keeps the legacy delivery: {}",
        streamed.receipt
    );

    let stats: Value = client()
        .get(format!("{}/api/adaptive/stats", ts.base))
        .bearer_auth("plm_admin")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let pairs = stats["pairs"].as_array().expect("pairs is a list");
    assert_eq!(pairs.len(), 1, "both attempts belong to one pair: {stats}");
    let pair = &pairs[0];
    assert_eq!(pair["requests"], json!(2));
    assert_eq!(pair["reasoning_samples"], json!(2));
    assert_eq!(pair["first_pass"], json!(1.0));
    // 12 characters seed the mean; 13 move it one step and open the
    // variance, measured from the mean before the step.
    let mean = pair["reasoning_chars"].as_f64().expect("a number");
    assert!((mean - 12.02).abs() < 1e-9, "mean: {mean}");
    let variance = pair["reasoning_variance"].as_f64().expect("a number");
    assert!((variance - 0.0196).abs() < 1e-9, "variance: {variance}");
}

/// One model asked for under two spellings - the case-folded name and the
/// `latest` tag both resolve to the same lane - feeds ONE learned pair,
/// whether the answer arrived buffered or streamed. The pair is keyed on
/// the model the gateway resolved, never on the spelling the caller
/// happened to write; otherwise every learned gate (gain, reasoning
/// budget, search, decomposition) would split by spelling and by lane.
#[tokio::test]
async fn e2e__one_model_under_two_spellings_feeds_one_learned_pair() {
    let ts = start(auto_config()).await;
    let buffered = json!({
        "model": "M1",
        "stream": false,
        "messages": [{"role": "user", "content": "name the capital of France"}],
    });
    let outcome = chat(&ts.base, &buffered, &[]).await;
    let streamed = json!({
        "model": "m1:latest",
        "stream": true,
        "messages": [{"role": "user", "content": "name the capital of France"}],
    });
    let stream = chat_stream(&ts.base, &streamed, &[("x-blazar-adaptive", "auto")]).await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert_eq!(stream.status, reqwest::StatusCode::OK);
    assert!(!stream.content().is_empty(), "{}", stream.raw);

    let pairs = stats_pairs(&ts.base).await;
    assert_eq!(pairs.len(), 1, "one model, one pair: {pairs:?}");
    assert_eq!(pairs[0]["model"], json!("m1"));
    assert_eq!(pairs[0]["requests"], json!(2));
    assert_eq!(pairs[0]["task_family"], json!("chat"));
}

/// The headers of a streaming `auto` request in the reasoning-cut tests.
fn streaming_auto_headers() -> Vec<(&'static str, &'static str)> {
    vec![
        ("x-blazar-adaptive", "auto"),
        (
            "x-blazar-adaptive-budget",
            "max_calls=4;max_parallel=3;deadline_ms=30000",
        ),
    ]
}

async fn stream_auto(base: &str) -> StreamOutcome {
    let mut request = plain_request("why is the sky blue?");
    request["stream"] = json!(true);
    chat_stream(base, &request, &streaming_auto_headers()).await
}

/// A reasoning delta of about `chars` characters (never more).
fn reasoning_of(chars: usize) -> Value {
    json!({ "reasoning_content": "thinking ".repeat(chars / 9) })
}

/// A script that teaches the pair how long a passing first attempt
/// reasons (thirty healthy streams), then answers the request under
/// test and every later round with a plain completion whose id differs
/// from the streams'.
fn taught_script(under_test: Reply) -> Vec<Reply> {
    let mut script: Vec<Reply> = (0..30)
        .map(|_| Reply::thinking_stream("a short plan", "42"))
        .collect();
    script.push(under_test);
    let mut repair = Reply::completion("111");
    repair.body = repair.body.replace("chatcmpl-scripted", "chatcmpl-repair");
    script.push(repair);
    script
}

/// The stats pairs a gateway serves.
async fn stats_pairs(base: &str) -> Vec<Value> {
    let stats: Value = client()
        .get(format!("{base}/api/adaptive/stats"))
        .bearer_auth("plm_admin")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    stats["pairs"].as_array().expect("pairs is a list").clone()
}

/// 20d. A caller that vanishes mid-delivery leaves no orphaned work:
/// the run finishes server-side, the pair stats record it, and the
/// very next request is served as if nothing happened. This is the
/// healthy-path half of the long-stall evidence: a dropped client is
/// a delivery failure, never a daemon wedge, and every internal round
/// stays correlatable in the log by its run id.
#[tokio::test]
async fn e2e__a_midstream_client_disconnect_is_recorded_and_does_not_wedge_the_gateway() {
    // The first reply streams a partial answer and then stalls for
    // three seconds before its connection closes (a cut-off stream);
    // the reply after it repairs cleanly.
    let stalling = Reply::stream_of(
        &[json!({"content": "partial answer"})],
        None,
        Some(Duration::from_secs(3)),
    );
    let script = vec![stalling, Reply::completion("next answer")];
    let remote = spawn_scripted(script);
    let cfg = with_remote(auto_config(), "far", &remote.base);
    let ts = start(cfg).await;

    // A raw socket plays the real client: ask for a stream, read until
    // the first SSE frame is on the wire, then hang up on the gateway.
    let addr: SocketAddr = ts
        .base
        .trim_start_matches("http://")
        .parse()
        .expect("the test gateway binds a loopback host:port");
    let mut request = plain_request("why is the sky blue?");
    request["stream"] = json!(true);
    let body = serde_json::to_string(&request).expect("the request serializes");
    let ask = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\n\
         Authorization: Bearer plm_admin\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nx-blazar-adaptive: auto\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    // The raw client runs as blocking work off the async runtime: a
    // current-thread test runtime cannot serve the very request a
    // blocked caller is waiting on, so the socket dance is awaited
    // through `spawn_blocking` and the runtime stays free to answer.
    let addr_string = addr.to_string();
    let vanished = tokio::task::spawn_blocking(move || {
        (|| {
            let mut caller =
                TcpStream::connect(addr_string).map_err(|e| format!("connect: {e}"))?;
            caller
                .write_all(ask.as_bytes())
                .map_err(|e| format!("send: {e}"))?;
            caller
                .set_read_timeout(Some(Duration::from_secs(15)))
                .map_err(|e| format!("timeout: {e}"))?;
            let mut seen = Vec::new();
            let mut byte = [0_u8; 1];
            while !seen.windows(6).any(|window| window == b"data: ") {
                match caller.read(&mut byte) {
                    Ok(1) => seen.push(byte[0]),
                    Ok(_) => {
                        return Err(format!(
                            "the stream ended before its first frame: {}",
                            String::from_utf8_lossy(&seen)
                        ));
                    }
                    Err(error) => {
                        return Err(format!(
                            "reading the first frame failed after {} bytes: {error}",
                            seen.len()
                        ));
                    }
                }
            }
            let seen = seen.len();
            caller
                .shutdown(Shutdown::Both)
                .map_err(|e| format!("shutdown: {e}"))?;
            Ok(seen)
        })()
    });
    vanished
        .await
        .expect("the raw client task completes")
        .expect("the raw client saw a stream frame and vanished");

    // The dropped run still terminates server-side: the pair stats
    // record it once the stalled reply finishes (a bounded wait - a
    // hang here is exactly the wedge this test exists to catch).
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let pairs = stats_pairs(&ts.base).await;
        let recorded = pairs
            .first()
            .and_then(|pair| pair.get("requests"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        if recorded >= 1 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "the dropped request never terminated: {pairs:?}"
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    }

    // The next request is served exactly as if nothing happened. The
    // framing is not the contract here - recovery is - so the answer is
    // asserted on the raw body whichever framing the lane chose.
    let outcome = stream_auto(&ts.base).await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert!(
        outcome.raw.contains("next answer"),
        "the follow-up is answered: {}",
        outcome.raw
    );
    assert_eq!(
        remote.calls(),
        2,
        "the dropped attempt and the follow-up are the only child calls"
    );
}

/// 20b. A first attempt that reasons past the learned budget and then
/// stalls is cut: the gateway hangs up on the stream, re-asks with the
/// reasoning mode off, and appends the answer as the tail long before
/// the stall would have ended. The caller keeps the reasoning already
/// delivered and the stream's own identity; the receipt names the cut
/// and the stats count it.
#[tokio::test]
async fn e2e__streaming_auto_cuts_a_stalled_reasoning_and_repairs_in_the_tail() {
    let stall = Reply::stream_of(&[reasoning_of(4800)], None, Some(Duration::from_secs(20)));
    let remote = spawn_scripted(taught_script(stall));
    let cfg = with_remote(auto_config(), "far", &remote.base);
    let ts = start(cfg).await;
    for _ in 0..30 {
        let seeded = stream_auto(&ts.base).await;
        assert_eq!(
            seeded.content(),
            "42",
            "the pair is taught on healthy streams"
        );
        assert!(
            seeded.receipt.is_empty(),
            "a healthy stream is delivered untouched: {}",
            seeded.raw
        );
    }
    let began = Instant::now();
    let outcome = stream_auto(&ts.base).await;
    let elapsed = began.elapsed();
    ts.state.sup.shutdown_all().await.unwrap();

    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert_eq!(
        outcome.content(),
        "111",
        "the tail is the repaired answer: {}",
        outcome.raw
    );
    assert!(
        elapsed < Duration::from_secs(10),
        "the cut ends the stall long before it would have ended: {elapsed:?}"
    );
    assert!(
        outcome.raw.contains(&"thinking ".repeat(400)),
        "the reasoning the caller already saw stays delivered: {}",
        outcome.raw
    );
    assert_eq!(
        outcome.events.last(),
        Some(&"[DONE]".to_string()),
        "the stream terminates: {:?}",
        outcome.events
    );
    assert!(
        !outcome.raw.contains("chatcmpl-repair"),
        "the tail continues the stream's own identity: {}",
        outcome.raw
    );
    assert_receipt_comment_after_done(
        &outcome,
        &[
            "mode=auto",
            "reasoning_cut_abort",
            "calls=2",
            "selection=repair",
            "stop=repaired",
        ],
    );
    assert_eq!(
        remote.calls(),
        32,
        "thirty taught requests, the cut attempt, and one repair"
    );
    assert_eq!(
        remote.request(31)["stream"],
        json!(false),
        "the repair round is buffered: {}",
        remote.request(31)
    );

    let pairs = stats_pairs(&ts.base).await;
    assert_eq!(pairs.len(), 1, "one pair: {pairs:?}");
    assert_eq!(
        pairs[0]["reasoning_samples"],
        json!(30),
        "a cut attempt does not teach the natural reasoning length"
    );
    assert_eq!(pairs[0]["reasoning_cuts"], json!(1));
    assert_eq!(
        pairs[0]["reasoning_cut_gain"],
        json!(1.0),
        "the cut ended in an answer"
    );
}

/// 20c. The watch only acts on a stream that is still all reasoning: a
/// reasoning inside the budget, and a stream whose answer started
/// before a long reasoning, are delivered untouched with no repair.
#[tokio::test]
async fn e2e__streaming_auto_leaves_a_reasoning_inside_the_budget_and_a_started_answer_alone() {
    let mut script: Vec<Reply> = (0..30)
        .map(|_| Reply::thinking_stream("a short plan", "42"))
        .collect();
    script.push(Reply::stream_of(
        &[reasoning_of(4000), json!({ "content": "77" })],
        Some("stop"),
        None,
    ));
    script.push(Reply::stream_of(
        &[json!({ "content": "9" }), reasoning_of(6000)],
        Some("stop"),
        None,
    ));
    let remote = spawn_scripted(script);
    let cfg = with_remote(auto_config(), "far", &remote.base);
    let ts = start(cfg).await;
    let mut outcomes = Vec::new();
    for _ in 0..30 {
        stream_auto(&ts.base).await;
    }
    for _ in 0..2 {
        outcomes.push(stream_auto(&ts.base).await);
    }
    ts.state.sup.shutdown_all().await.unwrap();

    let contents: Vec<String> = outcomes.iter().map(StreamOutcome::content).collect();
    assert_eq!(contents, ["77", "9"], "both answers arrive as streamed");
    for outcome in &outcomes {
        assert!(
            outcome.receipt.is_empty(),
            "an untouched stream carries no receipt: {}",
            outcome.raw
        );
        assert!(
            !outcome.raw.contains("reasoning_cut"),
            "no cut ran: {}",
            outcome.raw
        );
    }
    assert_eq!(remote.calls(), 32, "no repair round ran");
    let pairs = stats_pairs(&ts.base).await;
    assert_eq!(pairs[0]["reasoning_cuts"], json!(0));
}

/// 20d. The cut needs both a measured pair and a repair to follow: a
/// cold pair waits the stall out, and a gateway with repair switched
/// off lets the reasoning run to the stream's end.
#[tokio::test]
async fn e2e__streaming_auto_never_cuts_on_a_cold_pair_or_without_a_repair() {
    let stall = Reply::stream_of(&[reasoning_of(4800)], None, Some(Duration::from_secs(3)));

    let remote = spawn_scripted(vec![stall.clone(), Reply::completion("111")]);
    let cfg = with_remote(auto_config(), "far", &remote.base);
    let ts = start(cfg).await;
    let began = Instant::now();
    let outcome = stream_auto(&ts.base).await;
    let elapsed = began.elapsed();
    ts.state.sup.shutdown_all().await.unwrap();
    assert!(
        elapsed >= Duration::from_secs(3),
        "a cold pair waits the stall out: {elapsed:?}"
    );
    assert!(
        !outcome.raw.contains("reasoning_cut"),
        "no cut ran on a cold pair: {}",
        outcome.raw
    );
    assert_eq!(
        outcome.status,
        reqwest::StatusCode::OK,
        "the stream answers OK: {}",
        outcome.raw
    );
    assert_eq!(
        outcome.content(),
        "111",
        "the stream's end still repairs the non-answer: {} | receipt {} | calls {} | last request {}",
        outcome.raw,
        outcome.receipt,
        remote.calls(),
        remote.request(remote.calls() - 1)
    );
    assert_eq!(remote.calls(), 2, "the first attempt and its repair");

    let remote = spawn_scripted(taught_script(stall));
    let mut cfg = with_remote(auto_config(), "far", &remote.base);
    cfg.adaptive.repair = false;
    let ts = start(cfg).await;
    for _ in 0..30 {
        stream_auto(&ts.base).await;
    }
    let began = Instant::now();
    let outcome = stream_auto(&ts.base).await;
    let elapsed = began.elapsed();
    ts.state.sup.shutdown_all().await.unwrap();
    assert!(
        elapsed >= Duration::from_secs(3),
        "without a repair to follow the reasoning runs its course: {elapsed:?}"
    );
    assert!(
        !outcome.raw.contains("reasoning_cut"),
        "no cut ran without a repair: {}",
        outcome.raw
    );
    assert_eq!(remote.calls(), 31, "no repair round ran");
    assert_eq!(
        outcome.content(),
        "",
        "the stalled reasoning is all the caller gets"
    );
}

/// A marked `/api/chat` stream the stub answers with a rambling
/// reasoning (the `STUB_RAMBLE_ON` knob).
fn rambling_ollama_request() -> Value {
    json!({
        "model": "m1",
        "stream": true,
        "messages": [{"role": "user", "content": "please stub-ramble for me"}],
    })
}

/// Whether any NDJSON frame carries a thinking text: the reasoning the
/// engine streamed.
fn carries_thinking(outcome: &OllamaOutcome) -> bool {
    outcome
        .frames()
        .iter()
        .any(|frame| frame["message"]["thinking"].is_string())
}

/// 20e. The ollama lane streams through the same recovery: a first
/// attempt that is all reasoning is cut and re-asked, and the repaired
/// answer arrives as ordinary content lines of the same NDJSON stream
/// ahead of a well-formed final line - never as an error line.
#[tokio::test]
async fn e2e__ollama_streaming_auto_cuts_a_rambling_first_attempt_and_finishes_the_stream_cleanly()
{
    let ts = start_env(auto_config(), &[("STUB_RAMBLE_ON", "stub-ramble")]).await;
    let healthy = json!({
        "model": "m1",
        "stream": true,
        "messages": [{"role": "user", "content": "hello stream"}],
    });
    for _ in 0..30 {
        let seeded = ollama_chat(&ts.base, &healthy, &[]).await;
        assert_eq!(seeded.status, reqwest::StatusCode::OK, "{}", seeded.raw);
        assert!(
            seeded.content().starts_with("stub:"),
            "a healthy stream answers: {}",
            seeded.raw
        );
    }
    let outcome = ollama_chat(&ts.base, &rambling_ollama_request(), &[]).await;
    ts.state.sup.shutdown_all().await.unwrap();

    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert!(
        outcome.content_type.starts_with("application/x-ndjson"),
        "content type: {}",
        outcome.content_type
    );
    assert!(
        carries_thinking(&outcome),
        "the reasoning the caller already saw stays delivered: {}",
        outcome.raw
    );
    assert!(
        outcome.content().starts_with("stub:"),
        "the repaired answer is the stream's content: {}",
        outcome.raw
    );
    let frames = outcome.frames();
    let last = frames.last().expect("the stream closes with a final line");
    assert_eq!(last["done"], json!(true), "final line: {last}");
    assert_ne!(last["done_reason"], json!("error"), "final line: {last}");
    assert!(
        last["eval_count"].as_i64().is_some_and(|count| count > 0),
        "the final line carries the repair's measured counts: {last}"
    );
    assert!(
        frames.iter().all(|frame| frame.get("error").is_none()),
        "no error line: {}",
        outcome.raw
    );

    let pairs = stats_pairs(&ts.base).await;
    assert_eq!(pairs.len(), 1, "one pair: {pairs:?}");
    assert_eq!(pairs[0]["reasoning_cuts"], json!(1));
    assert_eq!(pairs[0]["reasoning_cut_gain"], json!(1.0));
}

/// 20f. An explicit `off` keeps nothing armed: the rambling stream
/// reaches the caller exactly as the engine produced it. (An unset
/// switch on this local lane resolves to `auto`, which is armed - the
/// armed ramble path is pinned by the tests above.)
#[tokio::test]
async fn e2e__ollama_streaming_without_adaptive_delivers_the_ramble_untouched() {
    let mut cfg = config_with_keys();
    cfg.adaptive.mode = Some(blazar_core::AdaptiveMode::Off);
    let ts = start_env(cfg, &[("STUB_RAMBLE_ON", "stub-ramble")]).await;
    let outcome = ollama_chat(&ts.base, &rambling_ollama_request(), &[]).await;
    ts.state.sup.shutdown_all().await.unwrap();

    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert!(carries_thinking(&outcome), "{}", outcome.raw);
    assert_eq!(
        outcome.content(),
        "",
        "no answer is invented: {}",
        outcome.raw
    );
    let frames = outcome.frames();
    let last = frames.last().expect("a final line");
    assert_eq!(last["done"], json!(true), "{last}");
    assert_eq!(last["done_reason"], json!("length"), "{last}");
}

/// 21. The pass-B skip: `headroom::snapshot` reads live state off a
/// real `AppState` - an idle gateway has no resident instance, no queue
/// and no first-token sample; a buffered answer leaves none either, and
/// a streamed one leaves the sample the admission verdict reads.
#[tokio::test]
async fn e2e__headroom_snapshot_reads_live_state_off_the_app_state() {
    let ts = start(config_with_keys()).await;
    let idle = blazar_gateway::adaptive::router::headroom::snapshot(&ts.state, "m1");
    assert_eq!(idle.queue_depth, 0, "nothing is parked at rest");
    assert_eq!(idle.slot_headroom, 0, "no resident instance yet");
    assert_eq!(idle.parallel, 0, "fewer than two free slots: no capacity");
    assert_eq!(idle.reason, Some("headroom"));
    assert_eq!(idle.host_pressure, "normal");
    assert_eq!(idle.ttft, None, "no sample yet");
    assert_eq!(idle.request_load, 0);

    // A buffered warm request leaves no first-token sample: its first
    // byte is its whole answer, which measures answer length, not
    // responsiveness. The instance idles to `Sleeping` once the
    // response drained, and `slot_headroom` counts `Ready` replicas
    // only (a sleeping one must be woken before it serves), so the warm
    // reading stays 0.
    let outcome = chat(
        &ts.base,
        &json!({
            "model": "m1",
            "stream": false,
            "messages": [{"role": "user", "content": "warm the lane"}],
        }),
        &[],
    )
    .await;
    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    let buffered = blazar_gateway::adaptive::router::headroom::snapshot(&ts.state, "m1");
    assert_eq!(
        buffered.ttft, None,
        "a buffered answer measures no first token: {buffered:?}"
    );

    // A streamed request does: its first frame lands at the first-token
    // latency the admission verdict reads.
    let streamed = chat_stream(
        &ts.base,
        &json!({
            "model": "m1",
            "stream": true,
            "messages": [{"role": "user", "content": "warm the lane"}],
        }),
        &[],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(streamed.status, reqwest::StatusCode::OK);
    let warm = blazar_gateway::adaptive::router::headroom::snapshot(&ts.state, "m1");
    assert_eq!(warm.queue_depth, 0);
    assert_eq!(
        warm.slot_headroom, 0,
        "a sleeping replica is not free capacity: {warm:?}"
    );
    assert_eq!(warm.parallel, 0);
    assert_eq!(warm.reason, Some("headroom"));
    let ttft = warm
        .ttft
        .expect("the streamed request left a first-token sample");
    assert!(
        ttft.within_target(),
        "the stub answers inside the target: {ttft:?}"
    );
    // The structural fields survive the round trip.
    assert_eq!(warm.host_pressure, "normal");
    assert_eq!(warm.request_load, 0, "the request finished");
}

/// 21b. Admission at spend time, on a lane whose capacity is known. A
/// schema request nothing can answer runs the resample burst; its width
/// is the live free slots (the request's own seat excluded) up to the
/// plan's ceiling, and the receipt names the verdict. A host under
/// pressure refuses the burst outright; a degraded host, like a lane
/// with one seat to spare, runs it one call at a time.
#[tokio::test]
async fn e2e__admission_sizes_the_burst_to_the_live_lane_and_names_the_verdict() {
    async fn resample(slots: u32, host: Option<u8>) -> Outcome {
        let mut cfg = auto_config();
        cfg.slots = slots;
        let ts = start_env(cfg, &[("STUB_SCHEMA_VIOLATION", "1")]).await;
        if let Some(level) = host {
            ts.state.sup.pin_host_pressure(Some(level));
        }
        let request = json!({
            "model": "m1",
            "stream": false,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "city", "schema": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"]
                }}
            },
            "messages": [{"role": "user", "content": "Name one city."}],
        });
        let outcome = chat(&ts.base, &request, &[]).await;
        ts.state.sup.shutdown_all().await.unwrap();
        outcome
    }
    fn admits(outcome: &Outcome, expected: &[&str]) {
        assert_eq!(outcome.status, reqwest::StatusCode::OK, "{}", outcome.body);
        for expected in expected {
            assert!(
                outcome.receipt.contains(expected),
                "receipt must contain {expected}: {}",
                outcome.receipt
            );
        }
    }

    // Four slots, the request's own among them: a three-wide burst.
    admits(
        &resample(4, None).await,
        &[
            "route=direct>repair>parallel",
            "budget_source=headroom admission=green",
            "parallel=3",
            "calls=5",
        ],
    );
    // Two slots leave one free: no burst fits beside the request.
    admits(
        &resample(2, None).await,
        &[
            "route=direct>repair>parallel",
            "admission=amber:headroom",
            "parallel=1",
            "calls=3",
        ],
    );
    // A pressed host refuses the burst: the repair still ran, nothing
    // optional did.
    let pressed = resample(4, Some(2)).await;
    admits(
        &pressed,
        &[
            "route=direct>repair ",
            "admission=red:host_pressure",
            "parallel=0",
            "calls=2",
        ],
    );
    assert!(
        !pressed.receipt.contains("parallel>"),
        "no optional stage ran: {}",
        pressed.receipt
    );
    // A degraded host admits the resample one call at a time.
    admits(
        &resample(4, Some(1)).await,
        &[
            "route=direct>repair>parallel",
            "admission=amber:host_degraded",
            "parallel=1",
            "calls=3",
        ],
    );
}

/// 21a. The ladder exhausted and still failing hands the ask to the
/// warm sibling the operator named: one call, its own stage in the
/// ledger, and the pair's own learned share carries the outcome. A
/// sibling that is not warm is named in the receipt and the ladder
/// stands as it ran.
#[tokio::test]
async fn e2e__escalation_hands_a_failed_ask_to_the_warm_sibling() {
    let mut cfg = auto_config();
    cfg.adaptive.escalate_to = Some("m2".into());
    cfg.adaptive.repair = false;
    cfg.adaptive.parallel = false;
    let ts = start_env(cfg, &[("STUB_FAIL_UNLESS_MODEL", "m2")]).await;
    ts.state.sup.ensure("m2").await.unwrap();
    let request = json!({
        "model": "m1",
        "stream": false,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "city", "schema": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            }}
        },
        "messages": [{"role": "user", "content": "{\"city\": \"Paris\"}"}],
    });
    let outcome = chat(&ts.base, &request, &[]).await;
    let pairs = stats_pairs(&ts.base).await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK, "{}", outcome.body);
    assert!(
        outcome.receipt.contains("route=direct>escalate"),
        "receipt must show the escalation: {}",
        outcome.receipt
    );
    for expected in [
        "selection=escalated",
        "stop=escalated",
        "accepted=yes",
        "calls=2",
        "stage=escalate",
    ] {
        assert!(
            outcome.receipt.contains(expected),
            "receipt must contain {expected}: {}",
            outcome.receipt
        );
    }
    let pair = pairs
        .iter()
        .find(|pair| pair["model"] == "m1" && pair["task_family"] == "schema")
        .expect("the escalated run is filed under its own pair");
    assert_eq!(pair["escalate_runs"], json!(1), "{pair}");
    assert_eq!(pair["escalate_gain"], json!(1.0), "{pair}");
}

#[tokio::test]
async fn e2e__a_cold_sibling_is_named_and_the_ladder_stands() {
    let mut cfg = auto_config();
    cfg.adaptive.escalate_to = Some("m2".into());
    cfg.adaptive.repair = false;
    cfg.adaptive.parallel = false;
    let ts = start_env(cfg, &[("STUB_FAIL_UNLESS_MODEL", "m2")]).await;
    let request = json!({
        "model": "m1",
        "stream": false,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "city", "schema": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            }}
        },
        "messages": [{"role": "user", "content": "Name one city."}],
    });
    let outcome = chat(&ts.base, &request, &[]).await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK, "{}", outcome.body);
    assert!(
        outcome.receipt.contains("escalate_target_cold"),
        "receipt must name the cold sibling: {}",
        outcome.receipt
    );
    assert!(
        !outcome.receipt.contains("route=direct>escalate"),
        "no escalation fired: {}",
        outcome.receipt
    );
    assert!(outcome.receipt.contains("calls=1"), "{}", outcome.receipt);
    assert!(
        outcome.receipt.contains("accepted=no"),
        "{}",
        outcome.receipt
    );
}

/// 22. Learned gating end to end (v3 §2): a pair whose every request
/// passes on the first attempt never runs its vote, so the vote has no
/// record of its own and stays in the ladder - however many requests
/// the pair saw. Only what a stage itself did may cut it.
#[tokio::test]
async fn e2e__learned_gating_keeps_the_vote_of_a_pair_that_never_needs_it() {
    let ts = start(deep_config()).await;
    let request = json!({
        "model": "m1",
        "stream": false,
        "messages": [{"role": "user", "content": "settled answer"}],
    });
    // The stub's answer passes the contract check, so the rescue-only vote
    // never runs. MIN_SAMPLES is 30, so the 31st request is the first one
    // the gate may judge.
    let floor = usize::try_from(blazar_gateway::adaptive::router::learned::MIN_SAMPLES).unwrap();
    for _ in 0..floor {
        let outcome = chat(&ts.base, &request, &[]).await;
        assert_eq!(outcome.status, reqwest::StatusCode::OK);
        assert!(
            outcome.receipt.contains("stop=first_pass") && outcome.receipt.contains("calls=1"),
            "a passing first answer needs no vote: {}",
            outcome.receipt
        );
    }
    let gate = ts
        .state
        .adaptive_runtime
        .gate("m1", "consensus")
        .expect("the pair is measured by now");
    assert_eq!(usize::try_from(gate.samples).unwrap(), floor);
    assert_eq!(
        (gate.parallel.samples, gate.parallel.gain),
        (0, 0.0),
        "the vote never ran, so it has no record: {gate:?}"
    );

    let judged = chat(&ts.base, &request, &[]).await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(judged.status, reqwest::StatusCode::OK);
    for expected in [
        "route=direct",
        "route_reason=no_trusted_check,deep_consensus",
        "calls=1",
        "stop=first_pass",
    ] {
        assert!(
            judged.receipt.contains(expected),
            "the receipt must contain {expected}: {}",
            judged.receipt
        );
    }
    assert!(
        !judged.receipt.contains("learned_no_gain")
            && !judged.receipt.contains("budget_source=learned"),
        "nothing was measured about the vote, so nothing was cut: {}",
        judged.receipt
    );
}

/// A vote that runs and never changes the answer is cut on its own
/// record; every fourth request afterwards runs it again, so a pair whose
/// work changed is measured again instead of being written off for good.
#[tokio::test]
async fn e2e__learned_gating_cuts_a_fruitless_vote_and_probes_every_fourth_request() {
    // Every reply is the same cut-off answer: the first attempt fails the
    // contract, the repair fails it the same way, and the vote's one
    // sample agrees with the first attempt (2/2). The vote ran on every
    // request and replaced nothing: three calls per request while it is in.
    let remote = spawn_scripted(vec![Reply::cut_off("cut answer")]);
    let cfg = with_remote(deep_config(), "far", &remote.base);
    let ts = start(cfg).await;
    let budget = [(
        "x-blazar-adaptive-budget",
        "max_calls=4;max_parallel=3;deadline_ms=5000",
    )];
    // The vote must run past the Wilson bar before the pair is allowed
    // to cut it: 73 zero-payoff runs put its 95 percent bound under the
    // minimum gain.
    let floor =
        usize::try_from(blazar_gateway::adaptive::router::learned::WILSON_CUT_RUNS).unwrap();
    let every = usize::try_from(blazar_gateway::adaptive::router::learned::EXPLORE_EVERY).unwrap();
    for _ in 0..floor {
        let outcome = chat(&ts.base, &plain_request("Pick a number."), &budget).await;
        assert_eq!(outcome.status, reqwest::StatusCode::OK, "{}", outcome.body);
        assert!(
            outcome.receipt.contains("agreement=2/2") && outcome.receipt.contains("calls=3"),
            "the vote runs and agrees with the first attempt: {}",
            outcome.receipt
        );
    }
    assert_eq!(
        remote.calls(),
        3 * floor,
        "the first attempt, the repair and one vote sample per request"
    );
    let gate = ts
        .state
        .adaptive_runtime
        .gate("far:m1", "consensus")
        .expect("the pair is measured by now");
    assert_eq!(usize::try_from(gate.samples).unwrap(), floor);
    assert_eq!(
        (gate.parallel.samples, gate.parallel.gain),
        (u64::try_from(floor).unwrap(), 0.0),
        "the vote ran on every request and paid off on none: {gate:?}"
    );
    let pair = stats_pairs(&ts.base)
        .await
        .into_iter()
        .find(|pair| pair["model"] == "far:m1" && pair["task_family"] == "consensus")
        .expect("the stats endpoint lists the pair");
    for (key, value) in [
        ("requests", json!(floor)),
        ("parallel_runs", json!(floor)),
        ("parallel_gain", json!(0.0)),
        ("parallel_paid", json!(0)),
    ] {
        assert_eq!(
            pair[key], value,
            "the stats endpoint carries the stage's own record: {pair}"
        );
    }

    let mut expected_calls = 3 * floor;
    for seen in floor..floor + 2 * every {
        let outcome = chat(&ts.base, &plain_request("Pick a number."), &budget).await;
        assert_eq!(outcome.status, reqwest::StatusCode::OK, "{}", outcome.body);
        if blazar_gateway::adaptive::router::learned::explores(u64::try_from(seen).unwrap()) {
            for expected in ["agreement=2/2", "calls=3"] {
                assert!(
                    outcome.receipt.contains(expected),
                    "the probe runs the vote again ({expected}): {}",
                    outcome.receipt
                );
            }
            assert!(
                !outcome.receipt.contains("learned_no_gain"),
                "a probe is not a cut request: {}",
                outcome.receipt
            );
            expected_calls += 3;
        } else {
            for expected in [
                "route=direct>repair",
                "deep_consensus,learned_no_gain",
                "budget_source=learned",
                "gain=yes",
                "calls=2",
            ] {
                assert!(
                    outcome.receipt.contains(expected),
                    "the cut receipt must contain {expected}: {}",
                    outcome.receipt
                );
            }
            assert!(
                !outcome.receipt.contains("agreement="),
                "no vote was taken: {}",
                outcome.receipt
            );
            expected_calls += 2;
        }
    }
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(
        remote.calls(),
        expected_calls,
        "a cut request spends no call on the vote; a probe spends the vote's three"
    );
}

// ---- MCP on the router's budgets ----

/// A stdio MCP server that lists one `read_file` tool and answers every
/// `tools/call` with `tool-ok:read_file`. The sh/PowerShell pair must
/// stay behavior-identical (same contract as the gateway suite's
/// speaker).
fn mcp_fs_server() -> blazar_core::config::McpServer {
    let speaker = r#"
while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p')
  case "$line" in
    *'"method":"initialize"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":"2025-06-18","capabilities":{},"serverInfo":{"name":"fs","version":"1"}}}\n' "$id" ;;
    *'"method":"tools/list"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"tools":[{"name":"read_file","description":"read","inputSchema":{"type":"object"}}]}}\n' "$id" ;;
    *'"method":"tools/call"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"content":[{"type":"text","text":"tool-ok:read_file"}]}}\n' "$id" ;;
  esac
done
"#;
    let ps_speaker = r#"
while ($true) {
  $line = [Console]::In.ReadLine()
  if ($null -eq $line) { break }
  $id = ''
  if ($line -match '"id":(\d+)') { $id = $Matches[1] }
  if ($line -match '"method":"initialize"') {
    [Console]::Out.WriteLine('{"jsonrpc":"2.0","id":' + $id + ',"result":{"protocolVersion":"2025-06-18","capabilities":{},"serverInfo":{"name":"fs","version":"1"}}}')
  } elseif ($line -match '"method":"tools/list"') {
    [Console]::Out.WriteLine('{"jsonrpc":"2.0","id":' + $id + ',"result":{"tools":[{"name":"read_file","description":"read","inputSchema":{"type":"object"}}]}}')
  } elseif ($line -match '"method":"tools/call"') {
    [Console]::Out.WriteLine('{"jsonrpc":"2.0","id":' + $id + ',"result":{"content":[{"type":"text","text":"tool-ok:read_file"}]}}')
  }
  [Console]::Out.Flush()
}
"#;
    let (command, env) = if cfg!(windows) {
        let mut env = std::collections::HashMap::new();
        env.insert("BLZ_PS".to_string(), ps_speaker.to_string());
        (
            vec![
                "powershell".into(),
                "-NoProfile".into(),
                "-Command".into(),
                "Invoke-Expression $env:BLZ_PS".into(),
            ],
            env,
        )
    } else {
        (
            vec!["sh".into(), "-c".into(), speaker.into()],
            std::collections::HashMap::new(),
        )
    };
    blazar_core::config::McpServer {
        name: "fs".into(),
        command,
        url: None,
        env,
        timeout_secs: 30,
        env_clear: Some(false),
        allowed_env: Vec::new(),
        cwd: None,
        max_output_bytes: None,
        follow_redirects: false,
        validate_args: true,
    }
}

/// The stub-llama-server env that makes every mediated loop exercise the
/// tool round: the model names the injected tool once, then reflects
/// the executed result in its final answer.
fn mcp_stub_env() -> Vec<(&'static str, &'static str)> {
    vec![
        ("STUB_TOOL_CALL", "1"),
        ("STUB_TOOL_CALL_NAME", "mcp__fs__read_file"),
        ("STUB_REFLECT_TOOL", "1"),
    ]
}

/// An OpenAI-lane chat request with the MCP selector header.
fn mcp_request(prompt: &str) -> Value {
    json!({
        "model": "m1",
        "stream": false,
        "messages": [{"role": "user", "content": prompt}],
    })
}

/// 23. The mediated MCP loop runs one tool round and stamps the
/// adaptive receipt describing the router's budget it ran under; the
/// legacy selector (no adaptive opt-in) answers without one.
#[tokio::test]
async fn e2e__mcp_adaptive_stamps_the_budget_receipt_and_legacy_does_not() {
    // Adaptive: the receipt names the mode, the ceiling, and what the
    // loop spent.
    let mut cfg = config_with_keys();
    cfg.mcp = vec![mcp_fs_server()];
    let ts = start_env(cfg, &mcp_stub_env()).await;
    let outcome = chat(
        &ts.base,
        &mcp_request("use the tool"),
        &[("x-blazar-mcp", "fs"), ("x-blazar-adaptive", "auto")],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert!(
        outcome.content().contains("tool-ok:read_file"),
        "the reply reflects the executed tool result: {}",
        outcome.content()
    );
    for expected in [
        "mode=auto",
        "max_calls=7",
        "rounds=1",
        "tool_calls=1",
        "schema=not_requested",
        "repairs=0",
    ] {
        assert!(
            outcome.receipt.contains(expected),
            "receipt must contain {expected}: {}",
            outcome.receipt
        );
    }
    // The outcome was recorded: one adaptive request, one pair.
    let snapshot = ts
        .state
        .adaptive_runtime
        .snapshot()
        .expect("statistics are readable");
    assert_eq!(snapshot.len(), 1, "one (model, family) pair: {snapshot:?}");
    assert_eq!(snapshot[0].model, "m1");
    assert_eq!(snapshot[0].task_family, "tools");
    assert_eq!(snapshot[0].stats.requests, 1);
    assert!((snapshot[0].stats.first_pass - 1.0).abs() < 1e-12);

    // Legacy: same tool round, no adaptive receipt, no statistics. The
    // unset local default would arm the controller, so the opt-out is
    // pinned by name.
    let mut cfg = config_with_keys();
    cfg.adaptive.mode = Some(blazar_core::AdaptiveMode::Off);
    cfg.mcp = vec![mcp_fs_server()];
    let ts = start_env(cfg, &mcp_stub_env()).await;
    let outcome = chat(
        &ts.base,
        &mcp_request("use the tool"),
        &[("x-blazar-mcp", "fs")],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert!(
        outcome.content().contains("tool-ok:read_file"),
        "the reply reflects the executed tool result: {}",
        outcome.content()
    );
    assert!(
        outcome.receipt.is_empty(),
        "the legacy mediated loop stamps no adaptive receipt: {}",
        outcome.receipt
    );
    let snapshot = ts
        .state
        .adaptive_runtime
        .snapshot()
        .expect("statistics are readable");
    assert!(snapshot.is_empty(), "nothing was recorded: {snapshot:?}");
}

/// 24. A tightened budget leaves no room for tool rounds: the loop
/// refuses on its first tool round and the error names the knob that
/// actually bound it - the model-call budget, not the wall clock.
#[tokio::test]
async fn e2e__mcp_budget_without_room_for_tools_names_the_real_knob() {
    let mut cfg = config_with_keys();
    cfg.mcp = vec![mcp_fs_server()];
    let ts = start_env(cfg, &mcp_stub_env()).await;
    let outcome = chat(
        &ts.base,
        &mcp_request("use the tool"),
        &[
            ("x-blazar-mcp", "fs"),
            ("x-blazar-adaptive", "auto"),
            (
                "x-blazar-adaptive-budget",
                "max_calls=1;max_parallel=2;deadline_ms=60000",
            ),
        ],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(
        outcome.status,
        reqwest::StatusCode::BAD_GATEWAY,
        "the tool round was refused, not silently dropped"
    );
    let message = outcome.body["error"]["message"]
        .as_str()
        .or_else(|| outcome.body["error"].as_str())
        .unwrap_or_default();
    assert!(
        message.contains("exceeded 0 tool rounds"),
        "the refusal states the ceiling it hit: {message}"
    );
    assert!(
        message.contains("max_calls"),
        "the refusal names the budget knob: {message}"
    );
    assert!(
        !message.contains("mcp_max_request_secs"),
        "the wall clock was never the bound: {message}"
    );
}

/// A model that spent its whole token budget on reasoning produced no
/// answer. With no trusted check to escalate on, the run ends there - and
/// must say so, not hand the caller a 200 with nothing in it.
#[tokio::test]
async fn e2e__a_blank_answer_is_an_error_not_a_success() {
    let remote = spawn_scripted(vec![Reply::exhausted("the user wants a number, so")]);
    let cfg = with_remote(auto_config(), "far", &remote.base);
    let ts = start(cfg).await;
    let outcome = chat(
        &ts.base,
        &plain_request(UNIT_PROMPT),
        &[("x-blazar-adaptive", "auto")],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(
        outcome.status,
        reqwest::StatusCode::BAD_GATEWAY,
        "a blank answer is not a success: receipt={} body={}",
        outcome.receipt,
        outcome.body
    );
    let details = outcome.body["error"]["details"]
        .as_str()
        .unwrap_or_default();
    assert!(
        details.contains("stop=no_trusted_check"),
        "the error says where the run stopped: {details}"
    );
    let message = outcome.body["error"]["message"]
        .as_str()
        .or_else(|| outcome.body["error"].as_str())
        .unwrap_or_default();
    assert!(
        message.contains("reasoning") && message.contains("answer"),
        "the message names the reasoning that never turned into an answer: {message}"
    );
}

/// The same blank answer under a trusted check with a single call to
/// spend: no candidate passes and nothing is left to try. Running out of
/// budget is not a licence to return the blank first attempt as a success.
#[tokio::test]
async fn e2e__a_blank_answer_is_an_error_when_the_budget_runs_out() {
    let remote = spawn_scripted(vec![Reply::exhausted("the user wants an object, so")]);
    let cfg = with_remote(auto_config(), "far", &remote.base);
    let ts = start(cfg).await;
    let outcome = chat(
        &ts.base,
        &schema_request(UNIT_PROMPT),
        &[
            ("x-blazar-adaptive", "auto"),
            (
                "x-blazar-adaptive-budget",
                "max_calls=1;max_parallel=2;deadline_ms=60000",
            ),
        ],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(
        outcome.status,
        reqwest::StatusCode::BAD_GATEWAY,
        "a blank answer is not a success: receipt={} body={}",
        outcome.receipt,
        outcome.body
    );
    let details = outcome.body["error"]["details"]
        .as_str()
        .unwrap_or_default();
    assert!(
        details.contains("stop=no_candidate_passed"),
        "the error says where the run stopped: {details}"
    );
}

/// An answer the token limit cut short still says something. When nothing
/// can repair it, it is what the caller gets.
#[tokio::test]
async fn e2e__a_cut_off_answer_still_stands_when_nothing_can_repair_it() {
    let remote = spawn_scripted(vec![Reply::cut_off("60 minutes, give or take")]);
    let cfg = with_remote(auto_config(), "far", &remote.base);
    let ts = start(cfg).await;
    let outcome = chat(
        &ts.base,
        &plain_request(UNIT_PROMPT),
        &[("x-blazar-adaptive", "auto")],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK, "{}", outcome.body);
    assert_eq!(
        outcome.body["choices"][0]["message"]["content"], "60 minutes, give or take",
        "the cut-off answer is still the answer"
    );
    assert_eq!(
        remote.calls(),
        2,
        "the repair got its one call and could do no better"
    );
}

/// An answer the token limit cut short, and a re-ask that answers: the
/// re-ask goes back to the original question. It must not carry the
/// data-analysis checklist - a small model reads that as a new task and
/// answers a definitional question with "no data was provided"
/// (2026-12-26, qwen2.5-1.5b-instruct at `max_tokens` 40).
#[tokio::test]
async fn e2e__a_cut_off_answer_is_reasked_without_the_data_checklist() {
    let remote = spawn_scripted(vec![
        Reply::cut_off("A binary search tree is a rooted tree that"),
        Reply::completion(
            "A binary search tree keeps its keys ordered, so each lookup halves the search range.",
        ),
    ]);
    let cfg = with_remote(auto_config(), "far", &remote.base);
    let ts = start(cfg).await;
    let mut request = plain_request("In one sentence, what is a binary search tree?");
    request["max_tokens"] = json!(40);
    let outcome = chat(&ts.base, &request, &[("x-blazar-adaptive", "auto")]).await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK, "{}", outcome.body);
    assert_eq!(remote.calls(), 2, "one attempt plus one re-ask");
    assert_eq!(
        outcome.content(),
        "A binary search tree keeps its keys ordered, so each lookup halves the search range.",
        "the complete re-ask replaces the cut-off draft"
    );
    let repair_turn = last_user_message(&remote.request(1));
    assert!(
        repair_turn.contains("cut off by the token limit"),
        "the re-ask names what went wrong: {repair_turn}"
    );
    assert!(
        repair_turn.contains("in at most 20 words"),
        "the re-ask carries a word budget of half the caller's cap in tokens: {repair_turn}"
    );
    assert!(
        !repair_turn.contains("check reported"),
        "the check's detail makes a small model answer about the check: {repair_turn}"
    );
    assert!(
        !repair_turn.contains("Restate the given data as quantities"),
        "the data-analysis checklist does not ride a cut-off re-ask: {repair_turn}"
    );
    assert!(
        !repair_turn.contains("A binary search tree"),
        "the re-ask itself never contains an answer: {repair_turn}"
    );
    for expected in [
        "route=direct>repair",
        "calls=2",
        "selection=repair",
        "stop=repaired",
    ] {
        assert!(
            outcome.receipt.contains(expected),
            "receipt must contain {expected}: {}",
            outcome.receipt
        );
    }
}

/// A re-ask that talks about the cutoff is a complete sentence, so the
/// contract check passes it; it must still not replace the cut-off
/// answer it was meant to improve (live 2026-12-26, qwen2.5-1.5b-instruct
/// at `max_tokens` 24: `Previous response cut off; gateway reported
/// "length" finish reason.`).
#[tokio::test]
async fn e2e__a_repair_that_describes_the_cutoff_never_replaces_the_first_answer() {
    let first = "A binary search tree is a rooted tree that";
    let remote = spawn_scripted(vec![
        Reply::cut_off(first),
        Reply::completion("Previous response cut off; gateway reported \"length\" finish reason."),
    ]);
    let cfg = with_remote(auto_config(), "far", &remote.base);
    let ts = start(cfg).await;
    let mut request = plain_request("In one sentence, what is a binary search tree?");
    request["max_tokens"] = json!(24);
    let outcome = chat(&ts.base, &request, &[("x-blazar-adaptive", "auto")]).await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK, "{}", outcome.body);
    assert_eq!(remote.calls(), 2, "one attempt plus one re-ask");
    assert_eq!(
        outcome.content(),
        first,
        "a repair that describes the cutoff is not an answer"
    );
    for expected in ["calls=2", "selection=first_attempt"] {
        assert!(
            outcome.receipt.contains(expected),
            "receipt must contain {expected}: {}",
            outcome.receipt
        );
    }
    assert!(
        !outcome.receipt.contains("selection=repair"),
        "the cut-off first answer stays the baseline: {}",
        outcome.receipt
    );
}

/// 25. The mediated loop's schema repair is bounded to one attempt (the
/// controller's own bound, built by the shared repair helper), even in
/// deep mode where the PR's static table allowed three.
#[tokio::test]
async fn e2e__mcp_schema_repair_runs_exactly_once_even_in_deep_mode() {
    let mut cfg = config_with_keys();
    cfg.mcp = vec![mcp_fs_server()];
    let ts = start_env(cfg, &mcp_stub_env()).await;
    let mut request = mcp_request("use the tool");
    request["response_format"] = json!({
        "type": "json_schema",
        "json_schema": {"name": "echo", "schema": {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"]
        }}
    });
    let outcome = chat(
        &ts.base,
        &request,
        &[("x-blazar-mcp", "fs"), ("x-blazar-adaptive", "deep")],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    // The reflected tool text is not JSON: the schema check fails, the
    // one repair runs, the second candidate still fails, and the
    // receipt says exactly one repair.
    for expected in ["mode=deep", "rounds=1", "schema=fail", "repairs=1"] {
        assert!(
            outcome.receipt.contains(expected),
            "receipt must contain {expected}: {}",
            outcome.receipt
        );
    }
    // The recorded outcome: a schema-family pair that failed.
    let snapshot = ts
        .state
        .adaptive_runtime
        .snapshot()
        .expect("statistics are readable");
    assert_eq!(snapshot.len(), 1, "one (model, family) pair: {snapshot:?}");
    assert_eq!(snapshot[0].task_family, "schema");
    assert_eq!(snapshot[0].stats.requests, 1);
    assert!((snapshot[0].stats.repairs - 1.0).abs() < 1e-12);
    assert!((snapshot[0].stats.first_pass - 0.0).abs() < 1e-12);
}

/// 26. The ollama lane under `deep` (the config switch, no header):
/// streaming is accepted - ollama's own default - and the finished
/// answer comes back as one well-formed NDJSON stream with the receipt
/// as a real response header, never inside the lines. The ollama stream
/// default (field omitted = stream) enters the same re-render.
#[tokio::test]
async fn e2e__ollama_deep_streaming_delivers_ndjson_with_the_receipt_as_a_header() {
    let ts = start(deep_config()).await;
    let request = json!({
        "model": "m1",
        "stream": true,
        "messages": [{"role": "user", "content": "hello stream"}],
    });
    let explicit = ollama_chat(&ts.base, &request, &[]).await;
    let mut omitted = request.clone();
    omitted
        .as_object_mut()
        .expect("an object request")
        .remove("stream");
    let defaulted = ollama_chat(&ts.base, &omitted, &[]).await;
    ts.state.sup.shutdown_all().await.unwrap();
    for outcome in [&explicit, &defaulted] {
        assert_eq!(outcome.status, reqwest::StatusCode::OK);
        assert!(
            outcome.content_type.starts_with("application/x-ndjson"),
            "content type: {}",
            outcome.content_type
        );
        let frames = outcome.frames();
        assert_eq!(frames.len(), 2, "{frames:?}");
        assert_eq!(frames[0]["message"]["role"], json!("assistant"));
        assert_eq!(
            frames[0]["message"]["content"],
            json!("stub:m1:hello stream"),
            "the passing first answer streams as message frames"
        );
        assert_eq!(frames[0]["done"], json!(false));
        let done = &frames[1];
        assert_eq!(done["done"], json!(true));
        assert_eq!(done["done_reason"], json!("stop"));
        assert_eq!(done["model"], json!("m1"));
        assert!(
            done["eval_count"].as_i64().unwrap_or(0) > 0,
            "the controller's summed usage rides the final line: {done}"
        );
        assert!(
            done["prompt_eval_count"].as_i64().unwrap_or(0) > 0,
            "the summed prompt count rides too: {done}"
        );
        // A passing first answer needs no vote: one call, first attempt kept.
        for expected in ["mode=deep", "route=direct", "calls=1", "stop=first_pass"] {
            assert!(
                outcome.receipt.contains(expected),
                "receipt must contain {expected}: {}",
                outcome.receipt
            );
        }
        assert!(
            !outcome.raw.contains("mode=deep"),
            "receipts never ride in the lines: {}",
            outcome.raw
        );
        assert!(
            outcome.raw.ends_with("}\n"),
            "every line is newline-terminated: {}",
            outcome.raw
        );
    }
    // Outcome recording (v3 §5): the ollama lane files its consensus
    // pair - streaming included.
    let snapshot = ts
        .state
        .adaptive_runtime
        .snapshot()
        .expect("statistics are readable");
    assert!(
        snapshot.iter().any(|pair| pair.model == "m1"
            && pair.task_family == "consensus"
            && pair.stats.requests >= 2),
        "both streaming requests were recorded: {snapshot:?}"
    );
}

/// 27. The ollama lane's legacy pin: streaming under `auto` (a
/// Direct-only plan) is the legacy stream - the same NDJSON frames,
/// the same framing, no receipt, and no controller round behind it
/// (the stream is only measured, as every passing first attempt is).
/// The legacy final line carries gateway-measured durations
/// (pre-existing ollama parity), so the pin compares frames with those
/// two fields lifted; everything else must match exactly.
#[tokio::test]
async fn e2e__ollama_streaming_auto_direct_only_is_byte_identical_legacy() {
    // Durations and the generation timestamp are per-request wall-clock
    // artifacts (the stub's clock can cross a second boundary between the
    // two calls); everything else must match byte for byte.
    let strip_volatile = |frames: &mut Vec<Value>| {
        for frame in frames {
            if let Some(object) = frame.as_object_mut() {
                object.remove("eval_duration");
                object.remove("total_duration");
                object.remove("created_at");
            }
        }
    };
    let ts = start(auto_config()).await;
    let request = json!({
        "model": "m1",
        "stream": true,
        "messages": [{"role": "user", "content": "legacy stream baseline"}],
    });
    let baseline = ollama_chat(&ts.base, &request, &[]).await;
    let adaptive = ollama_chat(&ts.base, &request, &[("x-blazar-adaptive", "auto")]).await;
    let pairs = stats_pairs(&ts.base).await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(baseline.status, reqwest::StatusCode::OK);
    assert!(
        baseline.content_type.starts_with("application/x-ndjson"),
        "content type: {}",
        baseline.content_type
    );
    let mut baseline_frames = baseline.frames();
    let mut adaptive_frames = adaptive.frames();
    strip_volatile(&mut baseline_frames);
    strip_volatile(&mut adaptive_frames);
    assert_eq!(
        baseline_frames, adaptive_frames,
        "a Direct-only plan must not change one frame of the legacy stream"
    );
    assert!(
        adaptive_frames.len() == 3,
        "the legacy shape: content frames then the done frame: {adaptive_frames:?}"
    );
    assert_eq!(
        baseline.content_type, adaptive.content_type,
        "the legacy content type stands"
    );
    assert_eq!(baseline.receipt, String::new());
    assert_eq!(adaptive.receipt, String::new());
    assert_eq!(pairs.len(), 1, "one measured pair: {pairs:?}");
    assert_eq!(pairs[0]["requests"], json!(2), "both streams are measured");
    assert_eq!(
        pairs[0]["first_pass"],
        json!(1.0),
        "both passed on their own"
    );
    for counter in ["repairs", "samples", "extra_calls", "reasoning_cuts"] {
        assert_eq!(
            pairs[0][counter].as_f64(),
            Some(0.0),
            "the controller never ran: {counter}"
        );
    }
}

/// 28. The ollama lane, buffered: a deep schema request under the
/// `auto` search policy with a verifier (the value signal) runs
/// the ladder and the search stage, and the translated ollama JSON
/// answer carries BOTH receipts - the search header survived the
/// dialect rebuild through the lane's capture-and-restamp path.
#[tokio::test]
async fn e2e__ollama_buffered_adaptive_stamps_the_receipt_and_search_header() {
    let verifier = spawn_scripted(vec![Reply::json(
        "200 OK",
        json!({"verdict": "pass"}).to_string(),
    )]);
    let mut cfg = deep_config();
    cfg.reasoning_verifier = Some(blazar_core::ReasoningVerifierConfig {
        url: format!("{}/score", verifier.base),
        ..blazar_core::ReasoningVerifierConfig::default()
    });
    let ts = start(cfg).await;
    // The ollama dialect asks for structure through `format`: the
    // translator maps it to the OpenAI response_format the checks read.
    let request = json!({
        "model": "m1",
        "stream": false,
        "format": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
        "messages": [{"role": "user", "content": "Name one city."}],
    });
    let outcome = ollama_chat(&ts.base, &request, &[]).await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert!(
        outcome.content_type.starts_with("application/json"),
        "a buffered answer stays JSON: {}",
        outcome.content_type
    );
    // The stub never satisfies the schema, so the ladder's answer
    // stands and the search stage ran without a verified terminal.
    assert_eq!(outcome.content(), "stub:m1:Name one city.");
    for expected in ["mode=deep", "route=direct>repair>parallel>search"] {
        assert!(
            outcome.receipt.contains(expected),
            "receipt must contain {expected}: {}",
            outcome.receipt
        );
    }
    assert!(
        outcome.search.contains("algorithm=prefix_puct"),
        "the search receipt rides onto the ollama answer: {}",
        outcome.search
    );
    // The ollama body carries the summed usage as eval counts.
    let body: Value = serde_json::from_str(&outcome.raw).expect("the buffered body is JSON");
    assert!(
        body["eval_count"].as_i64().unwrap_or(0) > 0,
        "summed usage on the ollama body: {body}"
    );
}

/// 29. The ollama lane's budget header: a valid header tightens the
/// plan and the receipt names its source; a malformed one is a 400 in
/// the lane's error shape before any admission is spent.
#[tokio::test]
async fn e2e__ollama_budget_header_tightens_the_plan_and_invalid_is_a_400() {
    let ts = start(deep_config()).await;
    let request = json!({
        "model": "m1",
        "stream": false,
        "messages": [{"role": "user", "content": "budget me"}],
    });
    let budgeted = ollama_chat(
        &ts.base,
        &request,
        &[(
            "x-blazar-adaptive-budget",
            "max_calls=2;max_parallel=2;deadline_ms=60000",
        )],
    )
    .await;
    let invalid = ollama_chat(
        &ts.base,
        &request,
        &[("x-blazar-adaptive-budget", "max_calls=99")],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(budgeted.status, reqwest::StatusCode::OK);
    assert!(
        budgeted.receipt.contains("budget_source=header"),
        "the receipt names the header as the budget source: {}",
        budgeted.receipt
    );
    assert!(
        budgeted.receipt.contains("mode=deep"),
        "the config switch drove the mode: {}",
        budgeted.receipt
    );
    assert_eq!(invalid.status, reqwest::StatusCode::BAD_REQUEST);
    assert!(
        invalid.raw.contains("max_calls"),
        "the 400 names the offending key in the lane's error shape: {}",
        invalid.raw
    );
}

/// 30. The ollama remote lane keeps its refusal for adaptive requests
/// - header or config switch - pointing at the `OpenAI` lane, exactly as
/// the PR framed it.
#[tokio::test]
async fn e2e__ollama_remote_lane_plus_adaptive_stays_refused() {
    let remote = spawn_scripted(vec![Reply::completion("unused")]);
    let cfg = with_remote(auto_config(), "far", &remote.base);
    let ts = start(cfg).await;
    let request = json!({
        "model": "far:m1",
        "messages": [{"role": "user", "content": "hi"}],
    });
    let header = ollama_chat(&ts.base, &request, &[("x-blazar-adaptive", "auto")]).await;
    let switched = ollama_chat(&ts.base, &request, &[]).await;
    ts.state.sup.shutdown_all().await.unwrap();
    for outcome in [&header, &switched] {
        assert_eq!(outcome.status, reqwest::StatusCode::BAD_REQUEST);
        assert!(
            outcome
                .raw
                .contains("X-Blazar-Adaptive for remote models is currently supported through OpenAI-compatible /v1/chat/completions"),
            "the refusal tells the caller where adaptive is served: {}",
            outcome.raw
        );
    }
    assert_eq!(
        remote.calls(),
        0,
        "the refusal fires before any upstream call"
    );
}

/// 31. The ollama lane's upstream-failure exit: a child that answers
/// 500 on every round makes the controller stop terminal, and the
/// lane's engine-error path carries the receipt out with the error -
/// then releases the lane (a second request succeeds on the same
/// child).
#[tokio::test]
async fn e2e__ollama_upstream_500_error_path_carries_the_receipt_and_releases_the_lane() {
    let cfg = blazar_core::Config {
        adaptive: blazar_core::AdaptiveConfig {
            mode: Some(blazar_core::AdaptiveMode::Auto),
            deadline_secs: 30,
            ..blazar_core::AdaptiveConfig::default()
        },
        ..config_with_keys()
    };
    let ts = start_env(cfg, &[("STUB_FAIL_ON", "fail-token-7")]).await;
    let request = json!({
        "model": "m1",
        "stream": false,
        "messages": [{"role": "user", "content": "fail-token-7 boom"}],
    });
    let outcome = ollama_chat(&ts.base, &request, &[]).await;
    assert_eq!(
        outcome.status,
        reqwest::StatusCode::INTERNAL_SERVER_ERROR,
        "the child's 500 is the lane's answer"
    );
    assert!(
        outcome.raw.contains("stub failure marker matched"),
        "the engine error text is honest: {}",
        outcome.raw
    );
    assert!(
        outcome.receipt.contains("stop=upstream_error"),
        "the receipt rides the error path: {}",
        outcome.receipt
    );
    // Idempotent close: the guard was released, the lane still serves.
    let second = ollama_chat(
        &ts.base,
        &json!({
            "model": "m1",
            "stream": false,
            "messages": [{"role": "user", "content": "plain follow-up"}],
        }),
        &[],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(
        second.status,
        reqwest::StatusCode::OK,
        "the second request must succeed after the failure"
    );
    assert_eq!(second.content(), "stub:m1:plain follow-up");
}

/// 31b. Stream-fault fallback (the `OpenAI` lane): a transient child 500 on
/// the FIRST attempt of an armed Direct-only stream re-enters the
/// buffered controller ladder - the finished answer streams back as SSE
/// with its receipt, instead of relaying the raw fault. A tightened
/// budget (`max_calls=1`) pins the Direct-only plan a live stream
/// rides; the default (unset) config arms local lanes, so no mode
/// header is needed; the stub's one-shot fail knob shapes the fault.
#[tokio::test]
async fn e2e__openai_stream_first_attempt_500_falls_back_to_the_buffered_ladder() {
    let once = std::env::temp_dir().join(format!("adaptive-failonce-{}.once", std::process::id()));
    let ts = start_env(
        config_with_keys(),
        &[
            ("STUB_FAIL_ON", "fail-once-token"),
            ("STUB_FAIL_ONCE_FILE", once.to_str().unwrap_or_default()),
        ],
    )
    .await;
    let outcome = chat_stream(
        &ts.base,
        &json!({
            "model": "m1",
            "stream": true,
            "messages": [{"role": "user", "content": "fail-once-token then recover"}],
        }),
        &[(
            "x-blazar-adaptive-budget",
            "max_calls=1;max_parallel=1;deadline_ms=60000",
        )],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();

    assert_eq!(
        outcome.status,
        reqwest::StatusCode::OK,
        "the fallback answered: {}",
        outcome.raw
    );
    assert!(
        outcome.content_type.starts_with("text/event-stream"),
        "content type: {}",
        outcome.content_type
    );
    assert_eq!(
        outcome.content(),
        "stub:m1:fail-once-token then recover",
        "the fallback's buffered answer is the stream's content: {}",
        outcome.raw
    );
    for expected in ["mode=auto", "stop=first_pass"] {
        assert!(
            outcome.receipt.contains(expected),
            "receipt must contain {expected}: {}",
            outcome.receipt
        );
    }
    assert_eq!(
        outcome.events.last().map(String::as_str),
        Some("[DONE]"),
        "the stream terminates: {:?}",
        outcome.events
    );
}

/// 31c. The same fallback on the ollama lane: the finished answer
/// arrives as a well-formed NDJSON stream with the final line's counts,
/// and the receipt rides as a real header. The same tightened budget
/// pins the Direct-only plan the live stream rides.
#[tokio::test]
async fn e2e__ollama_stream_first_attempt_500_falls_back_to_the_buffered_ladder() {
    let once = std::env::temp_dir().join(format!(
        "adaptive-failonce-ollama-{}.once",
        std::process::id()
    ));
    let ts = start_env(
        config_with_keys(),
        &[
            ("STUB_FAIL_ON", "fail-once-ollama"),
            ("STUB_FAIL_ONCE_FILE", once.to_str().unwrap_or_default()),
        ],
    )
    .await;
    let outcome = ollama_chat(
        &ts.base,
        &json!({
            "model": "m1",
            "stream": true,
            "messages": [{"role": "user", "content": "fail-once-ollama then recover"}],
        }),
        &[(
            "x-blazar-adaptive-budget",
            "max_calls=1;max_parallel=1;deadline_ms=60000",
        )],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();

    assert_eq!(
        outcome.status,
        reqwest::StatusCode::OK,
        "the fallback answered: {}",
        outcome.raw
    );
    assert!(
        outcome.content_type.starts_with("application/x-ndjson"),
        "content type: {}",
        outcome.content_type
    );
    assert_eq!(
        outcome.content(),
        "stub:m1:fail-once-ollama then recover",
        "the fallback's buffered answer is the stream's content: {}",
        outcome.raw
    );
    assert!(
        outcome.receipt.contains("mode=auto"),
        "the receipt proves the ladder answered: {}",
        outcome.receipt
    );
    let frames = outcome.frames();
    let last = frames.last().expect("the stream closes with a final line");
    assert_eq!(last["done"], json!(true), "final line: {last}");
    assert_ne!(last["done_reason"], json!("error"), "final line: {last}");
}

/// 31d. The fallback loses honestly: a child that faults on EVERY round
/// answers with the ladder's typed failure and its receipt - strictly
/// more information than the bare relay a legacy stream gets.
#[tokio::test]
async fn e2e__openai_stream_persistent_child_500_answers_with_the_ladder_receipt() {
    let ts = start_env(
        config_with_keys(),
        &[("STUB_FAIL_ON", "fail-always-stream")],
    )
    .await;
    let outcome = chat_stream(
        &ts.base,
        &json!({
            "model": "m1",
            "stream": true,
            "messages": [{"role": "user", "content": "fail-always-stream"}],
        }),
        &[(
            "x-blazar-adaptive-budget",
            "max_calls=1;max_parallel=1;deadline_ms=60000",
        )],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();

    assert_eq!(
        outcome.status,
        reqwest::StatusCode::INTERNAL_SERVER_ERROR,
        "the child's 500 is the lane's answer: {}",
        outcome.raw
    );
    assert!(
        outcome.raw.contains("stub failure marker matched"),
        "the engine error text is honest: {}",
        outcome.raw
    );
    assert!(
        outcome.receipt.contains("stop=upstream_error"),
        "the receipt rides the error path: {}",
        outcome.receipt
    );
}

/// 31e. The fallback never fires unarmed: an explicit `off` stream
/// relays the child 500 verbatim with no adaptive receipt - the legacy
/// contract, byte-for-byte.
#[tokio::test]
async fn e2e__openai_stream_legacy_off_relays_the_child_500_verbatim() {
    let cfg = blazar_core::Config {
        adaptive: blazar_core::AdaptiveConfig {
            mode: Some(blazar_core::AdaptiveMode::Off),
            ..blazar_core::AdaptiveConfig::default()
        },
        ..config_with_keys()
    };
    let ts = start_env(cfg, &[("STUB_FAIL_ON", "fail-legacy-stream")]).await;
    let outcome = chat_stream(
        &ts.base,
        &json!({
            "model": "m1",
            "stream": true,
            "messages": [{"role": "user", "content": "fail-legacy-stream"}],
        }),
        &[],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();

    assert_eq!(
        outcome.status,
        reqwest::StatusCode::INTERNAL_SERVER_ERROR,
        "the bare relay: {}",
        outcome.raw
    );
    assert!(
        outcome.raw.contains("stub failure marker matched"),
        "the engine error text rides verbatim: {}",
        outcome.raw
    );
    assert!(
        outcome.receipt.is_empty(),
        "no adaptive receipt on a legacy relay: {}",
        outcome.receipt
    );
}

/// 31f. A buffered first attempt that burns its whole completion budget
/// on reasoning - the hybrid-thinking starvation shape (live battery
/// 2026-11-28: two of six Qwen3.5-9B requests, and the bare
/// "produce a complete answer" retry came back shallow and wrong) -
/// repairs by KEEPING thinking on with the cap raised by the governed
/// allowance and a steering nudge, not by silencing the reasoning. The
/// stub's starve knob keys on the missing think control, so the re-ask
/// that flips it serves the normal reply: the deterministic trigger is
/// the control the stage under test flips.
#[tokio::test]
async fn e2e__starved_first_attempt_repairs_with_thinking_and_a_raised_budget() {
    let pass = std::env::temp_dir().join(format!("adaptive-thinkpass-{}.txt", std::process::id()));
    std::fs::write(&pass, "270").unwrap();
    let diag =
        std::env::temp_dir().join(format!("adaptive-starve-diag-{}.log", std::process::id()));
    let _ = std::fs::remove_file(&diag);
    let ts = start_env(
        auto_config(),
        &[
            ("STUB_STARVE_ON", "stub-starve"),
            ("STUB_THINK_PASS_FILE", pass.to_str().unwrap_or_default()),
            ("STUB_DIAG_FILE", diag.to_str().unwrap_or_default()),
        ],
    )
    .await;
    let outcome = chat(
        &ts.base,
        &json!({
            "model": "m1",
            "max_tokens": 4096,
            "messages": [{
                "role": "user",
                "content": "stub-starve: what is 250 * 1.2 * 0.9?"
            }],
        }),
        &[],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();
    let _ = std::fs::remove_file(&pass);

    assert_eq!(
        outcome.status,
        reqwest::StatusCode::OK,
        "the starved repair answers: {}",
        outcome.body
    );
    assert_eq!(
        outcome.content(),
        "270",
        "the thinking re-ask reaches the conclusion: {}",
        outcome.body
    );
    for expected in ["mode=auto", "stage=repair", "stop=repaired", "calls=2"] {
        assert!(
            outcome.receipt.contains(expected),
            "receipt must contain {expected}: {}",
            outcome.receipt
        );
    }
    // The re-ask kept thinking: the diag records the think controls of
    // every chat round the child served. Only this request's rounds count
    // (matched by its question): the lane's warm-up probes land in the
    // same log, in no fixed order.
    let diag_text = std::fs::read_to_string(&diag).unwrap_or_default();
    let _ = std::fs::remove_file(&diag);
    let rounds: Vec<&str> = diag_text
        .lines()
        .filter(|line| line.contains("chat [think-reflect") && line.contains("ask=stub-starve:"))
        .collect();
    assert!(
        rounds.len() >= 2,
        "the starved attempt and its repair both ran: {diag_text}"
    );
    let first = rounds[0];
    let last = rounds[rounds.len() - 1];
    assert!(
        first.contains("kwargs=unset"),
        "the first attempt asked for no thinking: {diag_text}"
    );
    assert!(
        last.contains("kwargs=on"),
        "the repair re-ask kept thinking on: {diag_text}"
    );
}

/// 31b. A clip that caught only the template's opening think stub (the
/// tiny-completion-cap ping shape) must repair with thinking OFF: the
/// starved think-on retry would turn a ping into a minute-long spiral
/// (live lane-B warmup: 20-char clip misclassified starved, 45.8 s of
/// re-thinking, still no answer, 502).
#[tokio::test]
async fn e2e__clipped_stub_ping_repairs_with_thinking_off() {
    let diag = std::env::temp_dir().join(format!("adaptive-clip-diag-{}.log", std::process::id()));
    let _ = std::fs::remove_file(&diag);
    let ts = start_env(
        auto_config(),
        &[
            ("STUB_CLIP_ON", "stub-clip"),
            ("STUB_DIAG_FILE", diag.to_str().unwrap_or_default()),
            ("STUB_THINK_WRAP", "reflect"),
        ],
    )
    .await;
    let outcome = chat(
        &ts.base,
        &json!({
            "model": "m1",
            "max_tokens": 2048,
            "messages": [{
                "role": "user",
                "content": "stub-clip: reply with the answer"
            }],
        }),
        &[],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();

    assert_eq!(
        outcome.status,
        reqwest::StatusCode::OK,
        "the clipped retry answers: {}",
        outcome.body
    );
    for expected in ["mode=auto", "stage=repair", "stop=repaired", "calls=2"] {
        assert!(
            outcome.receipt.contains(expected),
            "receipt must contain {expected}: {}",
            outcome.receipt
        );
    }
    // The repair re-ask carried the thinking switch explicitly off -
    // the reflected controls the child received prove the branch, in
    // the answer text and in the per-round diag alike.
    assert!(
        outcome.content().contains("kwargs=off"),
        "the repaired answer reflects the off switch: {}",
        outcome.body
    );
    let diag_text = std::fs::read_to_string(&diag).unwrap_or_default();
    let _ = std::fs::remove_file(&diag);
    // Only this request's rounds count: the lane's warm-up probes land in
    // the same diag log, in no fixed order.
    let rounds: Vec<&str> = diag_text
        .lines()
        .filter(|line| line.contains("chat [think-reflect") && line.contains("ask=stub-clip:"))
        .collect();
    assert!(
        rounds.len() >= 2,
        "the clipped attempt and its repair both ran: {diag_text}"
    );
    assert!(
        rounds[0].contains("kwargs=unset"),
        "the first attempt asked for no thinking: {diag_text}"
    );
    assert!(
        rounds[rounds.len() - 1].contains("kwargs=off"),
        "the repair re-ask switched thinking off: {diag_text}"
    );
}

/// 31c. A tool-bearing request arms the validation-only ladder: the
/// first round emits a call whose arguments violate the request's own
/// schema, the tool-args check fails with the violation quoted, one
/// repair round returns a call the schema accepts, and the client
/// never sees the malformed one.
#[tokio::test]
async fn e2e__malformed_tool_args_repair_the_call_before_the_client_sees_it() {
    let diag =
        std::env::temp_dir().join(format!("adaptive-toolargs-diag-{}.log", std::process::id()));
    let _ = std::fs::remove_file(&diag);
    let ts = start_env(
        auto_config(),
        &[
            ("STUB_TOOL_CALL", "1"),
            ("STUB_TOOL_CALL_ARGS", "{\"city\": 7}"),
            ("STUB_DIAG_FILE", diag.to_str().unwrap_or_default()),
        ],
    )
    .await;
    let outcome = chat(
        &ts.base,
        &json!({
            "model": "m1",
            "max_tokens": 2048,
            "tools": [{
                "type": "function",
                "function": {
                    "name": "echo",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"]
                    }
                }
            }],
            "messages": [{
                "role": "user",
                "content": "call the echo tool for paris"
            }],
        }),
        &[],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();

    assert_eq!(
        outcome.status,
        reqwest::StatusCode::OK,
        "the repaired call answers: {}",
        outcome.body
    );
    for expected in [
        "mode=auto",
        "route=direct>repair",
        "calls=2",
        "checks=contract,toolargs",
        // A tool handoff keeps its own stop - the response IS a call;
        // the route above is what says it was repaired.
        "stop=tool_handoff",
    ] {
        assert!(
            outcome.receipt.contains(expected),
            "receipt must contain {expected}: {}",
            outcome.receipt
        );
    }
    assert!(
        outcome.receipt.contains("tool_bearing_limited"),
        "the route reason names the validation-only ladder: {}",
        outcome.receipt
    );
    // The call the client received is the repaired, well-formed one.
    let repaired_args = outcome
        .body
        .pointer("/choices/0/message/tool_calls/0/function/arguments")
        .and_then(|value| value.as_str())
        .unwrap_or_default();
    assert!(
        repaired_args.contains("paris"),
        "the client sees the repaired arguments: {}",
        outcome.body
    );
    let diag_text = std::fs::read_to_string(&diag).unwrap_or_default();
    let _ = std::fs::remove_file(&diag);
    let rounds: Vec<&str> = diag_text
        .lines()
        .filter(|line| line.contains("chat "))
        .collect();
    assert!(
        rounds.len() >= 2,
        "the malformed attempt and its repair both ran: {diag_text}"
    );
}

/// 31d. The perf floor: a call the schema already accepts costs one
/// round and comes back unchanged - the tool-args check is the only
/// addition, and it costs no engine call.
#[tokio::test]
async fn e2e__valid_tool_args_pass_on_the_first_round_unchanged() {
    let diag = std::env::temp_dir().join(format!(
        "adaptive-toolargs-ok-diag-{}.log",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&diag);
    let ts = start_env(
        auto_config(),
        &[
            ("STUB_TOOL_CALL", "1"),
            ("STUB_DIAG_FILE", diag.to_str().unwrap_or_default()),
        ],
    )
    .await;
    let outcome = chat(
        &ts.base,
        &json!({
            "model": "m1",
            "max_tokens": 2048,
            "tools": [{
                "type": "function",
                "function": {
                    "name": "echo",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"]
                    }
                }
            }],
            "messages": [{
                "role": "user",
                "content": "call the echo tool for paris"
            }],
        }),
        &[],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();

    assert_eq!(
        outcome.status,
        reqwest::StatusCode::OK,
        "the first attempt answers: {}",
        outcome.body
    );
    for expected in [
        "mode=auto",
        "route=direct",
        "calls=1",
        "checks=contract,toolargs",
        "stop=tool_handoff",
    ] {
        assert!(
            outcome.receipt.contains(expected),
            "receipt must contain {expected}: {}",
            outcome.receipt
        );
    }
    let passed_args = outcome
        .body
        .pointer("/choices/0/message/tool_calls/0/function/arguments")
        .and_then(|value| value.as_str())
        .unwrap_or_default();
    assert!(
        passed_args.contains("paris"),
        "the call passes through unchanged: {}",
        outcome.body
    );
    let diag_text = std::fs::read_to_string(&diag).unwrap_or_default();
    let _ = std::fs::remove_file(&diag);
    let rounds: Vec<&str> = diag_text
        .lines()
        .filter(|line| line.contains("chat "))
        .collect();
    // The receipt's calls=1 is the authoritative round count; the diag
    // may also show the lane's pre-answer probes, so only require the
    // real round to be there.
    assert!(
        !rounds.is_empty(),
        "the valid call ran its one engine round: {diag_text}"
    );
}

/// 32. The anthropic lane: the config switch drives adaptive with no
/// header (v3 §1), the receipt lands on the translated anthropic body,
/// the budget header is wired into the plan, and a malformed one is a
/// 400 in the anthropic error envelope. The outcome is recorded.
#[tokio::test]
async fn e2e__anthropic_config_switch_drives_adaptive_budget_and_receipts() {
    let ts = start(auto_config()).await;
    let request = json!({
        "model": "m1",
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "hi there"}],
    });
    let outcome = anthropic_messages(&ts.base, &request, &[]).await;
    let budgeted = anthropic_messages(
        &ts.base,
        &request,
        &[(
            "x-blazar-adaptive-budget",
            "max_calls=2;max_parallel=2;deadline_ms=60000",
        )],
    )
    .await;
    let invalid = anthropic_messages(
        &ts.base,
        &request,
        &[("x-blazar-adaptive-budget", "max_calls=0")],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert_eq!(
        outcome.body["content"][0]["text"],
        json!("stub:m1:hi there"),
        "the translated answer is unchanged: {}",
        outcome.body
    );
    for expected in ["mode=auto", "stop=first_pass", "selection=first_attempt"] {
        assert!(
            outcome.receipt.contains(expected),
            "receipt must contain {expected}: {}",
            outcome.receipt
        );
    }
    assert!(
        budgeted.receipt.contains("budget_source=header"),
        "the caller's ceilings reached the plan: {}",
        budgeted.receipt
    );
    assert_eq!(invalid.status, reqwest::StatusCode::BAD_REQUEST);
    assert_eq!(
        invalid.body["error"]["type"],
        json!("invalid_request_error"),
        "the anthropic error envelope: {}",
        invalid.body
    );
    // Outcome recording (v3 §5): the anthropic lane files its pair.
    let snapshot = ts
        .state
        .adaptive_runtime
        .snapshot()
        .expect("statistics are readable");
    assert!(
        snapshot
            .iter()
            .any(|pair| pair.model == "m1" && pair.task_family == "chat"),
        "the anthropic request was recorded: {snapshot:?}"
    );
}

/// 33. The anthropic lane carries the search receipt too: a verifier
/// that fails every answer drives the ladder through repair and burst
/// into the search stage (the `auto` policy joins on a verifier), and
/// the translated response keeps both controller headers.
#[tokio::test]
async fn e2e__anthropic_search_receipt_is_carried_onto_the_translated_response() {
    let verifier = spawn_scripted(vec![Reply::json(
        "200 OK",
        json!({"verdict": "fail", "feedback": "the answer is not a city"}).to_string(),
    )]);
    let mut cfg = deep_config();
    cfg.reasoning_verifier = Some(blazar_core::ReasoningVerifierConfig {
        url: format!("{}/score", verifier.base),
        ..blazar_core::ReasoningVerifierConfig::default()
    });
    let ts = start(cfg).await;
    let request = json!({
        "model": "m1",
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "Name one city."}],
    });
    let outcome = anthropic_messages(&ts.base, &request, &[]).await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    for expected in ["mode=deep", "route=direct>repair>parallel>search"] {
        assert!(
            outcome.receipt.contains(expected),
            "receipt must contain {expected}: {}",
            outcome.receipt
        );
    }
    assert!(
        outcome.search.contains("algorithm=prefix_puct"),
        "the search receipt survived the anthropic rebuild: {}",
        outcome.search
    );
}

/// 34. Search wiring, the positive side (v3 §2 rule 5): under the
/// `auto` policy a PRM whose calibration pin matches is the value
/// signal - the search stage runs after the failed ladder, its branch
/// answer is schema-verified, and both receipts are stamped -
/// selection=search.
#[tokio::test]
async fn e2e__calibrated_prm_runs_the_search_stage_and_stamps_both_receipts() {
    let prm = spawn_scripted(vec![Reply::json(
        "200 OK",
        json!({"score": 0.9, "uncertainty": 0.1, "calibration_id": "math-prm-test"}).to_string(),
    )]);
    let remote = spawn_scripted(vec![
        Reply::completion("not json"),
        Reply::completion("still not json"),
        Reply::completion("more not json"),
        Reply::completion("even more not json"),
        Reply::completion("not json again"),
        // The one search expansion: a branch that is ready, carrying a
        // final answer the schema check accepts.
        Reply::completion(
            &json!({"branches": [
                {"step": "write the object", "prior": 0.9,
                 "final_answer": "{\"city\": \"Oslo\"}"},
            ]})
            .to_string(),
        ),
    ]);
    let mut cfg = deep_config();
    cfg.reasoning_prm = Some(blazar_core::ReasoningPrmConfig {
        url: format!("{}/score", prm.base),
        calibration_id: Some("math-prm-test".into()),
        timeout_ms: 500,
        ..blazar_core::ReasoningPrmConfig::default()
    });
    let cfg = with_remote(cfg, "far", &remote.base);
    let ts = start(cfg).await;
    let outcome = chat(&ts.base, &schema_request("Name one city."), &[]).await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert_eq!(
        remote.calls(),
        6,
        "direct, repair, a burst of three, one search expansion"
    );
    assert_eq!(outcome.content(), "{\"city\": \"Oslo\"}");
    for expected in [
        "route=direct>repair>parallel>search",
        "stop=verified_answer",
        "selection=search",
    ] {
        assert!(
            outcome.receipt.contains(expected),
            "receipt must contain {expected}: {}",
            outcome.receipt
        );
    }
    assert!(
        outcome.search.contains("algorithm=prefix_puct"),
        "the search receipt describes the run: {}",
        outcome.search
    );
    assert!(
        outcome.search.contains("verified=true"),
        "the terminal was verified by the schema check: {}",
        outcome.search
    );
    assert!(
        outcome.search.contains("prm_calibrated_nodes="),
        "the calibrated PRM graded the branches: {}",
        outcome.search
    );
    assert!(prm.calls() >= 1, "the PRM endpoint was consulted");
}

/// 35. Lifecycle, the cancelled burst: the deadline lands while the
/// burst samples are in flight (both parked upstream), the response is
/// the bounded best-answer-so-far, and the remote lane still serves a
/// follow-up - the cancelled rounds left nothing running or held.
#[tokio::test]
async fn e2e__cancelled_burst_leaks_no_tasks_and_the_lane_serves_after() {
    let remote = spawn_scripted(vec![
        Reply::completion("not json"),
        Reply::completion("still not json"),
        // The burst samples park; the deadline cancels them in flight.
        Reply::parked(),
        Reply::parked(),
        // The follow-up is served after the cancelled burst.
        Reply::completion("recovered"),
    ]);
    let cfg = with_remote(deep_config(), "far", &remote.base);
    let ts = start(cfg).await;
    let began = std::time::Instant::now();
    let outcome = chat(
        &ts.base,
        &schema_request("Name one city."),
        &[(
            "x-blazar-adaptive-budget",
            "max_calls=6;max_parallel=2;deadline_ms=1000",
        )],
    )
    .await;
    let elapsed = began.elapsed();
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(
        outcome.status,
        reqwest::StatusCode::OK,
        "the deadline still delivers the best answer"
    );
    assert_eq!(
        outcome.content(),
        "not json",
        "the first attempt is the best answer so far"
    );
    assert_eq!(
        remote.calls(),
        4,
        "direct, repair, and the two parked burst attempts"
    );
    for expected in ["stop=deadline", "selection=first_attempt"] {
        assert!(
            outcome.receipt.contains(expected),
            "the stop value is honest: {}",
            outcome.receipt
        );
    }
    assert!(
        elapsed < Duration::from_secs(30),
        "bounded by the deadline, took {elapsed:?}"
    );
    // Nothing was left running: the lane serves the next request.
    let follow_up = chat(&ts.base, &plain_request("follow up"), &[]).await;
    assert_eq!(
        follow_up.status,
        reqwest::StatusCode::OK,
        "the lane must serve after a cancelled burst"
    );
    assert_eq!(follow_up.content(), "recovered");
}

/// 36. The stats endpoint's task-family contract (v3 §5): the pairs
/// are keyed by exactly the controller's four-word vocabulary - with a
/// usable verifier configured, `schema` and `verifier` pairs; without
/// one, `schema`, `consensus` and `plain`.
#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn e2e__stats_task_family_vocabulary_keys_on_request_shape() {
    // With a usable verifier: a plain request lands under `verifier`
    // (its only trusted check), a schema request under `schema`.
    let verifier = spawn_scripted(vec![Reply::json(
        "200 OK",
        json!({"verdict": "pass"}).to_string(),
    )]);
    let mut cfg = auto_config();
    cfg.reasoning_verifier = Some(blazar_core::ReasoningVerifierConfig {
        url: format!("{}/score", verifier.base),
        ..blazar_core::ReasoningVerifierConfig::default()
    });
    let ts = start(cfg).await;
    // The local stub serves model `m1` (plain_request targets the
    // remote lane's `far:m1`).
    let plain = chat(
        &ts.base,
        &json!({
            "model": "m1",
            "stream": false,
            "messages": [{"role": "user", "content": "unit conversion"}],
        }),
        &[],
    )
    .await;
    let schema = chat(
        &ts.base,
        &json!({
            "model": "m1",
            "stream": false,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "city", "schema": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"]
                }}
            },
            "messages": [{"role": "user", "content": "Name one city."}],
        }),
        &[],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(plain.status, reqwest::StatusCode::OK);
    assert_eq!(schema.status, reqwest::StatusCode::OK);
    let families = stats_families(&ts.base).await;
    assert_eq!(
        families,
        vec!["schema".to_string(), "verifier".to_string()],
        "with a usable verifier: {families:?}"
    );

    // Without a verifier: deep votes land under `consensus`, an auto
    // reasoning-shaped ask under `reasoning`, an auto plain chat under
    // `chat`, a schema request under `schema`, and an ask with a
    // computable answer under `arithmetic` (the merged tree treats a
    // determinate sum as its own trusted check, ahead of the reasoning
    // shape). A tools-carrying body stays on the legacy lane here (the
    // router never admits caller tools); the mediated MCP loop files
    // those under `tools`, pinned by the MCP stamp test.
    let ts = start(deep_config()).await;
    let deep = chat(
        &ts.base,
        &json!({
            "model": "m1",
            "stream": false,
            "messages": [{"role": "user", "content": "hello vote"}],
        }),
        &[],
    )
    .await;
    let auto = chat(
        &ts.base,
        &json!({
            "model": "m1",
            "stream": false,
            "messages": [{"role": "user", "content": "hello plain"}],
        }),
        &[("x-blazar-adaptive", "auto")],
    )
    .await;
    let reasoning = chat(
        &ts.base,
        &json!({
            "model": "m1",
            "stream": false,
            "messages": [{"role": "user", "content": "Why do rivers meander across plains?"}],
        }),
        &[("x-blazar-adaptive", "auto")],
    )
    .await;
    let arithmetic = chat(
        &ts.base,
        &json!({
            "model": "m1",
            "stream": false,
            "messages": [{"role": "user", "content": "What is 2 + 2?"}],
        }),
        &[("x-blazar-adaptive", "auto")],
    )
    .await;
    let schema = chat(
        &ts.base,
        &json!({
            "model": "m1",
            "stream": false,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "city", "schema": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"]
                }}
            },
            "messages": [{"role": "user", "content": "Name one city."}],
        }),
        &[],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(deep.status, reqwest::StatusCode::OK);
    assert_eq!(auto.status, reqwest::StatusCode::OK);
    assert_eq!(reasoning.status, reqwest::StatusCode::OK);
    assert_eq!(arithmetic.status, reqwest::StatusCode::OK);
    assert_eq!(schema.status, reqwest::StatusCode::OK);
    let families = stats_families(&ts.base).await;
    assert_eq!(
        families,
        vec![
            "arithmetic".to_string(),
            "chat".to_string(),
            "consensus".to_string(),
            "reasoning".to_string(),
            "schema".to_string(),
        ],
        "without a verifier: {families:?}"
    );
}

/// The sorted task families the stats endpoint reports for the local
/// stub model, read through the authenticated endpoint (the contract
/// the learned gate and the pairs share).
async fn stats_families(base: &str) -> Vec<String> {
    let response = client()
        .get(format!("{base}/api/adaptive/stats"))
        .bearer_auth("plm_admin")
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::OK);
    let stats: Value = response.json().await.unwrap();
    let pairs = stats["pairs"].as_array().expect("pairs is a list");
    let mut families: Vec<String> = pairs
        .iter()
        .map(|pair| pair["task_family"].as_str().unwrap_or_default().to_string())
        .collect();
    families.sort();
    families
}

/// 37. The anthropic lane's upstream-failure exit: the child's 500 is
/// terminal for the controller, and the lane's engine-error path
/// carries the receipt out with the error - then releases the lane (a
/// second request succeeds on the same child).
#[tokio::test]
async fn e2e__anthropic_upstream_500_error_path_carries_the_receipt_and_releases_the_lane() {
    let cfg = blazar_core::Config {
        adaptive: blazar_core::AdaptiveConfig {
            mode: Some(blazar_core::AdaptiveMode::Auto),
            deadline_secs: 30,
            ..blazar_core::AdaptiveConfig::default()
        },
        ..config_with_keys()
    };
    let ts = start_env(cfg, &[("STUB_FAIL_ON", "fail-token-9")]).await;
    let request = json!({
        "model": "m1",
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "fail-token-9 boom"}],
    });
    let outcome = anthropic_messages(&ts.base, &request, &[]).await;
    assert_eq!(
        outcome.status,
        reqwest::StatusCode::INTERNAL_SERVER_ERROR,
        "the child's 500 is the lane's answer"
    );
    assert!(
        outcome.body["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("stub failure marker matched"),
        "the engine error text is honest: {}",
        outcome.body
    );
    assert!(
        outcome.receipt.contains("stop=upstream_error"),
        "the receipt rides the error path: {}",
        outcome.receipt
    );
    // Idempotent close: the guard was released, the lane still serves.
    let second = anthropic_messages(
        &ts.base,
        &json!({
            "model": "m1",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "plain follow-up"}],
        }),
        &[],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();
    assert_eq!(
        second.status,
        reqwest::StatusCode::OK,
        "the second request must succeed after the failure"
    );
    assert_eq!(
        second.body["content"][0]["text"],
        json!("stub:m1:plain follow-up"),
        "the translated answer is unchanged: {}",
        second.body
    );
}

fn tool_call_reply() -> Reply {
    Reply::json(
        "200 OK",
        json!({
            "id": "chatcmpl-scripted",
            "object": "chat.completion",
            "created": 1,
            "model": "m1",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "blazar__context_search",
                            "arguments": "{\"query\":\"quota\",\"max_results\":2}"
                        }
                    }]
                },
                "logprobs": null,
                "finish_reason": "tool_calls"
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        })
        .to_string(),
    )
}

fn huge_prompt() -> String {
    format!(
        "{}\n\nWhat is the quota?",
        "quota report context line. ".repeat(800)
    )
}

/// An oversized remote prompt is decomposed into bounded per-chunk extract
/// calls and one reduce call instead of being refused outright. The mode is
/// pinned: under the default `auto` policy an input this far past the budget
/// goes to the agent loop instead (see
/// `e2e__auto_decompose_hands_an_input_map_reduce_cannot_cover_to_the_agent_loop`).
#[tokio::test]
async fn e2e__oversized_remote_prompt_decomposes_into_extracts_and_a_reduce_call() {
    let remote = spawn_scripted(vec![
        Reply::completion("note one"),
        Reply::completion("reduce answer"),
    ]);
    let mut cfg = with_remote(auto_config(), "far", &remote.base);
    cfg.model_overrides.insert(
        "far:m1".to_string(),
        blazar_core::ModelOverride {
            ctx: Some(128),
            ..Default::default()
        },
    );
    cfg.adaptive.decompose_mode = blazar_core::DecomposeMode::MapReduce;
    let ts = start(cfg).await;
    let outcome = chat(
        &ts.base,
        &plain_request(&huge_prompt()),
        &[
            ("x-blazar-adaptive", "auto"),
            (
                "x-blazar-adaptive-budget",
                "max_calls=7;max_parallel=2;deadline_ms=60000",
            ),
        ],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();

    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert_eq!(
        remote.calls(),
        7,
        "six bounded extracts plus one reduce call"
    );
    let extract = last_user_message(&remote.request(0));
    assert!(
        extract.contains("Passage:") && extract.contains("What is the quota?"),
        "extract prompt: {extract}"
    );
    let reduce = last_user_message(&remote.request(6));
    assert!(reduce.contains("Notes:"), "reduce prompt: {reduce}");
    assert_eq!(outcome.content(), "reduce answer");
    for expected in [
        "route=decompose",
        "stage=decompose",
        "selection=map_reduce",
        "calls=7",
    ] {
        assert!(
            outcome.receipt.contains(expected),
            "receipt must contain {expected}: {}",
            outcome.receipt
        );
    }
}

/// The extract notes are the model's summary of each chunk, and a
/// summary can drop the one line the question is about. The retrieved
/// lines are the safety net: the passages the question matches reach
/// the reduce call verbatim even when every extract note missed them
/// (the needle-miss class a 2026-11-28 live run reported before the
/// retrieval layer existed). The reduce must see the needle and quote
/// it as its evidence.
#[tokio::test]
async fn e2e__decompose_retrieval_brings_a_needle_the_extracts_missed() {
    let document = format!(
        "{}\nThe maintenance window opens at 02:00 UTC.\n{}\n\nWhat is the quota and when does the maintenance window open?",
        "quota report context line. ".repeat(400),
        "quota report context line. ".repeat(400),
    );
    let remote = spawn_scripted(vec![
        // Every extract note is a generic line: the needle chunk is
        // among the extracts, but its note drops the window fact.
        Reply::completion("quota report context line"),
        Reply::completion("quota report context line"),
        Reply::completion("quota report context line"),
        Reply::completion("quota report context line"),
        Reply::completion("quota report context line"),
        Reply::completion("quota report context line"),
        // The reduce answers from the retrieved passage and quotes it.
        Reply::completion("Answer: 02:00 UTC\nEvidence: The maintenance window opens at 02:00 UTC"),
    ]);
    let mut cfg = with_remote(auto_config(), "far", &remote.base);
    cfg.model_overrides.insert(
        "far:m1".to_string(),
        blazar_core::ModelOverride {
            ctx: Some(128),
            ..Default::default()
        },
    );
    cfg.adaptive.decompose_mode = blazar_core::DecomposeMode::MapReduce;
    let ts = start(cfg).await;
    let outcome = chat(
        &ts.base,
        &plain_request(&document),
        &[
            ("x-blazar-adaptive", "auto"),
            (
                "x-blazar-adaptive-budget",
                "max_calls=7;max_parallel=2;deadline_ms=60000",
            ),
        ],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();

    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert_eq!(
        remote.calls(),
        7,
        "six bounded extracts plus one reduce call: {}",
        outcome.receipt
    );
    assert_eq!(outcome.content(), "02:00 UTC");
    for expected in ["route=decompose", "selection=map_reduce", "calls=7"] {
        assert!(
            outcome.receipt.contains(expected),
            "receipt must contain {expected}: {}",
            outcome.receipt
        );
    }
    let reduce = last_user_message(&remote.request(6));
    assert!(
        reduce.contains("The maintenance window opens at 02:00 UTC"),
        "the retrieved lines must bring the needle the extract notes missed to the reduce: {reduce}"
    );
}

/// A grounded map-reduce answer - one that quotes the material it was
/// shown - returns from the recursing stage without spending a single
/// extra call: the recursion only exists for unquoted answers.
#[tokio::test]
async fn e2e__grounded_decompose_answer_returns_without_recursion() {
    let remote = spawn_scripted(vec![
        Reply::completion("note one"),
        Reply::completion("note two"),
        Reply::completion("note three"),
        Reply::completion("note four"),
        Reply::completion("note five"),
        Reply::completion("note six"),
        // The answer quotes a line the retrieved material contains, so
        // the reduce's evidence check passes on the first try.
        Reply::completion("Answer: 42\nEvidence: quota report context line"),
    ]);
    let mut cfg = with_remote(auto_config(), "far", &remote.base);
    cfg.model_overrides.insert(
        "far:m1".to_string(),
        blazar_core::ModelOverride {
            ctx: Some(128),
            ..Default::default()
        },
    );
    cfg.adaptive.decompose_mode = blazar_core::DecomposeMode::MapReduce;
    let ts = start(cfg).await;
    let outcome = chat(
        &ts.base,
        &plain_request(&huge_prompt()),
        &[
            ("x-blazar-adaptive", "auto"),
            (
                "x-blazar-adaptive-budget",
                "max_calls=7;max_parallel=2;deadline_ms=60000",
            ),
        ],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();

    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert_eq!(outcome.content(), "42");
    // Exactly the plain stage's seven calls: no halves, no arbitration.
    assert_eq!(remote.calls(), 7);
    for expected in ["route=decompose", "selection=map_reduce", "calls=7"] {
        assert!(
            outcome.receipt.contains(expected),
            "receipt must contain {expected}: {}",
            outcome.receipt
        );
    }
}

/// The three-chunk material keeps the call arithmetic exact: six extracts
/// and one reduce above, three extracts, one reduce and one unquoted
/// retry here. The budget leaves two calls, which the recursing stage
/// spends on one analysis per half; agreeing halves settle the answer.
#[tokio::test]
async fn e2e__unquoted_decompose_recurses_into_agreeing_halves() {
    let remote = spawn_scripted(vec![
        Reply::completion("note one"),
        Reply::completion("note two"),
        Reply::completion("note three"),
        // Reduce and its unquoted retry: no evidence line, so the
        // first answer stands unquoted and the recursion fires.
        Reply::completion("110"),
        Reply::completion("110"),
        // One single-round analysis per half, agreeing on the answer.
        Reply::completion("111"),
        Reply::completion("111"),
    ]);
    let mut cfg = with_remote(auto_config(), "far", &remote.base);
    cfg.model_overrides.insert(
        "far:m1".to_string(),
        blazar_core::ModelOverride {
            ctx: Some(128),
            ..Default::default()
        },
    );
    cfg.adaptive.decompose_mode = blazar_core::DecomposeMode::MapReduce;
    let ts = start(cfg).await;
    // repeat(60) is about three chunks at this context size, so the plain
    // stage spends five calls (three extracts, reduce, unquoted retry)
    // and the budget header leaves exactly two for the halves.
    let prompt = format!(
        "{}\n\nWhat is the quota?",
        "quota report context line. ".repeat(60)
    );
    let outcome = chat(
        &ts.base,
        &plain_request(&prompt),
        &[
            ("x-blazar-adaptive", "auto"),
            (
                "x-blazar-adaptive-budget",
                "max_calls=7;max_parallel=2;deadline_ms=60000",
            ),
        ],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();

    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert_eq!(outcome.content(), "111");
    assert_eq!(remote.calls(), 7, "five stage calls plus two halves");
    // The half analysis carries the derivation checklist and its own
    // half of the material.
    let half = last_user_message(&remote.request(5));
    assert!(
        half.contains("Restate the given data as quantities")
            && half.contains("Question: What is the quota?")
            && half.contains("Passage:"),
        "half-analysis prompt: {half}"
    );
    for expected in [
        "route=decompose",
        "selection=map_reduce_recursive",
        "calls=7",
    ] {
        assert!(
            outcome.receipt.contains(expected),
            "receipt must contain {expected}: {}",
            outcome.receipt
        );
    }
}

/// Three distinct answers - the unquoted first attempt and two halves
/// that disagree - go to one arbitration round, which re-derives and
/// picks the candidate whose answer it repeats.
#[tokio::test]
async fn e2e__disagreeing_halves_go_to_one_arbitration_round() {
    let remote = spawn_scripted(vec![
        Reply::completion("note one"),
        Reply::completion("note two"),
        Reply::completion("note three"),
        // The reduce and its unquoted retry.
        Reply::completion("110"),
        Reply::completion("110"),
        // The halves disagree...
        Reply::completion("111"),
        Reply::completion("112"),
        // ...and the arbitration re-derives to the first half's answer.
        Reply::completion("111"),
    ]);
    let mut cfg = with_remote(auto_config(), "far", &remote.base);
    cfg.model_overrides.insert(
        "far:m1".to_string(),
        blazar_core::ModelOverride {
            ctx: Some(128),
            ..Default::default()
        },
    );
    cfg.adaptive.decompose_mode = blazar_core::DecomposeMode::MapReduce;
    // The arbitration needs an eighth call. The budget header only
    // tightens, so the ceiling itself has to come from the config.
    cfg.adaptive.max_extra_calls = 7;
    let ts = start(cfg).await;
    let prompt = format!(
        "{}\n\nWhat is the quota?",
        "quota report context line. ".repeat(60)
    );
    let outcome = chat(
        &ts.base,
        &plain_request(&prompt),
        &[
            ("x-blazar-adaptive", "auto"),
            (
                "x-blazar-adaptive-budget",
                "max_calls=8;max_parallel=2;deadline_ms=60000",
            ),
        ],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();

    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert_eq!(outcome.content(), "111");
    assert_eq!(
        remote.calls(),
        8,
        "five stage calls, two halves, one arbitration"
    );
    let arbitration = last_user_message(&remote.request(7));
    assert!(
        arbitration.contains("Independent analyses of the same material")
            && arbitration.contains("Candidate 0: 110")
            && arbitration.contains("Candidate 1: 111")
            && arbitration.contains("Candidate 2: 112"),
        "arbitration prompt: {arbitration}"
    );
    // The arbitration round keeps a verdict-scale output cap: enough for a
    // reasoning judge to derive and conclude, the starvation guard the
    // live battery pinned.
    assert_eq!(
        remote.request(7)["max_tokens"],
        json!(2048),
        "arbitration round output cap: {}",
        remote.request(7)
    );
    for expected in ["selection=map_reduce_recursive", "calls=8"] {
        assert!(
            outcome.receipt.contains(expected),
            "receipt must contain {expected}: {}",
            outcome.receipt
        );
    }
}

/// Without two calls left there is nothing to recurse with: the
/// unquoted first attempt stands, and the receipt carries exactly the
/// plain stage's cost.
#[tokio::test]
async fn e2e__no_recursion_without_budget_for_two_halves() {
    let remote = spawn_scripted(vec![
        Reply::completion("note one"),
        Reply::completion("note two"),
        Reply::completion("note three"),
        // The reduce and its unquoted retry spend the whole budget.
        Reply::completion("110"),
        Reply::completion("110"),
    ]);
    let mut cfg = with_remote(auto_config(), "far", &remote.base);
    cfg.model_overrides.insert(
        "far:m1".to_string(),
        blazar_core::ModelOverride {
            ctx: Some(128),
            ..Default::default()
        },
    );
    cfg.adaptive.decompose_mode = blazar_core::DecomposeMode::MapReduce;
    let ts = start(cfg).await;
    let prompt = format!(
        "{}\n\nWhat is the quota?",
        "quota report context line. ".repeat(60)
    );
    // Three chunks, a reduce and its retry already fill the budget: no
    // calls remain for even a single half analysis.
    let outcome = chat(
        &ts.base,
        &plain_request(&prompt),
        &[
            ("x-blazar-adaptive", "auto"),
            (
                "x-blazar-adaptive-budget",
                "max_calls=5;max_parallel=2;deadline_ms=60000",
            ),
        ],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();

    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert_eq!(outcome.content(), "110");
    assert_eq!(remote.calls(), 5, "the plain stage's calls, nothing more");
    for expected in ["selection=map_reduce", "calls=5"] {
        assert!(
            outcome.receipt.contains(expected),
            "receipt must contain {expected}: {}",
            outcome.receipt
        );
    }
}

/// The agent decomposition mode offers the built-in context tools, executes a
/// tool round, and answers on the tool-free turn that follows.
#[tokio::test]
async fn e2e__agent_decompose_runs_tool_rounds_then_answers() {
    let remote = spawn_scripted(vec![
        tool_call_reply(),
        Reply::quoting_tool_result("final answer"),
    ]);
    let mut cfg = with_remote(auto_config(), "far", &remote.base);
    cfg.model_overrides.insert(
        "far:m1".to_string(),
        blazar_core::ModelOverride {
            ctx: Some(128),
            ..Default::default()
        },
    );
    cfg.adaptive.decompose_mode = blazar_core::DecomposeMode::Agent;
    let ts = start(cfg).await;
    let outcome = chat(
        &ts.base,
        &plain_request(&huge_prompt()),
        &[("x-blazar-adaptive", "auto")],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();

    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert_eq!(remote.calls(), 2);
    assert_eq!(outcome.content(), "final answer");
    let names: Vec<String> = remote.request(0)["tools"]
        .as_array()
        .map(|tools| {
            tools
                .iter()
                .filter_map(|tool| tool["function"]["name"].as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    for expected in [
        "blazar__context_probe",
        "blazar__context_search",
        "blazar__context_read",
        "blazar__llm_query",
    ] {
        assert!(
            names.iter().any(|name| name == expected),
            "tool offer must include {expected}: {names:?}"
        );
    }
    let carries_tool_result = remote.request(1)["messages"]
        .as_array()
        .is_some_and(|messages| {
            messages.iter().any(|message| {
                message["role"] == "tool"
                    && message["tool_call_id"] == "call_1"
                    && !message["content"].as_str().unwrap_or("").is_empty()
            })
        });
    assert!(
        carries_tool_result,
        "the second round must carry the executed tool result"
    );
    for expected in ["selection=agent", "stage=decompose", "calls=2"] {
        assert!(
            outcome.receipt.contains(expected),
            "receipt must contain {expected}: {}",
            outcome.receipt
        );
    }
}

/// Under the default `auto` policy an input map-reduce could not cover
/// inside the call budget goes to the agent loop, whose search tools still
/// reach every chunk; the receipt names the policy and the reason.
#[tokio::test]
async fn e2e__auto_decompose_hands_an_input_map_reduce_cannot_cover_to_the_agent_loop() {
    let remote = spawn_scripted(vec![
        tool_call_reply(),
        Reply::quoting_tool_result("final answer"),
    ]);
    let mut cfg = with_remote(auto_config(), "far", &remote.base);
    cfg.model_overrides.insert(
        "far:m1".to_string(),
        blazar_core::ModelOverride {
            ctx: Some(128),
            ..Default::default()
        },
    );
    let ts = start(cfg).await;
    let outcome = chat(
        &ts.base,
        &plain_request(&huge_prompt()),
        &[
            ("x-blazar-adaptive", "auto"),
            (
                "x-blazar-adaptive-budget",
                "max_calls=7;max_parallel=2;deadline_ms=60000",
            ),
        ],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();

    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert_eq!(
        remote.calls(),
        2,
        "one tool round and one plain answer: {}",
        outcome.receipt
    );
    assert_eq!(outcome.content(), "final answer");
    for expected in [
        "route=decompose",
        "selection=agent",
        "calls=2",
        "decompose_auto,map_reduce_exceeds_budget",
    ] {
        assert!(
            outcome.receipt.contains(expected),
            "receipt must contain {expected}: {}",
            outcome.receipt
        );
    }
}

/// A prompt just past the fit ratio is one chunk, so a cold pair runs the
/// fitted map-reduce; every fourth recorded request explores the other mode
/// so the pair learns which decomposition actually answers. The task family
/// keys on the request's shape, so the warm-ups are overflowing requests
/// too - each one runs the fitted map-reduce and grounds in two calls - to
/// file under the same `context` pair the explored request counts against.
#[tokio::test]
async fn e2e__auto_decompose_explores_the_other_mode_every_fourth_request() {
    let just_over = format!(
        "{}\n\nWhat is the quota?",
        "quota report context line. ".repeat(17)
    );
    let overflow = plain_request(&just_over);
    let pin = |base: &str| {
        let mut cfg = with_remote(auto_config(), "far", base);
        cfg.model_overrides.insert(
            "far:m1".to_string(),
            blazar_core::ModelOverride {
                ctx: Some(128),
                ..Default::default()
            },
        );
        cfg
    };
    let headers = [("x-blazar-adaptive", "auto")];

    let remote = spawn_scripted(vec![
        Reply::completion("note one"),
        Reply::completion("Answer: reduce answer\nEvidence: note one"),
    ]);

    let ts = start(pin(&remote.base)).await;
    let fitted = chat(&ts.base, &overflow, &headers).await;
    ts.state.sup.shutdown_all().await.unwrap();

    assert_eq!(fitted.status, reqwest::StatusCode::OK);
    assert_eq!(
        remote.calls(),
        2,
        "one extract and one reduce: {}",
        fitted.receipt
    );
    assert_eq!(fitted.content(), "reduce answer");
    assert!(
        fitted.receipt.contains("selection=map_reduce")
            && fitted.receipt.contains("decompose_auto"),
        "a cold pair runs the fitted map-reduce: {}",
        fitted.receipt
    );
    assert!(
        !fitted.receipt.contains("map_reduce_exceeds_budget"),
        "one chunk fits the budget: {}",
        fitted.receipt
    );

    let remote = spawn_scripted(vec![
        Reply::completion("note one"),
        Reply::completion("Answer: reduce answer\nEvidence: note one"),
        Reply::completion("note two"),
        Reply::completion("Answer: reduce answer\nEvidence: note two"),
        Reply::completion("note three"),
        Reply::completion("Answer: reduce answer\nEvidence: note three"),
        tool_call_reply(),
        Reply::quoting_tool_result("final answer"),
    ]);
    let ts = start(pin(&remote.base)).await;
    for _ in 0..3 {
        let warm = chat(&ts.base, &overflow, &headers).await;
        assert_eq!(warm.status, reqwest::StatusCode::OK, "{}", warm.body);
    }
    let explored = chat(&ts.base, &overflow, &headers).await;
    ts.state.sup.shutdown_all().await.unwrap();

    assert_eq!(explored.status, reqwest::StatusCode::OK);
    assert_eq!(explored.content(), "final answer");
    assert_eq!(
        remote.calls(),
        8,
        "three fitted warm-ups, a tool round and a plain answer: {}",
        explored.receipt
    );
    assert!(
        explored.receipt.contains("selection=agent"),
        "the fourth recorded request explores the other mode: {}",
        explored.receipt
    );
}

/// A model that never stops calling tools is bounded: eight tool rounds,
/// then exactly one tool-free final call.
#[tokio::test]
async fn e2e__agent_decompose_exhausts_rounds_and_makes_one_final_plain_call() {
    let mut script = Vec::new();
    for _ in 0..8 {
        script.push(tool_call_reply());
    }
    script.push(Reply::completion("final answer"));
    let remote = spawn_scripted(script);
    let mut cfg = with_remote(auto_config(), "far", &remote.base);
    cfg.model_overrides.insert(
        "far:m1".to_string(),
        blazar_core::ModelOverride {
            ctx: Some(128),
            ..Default::default()
        },
    );
    cfg.adaptive.decompose_mode = blazar_core::DecomposeMode::Agent;
    // The rounds cap must bind before the call budget does.
    cfg.adaptive.max_extra_calls = 12;
    let ts = start(cfg).await;
    let outcome = chat(
        &ts.base,
        &plain_request(&huge_prompt()),
        &[("x-blazar-adaptive", "auto")],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();

    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert_eq!(
        remote.calls(),
        9,
        "eight bounded tool rounds plus one final plain call"
    );
    assert!(
        remote.request(8).get("tools").is_none(),
        "the final round must not offer tools"
    );
    let final_turn = last_user_message(&remote.request(8));
    assert!(
        final_turn.contains("final answer"),
        "final prompt: {final_turn}"
    );
    assert_eq!(outcome.content(), "final answer");
    for expected in ["calls=9", "selection=agent"] {
        assert!(
            outcome.receipt.contains(expected),
            "receipt must contain {expected}: {}",
            outcome.receipt
        );
    }
}

/// A round-one reply that answers without any tool call has seen none of
/// the stored context, so the loop never returns it: the gateway runs the
/// context search itself, hands the excerpt to the reserved final call,
/// and only that grounded answer reaches the caller.
#[tokio::test]
async fn e2e__agent_decompose_grounds_a_round_one_answer_that_skipped_the_tools() {
    let remote = spawn_scripted(vec![
        Reply::completion("I cannot determine the quota from the given information."),
        Reply::completion("the quota is 40 percent"),
    ]);
    let mut cfg = with_remote(auto_config(), "far", &remote.base);
    cfg.model_overrides.insert(
        "far:m1".to_string(),
        blazar_core::ModelOverride {
            ctx: Some(128),
            ..Default::default()
        },
    );
    cfg.adaptive.decompose_mode = blazar_core::DecomposeMode::Agent;
    let ts = start(cfg).await;
    let outcome = chat(
        &ts.base,
        &json!({
            "model": "far:m1",
            "max_tokens": 200,
            "messages": [{"role": "user", "content": huge_prompt()}],
        }),
        &[("x-blazar-adaptive", "auto")],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();

    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert_eq!(
        remote.calls(),
        2,
        "the declined round plus the grounded final call: {}",
        outcome.receipt
    );
    assert_eq!(
        outcome.content(),
        "the quota is 40 percent",
        "the ungrounded round-one text must never become the answer"
    );
    assert!(
        remote.request(1).get("tools").is_none(),
        "the grounded final call must not offer tools"
    );
    for index in 0..2 {
        assert_eq!(
            remote.request(index)["max_tokens"],
            json!(512),
            "agent sub-call {index} keeps the stage output floor: {}",
            remote.request(index)
        );
    }
    let final_turn = last_user_message(&remote.request(1));
    assert!(
        final_turn.contains("quota"),
        "the final call carries the excerpt the gateway retrieved: {final_turn}"
    );
    for expected in [
        "selection=agent",
        "stage=decompose",
        "calls=2",
        "tool_rounds=0",
    ] {
        assert!(
            outcome.receipt.contains(expected),
            "receipt must contain {expected}: {}",
            outcome.receipt
        );
    }
}

/// Stage sub-calls carry their own bounded output budget and the caller's
/// template kwargs: a caller capping the whole run at 200 tokens with
/// thinking off must not starve the reduce call into an empty answer.
#[tokio::test]
async fn e2e__map_reduce_sub_calls_keep_their_own_budget_and_the_caller_s_template_kwargs() {
    let remote = spawn_scripted(vec![
        Reply::completion("note one"),
        Reply::completion("note two"),
        Reply::completion("note three"),
        Reply::completion("reduce answer"),
    ]);
    let mut cfg = with_remote(auto_config(), "far", &remote.base);
    cfg.model_overrides.insert(
        "far:m1".to_string(),
        blazar_core::ModelOverride {
            ctx: Some(128),
            ..Default::default()
        },
    );
    cfg.adaptive.decompose_mode = blazar_core::DecomposeMode::MapReduce;
    let ts = start(cfg).await;
    let outcome = chat(
        &ts.base,
        &json!({
            "model": "far:m1",
            "max_tokens": 200,
            "chat_template_kwargs": {"enable_thinking": false},
            "messages": [{"role": "user", "content": huge_prompt()}],
        }),
        &[
            ("x-blazar-adaptive", "auto"),
            (
                "x-blazar-adaptive-budget",
                "max_calls=4;max_parallel=2;deadline_ms=60000",
            ),
        ],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();

    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert_eq!(
        remote.calls(),
        4,
        "three extracts plus one reduce: {}",
        outcome.receipt
    );
    assert_eq!(outcome.content(), "reduce answer");
    for index in 0..4 {
        let sub_call = remote.request(index);
        assert_eq!(
            sub_call["max_tokens"],
            json!(512),
            "sub-call {index} keeps the stage output cap: {sub_call}"
        );
        assert_eq!(
            sub_call["chat_template_kwargs"]["enable_thinking"],
            json!(false),
            "sub-call {index} keeps the caller's thinking preference: {sub_call}"
        );
    }
}

/// A decomposition that answers is not a direct first attempt: the
/// reasoning its reduce call carried must not feed the pair's learned
/// reasoning budget, or a staged plan stretches the cutoff every
/// oversized request runs.
#[tokio::test]
async fn e2e__a_decompose_answer_does_not_feed_the_reasoning_length_stats() {
    let remote = spawn_scripted(vec![
        Reply::completion("note one"),
        Reply::completion("note two"),
        Reply::completion("note three"),
        Reply::thinking_completion("a staged plan", "reduce answer"),
    ]);
    let mut cfg = with_remote(auto_config(), "far", &remote.base);
    cfg.model_overrides.insert(
        "far:m1".to_string(),
        blazar_core::ModelOverride {
            ctx: Some(128),
            ..Default::default()
        },
    );
    cfg.adaptive.decompose_mode = blazar_core::DecomposeMode::MapReduce;
    let ts = start(cfg).await;
    let outcome = chat(
        &ts.base,
        &json!({
            "model": "far:m1",
            "messages": [{"role": "user", "content": huge_prompt()}],
        }),
        &[
            ("x-blazar-adaptive", "auto"),
            (
                "x-blazar-adaptive-budget",
                "max_calls=4;max_parallel=2;deadline_ms=60000",
            ),
        ],
    )
    .await;
    ts.state.sup.shutdown_all().await.unwrap();

    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert_eq!(outcome.content(), "reduce answer");
    let pairs = stats_pairs(&ts.base).await;
    assert_eq!(pairs.len(), 1, "one pair: {pairs:?}");
    let pair = &pairs[0];
    assert_eq!(pair["requests"], json!(1));
    assert_eq!(
        pair["reasoning_samples"],
        json!(0),
        "a decompose answer is not a direct attempt: {pair}"
    );
    assert!(
        pair["reasoning_chars"].as_f64() == Some(0.0),
        "no mean is seeded from the stage's reasoning: {pair}"
    );
}

/// After a contract failure the think stage re-asks the same request with
/// thinking enabled; the child's diag log proves the flipped control arrived
/// while the reply it certifies stays schema-valid.
#[tokio::test]
async fn e2e__think_stage_reasks_with_thinking_enabled_after_a_contract_failure() {
    let dir = tempfile::tempdir().unwrap();
    let pass = dir.path().join("pass.txt");
    let diag = dir.path().join("diag.log");
    std::fs::write(&pass, "{\"city\":\"Paris\"}").unwrap();
    let ts = start_env(
        auto_config(),
        &[
            ("STUB_EMPTY", "1"),
            ("STUB_THINK_PASS_FILE", pass.to_str().unwrap()),
            ("STUB_DIAG_FILE", diag.to_str().unwrap()),
        ],
    )
    .await;
    let request = json!({
        "model": "m1",
        "stream": false,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "city",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {"city": {"type": "string", "enum": ["Paris"]}},
                    "required": ["city"],
                    "additionalProperties": false
                }
            }
        },
        "messages": [{"role": "user", "content": "What is the capital of France?"}]
    });
    let outcome = chat(&ts.base, &request, &[("x-blazar-adaptive", "auto")]).await;
    ts.state.sup.shutdown_all().await.unwrap();

    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    assert_eq!(outcome.content(), "{\"city\":\"Paris\"}");
    for expected in ["calls=3", "stage=think", "selection=think", "stop=think"] {
        assert!(
            outcome.receipt.contains(expected),
            "receipt must contain {expected}: {}",
            outcome.receipt
        );
    }
    // The diag log certifies what the child received: exactly one round
    // carried the flipped thinking control; the direct and repair rounds
    // did not (warmup rounds, if any, cannot flip it either).
    let diag_text = std::fs::read_to_string(&diag).unwrap();
    let chat_lines: Vec<&str> = diag_text
        .lines()
        .filter(|line| line.contains("chat "))
        .collect();
    let think_lines: Vec<&str> = chat_lines
        .iter()
        .copied()
        .filter(|line| line.contains("kwargs=on"))
        .collect();
    assert!(
        chat_lines.len() >= 3,
        "direct, repair and think rounds: {diag_text}"
    );
    assert_eq!(think_lines.len(), 1, "exactly one think round: {diag_text}");
}

/// With adaptive off, an overflowing prompt keeps its exact refusal; with auto
/// and decomposition on, the same prompt is decomposed instead of refused.
// Quality non-compromise pin for the local lane: auto mode without a trusted
// check must spend exactly one upstream call and return the model's own first
// answer unmodified. The remote lane is pinned by
// e2e__auto_without_a_trusted_check_returns_the_first_answer_unchanged.
// The gateway probes the child with its own warm-up completions at boot, so
// the call count is asserted as the delta around this request, not as an
// absolute.
#[tokio::test]
async fn e2e__local_auto_without_a_trusted_check_makes_one_call_and_keeps_the_answer() {
    fn chat_lines(path: &std::path::Path) -> usize {
        std::fs::read_to_string(path)
            .unwrap()
            .lines()
            .filter(|l| l.contains("chat "))
            .count()
    }

    let dir = tempfile::tempdir().unwrap();
    let diag = dir.path().join("diag.log");
    let ts = start_env(auto_config(), &[("STUB_DIAG_FILE", diag.to_str().unwrap())]).await;
    let request = json!({
        "model": "m1",
        "stream": false,
        "messages": [{"role": "user", "content": "What is the capital of France?"}]
    });
    let control = chat(&ts.base, &request, &[]).await;
    let before = chat_lines(&diag);
    let outcome = chat(&ts.base, &request, &[("x-blazar-adaptive", "auto")]).await;
    let after = chat_lines(&diag);
    ts.state.sup.shutdown_all().await.unwrap();

    assert_eq!(control.status, reqwest::StatusCode::OK);
    assert_eq!(outcome.status, reqwest::StatusCode::OK);
    // The stub echoes the prompt deterministically, so a byte-identical reply
    // proves the first attempt came back untouched.
    assert_eq!(
        outcome.content(),
        control.content(),
        "auto without a trusted check must return the legacy answer unchanged"
    );
    assert_eq!(
        after - before,
        1,
        "the child must serve exactly one completion"
    );
    assert!(
        outcome.receipt.contains("calls=1"),
        "the receipt must report exactly one call: {}",
        outcome.receipt
    );
}

#[tokio::test]
async fn e2e__fit_refusal_names_the_request_num_ctx_when_it_caps_the_window() {
    // A request pinning its own window below the model's configured one is
    // the binding constraint: the refusal must say so, or the operator
    // chases config knobs their own request overrides (the reference harness
    // condensation_stress chain, 2026-11-30). The pin rides the
    // X-Blazar-Num-Ctx header here: request 1 applies it (child restarts
    // at the pinned window), request 2 is refused AT it.
    let mut cfg = config_with_keys();
    cfg.adaptive.mode = Some(blazar_core::AdaptiveMode::Off);
    cfg.default_ctx = 4096;
    let server = start(cfg).await;

    let small = json!({
        "model": "m1",
        "stream": false,
        "messages": [{"role": "user", "content": "hi"}]
    });
    let applied = chat(&server.base, &small, &[("x-blazar-num-ctx", "64")]).await;
    assert_eq!(applied.status, reqwest::StatusCode::OK);

    let big = format!(
        "{}

What is this about?",
        "context ".repeat(3000)
    );
    let request = json!({
        "model": "m1",
        "stream": false,
        "messages": [{"role": "user", "content": big}]
    });
    let refused = chat(&server.base, &request, &[("x-blazar-num-ctx", "64")]).await;
    server.state.sup.shutdown_all().await.unwrap();
    assert_eq!(refused.status, reqwest::StatusCode::BAD_REQUEST);
    let message = refused.body["error"]["message"]
        .as_str()
        .unwrap_or_default();
    assert!(
        message.contains("exceeds the") && message.contains("64-token context"),
        "refusal body: {message}"
    );
    assert!(
        message.contains("the request's own X-Blazar-Num-Ctx")
            && message.contains("model is configured for 4096"),
        "the refusal must name the binding knob: {message}"
    );
}

#[tokio::test]
async fn e2e__fit_refusal_stays_exact_when_off_and_is_absorbed_when_auto() {
    let big = format!("{}\n\nWhat is this about?", "context ".repeat(3000));
    let request = json!({
        "model": "m1",
        "stream": false,
        "messages": [{"role": "user", "content": big}]
    });

    // The exact-refusal half pins an explicit opt-out: an unset switch
    // on this local lane now resolves to auto (and absorbs the refusal
    // via decompose), so legacy behavior needs `off` by name.
    let mut cfg_off = config_with_keys();
    cfg_off.adaptive.mode = Some(blazar_core::AdaptiveMode::Off);
    cfg_off.default_ctx = 64;
    let off = start(cfg_off).await;
    let refused = chat(&off.base, &request, &[]).await;
    off.state.sup.shutdown_all().await.unwrap();
    assert_eq!(refused.status, reqwest::StatusCode::BAD_REQUEST);
    let message = refused.body["error"]["message"]
        .as_str()
        .unwrap_or_default();
    assert!(
        message.contains("exceeds the") && message.contains("64-token context"),
        "refusal body: {message}"
    );

    let mut cfg_auto = auto_config();
    cfg_auto.default_ctx = 64;
    cfg_auto.adaptive.decompose_mode = blazar_core::DecomposeMode::MapReduce;
    let on = start(cfg_auto).await;
    let absorbed = chat(&on.base, &request, &[("x-blazar-adaptive", "auto")]).await;
    on.state.sup.shutdown_all().await.unwrap();
    assert_eq!(absorbed.status, reqwest::StatusCode::OK);
    for expected in ["stage=decompose", "selection=map_reduce"] {
        assert!(
            absorbed.receipt.contains(expected),
            "receipt must contain {expected}: {}",
            absorbed.receipt
        );
    }
}
