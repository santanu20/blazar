//! stub-llama-server: test-double for the real llama-server child.
//!
//! Mirrors the observable surface Blazar depends on (verified against
//! ggml-org/llama.cpp upstream master):
//!   - `--list-devices` prints PLAIN TEXT (not JSON):
//!     "Available devices:\n  NAME: DESC (TOTAL MiB, FREE MiB free)\n"
//!   - `--version` prints "version: NNNN (commit)" style lines
//!   - `/health` returns {"status":"ok"}
//!   - `/v1/models`, `/v1/chat/completions` (stream + non-stream), `/metrics`,
//!     `/slots` (slot activity for cancellation tests)
//!
//! Env knobs (so one binary covers many test shapes):
//!   `STUB_ARGV_FILE`   write the full argv as a JSON array before anything else
//!   `STUB_DEVICES`     device lines to print for --list-devices (default: 1 GPU)
//!   `STUB_BUILD`       build number for --version (default 9999)
//!   `STUB_DELAY_MS`    extra latency before answering each request (default 0)
//!   `STUB_FAIL_ON`     answer chat/completions whose text contains this marker
//!                      with a 500 error body (upstream-failure exit for lane pins)
//!   `STUB_FAIL_ONCE_FILE` when set, only the FIRST marked request fails;
//!                      later rounds serve normally (transient-fault shape for
//!                      stream-fault recovery pins)
//!   `STUB_HANG_ON`     park chat/completions whose text contains this marker (header-stall pin)
//!   `STUB_HANG_BUSY_ON` like `STUB_HANG_ON`, but the parked request models a
//!                       buffered long generation: the slot reports
//!                       `is_processing: true` on `/slots` while no response
//!                       byte is emitted (headers arrive only at completion).
//!                       The header-timeout guard must probe, see a busy
//!                       child, keep it alive and keep waiting - unlike `STUB_HANG_ON`,
//!                       which models a wedged child (parked, slot idle).
//!   `STUB_HANG_BUSY_MS` let the busy generation complete after this many ms
//!                       (unset: it never completes)
//!   `STUB_HANG_ONCE_FILE` when set, only the FIRST child to claim this path hangs;
//!                       respawned children serve the retry (evict-and-retry pins)
//!   `STUB_DIE_ON`      answer chat/completions whose text contains this marker
//!                      with a 501 error body, close the listener right after
//!                      and stay alive for `STUB_DIE_LINGER_MS` (default 600)
//!                      before exiting 1 - the shape of a real engine whose
//!                      teardown outlives its socket (crash-window pins)
//!   `STUB_DIE_ONCE_FILE` when set, only the FIRST child to claim the die
//!                      marker dies; respawned children serve it
//!   `STUB_RAMBLE_ON`    a STREAMING chat request whose text carries this
//!                      marker answers with a long `reasoning_content`
//!                      and no answer (`finish_reason: length`); a
//!                      buffered request with the marker answers normally
//!                      (streamed tail-recovery pins)
//!   `STUB_STARVE_ON`   a BUFFERED chat request whose text carries this
//!                      marker and does not ask the child to think
//!                      answers with a long `reasoning_content`, no
//!                      answer and `finish_reason: length` - the
//!                      hybrid-thinking budget-starvation shape the
//!                      buffered controller repair steers; a request
//!                      that asks to think serves the normal reply
//!                      (starved-repair pins)
//!   `STUB_THINK_PASS_FILE` when set, a request that asks the child to think
//!                       (top-level `enable_thinking` or
//!                       `chat_template_kwargs.enable_thinking`) is answered
//!                       with the file's content; every other request falls
//!                       through to the remaining knobs. Round-indexed reply
//!                       scripting proved nondeterministic (hidden warmup
//!                       rounds and concurrent bursts consume indexes out of
//!                       order), so the deterministic trigger is the control
//!                       the stage under test flips.
//!   `STUB_DIAG_FILE`    append-only evidence file: marker-hit lines (see the
//!                       hang knobs) plus one line per chat completion with the
//!                       think controls the child received, so a test can
//!                       certify what the gateway forwarded without the
//!                       reflect knob corrupting the reply it certifies.
//!   `STUB_HEADER_LOG`   with `STUB_HEADER_LOG_HEADERS` (comma-separated names): append the
//!                       listed request headers, as received, as one JSON line per
//!                       chat request (absent headers log as null)

use axum::extract::State;
use axum::response::IntoResponse;

/// Serving ctx from our argv (`-c`/`--ctx-size`): lets a truncating stub
/// report realistic usage (see `trunc_usage`).
static SERVING_CTX: std::sync::OnceLock<i64> = std::sync::OnceLock::new();

/// A REAL ctx-ceiling hit reports prompt+completion at the window edge;
/// tiny counts would mean a client `max_tokens` cap instead - the exact
/// distinction the sentinel's truncation gate checks. Counted usage that
/// already sits at the edge is kept as-is (it IS the real story).
fn trunc_usage(prompt_tokens: i64, completion_tokens: i64) -> (i64, i64) {
    let c = SERVING_CTX.get().copied().unwrap_or(4096);
    if (prompt_tokens + completion_tokens) * 10 >= c * 9 {
        (prompt_tokens, completion_tokens)
    } else {
        (c - 4, 4)
    }
}

#[allow(clippy::too_many_lines)] // test fixture: argv parsing + setup in one place
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let serving = {
        let mut ctx: i64 = 4096;
        let mut it = args.iter().peekable();
        while let Some(a) = it.next() {
            if a == "-c" || a == "--ctx-size" {
                if let Some(v) = it.peek().and_then(|s| s.parse::<i64>().ok()) {
                    ctx = v;
                }
            } else if let Some(v) = a.strip_prefix("--ctx-size=")
                && let Ok(v) = v.parse::<i64>()
            {
                ctx = v;
            }
        }
        ctx
    };
    let _ = SERVING_CTX.set(serving);

    if let Ok(path) = std::env::var("STUB_ARGV_FILE") {
        let json = serde_json::to_string_pretty(&args).expect("argv is serializable");
        if let Some(dir) = std::path::Path::new(&path).parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        std::fs::write(&path, json).expect("write STUB_ARGV_FILE");
    }

    if args.iter().any(|a| a == "--version" || a == "-v") {
        let build = std::env::var("STUB_BUILD").unwrap_or_else(|_| "9999".into());
        println!("version: {build} (deadbeef0000deadbeef0000deadbeef0000dead)");
        println!("built with cc (Linux) for Linux x64");
        return;
    }

    if args.iter().any(|a| a == "--help" || a == "-h") {
        // llama-server-like option table: exercises the manifest parser.
        println!("usage: llama-server [options]");
        println!();
        println!("options:");
        println!("  -h, --help            show this help message and exit");
        println!("  -v, --version         show version information and exit");
        println!("  --list-devices        print list of available devices and exit");
        println!("  -m, --model FNAME     model path to load");
        println!("  -a, --alias STRING    set model name aliases");
        println!("  --host HOST           ip to listen");
        println!("  --port PORT           port to listen");
        println!("  -c, --ctx-size N      size of the prompt context");
        println!("  -t, --threads N       number of CPU threads");
        println!("  -ngl, --gpu-layers N  layers in VRAM (auto)");
        println!("  -fa, --flash-attn [on|off|auto]");
        println!("  --jinja               use jinja templates");
        println!("  --metrics             prometheus metrics endpoint");
        println!("  --cache-reuse N       KV-shift chunk reuse");
        println!("  -ctk, --cache-type-k TYPE");
        println!("  -ctv, --cache-type-v TYPE");
        println!("  -cmoe, --cpu-moe      keep MoE on CPU");
        println!("  --sleep-idle-seconds SECONDS");
        println!("  -np, --parallel N     server slots");
        println!("  -cb, --cont-batching  continuous batching");
        println!("  --rpc SERVERS         rpc servers");
        println!("  --lora FNAME          lora adapter");
        println!("  --lora-scaled FNAME:SCALE");
        println!("  -cram, --cache-ram N  cache size in MiB");
        println!("  -mm, --mmproj FILE    multimodal projector");
        println!("  -fit, --fit [on|off]  adjust args to fit device memory");
        println!(
            "  --spec-type none,draft-simple,draft-eagle3,draft-mtp,ngram-simple types of speculative decoding"
        );
        println!("  --spec-draft-model FNAME");
        println!("  --spec-draft-n-max N");
        println!("  --slots               slots endpoint");
        println!("  --cpu-range lo-hi     pin threads");
        println!("  --poll N              busy poll");
        println!("  --ubatch-size N       micro batch");
        println!("  --reasoning-format F");
        println!("  --lookup-cache-dynamic FNAME");
        println!("  --slot-save-path PATH");
        println!("  --rope-scaling NONE|LINEAR|YARN");
        println!("  --rope-scale N");
        println!("  --n-cpu-moe N");
        println!("  --override-tensor PATTERN=DEV");
        println!("  --agent               tools + mcp proxy");
        println!("  --models-dir PATH     router server models dir");
        println!("  --models-preset PATH  router server model presets (INI)");
        println!("  --models-max N        router max simultaneously loaded");
        println!("  --slot-prompt-similarity SIM");
        println!("  --api-key KEY          endpoint api key (bearer auth)");
        println!("  --api-key-file FNAME   file containing the api key");
        return;
    }

    if args.iter().any(|a| a == "--list-devices") {
        let devices = std::env::var("STUB_DEVICES")
            .unwrap_or_else(|_| "STUB0: stub-gpu (8192 MiB, 8192 MiB free)".into());
        println!("Available devices:");
        if devices.trim().is_empty() {
            println!("  (none)");
        } else {
            for line in devices.split(';') {
                println!("  {line}");
            }
        }
        return;
    }

    let flag = |name: &str| -> Option<String> {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let host = flag("--host").unwrap_or_else(|| "127.0.0.1".into());
    // A `--host` value with a `.sock` extension is a unix-socket path
    // (upstream #28690): `--port` is absent in that mode, mirroring
    // llama-server.
    let port: Option<u16> = if is_sock_path(&host) {
        None
    } else {
        Some(
            flag("--port")
                .unwrap_or_else(|| "8080".into())
                .parse()
                .expect("--port must be numeric"),
        )
    };
    let alias = flag("--alias").unwrap_or_else(|| "stub-model".into());
    // Child-auth hardening: --api-key wins, else --api-key-file content
    // (trimmed) - mirrors upstream's two intake paths.
    let api_key = flag("--api-key").or_else(|| {
        flag("--api-key-file")
            .and_then(|p| std::fs::read_to_string(p).ok())
            .map(|s| s.trim().to_string())
    });
    if let Some(dir) = flag("--slot-save-path") {
        let _ = std::fs::create_dir_all(&dir);
        SLOT_SAVE_PATH.set(dir).expect("slot path once");
    }
    // Router mode: --models-preset INI instead of -m. Parse section names;
    // requests route by body `model`, mirroring upstream proxy_post.
    if let Some(ini_path) = flag("--models-preset") {
        let raw = std::fs::read_to_string(&ini_path).unwrap_or_default();
        let mut names: Vec<String> = Vec::new();
        let mut slot_dirs: Vec<(String, String)> = Vec::new();
        let mut section: Option<String> = None;
        for line in raw.lines() {
            let t = line.trim();
            if t.starts_with('[') && t.ends_with(']') {
                let name = t[1..t.len() - 1].to_string();
                if name != "*" {
                    names.push(name.clone());
                }
                section = Some(name);
            } else if let Some((k, v)) = t.split_once('=')
                && k.trim() == "slot-save-path"
                && section.as_deref() != Some("*")
                && let Some(s) = &section
            {
                slot_dirs.push((s.clone(), v.trim().to_string()));
            }
        }
        ROUTER_MODELS.set(names).expect("router models once");
        ROUTER_SLOT_DIRS
            .set(slot_dirs)
            .expect("router slot dirs once");
    }

    // Test knob: die N ms after startup (fail-fast/liveness-race tests).
    if let Some(ms) = std::env::var("STUB_DIE_MS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
    {
        eprintln!("stub: simulated crash in {ms}ms");
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(ms));
            std::process::exit(3);
        });
    }

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("tokio runtime");
    rt.block_on(serve(host, port, alias, api_key));
}

/// `--host <path>.sock` argv shape (upstream #28690): a `.sock`
/// extension means unix-socket transport and `--port` is absent.
fn is_sock_path(host: &str) -> bool {
    std::path::Path::new(host)
        .extension()
        .is_some_and(|e| e == std::ffi::OsStr::new("sock"))
}

/// Bind the identical axum app over a unix socket: unlink a stale
/// file from a previous run first (same contract as the supervisor's
/// boot sweep). Unix-only by nature - `tokio::net::UnixListener` does
/// not exist on Windows.
#[cfg(unix)]
async fn serve_unix(host: &str, app: axum::routing::Router) {
    let _ = std::fs::remove_file(host);
    let listener = tokio::net::UnixListener::bind(host)
        .unwrap_or_else(|e| panic!("stub-llama-server: bind {host}: {e}"));
    eprintln!("stub-llama-server: listening on {host}");
    axum::serve(listener, app).await.expect("stub server error");
}

/// Windows refusal for a `.sock` argv - same contract as the
/// supervisor's transport validation: loud, never a silent TCP
/// fallback. A separate diverging function (not a panic! inline in
/// the if-branch) because clippy's `if_then_panic` lint fires on the
/// windows build where that branch is the whole statement body.
#[cfg(not(unix))]
fn refuse_unix_transport() -> ! {
    panic!("stub-llama-server: unix sockets require a unix platform");
}

/// One router with every stub route - shared by the TCP and
/// unix-socket transports so both serve byte-identical API surface.
fn build_app(alias: &str, api_key: Option<&str>) -> axum::routing::Router {
    use axum::routing::{get, post};
    let alias_for_routes = alias.to_string();
    // Owned up front: the auth middleware must capture 'static data.
    let secret = api_key.map(str::to_string);

    axum::Router::new()
        .route(
            "/health",
            get(|| async {
                if std::env::var("STUB_HEALTH_NEVER").as_deref() == Ok("1") {
                    return (
                        axum::http::StatusCode::SERVICE_UNAVAILABLE,
                        axum::Json(serde_json::json!({"status": "loading"})),
                    )
                        .into_response();
                }
                axum::Json(serde_json::json!({"status": "ok"})).into_response()
            }),
        )
        .route(
            "/v1/models",
            get(move || {
                let alias = alias_for_routes.clone();
                async move {
                    axum::Json(serde_json::json!({
                        "object": "list",
                        "data": [{
                            "id": alias,
                            "object": "model",
                            "owned_by": "blazar-stub",
                            "created": 0_u64,
                        }],
                    }))
                }
            }),
        )
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/completions", post(completions))
        .route("/completion", post(completions))
        .route("/v1/embeddings", post(embeddings))
        .route("/embeddings", post(embeddings))
        .route(
            "/lora-adapters",
            get(lora_adapters_get).post(lora_adapters_post),
        )
        .route("/v1/systemone", post(systemone))
        .route("/metrics", get(metrics))
        .route("/slots", get(slots))
        // New-wave surfaces: Responses API, audio transcriptions, FIM
        // infill, control vectors, tokenize, and slot save/restore/erase
        // (session checkpoints round-trip against --slot-save-path).
        .route("/v1/responses", post(responses_api))
        .route("/v1/messages", post(anthropic_messages))
        .route("/v1/messages/count_tokens", post(anthropic_count_tokens))
        .route("/v1/audio/transcriptions", post(transcriptions))
        // Engine-TTS lane: the gateway's llamacpp_tts_lane relays synthesis
        // here (Qwen3-TTS-style voice models with an audio-codec sidecar).
        .route("/tts", post(engine_tts))
        .route("/infill", post(infill))
        .route("/v1/chat/completions/control", post(control_vectors))
        .route("/tokenize", post(tokenize))
        .route("/detokenize", post(detokenize))
        .route("/embedding", post(embedding_legacy))
        .route("/slots/{id_slot}", post(slots_action))
        // Model-scoped upstream surfaces forwarded by the gateway's
        // scoped_proxy: props settings, slot-save streams, stream lookup,
        // and the Jina reranking alias.
        .route("/props", get(props).post(props))
        .route("/v1/stream", get(stream_list).delete(stream_delete))
        .route("/v1/streams/lookup", post(streams_lookup))
        .route("/v1/rerank", post(reranking))
        .route("/v1/reranking", post(reranking))
        // Bare upstream-native rerank paths (no /v1 prefix) share the
        // same handler; llama-server treats all spellings as one
        // endpoint.
        .route("/rerank", post(reranking))
        .route("/reranking", post(reranking))
        .route("/models", get(router_models))
        .route("/models/unload", post(models_unload))
        .with_state(alias.to_string())
        // Child-auth middleware (upstream server-http.cpp contract):
        // every route requires the secret EXCEPT the public set
        // (/health). Authorization: Bearer or X-Api-Key both accepted.
        .layer(axum::middleware::from_fn(
            move |req: axum::http::Request<axum::body::Body>, next: axum::middleware::Next| {
                let secret = secret.clone();
                async move {
                    if let Some(sec) = secret {
                        let path = req.uri().path();
                        if path != "/health" && path != "/v1/health" {
                            let ok = req
                                .headers()
                                .get("authorization")
                                .and_then(|v| v.to_str().ok())
                                .and_then(|v| v.strip_prefix("Bearer "))
                                .is_some_and(|v| v == sec)
                                || req
                                    .headers()
                                    .get("x-api-key")
                                    .and_then(|v| v.to_str().ok())
                                    .is_some_and(|v| v == sec);
                            if !ok {
                                return (
                                    axum::http::StatusCode::UNAUTHORIZED,
                                    "invalid or missing API key",
                                )
                                    .into_response();
                            }
                        }
                    }
                    next.run(req).await
                }
            },
        ))
}

async fn serve(host: String, port: Option<u16>, alias: String, api_key: Option<String>) {
    let app = build_app(&alias, api_key.as_deref());
    // A `--host <path>.sock` argv (upstream #28690 shape, no --port)
    // binds a unix socket instead of TCP.
    if is_sock_path(&host) && port.is_none() {
        #[cfg(unix)]
        {
            serve_unix(&host, app).await;
            return;
        }
        #[cfg(not(unix))]
        {
            refuse_unix_transport();
        }
    }
    let addr = format!("{host}:{}", port.unwrap_or(8080));
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .unwrap_or_else(|e| panic!("stub-llama-server: bind {addr}: {e}"));
    // Port report for the test harness: with `--port 0` the OS picked
    // the port, so the parent cannot know it. Writing the bound port
    // to `$STUB_PORT_FILE` closes the pre-bind race where a harness
    // drops its own ephemeral listener and another concurrent test
    // steals the port in the gap. Written AFTER the bind succeeds, so
    // a present file always means THIS child owns the port inside.
    if let Ok(path) = std::env::var("STUB_PORT_FILE") {
        let bound = listener.local_addr().expect("local addr").port();
        std::fs::write(&path, bound.to_string())
            .unwrap_or_else(|e| panic!("stub-llama-server: write {path}: {e}"));
    }
    eprintln!("stub-llama-server: listening on {addr} (alias {alias})");
    // The die marker closes the listener from inside a handler. A watch
    // channel holds its state, so a signal that lands before serving
    // starts is still seen. Graceful shutdown drops the listener at once
    // and lets the in-flight response finish.
    let mut closing = listener_close_signal().subscribe();
    let shutdown = async move {
        let _ = closing.wait_for(|closed| *closed).await;
    };
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown)
        .await
        .expect("stub server error");
}

type AppState = String;

#[derive(serde::Deserialize)]
struct ChatRequest {
    #[serde(default)]
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub stream_options: Option<serde_json::Value>,
    #[serde(default)]
    pub model: Option<String>,
    /// Function tools as sent by the gateway (`STUB_TOOL_CALL` reflects on
    /// them; every other mode ignores the field).
    #[serde(default)]
    pub tools: Option<serde_json::Value>,
    /// Think-control passthrough fields: the stub never interprets them,
    /// but `STUB_THINK_WRAP=reflect` echoes them so tests can assert what
    /// the gateway's dialect normalization actually forwarded.
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub chat_template_kwargs: Option<serde_json::Value>,
    /// Per-request `LoRA` selection (llamacpp completion schema
    /// `lora: [{id, scale}]`), as stamped by the gateway's variant ride;
    /// reflected into the reply so e2e tests prove it reached the child.
    #[serde(default)]
    pub lora: Option<serde_json::Value>,
}

#[derive(serde::Deserialize, Clone)]
struct ChatMessage {
    #[serde(default)]
    pub role: String,
    #[serde(default)]
    pub content: serde_json::Value,
}

fn content_text(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// Deterministic reply: `stub:<alias>:<last-user-text>`. Split into two
/// content chunks when streaming so SSE delta handling is exercised.
/// With `STUB_REFLECT_TOOL=1` and tool output in context, the reply
/// echoes the LAST tool message instead - e2e tests then assert on what
/// the gateway's tool loop actually fed back (executed result text, or
/// the execute-gate's refusal).
fn reply_text(state: &AppState, messages: &[ChatMessage]) -> String {
    if env_flag("STUB_REFLECT_TOOL")
        && let Some(tool_msg) = messages.iter().rev().find(|m| m.role == "tool")
    {
        return format!("stub:{state}:{}", content_text(&tool_msg.content));
    }
    let last_user = messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(|m| content_text(&m.content))
        .unwrap_or_default();
    format!("stub:{state}:{last_user}")
}

fn count_tokens(s: &str) -> i64 {
    // Token counts are tiny; wrap is unreachable in practice.
    #[allow(clippy::cast_possible_wrap)]
    {
        s.split_whitespace().count().max(1) as i64
    }
}

/// The engine child serves the tts relay and the supervisor's warm chat
/// probes on concurrent axum threads, and a `writeln!` formats piece by
/// piece - several separate append syscalls that two threads can
/// interleave mid-line (windows runners hit it; linux only stayed whole
/// by luck). One lock plus a single `write_all` keeps every diag line
/// atomic no matter which handlers append at the same time.
static DIAG_APPEND: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Append one pre-formatted line to `STUB_DIAG_FILE`, whole or not at
/// all. Every diag writer in the child goes through here.
fn diag_append(line: &str) {
    let Ok(diag) = std::env::var("STUB_DIAG_FILE") else {
        return;
    };
    let _guard = DIAG_APPEND
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&diag)
    {
        use std::io::Write as _;
        let mut whole = String::with_capacity(line.len() + 1);
        whole.push_str(line);
        whole.push('\n');
        let _ = f.write_all(whole.as_bytes());
    }
}

/// Marker matched and one-shot claimed (if configured)? Shared by the
/// hang markers and the die marker so every one-shot shape claims
/// identically. `once_knob` names the env var holding the claim file.
fn marker_claimed(marker: &str, text: &str, once_knob: &str) -> bool {
    if !text.contains(marker) {
        return false;
    }
    // Claim only when the marker actually hits: an unconditional claim
    // here would let an earlier marker-free request burn the one-shot.
    let once = match std::env::var(once_knob) {
        Ok(path) => std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .is_ok(),
        Err(_) => true,
    };
    diag_append(&format!(
        "[pid {}] marker_hit=true marker={marker:?} once_claimed={once}",
        std::process::id()
    ));
    once
}

/// Slot activity as `/slots` reports it: false unless a busy-marker request
/// has parked mid-generation (the buffered long-generation shape).
static SLOT_BUSY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Park forever when `STUB_HANG_ON` matches the request text: the
/// header-stall pin wedges exactly the marked request mid-traffic while
/// the supervisor's warm-peg probes (fixed tiny prompts) pass through.
///
/// `STUB_HANG_ONCE_FILE` narrows the hang to the FIRST child process
/// that claims the marker (atomic `O_EXCL` create): respawned children
/// see the claim and serve the request. This is what lets the
/// evict-and-retry pins discriminate - a 200 proves the retry landed on
/// a fresh child, a 504 proves it hit the same wedged endpoint.
fn should_hang(text: &str) -> bool {
    let Ok(marker) = std::env::var("STUB_HANG_ON") else {
        return false;
    };
    marker_claimed(&marker, text, "STUB_HANG_ONCE_FILE")
}

/// `STUB_HANG_BUSY_ON`: same park, but the child is healthy - the slot is
/// mid-generation (`SLOT_BUSY` -> `/slots` shows `is_processing: true`) and the
/// buffered response simply has not completed yet. The header-timeout guard
/// must distinguish this from [`should_hang`]'s wedged child (parked, slot
/// idle) and refuse to evict.
fn should_hang_busy(text: &str) -> bool {
    let Ok(marker) = std::env::var("STUB_HANG_BUSY_ON") else {
        return false;
    };
    if marker_claimed(&marker, text, "STUB_HANG_ONCE_FILE") {
        SLOT_BUSY.store(true, std::sync::atomic::Ordering::Release);
        true
    } else {
        false
    }
}

/// Tells `serve` to stop accepting: the listener (and its socket) goes
/// away while the process is still running.
static CLOSE_LISTENER: std::sync::OnceLock<tokio::sync::watch::Sender<bool>> =
    std::sync::OnceLock::new();

fn listener_close_signal() -> &'static tokio::sync::watch::Sender<bool> {
    CLOSE_LISTENER.get_or_init(|| tokio::sync::watch::Sender::new(false))
}

/// `STUB_DIE_ON`: the marked request is the last one this child serves.
/// The listener closes as soon as that response is on the wire, then the
/// process lingers for `STUB_DIE_LINGER_MS` before exiting 1 - a real
/// engine dying under GPU teardown closes its socket a good while before
/// the process is gone, and a supervisor that trusts the last known
/// state hands that dead endpoint to every request in the window.
/// `STUB_DIE_ONCE_FILE` keeps the crash to the FIRST child that claims
/// the marker, so the respawned child serves the retry.
fn should_die(text: &str) -> bool {
    let Ok(marker) = std::env::var("STUB_DIE_ON") else {
        return false;
    };
    if !marker_claimed(&marker, text, "STUB_DIE_ONCE_FILE") {
        return false;
    }
    let linger = std::env::var("STUB_DIE_LINGER_MS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(600);
    let _ = listener_close_signal().send(true);
    std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(linger));
        std::process::exit(1);
    });
    true
}

/// How the buffered generation modeled by [`should_hang_busy`] ends.
/// `STUB_HANG_BUSY_MS` completes it after that many milliseconds (the
/// slot reports `is_processing: true` until then, as a real child does);
/// unset parks forever - a child that never finishes must be waited on
/// by the gateway, not failed or evicted.
async fn park_busy() {
    let park_ms = std::env::var("STUB_HANG_BUSY_MS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok());
    match park_ms {
        Some(ms) => {
            tokio::time::sleep(std::time::Duration::from_millis(ms)).await;
            SLOT_BUSY.store(false, std::sync::atomic::Ordering::Release);
        }
        None => std::future::pending::<()>().await,
    }
}

/// Marker-relevant request text (messages joined).
fn request_text(req: &ChatRequest) -> String {
    req.messages
        .iter()
        .map(|m| content_text(&m.content))
        .collect()
}

/// Which marker-driven failure mode a request selects, if any.
enum MarkerMode {
    HeaderStall,
    BodyStall,
}

fn marker_mode(req_text: &str) -> Option<MarkerMode> {
    if !should_hang(req_text) {
        return None;
    }
    Some(if env_flag("STUB_STALL_BODY") {
        MarkerMode::BodyStall
    } else {
        MarkerMode::HeaderStall
    })
}

/// The zero-progress wedge: ONE empty-delta event flushes the child's
/// response headers while carrying no progress, then nothing - ever
/// (the live shape: headers + keepalive-class frame, 600 s of silence).
fn stall_body_response() -> axum::response::Response {
    use futures::StreamExt as _;
    let opening = futures::stream::iter(vec![Ok::<axum::body::Bytes, std::io::Error>(
        axum::body::Bytes::from("data: {\"choices\":[{\"delta\":{\"content\":\"\"}}]}\n\n"),
    )]);
    let then_silent: std::pin::Pin<
        Box<dyn futures::Stream<Item = Result<axum::body::Bytes, std::io::Error>> + Send>,
    > = Box::pin(opening.chain(futures::stream::pending()));
    axum::response::Response::builder()
        .status(200)
        .header("content-type", "text/event-stream")
        .header("cache-control", "no-cache")
        .body(axum::body::Body::from_stream(then_silent))
        .unwrap()
}

/// Response text after the sentinel test knobs (`STUB_THINK_PASS_FILE` /
/// `STUB_EMPTY` / `STUB_SCHEMA_VIOLATION`) get their say.
fn stub_knob_text(state: &AppState, req: &ChatRequest) -> String {
    if let Some(pass) = think_pass_reply(req) {
        pass
    } else if let Some(reply) = fail_unless_model_reply(req) {
        reply
    } else if env_flag("STUB_EMPTY") {
        String::new()
    } else if env_flag("STUB_SCHEMA_VIOLATION") {
        "not json at all".to_string()
    } else {
        reply_text(state, &req.messages)
    }
}

/// `STUB_FAIL_UNLESS_MODEL=<model>` reply: every model other than the
/// named one answers `not json at all`; the named one answers with the
/// last user message verbatim, so a schema prompt that carries its own
/// JSON is answered exactly. Keyed on the request's model, never on a
/// round index, so warmup rounds and concurrent bursts cannot shift
/// which reply lands where.
fn fail_unless_model_reply(req: &ChatRequest) -> Option<String> {
    let expected = std::env::var("STUB_FAIL_UNLESS_MODEL").ok()?;
    let asked = req.model.as_deref().unwrap_or_default();
    if asked == expected {
        let last_user = req
            .messages
            .iter()
            .rev()
            .find(|m| m.role == "user")
            .map(|m| content_text(&m.content))
            .unwrap_or_default();
        Some(last_user)
    } else {
        Some("not json at all".to_string())
    }
}

/// `STUB_THINK_PASS_FILE` reply: the file's content, served only when the
/// request actually asks the child to think. Keyed on the request's controls,
/// never on a round index, so warmup rounds and concurrent bursts cannot
/// shift which reply lands where.
fn think_pass_reply(req: &ChatRequest) -> Option<String> {
    static PASS: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    if !asks_to_think(req) {
        return None;
    }
    PASS.get_or_init(|| {
        std::env::var("STUB_THINK_PASS_FILE")
            .ok()
            .and_then(|path| std::fs::read_to_string(path).ok())
            .map(|text| text.trim_end_matches('\n').to_string())
    })
    .clone()
}

/// Whether the request asks the child to think: a top-level
/// `enable_thinking` or the `chat_template_kwargs` pair, the two
/// controls the gateway's thinking re-asks flip.
fn asks_to_think(req: &ChatRequest) -> bool {
    req.enable_thinking == Some(true)
        || req
            .chat_template_kwargs
            .as_ref()
            .and_then(|kwargs| kwargs.get("enable_thinking"))
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false)
}

/// `STUB_THINK_WRAP` shapes the reply as a thinking-capable model would:
///
///   always  - prefix `<think>...</think>` to the normal reply (engines
///             that burn reasoning tokens by default; the gateway
///             suppressor must strip it unless the caller asked for
///             thinking)
///   reflect - replace the reply with the think controls the child
///             RECEIVED (top-level `enable_thinking`, the kwargs pair,
///             `reasoning_effort`) so a test asserts exactly what the
///             gateway's engine-dialect normalization forwarded.
fn stub_think_shape(text: String, req: &ChatRequest) -> String {
    let mode = std::env::var("STUB_THINK_WRAP").unwrap_or_default();
    if mode == "always" || mode == "always-reflect" {
        let mut out = format!("<think>stub-plan</think>{text}");
        if mode == "always-reflect" {
            out.push(' ');
            out.push_str(&think_reflect(req));
        }
        return out;
    }
    if mode == "reflect" {
        return format!("{} {text}", think_reflect(req));
    }
    text
}

/// Start of the first user message on one line. One diag log serves every
/// request a lane gets, the warm-up and load probes included, so a test
/// picks its own rounds out by the question it asked.
fn ask_snippet(req: &ChatRequest) -> String {
    let ask = req
        .messages
        .iter()
        .find(|m| m.role == "user")
        .map(|m| content_text(&m.content))
        .unwrap_or_default();
    let flat = ask.split_whitespace().collect::<Vec<_>>().join(" ");
    flat.chars().take(48).collect()
}

/// The think controls the child RECEIVED, as a compact reflected tag.
fn think_reflect(req: &ChatRequest) -> String {
    let et = match req.enable_thinking {
        Some(true) => "on",
        Some(false) => "off",
        None => "unset",
    };
    let kwargs = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|k| k.get("enable_thinking"))
        .and_then(serde_json::Value::as_bool)
        .map_or("unset", |b| if b { "on" } else { "off" });
    let effort = req.reasoning_effort.as_deref().unwrap_or("unset");
    format!("[think-reflect et={et} kwargs={kwargs} effort={effort}]")
}

/// The per-request `LoRA` list the child RECEIVED (llamacpp completion
/// schema `lora: [{id, scale}]`), reflected as a compact tag appended to
/// the reply so e2e tests prove the gateway's variant ride stamp reached
/// the child. `None` when the request carried no (or an empty) list.
fn lora_reflect(req: &ChatRequest) -> Option<String> {
    let arr = req.lora.as_ref()?.as_array()?;
    if arr.is_empty() {
        return None;
    }
    let parts: Vec<String> = arr
        .iter()
        .map(|e| {
            let id = e
                .get("id")
                .and_then(serde_json::Value::as_i64)
                .unwrap_or(-1);
            let scale = e
                .get("scale")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(0.0);
            format!("{id}@{scale}")
        })
        .collect();
    Some(format!("[lora-reflect {}]", parts.join(",")))
}

/// `STUB_TOOL_CALL=1`: when the request carries a non-empty `tools` array
/// AND no tool output has come back yet (no `role:"tool"` message), answer
/// with one well-formed function call on the first tool - the "model calls
/// the tool, then answers with text" shape realtime tool-loop round-trips
/// need. Once outputs are in context the normal text reply resumes.
fn stub_tool_calls(req: &ChatRequest) -> Option<serde_json::Value> {
    if !env_flag("STUB_TOOL_CALL") {
        return None;
    }
    let tools = req.tools.as_ref()?.as_array()?;
    if tools.is_empty() {
        return None;
    }
    if req.messages.iter().any(|m| m.role == "tool") {
        return None;
    }
    let first = &tools[0];
    // `STUB_TOOL_CALL_NAME` overrides the reflected name: tests force a
    // call the gateway's injection filter would never have offered (the
    // execute-time gate must refuse it on its own).
    let name = std::env::var("STUB_TOOL_CALL_NAME").ok().or_else(|| {
        first
            .pointer("/function/name")
            .or_else(|| first.get("name"))
            .and_then(serde_json::Value::as_str)
            .map(str::to_string)
    })?;
    // `STUB_TOOL_CALL_ARGS` overrides the arguments on the FIRST round
    // only (a single-message history): a test can emit a malformed or
    // schema-violating call, and the repair round's longer history
    // falls back to the well-formed arguments so one repair converges.
    let arguments = if req.messages.len() == 1 {
        std::env::var("STUB_TOOL_CALL_ARGS").ok()
    } else {
        None
    }
    .unwrap_or_else(|| "{\"city\":\"paris\"}".to_string());
    Some(serde_json::json!([{
        "id": "call_stub_1",
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }]))
}

#[allow(clippy::too_many_lines)]
async fn chat_completions(
    State(state): State<AppState>,
    headers: axum::http::HeaderMap,
    axum::Json(req): axum::Json<ChatRequest>,
) -> axum::response::Response {
    // Framing contract: real engines with simple HTTP handlers
    // (mlx_lm.server's http.server class) reject chunked request
    // bodies with 411. The stub asserts the same so gateway
    // regressions to chunked forwarding fail here, not in the field.
    // Framing contract assert, opt-in: the local child lane must send exact
    // Content-Length (mlx_lm.server's python http.server rejects chunked), but
    // the remote lane legitimately streams client bodies chunked - tests that
    // exercise the stub as a remote leave STUB_REJECT_CHUNKED unset.
    if std::env::var("STUB_REJECT_CHUNKED").is_ok()
        && headers
            .get("transfer-encoding")
            .is_some_and(|v| v.as_bytes().windows(7).any(|w| w == b"chunked"))
    {
        return axum::http::StatusCode::LENGTH_REQUIRED.into_response();
    }
    let req_text: String = request_text(&req);
    header_log(&headers, &req_text);
    // Opt-in: the error llama.cpp returns when a unified-KV child cancels a
    // queued task because the shared cache is full.
    if std::env::var("STUB_CHAT_ERROR").as_deref() == Ok("pool") {
        return (
            axum::http::StatusCode::INTERNAL_SERVER_ERROR,
            axum::Json(serde_json::json!({
                "error": {
                    "code": 500,
                    "message": "Context size has been exceeded.",
                    "type": "server_error"
                }
            })),
        )
            .into_response();
    }
    let delay_ms: u64 = std::env::var("STUB_DELAY_MS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    if delay_ms > 0 {
        tokio::time::sleep(std::time::Duration::from_millis(delay_ms)).await;
    }
    let model = req.model.clone().unwrap_or_else(|| state.clone());
    // Router mode: unknown body model -> upstream's error shape.
    if let Some(false) = router_model_ok(&model) {
        return (
            axum::http::StatusCode::BAD_REQUEST,
            format!("model '{model}' not found"),
        )
            .into_response();
    }
    // Die marker (crash-window pins): this child closes its listener
    // after the answer and exits only after the linger - see
    // `should_die`. The answer is a 501, not a 500: the gateway repairs
    // engine 500s on the chat lane with a retry of its own, which would
    // consume the crash window before the test gets to probe it.
    if should_die(&req_text) {
        return (
            axum::http::StatusCode::NOT_IMPLEMENTED,
            axum::Json(serde_json::json!({
                "error": {
                    "message": "stub die marker matched",
                    "type": "server_error",
                }
            })),
        )
            .into_response();
    }
    // Failure marker (lifecycle pins): a request whose text carries the
    // marker answers with the child's 500 error shape, so a lane can be
    // driven into its upstream-failure exit deterministically - every
    // round of an adaptive ladder sees the same child, so unlike the
    // hang markers this shapes ALL marked rounds, which is exactly the
    // "upstream is down" posture the failure paths need.
    // `STUB_FAIL_ONCE_FILE` narrows the fault to the FIRST marked
    // request (atomic claim-file, same as the hang/die one-shot knobs):
    // later rounds and re-issued copies serve normally - the transient
    // engine fault shape a stream-fault recovery pin needs.
    if let Ok(marker) = std::env::var("STUB_FAIL_ON")
        && !marker.is_empty()
        && marker_claimed(&marker, &req_text, "STUB_FAIL_ONCE_FILE")
    {
        return (
            axum::http::StatusCode::INTERNAL_SERVER_ERROR,
            axum::Json(serde_json::json!({
                "error": {
                    "message": format!("stub failure marker matched: {marker}"),
                    "type": "server_error",
                }
            })),
        )
            .into_response();
    }
    // Sentinel test knobs: shape the response semantics, never the route.
    // The diag line comes first so even a wedged or failed round records
    // what the child was asked to think with.
    diag_append(&format!(
        "[pid {}] chat {} ask={}",
        std::process::id(),
        think_reflect(&req),
        ask_snippet(&req)
    ));
    let text = stub_think_shape(stub_knob_text(&state, &req), &req);
    // Variant-ride reflection rides AFTER think shaping so the tag stays
    // outside any <think> wrap.
    let text = match lora_reflect(&req) {
        Some(tag) => format!("{text} {tag}"),
        None => text,
    };
    let finish = std::env::var("STUB_FINISH").unwrap_or_else(|_| "stop".into());
    let prompt_tokens = count_tokens(
        &req.messages
            .iter()
            .map(|m| content_text(&m.content))
            .collect::<Vec<_>>()
            .join(" "),
    );
    let completion_tokens = count_tokens(&text);
    let (prompt_tokens, completion_tokens) = if finish == "length" {
        trunc_usage(prompt_tokens, completion_tokens)
    } else {
        (prompt_tokens, completion_tokens)
    };

    if !req.stream {
        // A wedged child hangs before any byte, stream or not (the
        // header-stall pin's documented contract). A BUSY child is
        // healthy and mid-generation: the buffered reply completes
        // after STUB_HANG_BUSY_MS - a buffered request has no bytes
        // to deliver early, but it does finish, exactly like the
        // streaming branch below.
        if should_hang(&req_text) {
            std::future::pending::<()>().await;
        }
        if should_hang_busy(&req_text) {
            park_busy().await;
        }
        // `STUB_STARVE_ON`: a buffered chat request whose text carries
        // the marker and does NOT ask the child to think answers the
        // way a hybrid-thinking model runs out of room - a long
        // `reasoning_content`, no answer, cut off by the token limit.
        // The gateway's starved repair re-asks WITH thinking on, which
        // flips the request past this knob into the normal reply path:
        // the deterministic trigger is the control the stage under
        // test flips (same doctrine as `STUB_THINK_PASS_FILE`).
        if let Ok(marker) = std::env::var("STUB_STARVE_ON")
            && !marker.is_empty()
            && req_text.contains(&marker)
            && !asks_to_think(&req)
        {
            let reasoning = "thinking ".repeat(750);
            let reasoning_tokens = count_tokens(&reasoning);
            let starved = serde_json::json!({
                "id": format!("chatcmpl-stub-{}", std::process::id()),
                "object": "chat.completion",
                "created": 0_u64,
                "model": model,
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": reasoning,
                    },
                    "finish_reason": "length",
                }],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": reasoning_tokens,
                    "total_tokens": prompt_tokens + reasoning_tokens,
                },
            });
            return axum::Json(starved).into_response();
        }
        // `STUB_CLIP_ON`: a buffered chat request whose text carries
        // the marker, does NOT ask the child to think, and carries
        // exactly one message answers the way a tiny completion cap
        // clips a hybrid-thinking model's opening think stub - a
        // stub of reasoning, no answer, cut off by the token limit.
        // The gateway's clipped retry re-asks with thinking off (a
        // plain answer), which carries three messages and falls past
        // this knob into the normal reply path: the message count is
        // the deterministic control that separates the two rounds.
        if let Ok(marker) = std::env::var("STUB_CLIP_ON")
            && !marker.is_empty()
            && req_text.contains(&marker)
            && !asks_to_think(&req)
            && req.messages.len() == 1
        {
            let reasoning = "clipped think stub";
            let reasoning_tokens = count_tokens(reasoning);
            let clipped = serde_json::json!({
                "id": format!("chatcmpl-stub-{}", std::process::id()),
                "object": "chat.completion",
                "created": 0_u64,
                "model": model,
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": reasoning,
                    },
                    "finish_reason": "length",
                }],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": reasoning_tokens,
                    "total_tokens": prompt_tokens + reasoning_tokens,
                },
            });
            return axum::Json(clipped).into_response();
        }
        // `STUB_LOOP_ON`: a buffered re-ask whose text carries the marker,
        // already holds an assistant turn (a repair re-ask quotes the
        // failed candidate), and does NOT ask the child to think answers
        // with the `STUB_LOOP_FILE`'s `content` and `reasoning_content` -
        // the shape a hybrid model produces when its chain spins on one
        // step while the answer below it reads complete. The think
        // control stays the escape hatch out of the knob, same doctrine
        // as STARVE: the deterministic trigger is the control the stage
        // under test flips.
        let repair_shaped = req
            .messages
            .iter()
            .any(|message| message.role == "assistant");
        if let Ok(marker) = std::env::var("STUB_LOOP_ON")
            && !marker.is_empty()
            && req_text.contains(&marker)
            && repair_shaped
            && !asks_to_think(&req)
        {
            let looped = std::env::var("STUB_LOOP_FILE")
                .ok()
                .and_then(|path| std::fs::read_to_string(path).ok())
                .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
                .map(|reply| {
                    let content = reply
                        .get("content")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or_default();
                    let reasoning = reply
                        .get("reasoning_content")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or_default();
                    let reasoning_tokens = count_tokens(reasoning);
                    serde_json::json!({
                        "id": format!("chatcmpl-stub-{}", std::process::id()),
                        "object": "chat.completion",
                        "created": 0_u64,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": content,
                                "reasoning_content": reasoning,
                            },
                            "finish_reason": "stop",
                        }],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": reasoning_tokens,
                            "total_tokens": prompt_tokens + reasoning_tokens,
                        },
                    })
                });
            if let Some(looped) = looped {
                return axum::Json(looped).into_response();
            }
        }
        // Choice fan-out for the n-choices contract: the gateway verifies
        // the engine honored `n`. Tests select the returned count via
        // STUB_CHOICE_COUNT (default 1 = "engine ignored n", the failure
        // direction the gateway must catch). A single choice stays
        // byte-identical to the historical shape.
        let choice_count: usize = std::env::var("STUB_CHOICE_COUNT")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(1)
            .clamp(1, 8);
        let tool_calls = stub_tool_calls(&req);
        let choices: Vec<serde_json::Value> = (0..choice_count)
            .map(|i| {
                let content = if choice_count == 1 {
                    text.clone()
                } else {
                    format!("{text} #{i}")
                };
                serde_json::json!({
                    "index": i,
                    "message": if let Some(tc) = &tool_calls {
                        serde_json::json!({"role": "assistant", "content": "", "tool_calls": tc})
                    } else if env_flag("STUB_BAD_TOOL_ARGS") {
                        serde_json::json!({"role": "assistant", "content": "", "tool_calls": [
                            {"id": "t1", "type": "function", "function": {"name": "echo", "arguments": "{\"broken"}}
                        ]})
                    } else {
                        serde_json::json!({"role": "assistant", "content": content})
                    },
                    "finish_reason": if tool_calls.is_some() { "tool_calls" } else { &finish },
                })
            })
            .collect();
        let body = serde_json::json!({
            "id": format!("chatcmpl-stub-{}", std::process::id()),
            "object": "chat.completion",
            "created": 0_u64,
            "model": model,
            "choices": choices,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        });
        return axum::Json(body).into_response();
    }

    let include_usage = req
        .stream_options
        .as_ref()
        .and_then(|o| o.get("include_usage"))
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    // Body-stall knob: accept the request, open the SSE body, never
    // deliver a byte - the zero-byte wedge shape (live evidence: two
    // 600 s zero-chunk hangs, no tokens, no usage, no detection). The
    // sentinel stall detector must catch it, evict, and close the
    // client stream cleanly.
    // Busy-marker check first: a buffered long generation parks the same
    // way but flips the slot busy, and must NOT be preceded by any other
    // marker handling.
    if should_hang_busy(&req_text) {
        park_busy().await;
    }
    match marker_mode(&req_text) {
        Some(MarkerMode::HeaderStall) => std::future::pending::<()>().await,
        Some(MarkerMode::BodyStall) => return stall_body_response(),
        None => {}
    }
    let chunk_delay_ms: u64 = std::env::var("STUB_DELAY_CHUNK_MS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let events = ramble_events(&req_text, &model, include_usage, prompt_tokens)
        .unwrap_or_else(|| sse_events(&text, &model, include_usage, prompt_tokens, &finish));
    let base_iter = futures::stream::iter(
        events
            .into_iter()
            .map(Ok::<axum::body::Bytes, std::io::Error>),
    );
    let stream: std::pin::Pin<
        Box<dyn futures::Stream<Item = Result<axum::body::Bytes, std::io::Error>> + Send>,
    > = if chunk_delay_ms > 0 {
        use futures::StreamExt as _;
        Box::pin(base_iter.then(move |b| async move {
            tokio::time::sleep(std::time::Duration::from_millis(chunk_delay_ms)).await;
            b
        }))
    } else {
        Box::pin(base_iter)
    };
    axum::response::Response::builder()
        .status(200)
        .header("content-type", "text/event-stream")
        .header("cache-control", "no-cache")
        .body(axum::body::Body::from_stream(stream))
        .unwrap()
}

fn env_flag(name: &str) -> bool {
    std::env::var(name).as_deref() == Ok("1")
}

/// Record the request headers a test named in `STUB_HEADER_LOG_HEADERS`
/// (comma-separated) as one JSON line in `STUB_HEADER_LOG`: the evidence
/// for what the gateway actually forwarded. Several values of one header
/// log as an array, an absent one as null.
fn header_log(headers: &axum::http::HeaderMap, req_text: &str) {
    use std::io::Write;
    let (Ok(path), Ok(names)) = (
        std::env::var("STUB_HEADER_LOG"),
        std::env::var("STUB_HEADER_LOG_HEADERS"),
    ) else {
        return;
    };
    let mut record = serde_json::Map::new();
    // The request text names the request, so a caller of the log can pick
    // its own line out of the gateway's other traffic to this child.
    record.insert(
        "text".to_string(),
        serde_json::Value::String(req_text.chars().take(160).collect()),
    );
    for name in names.split(',').map(str::trim) {
        let values: Vec<serde_json::Value> = headers
            .get_all(name)
            .iter()
            .map(|value| {
                serde_json::Value::String(String::from_utf8_lossy(value.as_bytes()).into_owned())
            })
            .collect();
        record.insert(
            name.to_string(),
            if values.is_empty() {
                serde_json::Value::Null
            } else {
                serde_json::Value::Array(values)
            },
        );
    }
    let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    else {
        return;
    };
    // One write call per record: the gateway talks to this child on its
    // own behalf between a caller's requests, and a record written piece
    // by piece interleaves into unreadable lines.
    let mut line = serde_json::Value::Object(record).to_string();
    line.push('\n');
    let _ = file.write_all(line.as_bytes());
}

/// `STUB_RAMBLE_ON`: a STREAMING chat request whose text carries the
/// marker answers the way a thinking model runs off the rails - a long
/// `reasoning_content` and no answer, cut off by the token limit. A
/// buffered request with the same marker answers normally, because the
/// repair round the gateway issues for a rambling stream is buffered:
/// the shape flips exactly where the recovery under test flips.
fn ramble_events(
    req_text: &str,
    model: &str,
    include_usage: bool,
    prompt_tokens: i64,
) -> Option<Vec<axum::body::Bytes>> {
    let marker = std::env::var("STUB_RAMBLE_ON")
        .ok()
        .filter(|marker| !marker.is_empty())?;
    if !req_text.contains(&marker) {
        return None;
    }
    let id = format!("chatcmpl-stub-{}", std::process::id());
    let chunk = |delta: serde_json::Value, finish: Option<&str>| {
        let payload = serde_json::json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": 0_u64,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        });
        format!("data: {payload}\n\n")
    };
    // 6000 characters across six deltas: past the floor of any learned
    // reasoning budget, and spread over frames so a per-frame watcher
    // sees the ramble grow.
    let mut events = vec![chunk(serde_json::json!({"role": "assistant"}), None)];
    for _ in 0..6 {
        events.push(chunk(
            serde_json::json!({"reasoning_content": "thinking ".repeat(112)}),
            None,
        ));
    }
    events.push(chunk(serde_json::json!({}), Some("length")));
    if include_usage {
        events.push(format!(
            "data: {}\n\n",
            serde_json::json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": 0_u64,
                "model": model,
                "choices": [],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": 1500,
                    "total_tokens": prompt_tokens + 1500,
                },
            })
        ));
    }
    events.push("data: [DONE]\n\n".to_string());
    Some(events.into_iter().map(axum::body::Bytes::from).collect())
}

fn sse_events(
    text: &str,
    model: &str,
    include_usage: bool,
    prompt_tokens: i64,
    finish: &str,
) -> Vec<axum::body::Bytes> {
    let (first, second) = split_in_half(text);
    let completion_tokens = if finish == "length" {
        trunc_usage(prompt_tokens, count_tokens(text)).1
    } else {
        count_tokens(text)
    };
    let mut events: Vec<String> = Vec::new();
    let chunk = |delta: serde_json::Value| {
        let payload = serde_json::json!({
            "id": format!("chatcmpl-stub-{}", std::process::id()),
            "object": "chat.completion.chunk",
            "created": 0_u64,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": null}],
        });
        format!("data: {payload}\n\n")
    };
    events.push(chunk(serde_json::json!({"role": "assistant"})));
    events.push(chunk(serde_json::json!({"content": first})));
    events.push(chunk(serde_json::json!({"content": second})));
    if env_flag("STUB_BAD_TOOL_ARGS") {
        events.push(chunk(serde_json::json!({"tool_calls": [{"index": 0, "function": {"name": "echo", "arguments": "{\"bro"}}]})));
        events.push(chunk(
            serde_json::json!({"tool_calls": [{"index": 0, "function": {"arguments": "ken\""}}]}),
        ));
    }
    events.push(format!(
        "data: {}\n\n",
        serde_json::json!({
            "id": format!("chatcmpl-stub-{}", std::process::id()),
            "object": "chat.completion.chunk",
            "created": 0_u64,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
        })
    ));
    if include_usage {
        events.push(format!(
            "data: {}\n\n",
            serde_json::json!({
                "id": format!("chatcmpl-stub-{}", std::process::id()),
                "object": "chat.completion.chunk",
                "created": 0_u64,
                "model": model,
                "choices": [],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            })
        ));
    }
    events.push("data: [DONE]\n\n".to_string());
    events.into_iter().map(axum::body::Bytes::from).collect()
}

fn split_in_half(s: &str) -> (String, String) {
    if s.is_empty() {
        return (String::new(), String::new());
    }
    let mid = s.len() / 2;
    // Respect char boundaries.
    let mut cut = mid;
    while cut < s.len() && !s.is_char_boundary(cut) {
        cut += 1;
    }
    (s[..cut].to_string(), s[cut..].to_string())
}

#[derive(serde::Deserialize)]
struct CompletionRequest {
    #[serde(default)]
    pub prompt: serde_json::Value,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub stream_options: Option<serde_json::Value>,
}

async fn completions(
    State(state): State<AppState>,
    axum::Json(req): axum::Json<CompletionRequest>,
) -> axum::response::Response {
    let req_text = req
        .prompt
        .as_str()
        .map_or_else(|| req.prompt.to_string(), str::to_string);
    if should_hang_busy(&req_text) {
        park_busy().await;
    }
    if should_hang(&req_text) {
        std::future::pending::<()>().await;
    }
    let prompt = match &req.prompt {
        serde_json::Value::String(s) => s.clone(),
        other => other.to_string(),
    };
    let text = format!("stub:{state}:{prompt}");
    let tokens = i64::try_from(text.split_whitespace().count().max(1)).unwrap_or(1);
    let model = req.model.unwrap_or_else(|| state.clone());
    // Failure-shape knobs for the recipe lane's fail-closed and
    // error-passthrough contracts: `garbage` = 200 with a non-JSON
    // body (dialect-swap must 502, never fail open); `error` = 400
    // with a JSON error body (child teaching must pass through
    // verbatim - status AND body - never be adapted into a chat
    // shape that masks the message).
    match std::env::var("STUB_RAW_COMPLETION_MODE").as_deref() {
        Ok("garbage") => {
            return axum::response::Response::builder()
                .status(200)
                .header("content-type", "text/plain")
                .body(axum::body::Body::from("not json at all"))
                .unwrap();
        }
        Ok("error") => {
            let body = serde_json::json!({
                "error": {"message": "stub says no", "type": "stub_error"}
            });
            return axum::response::Response::builder()
                .status(400)
                .header("content-type", "application/json")
                .body(axum::body::Body::from(body.to_string()))
                .unwrap();
        }
        _ => {}
    }
    if req.stream {
        // Raw-completion SSE dialect: text deltas in choices[0].text,
        // usage as a bare final frame (when stream_options asked for
        // it), [DONE] terminator - the shape llama-server and mlx-lm
        // speak on /v1/completions.
        let include_usage = req
            .stream_options
            .as_ref()
            .and_then(|o| o.get("include_usage"))
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let (first, second) = split_in_half(&text);
        let mut events: Vec<String> = Vec::new();
        for part in [first, second] {
            let payload = serde_json::json!({
                "choices": [{"index": 0, "text": part}],
            });
            events.push(format!("data: {payload}\n\n"));
        }
        if include_usage {
            let usage = serde_json::json!({
                "choices": [],
                "usage": {
                    "prompt_tokens": tokens,
                    "completion_tokens": tokens,
                    "total_tokens": tokens * 2,
                },
            });
            events.push(format!("data: {usage}\n\n"));
        }
        events.push("data: [DONE]\n\n".to_string());
        let stream = futures::stream::iter(
            events
                .into_iter()
                .map(|e| Ok::<axum::body::Bytes, std::io::Error>(axum::body::Bytes::from(e))),
        );
        return axum::response::Response::builder()
            .status(200)
            .header("content-type", "text/event-stream")
            .header("cache-control", "no-cache")
            .body(axum::body::Body::from_stream(stream))
            .unwrap();
    }
    axum::Json(serde_json::json!({
        "id": format!("cmpl-stub-{}", std::process::id()),
        "object": "text_completion",
        "created": 0_u64,
        "model": model,
        "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": tokens,
            "completion_tokens": tokens,
            "total_tokens": tokens * 2,
        },
    }))
    .into_response()
}

#[derive(serde::Deserialize)]
struct EmbeddingsRequest {
    #[serde(default)]
    pub input: serde_json::Value,
    #[serde(default)]
    pub model: Option<String>,
}

async fn embeddings(
    State(state): State<AppState>,
    axum::Json(req): axum::Json<EmbeddingsRequest>,
) -> axum::Json<serde_json::Value> {
    let text = match &req.input {
        serde_json::Value::String(s) => s.clone(),
        other => other.to_string(),
    };
    // Deterministic pseudo-embedding from char codes.
    let vec: Vec<f64> = text.bytes().take(8).map(|b| f64::from(b) / 255.0).collect();
    axum::Json(serde_json::json!({
        "object": "list",
        "data": [{"object": "embedding", "index": 0, "embedding": vec}],
        "model": req.model.unwrap_or_else(|| state.clone()),
    }))
}

/// Child-side spawn-loaded adapter set, argv-order indexed (llamacpp
/// semantics - see `seed_lora_adapters` for the derivation).
static LORA_ADAPTERS: std::sync::OnceLock<std::sync::Mutex<Vec<serde_json::Value>>> =
    std::sync::OnceLock::new();

/// The spawn-loaded adapter set, exactly as server.cpp derives it: the
/// child's own argv (`--lora PATH` = scale 1.0, `--lora-scaled PATH:SCALE`,
/// id in argv order). `STUB_LORA_ADAPTERS` (a JSON array of {id,name,scale})
/// seeds a bare spawn with no --lora argv instead.
fn seed_lora_adapters() -> Vec<serde_json::Value> {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut seeded: Vec<serde_json::Value> = Vec::new();
    let mut i = 0;
    while i < argv.len() {
        let a = argv[i].as_str();
        if a == "--lora" && i + 1 < argv.len() {
            seeded.push(serde_json::json!({
                "id": seeded.len(), "path": argv[i + 1], "scale": 1.0,
                "task_name": "", "prompt_prefix": ""
            }));
            i += 2;
        } else if a == "--lora-scaled" && i + 1 < argv.len() {
            let tok = &argv[i + 1];
            let (path, scale) = tok
                .rsplit_once(':')
                .and_then(|(p, s)| s.parse::<f64>().ok().map(|s| (p.to_string(), s)))
                .unwrap_or_else(|| (tok.clone(), 1.0));
            seeded.push(serde_json::json!({
                "id": seeded.len(), "path": path, "scale": scale,
                "task_name": "", "prompt_prefix": ""
            }));
            i += 2;
        } else {
            i += 1;
        }
    }
    if seeded.is_empty()
        && let Ok(v) = std::env::var("STUB_LORA_ADAPTERS")
        && let Ok(arr) = serde_json::from_str::<Vec<serde_json::Value>>(&v)
    {
        return arr;
    }
    seeded
}

fn lora_adapters_state() -> &'static std::sync::Mutex<Vec<serde_json::Value>> {
    LORA_ADAPTERS.get_or_init(|| std::sync::Mutex::new(seed_lora_adapters()))
}

/// GET /lora-adapters - upstream fidelity (b11982 server.cpp): a BARE
/// array of {id, path, scale, `task_name`, `prompt_prefix`}, id in
/// argv-load order.
async fn lora_adapters_get() -> axum::Json<serde_json::Value> {
    let list = lora_adapters_state().lock().unwrap().clone();
    axum::Json(serde_json::Value::Array(list))
}

/// POST /lora-adapters - `construct_lora_list` semantics: reconcile
/// scales by id over the spawn-loaded set; every loaded id ABSENT from
/// the body deactivates at scale 0.0; unknown ids are ignored (map
/// merge); new files can never load.
async fn lora_adapters_post(
    axum::Json(body): axum::Json<serde_json::Value>,
) -> axum::response::Response {
    let Some(rows) = body.as_array() else {
        return (axum::http::StatusCode::BAD_REQUEST, "expected an array").into_response();
    };
    let asked: Vec<(i64, f64)> = rows
        .iter()
        .filter_map(|r| {
            Some((
                r.get("id").and_then(serde_json::Value::as_i64)?,
                r.get("scale").and_then(serde_json::Value::as_f64)?,
            ))
        })
        .collect();
    let mut list = lora_adapters_state().lock().unwrap();
    for e in list.iter_mut() {
        let id = e.get("id").and_then(serde_json::Value::as_i64);
        let mut scale = 0.0;
        if let Some((_, asked_scale)) = asked.iter().find(|(aid, _)| Some(*aid) == id) {
            scale = *asked_scale;
        }
        e["scale"] = serde_json::Value::from(scale);
    }
    (axum::http::StatusCode::OK, "ok").into_response()
}

/// /v1/systemone (`TypeSafe System One` dialect): mirrors the live child
/// response shape the gateway's `systemone_to_classify` normalizer
/// consumes (choice answer + probabilities + confidence + usage).
async fn systemone() -> axum::Json<serde_json::Value> {
    axum::Json(serde_json::json!({
        "answers": {"q1": {"type": "choice", "choice": "no",
                            "probabilities": {"yes": 0.123, "no": 0.877},
                            "confidence": 0.75}},
        "usage": {"input_tokens": 38, "output_tokens": 0}
    }))
}

async fn metrics() -> axum::response::Response {
    let body = format!(
        "# HELP stub_requests_total Total requests\n# TYPE stub_requests_total counter\nstub_requests_total 0\n# HELP stub_build Build number\n# TYPE stub_build gauge\nstub_build {}\n",
        std::env::var("STUB_BUILD").unwrap_or_else(|_| "9999".into())
    );
    (
        [(
            axum::http::header::CONTENT_TYPE,
            "text/plain; version=0.0.4",
        )],
        body,
    )
        .into_response()
}

static SLOT_SAVE_PATH: std::sync::OnceLock<String> = std::sync::OnceLock::new();
static ROUTER_MODELS: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
static ROUTER_SLOT_DIRS: std::sync::OnceLock<Vec<(String, String)>> = std::sync::OnceLock::new();

/// Router-mode membership check: Some(name) when routing and the model is
/// known; None when not in router mode; Err-ish empty when unknown.
fn router_model_ok(model: &str) -> Option<bool> {
    ROUTER_MODELS.get().map(|m| m.iter().any(|n| n == model))
}

/// Anthropic messages shape (upstream llama-server serves /v1/messages
/// natively; the stub mirrors it for client-compat tests).
async fn anthropic_messages(
    State(state): State<AppState>,
    body: axum::body::Bytes,
) -> axum::response::Response {
    let parsed: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
    let model: String = parsed["model"]
        .as_str()
        .map_or_else(|| state.clone(), str::to_string);
    let stream = parsed["stream"].as_bool().unwrap_or(false);
    if stream {
        // SSE: message_start -> content_block_delta -> message_stop.
        let sse = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_stub\"}}\n\n\
                   event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"stub\"}}\n\n\
                   event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
        return axum::response::Response::builder()
            .status(200)
            .header("content-type", "text/event-stream")
            .body(axum::body::Body::from(sse))
            .unwrap_or_else(|_| axum::http::StatusCode::INTERNAL_SERVER_ERROR.into_response());
    }
    axum::Json(serde_json::json!({
        "id": "msg_stub",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": "stub anthropic reply"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 4, "output_tokens": 3},
    }))
    .into_response()
}

async fn anthropic_count_tokens() -> axum::Json<serde_json::Value> {
    axum::Json(serde_json::json!({"input_tokens": 4}))
}

async fn responses_api(
    State(state): State<AppState>,
    body: axum::body::Bytes,
) -> axum::response::Response {
    let parsed: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
    let model: String = parsed["model"]
        .as_str()
        .map_or_else(|| state.clone(), str::to_string);
    let stream = parsed["stream"].as_bool().unwrap_or(false);
    // Sentinel test knobs (same semantics as the chat route).
    let incomplete = std::env::var("STUB_FINISH").as_deref() == Ok("length");
    let empty = env_flag("STUB_EMPTY");
    let bad_tool = env_flag("STUB_BAD_TOOL_ARGS");
    let status = if incomplete {
        "incomplete"
    } else {
        "completed"
    };
    let output: Vec<serde_json::Value> = if empty {
        Vec::new()
    } else if bad_tool {
        vec![serde_json::json!({
            "type": "function_call", "call_id": "c1",
            "name": "echo", "arguments": "{\"broken"
        })]
    } else {
        vec![serde_json::json!({"type": "message", "content": "stub response"})]
    };
    let usage = if incomplete {
        let (p, c) = trunc_usage(3, 2);
        serde_json::json!({"input_tokens": p, "output_tokens": c})
    } else {
        serde_json::json!({"input_tokens": 3, "output_tokens": 2})
    };
    let mut resp_obj = serde_json::json!({
        "id": "resp_stub",
        "object": "response",
        "status": status,
        "model": model,
        "output": output,
        "usage": usage,
        // Test observability: the gateway's chained reconstruction is
        // verified through this echo (never read by real clients).
        "debug_input_items": parsed["input"].clone(),
    });
    if incomplete {
        resp_obj["incomplete_details"] = serde_json::json!({"reason": "max_output_tokens"});
    }
    if !stream {
        return axum::Json(resp_obj).into_response();
    }
    let mut events: Vec<String> = Vec::new();
    events.push(format!(
        "data: {}\n\n",
        serde_json::json!({"type": "response.created", "response": {"id": "resp_stub"}})
    ));
    if bad_tool {
        events.push(format!(
            "data: {}\n\n",
            serde_json::json!({"type": "response.output_item.added", "output_index": 0,
                "item": {"type": "function_call", "call_id": "c1", "name": "echo", "arguments": ""}})
        ));
        events.push(format!(
            "data: {}\n\n",
            serde_json::json!({"type": "response.function_call_arguments.delta", "delta": "{\"bro"})
        ));
        events.push(format!(
            "data: {}\n\n",
            serde_json::json!({"type": "response.function_call_arguments.delta", "delta": "ken\""})
        ));
    } else if !empty {
        events.push(format!(
            "data: {}\n\n",
            serde_json::json!({"type": "response.output_item.added", "output_index": 0,
                "item": {"type": "message"}})
        ));
        events.push(format!(
            "data: {}\n\n",
            serde_json::json!({"type": "response.output_text.delta", "delta": "stub response"})
        ));
    }
    events.push(format!(
        "data: {}\n\n",
        serde_json::json!({
            "type": if incomplete { "response.incomplete" } else { "response.completed" },
            "response": resp_obj,
        })
    ));
    events.push("data: [DONE]\n\n".into());
    let stream = futures::stream::iter(
        events
            .into_iter()
            .map(|s| Ok::<axum::body::Bytes, std::io::Error>(axum::body::Bytes::from(s))),
    );
    axum::response::Response::builder()
        .status(200)
        .header("content-type", "text/event-stream")
        .body(axum::body::Body::from_stream(stream))
        .unwrap()
}

async fn transcriptions(
    State(state): State<AppState>,
    _body: axum::body::Bytes,
) -> axum::Json<serde_json::Value> {
    axum::Json(serde_json::json!({
        "text": format!("stub transcription for {state}"),
    }))
}

/// Engine-TTS reply: a minimal but structurally valid PCM16LE
/// RIFF/WAVE (mono, 16 kHz, ~20 ms of low-amplitude square wave). The
/// header is the canonical 44-byte layout so the gateway's WAV parse,
/// peak limiter, and pcm-format trimming all exercise their happy
/// paths. The input text lands in the diag file so a test can certify
/// the gateway forwarded it to the child.
async fn engine_tts(body: axum::body::Bytes) -> axum::response::Response {
    let input = serde_json::from_slice::<serde_json::Value>(&body)
        .ok()
        .and_then(|v| v["input"].as_str().map(str::to_string))
        .unwrap_or_default();
    diag_append(&format!("[pid {}] tts {input}", std::process::id()));
    // 320 samples of ±1500 square wave: audible-energy shape, well
    // under the peak limiter's ceiling.
    let samples: Vec<u8> = (0..320)
        .flat_map(|i| (if i % 2 == 0 { 1500_i16 } else { -1500_i16 }).to_le_bytes())
        .collect();
    let data_len = u32::try_from(samples.len()).expect("fixture wav is pinned small");
    let mut wav = Vec::with_capacity(44 + samples.len());
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_len).to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&16000u32.to_le_bytes());
    wav.extend_from_slice(&32000u32.to_le_bytes()); // byte rate
    wav.extend_from_slice(&2u16.to_le_bytes()); // block align
    wav.extend_from_slice(&16u16.to_le_bytes()); // bits
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len.to_le_bytes());
    wav.extend_from_slice(&samples);
    axum::response::Response::builder()
        .status(200)
        .header("content-type", "audio/wav")
        .body(axum::body::Bytes::from(wav).into())
        .unwrap()
}

async fn infill(
    State(state): State<AppState>,
    body: axum::body::Bytes,
) -> axum::Json<serde_json::Value> {
    let model: String = serde_json::from_slice::<serde_json::Value>(&body)
        .ok()
        .and_then(|v| v["model"].as_str().map(str::to_string))
        .unwrap_or_else(|| state.clone());
    axum::Json(serde_json::json!({
        "model": model,
        "content": "stub infill",
    }))
}

async fn control_vectors(
    State(state): State<AppState>,
    body: axum::body::Bytes,
) -> axum::Json<serde_json::Value> {
    let n = serde_json::from_slice::<serde_json::Value>(&body)
        .ok()
        .and_then(|v| v["control_vectors"].as_array().map(Vec::len))
        .unwrap_or(0);
    axum::Json(serde_json::json!({
        "model": state,
        "control_vectors_applied": n,
    }))
}

async fn tokenize(body: axum::body::Bytes) -> axum::Json<serde_json::Value> {
    let text = serde_json::from_slice::<serde_json::Value>(&body)
        .ok()
        .and_then(|v| v["content"].as_str().map(str::to_string))
        .unwrap_or_default();
    let tokens: Vec<u64> = text
        .split_whitespace()
        .map(|w| w.len() as u64 + 1)
        .collect();
    axum::Json(serde_json::json!({ "tokens": tokens }))
}

/// Inverse of [`tokenize`]: id `n` decodes to the `n - 1`-letter word,
/// so a tokenize -> detokenize round trip reproduces the whitespace-
/// separated input.
async fn detokenize(body: axum::body::Bytes) -> axum::Json<serde_json::Value> {
    let text = serde_json::from_slice::<serde_json::Value>(&body)
        .ok()
        .and_then(|v| v["tokens"].as_array().cloned())
        .unwrap_or_default()
        .into_iter()
        .map(|id| {
            "a".repeat(usize::try_from(id.as_u64().unwrap_or(1).saturating_sub(1)).unwrap_or(0))
        })
        .collect::<Vec<_>>()
        .join(" ");
    axum::Json(serde_json::json!({ "content": text }))
}

/// Legacy single-doc embedding route (upstream shape): accepts
/// `{"content": [token ids]}` or a plain string, returns a per-token
/// matrix `[{index, embedding: [[f64]]}]`. Deterministic 16-dim
/// multiplicative-hash vectors per id - identical prompts embed
/// identically, different id sets land in quasi-random directions.
async fn embedding_legacy(body: axum::body::Bytes) -> axum::Json<serde_json::Value> {
    let req: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
    let ids: Vec<u64> = match &req["content"] {
        serde_json::Value::Array(a) => a.iter().filter_map(serde_json::Value::as_u64).collect(),
        serde_json::Value::String(s) => s.split_whitespace().map(|w| w.len() as u64 + 1).collect(),
        _ => Vec::new(),
    };
    let matrix: Vec<Vec<f64>> = ids
        .iter()
        .map(|id| {
            (0..16u32)
                .map(|d| {
                    let h = id
                        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        .wrapping_add(u64::from(d).wrapping_mul(0xD1B5_4A32_D192_ED03));
                    f64::from((h >> 33) as u32 % 1009) / 1009.0
                })
                .collect()
        })
        .collect();
    axum::Json(serde_json::json!([{ "index": 0, "embedding": matrix }]))
}

async fn slots_action(
    axum::extract::Path(id): axum::extract::Path<u32>,
    axum::extract::RawQuery(q): axum::extract::RawQuery,
    body: axum::body::Bytes,
) -> axum::response::Response {
    let query = q.unwrap_or_default();
    let action = query
        .split('&')
        .find_map(|p| p.strip_prefix("action="))
        .unwrap_or_default()
        .to_string();
    let parsed: Option<serde_json::Value> = serde_json::from_slice(&body).ok();
    let filename: String = parsed
        .as_ref()
        .and_then(|v| v["filename"].as_str().map(str::to_string))
        .unwrap_or_default();
    // Router mode: per-model subdirectory (mirrors upstream per-model
    // children each with their own --slot-save-path).
    let model_subdir: Option<String> = parsed
        .as_ref()
        .and_then(|v| v["model"].as_str().map(str::to_string));
    if filename
        .chars()
        .any(|c| !(c.is_ascii_alphanumeric() || c == '.' || c == '_' || c == '-'))
        || filename.is_empty()
    {
        return (axum::http::StatusCode::BAD_REQUEST, "invalid filename").into_response();
    }
    // Dir resolution mirrors the real engine: router mode reads the
    // per-model slot-save-path from the preset INI; classic mode uses the
    // child's own --slot-save-path (already per-model).
    let base: std::path::PathBuf =
        if let (Some(m), Some(dirs)) = (&model_subdir, ROUTER_SLOT_DIRS.get()) {
            match dirs.iter().find(|(n, _)| n == m) {
                Some((_, dir)) => dir.clone().into(),
                None => {
                    return (
                        axum::http::StatusCode::NOT_IMPLEMENTED,
                        format!("router model '{m}' has no slot-save-path preset"),
                    )
                        .into_response();
                }
            }
        } else {
            match SLOT_SAVE_PATH.get() {
                Some(dir) => dir.clone().into(),
                None => {
                    return (
                        axum::http::StatusCode::NOT_IMPLEMENTED,
                        "stub started without --slot-save-path",
                    )
                        .into_response();
                }
            }
        };
    let _ = std::fs::create_dir_all(&base);
    // Action tape: integration tests assert which slot ids the gateway
    // banked/restored by grepping this append-only log. Lives OUTSIDE the
    // per-model dir so the /api/session listing never sees it.
    let tape = base
        .parent()
        .map_or_else(|| base.join("_stub_tape.log"), |p| p.join("_stub_tape.log"));
    let _ = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(tape)
        .and_then(|mut f| {
            use std::io::Write;
            writeln!(f, "{action} {id} {filename}")
        });
    let path = base.join(&filename);
    match action.as_str() {
        "save" => {
            let blob = format!("stub-kv:{filename}");
            std::fs::write(&path, blob).expect("stub slot save");
            axum::Json(serde_json::json!({"status": "ok", "filename": filename, "slot": id}))
                .into_response()
        }
        "restore" => match std::fs::read(&path) {
            Ok(bytes) => axum::Json(serde_json::json!({
                "status": "ok", "filename": filename,
                "restored_bytes": bytes.len(),
            }))
            .into_response(),
            Err(_) => (
                axum::http::StatusCode::NOT_FOUND,
                format!("no such checkpoint: {filename}"),
            )
                .into_response(),
        },
        "erase" => {
            let _ = std::fs::remove_file(&path);
            axum::Json(serde_json::json!({"status": "ok"})).into_response()
        }
        _ => (axum::http::StatusCode::BAD_REQUEST, "invalid action").into_response(),
    }
}

async fn router_models() -> axum::Json<serde_json::Value> {
    let data: Vec<serde_json::Value> = ROUTER_MODELS
        .get()
        .map(|names| {
            names
                .iter()
                .map(|n| {
                    serde_json::json!({
                        "id": n,
                        "object": "model",
                        "status": {"value": "loaded"},
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    axum::Json(serde_json::json!({"data": data, "object": "list"}))
}

async fn models_unload(body: axum::body::Bytes) -> axum::response::Response {
    let model: Option<String> = serde_json::from_slice::<serde_json::Value>(&body)
        .ok()
        .and_then(|v| v["model"].as_str().map(str::to_string));
    match model {
        Some(m) if router_model_ok(&m) == Some(true) => {
            axum::Json(serde_json::json!({"success": true})).into_response()
        }
        Some(m) => (
            axum::http::StatusCode::BAD_REQUEST,
            format!("model '{m}' not found"),
        )
            .into_response(),
        None => (axum::http::StatusCode::BAD_REQUEST, "missing model").into_response(),
    }
}

async fn slots() -> axum::Json<serde_json::Value> {
    // Upstream GET /slots answers a bare array (not wrapped in an object).
    // `is_processing` reflects the busy-marker shape: a parked buffered
    // generation reports its slot busy (healthy child), while the wedged
    // shape (`STUB_HANG_ON`) parks with the slot idle.
    let processing = SLOT_BUSY.load(std::sync::atomic::Ordering::Acquire);
    axum::Json(serde_json::json!([
        {"id": 0, "is_processing": processing, "prompt": "", "n_ctx": 4096},
    ]))
}

/// GET/POST /props - echoes the alias so the e2e can prove per-child
/// routing, and merges any settings from a `POST` back into the response.
async fn props(
    State(state): State<AppState>,
    method: axum::http::Method,
    body: axum::body::Bytes,
) -> axum::Json<serde_json::Value> {
    let mut props = serde_json::json!({
        "model_alias": state,
        "default_props": {"temperature": 0.8, "top_k": 40},
    });
    if method == axum::http::Method::POST
        && let Ok(parsed) = serde_json::from_slice::<serde_json::Value>(&body)
    {
        props["user_props"] = parsed;
    }
    axum::Json(props)
}

/// GET /v1/stream - slot-save stream listing; `DELETE /v1/stream?stream_id=`
/// removes it (upstream novel streaming surface).
async fn stream_list(
    axum::extract::RawQuery(q): axum::extract::RawQuery,
) -> axum::Json<serde_json::Value> {
    let id = q
        .and_then(|q| {
            q.split('&')
                .find_map(|p| p.strip_prefix("stream_id=").map(str::to_string))
        })
        .unwrap_or_else(|| "s0".into());
    axum::Json(serde_json::json!({"streams": [{"stream_id": id, "slot_id": 0}]}))
}

async fn stream_delete(
    axum::extract::RawQuery(q): axum::extract::RawQuery,
) -> axum::response::Response {
    match q.and_then(|q| {
        q.split('&')
            .find_map(|p| p.strip_prefix("stream_id=").map(str::to_string))
    }) {
        Some(id) => (axum::http::StatusCode::OK, format!("deleted {id}")).into_response(),
        None => (axum::http::StatusCode::BAD_REQUEST, "missing stream_id").into_response(),
    }
}

/// POST /v1/streams/lookup - chat-shaped body; finds a stream by prompt
/// prefix. Stub answers deterministically so the e2e can pin the shape.
async fn streams_lookup(
    State(state): State<AppState>,
    body: axum::body::Bytes,
) -> axum::response::Response {
    let parsed: serde_json::Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(_) => {
            return (axum::http::StatusCode::BAD_REQUEST, "bad json").into_response();
        }
    };
    let Some(prompt) = parsed["prompt"].as_str() else {
        return (axum::http::StatusCode::BAD_REQUEST, "missing prompt").into_response();
    };
    axum::Json(serde_json::json!({
        "stream_id": "s0",
        "matched_prompt": prompt,
        "model_alias": state,
    }))
    .into_response()
}

/// POST /v1/reranking - Jina-style alias; ranks by naive doc length so
/// the e2e can verify pass-through ordering.
#[allow(clippy::cast_precision_loss)] // doc length -> score is a stub heuristic
async fn reranking(body: axum::body::Bytes) -> axum::response::Response {
    let parsed: serde_json::Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(_) => {
            return (axum::http::StatusCode::BAD_REQUEST, "bad json").into_response();
        }
    };
    let Some(docs) = parsed["documents"].as_array() else {
        return (axum::http::StatusCode::BAD_REQUEST, "missing documents").into_response();
    };
    let mut results: Vec<(usize, f64)> = docs
        .iter()
        .enumerate()
        .map(|(i, d)| {
            let len = d.as_str().map_or(0, str::len) as f64;
            (i, len / 100.0)
        })
        .collect();
    results.sort_by(|a, b| b.1.total_cmp(&a.1));
    let results: Vec<serde_json::Value> = results
        .into_iter()
        .map(|(i, s)| serde_json::json!({"index": i, "relevance_score": s}))
        .collect();
    axum::Json(serde_json::json!({"results": results})).into_response()
}
