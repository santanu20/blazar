//! Sentinel end-to-end: real gateway over a real supervisor spawning
//! stub-llama-server children with env-shaped response semantics.
//! Proves the two load-bearing invariants together:
//! 1. detections land in the ring (`blazar why` data), and
//! 2. response BYTES are untouched - parity under observation.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use blazar_core::hardware::{GpuInfo, Hardware};
use blazar_core::store::Store;
use blazar_core::{BlazarDirs, Config};
use blazar_gateway::router;
use blazar_gateway::state::AppState;
use blazar_runtime::{EventBus, LlamaCppEngine, Supervisor};

fn stub_bin() -> PathBuf {
    let exe = std::env::current_exe().expect("test exe path");
    // Windows binaries carry the .exe suffix cargo appends at build time.
    let name = if cfg!(windows) {
        "stub-llama-server.exe"
    } else {
        "stub-llama-server"
    };
    for dir in exe.ancestors() {
        let candidate = dir.join(name);
        if candidate.exists() {
            return candidate;
        }
        if dir.file_name().is_some_and(|n| n == "target") {
            break;
        }
    }
    panic!("stub-llama-server not found near {}", exe.display());
}

fn pstr(s: &str) -> Vec<u8> {
    let mut v = (s.len() as u64).to_le_bytes().to_vec();
    v.extend_from_slice(s.as_bytes());
    v
}

/// GGUF fixture WITH a tool-capable template unless `bare` (no template:
/// the precheck's `TemplateSupport::Missing` case).
fn write_gguf(path: &std::path::Path, bare: bool) {
    let mut b: Vec<u8> = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes());
    let mut kvs: Vec<(&str, u8, Vec<u8>)> = vec![
        ("general.architecture", 8, pstr("qwen3")),
        ("qwen3.block_count", 4, 28u32.to_le_bytes().to_vec()),
        ("qwen3.context_length", 4, 40_960u32.to_le_bytes().to_vec()),
        ("qwen3.head_count", 4, 16u32.to_le_bytes().to_vec()),
        ("qwen3.head_count_kv", 4, 8u32.to_le_bytes().to_vec()),
        ("qwen3.embedding_length", 4, 1024u32.to_le_bytes().to_vec()),
    ];
    if !bare {
        let template = "{%- if tools %}{{ tool_calls }}{%- endif %}";
        kvs.push(("tokenizer.chat_template", 8, pstr(template)));
    }
    b.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, t, v) in kvs {
        b.extend_from_slice(&(k.len() as u64).to_le_bytes());
        b.extend_from_slice(k.as_bytes());
        b.extend_from_slice(&u32::from(t).to_le_bytes());
        b.extend_from_slice(&v);
    }
    std::fs::write(path, b).unwrap();
}

struct TestServer {
    base: String,
    _tmp: tempfile::TempDir,
    state: Arc<AppState>,
    _sup_reaper: tokio::task::JoinHandle<()>,
}

async fn start(config: Config, stub_env: &[(&str, &str)], bare_template: bool) -> TestServer {
    let tmp = tempfile::tempdir().unwrap();
    let dirs = BlazarDirs {
        config_dir: tmp.path().join("c"),
        data_dir: tmp.path().join("d"),
    };
    dirs.ensure().unwrap();
    let gguf = dirs.models_dir().join("m1-q4_k_m.gguf");
    write_gguf(&gguf, bare_template);
    let store = Store::open(&dirs).unwrap();
    store
        .upsert_model(&blazar_core::ModelRow {
            name: "m1".into(),
            repo: "o/m1".into(),
            quant: "Q4_K_M".into(),
            path: gguf.display().to_string(),
            bytes: 500_000_000,
            sha256: None,
            mmproj_path: None,
            components: vec![],
            shards: 1,
            arch: Some("qwen3".into()),
            params: Some(0.5),
            ctx_train: Some(40_960),
            pulled_at: 1,
            last_used_at: 1,

            license: None,
        })
        .unwrap();

    let mut engine =
        LlamaCppEngine::new(blazar_runtime::probe_manifest(&stub_bin(), "stub").unwrap());
    engine.child_env = stub_env
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    let mut s = Supervisor::new(
        dirs.clone(),
        config.clone(),
        EventBus::default(),
        Hardware {
            physical_cores: 4,
            total_ram_mib: 16_000,
            mem_available_mib: None,
            gpus: vec![GpuInfo {
                name: "g".into(),
                description: "STUB".into(),
                total_mib: 24_000,
                free_mib: 24_000,
            }],
        },
        Arc::new(engine),
    );
    s.reaper_interval = Duration::from_hours(1);
    let sup = Arc::new(s);
    let reaper = sup.spawn_reaper();
    let state = Arc::new(AppState::new(
        dirs.clone(),
        &config,
        sup.clone(),
        EventBus::default(),
    ));
    let app = router(state.clone());
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
        .await
        .unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    TestServer {
        base: format!("http://127.0.0.1:{port}"),
        _tmp: tmp,
        state,
        _sup_reaper: reaper,
    }
}

fn client() -> reqwest::Client {
    blazar_core::tls::ensure_tls_provider();
    reqwest::Client::builder()
        .timeout(Duration::from_mins(1))
        .build()
        .unwrap()
}

/// The analyzer finalizes off the response path: poll the ring until a
/// record for `route` exists (or fail loud).
async fn await_record(ts: &TestServer, route: &str) -> blazar_gateway::sentinel::SentinelRecord {
    for _ in 0..200 {
        let recs = ts.state.sentinel.why(None, 50);
        if let Some(r) = recs.iter().find(|r| r.route == route) {
            return r.clone();
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!(
        "no sentinel record for route {route}: {:?}",
        ts.state.sentinel.why(None, 5)
    );
}

fn codes(rec: &blazar_gateway::sentinel::SentinelRecord) -> Vec<&'static str> {
    rec.detections.iter().map(|d| d.code.as_str()).collect()
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__sentinel__engine_child_degrade_stamps_requests_and_why() {
    // A live child that logged a flash-attention KV-type degrade must
    // stamp EVERY request it serves: x-blazar-warnings header, an
    // engine_slow_attn detection on the record, and an entry in
    // /api/why's engine_degrades - the degrade is per-child, the
    // visibility is per-request.
    let ts = start(Config::default(), &[], false).await;
    let c = client();
    // Boot the model so a live child exists.
    let ok = c
        .post(format!("{}/v1/chat/completions", ts.base))
        .json(&serde_json::json!({
            "model": "m1",
            "stream": false,
            "max_tokens": 8,
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(ok.status(), 200);
    let live = ts.state.sup.live_http_endpoints();
    let child = live
        .iter()
        .find(|e| e.name == "m1")
        .map(|e| blazar_runtime::degrades::endpoint_id(&e.endpoint))
        .expect("live child for m1");
    let warn_line = "fattn: no FlashAttention vector kernel compiled for K/V types \
                     q5_1-q5_1, converting K and V to f16 instead (slow)";
    blazar_runtime::degrades::record(child.clone(), warn_line.to_string(), "note".into());
    // The stamped request: header + record detection.
    let resp = c
        .post(format!("{}/v1/chat/completions", ts.base))
        .json(&serde_json::json!({
            "model": "m1",
            "stream": false,
            "max_tokens": 8,
            "messages": [{"role": "user", "content": "again"}],
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let header = resp
        .headers()
        .get("x-blazar-warnings")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_string();
    assert!(header.contains("engine_slow_attn"), "header: {header}");
    let rec = await_record(&ts, "openai-chat").await;
    assert!(
        codes(&rec).contains(&"engine_slow_attn"),
        "{:?}",
        codes(&rec)
    );
    // /api/why exposes the live degrade, model-resolved.
    let why = c
        .get(format!("{}/api/why", ts.base))
        .send()
        .await
        .unwrap()
        .json::<serde_json::Value>()
        .await
        .unwrap();
    let degrades = why["engine_degrades"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    assert!(
        degrades
            .iter()
            .any(|d| d["model"] == "m1" && d["line"].as_str() == Some(warn_line)),
        "engine_degrades: {degrades:?}"
    );
    // Registry hygiene: this test must not leak the degrade into other
    // tests sharing the process.
    blazar_runtime::degrades::clear(&child);
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__sentinel__truncation_and_near_limit() {
    // Contract 1 (default): prompt_preflight refuses the over-ctx prompt
    // pre-hoc with a teaching 400 - the engine never truncates silently.
    // Pinned to the legacy lane: under the unset `auto` default the
    // adaptive decomposition stage absorbs the overflow instead (that
    // side is pinned on the adaptive suite).
    let cfg = Config {
        default_ctx: 8,
        adaptive: blazar_core::AdaptiveConfig {
            mode: Some(blazar_core::AdaptiveMode::Off),
            ..Default::default()
        },
        ..Config::default()
    };
    let ts = start(cfg, &[("STUB_FINISH", "length")], false).await;
    let c = client();
    let long: String = "word ".repeat(50);
    let refused = c
        .post(format!("{}/v1/chat/completions", ts.base))
        .json(&serde_json::json!({
            "model": "m1",
            "stream": false,
            "messages": [{"role": "user", "content": long}],
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(refused.status(), 400);
    let body: serde_json::Value = refused.json().await.unwrap();
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("truncat"),
        "teaching error: {body}"
    );
    ts.state.sup.shutdown_all().await.unwrap();

    // Contract 2 (preflight off): the sentinel catches the engine's
    // silent truncation post-hoc - the safety net stays pinned.
    // Same legacy-lane pin as Contract 1: the sentinel observation
    // contract belongs to the path whose bytes reach the caller
    // unmediated.
    let cfg = Config {
        default_ctx: 8,
        prompt_preflight: false,
        adaptive: blazar_core::AdaptiveConfig {
            mode: Some(blazar_core::AdaptiveMode::Off),
            ..Default::default()
        },
        ..Config::default()
    };
    let ts = start(cfg, &[("STUB_FINISH", "length")], false).await;
    let r: serde_json::Value = c
        .post(format!("{}/v1/chat/completions", ts.base))
        .json(&serde_json::json!({
            "model": "m1",
            "stream": false,
            "messages": [{"role": "user", "content": long}],
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    // Bytes untouched: the stub's finish_reason rides through verbatim.
    assert_eq!(r["choices"][0]["finish_reason"], "length");
    let rec = await_record(&ts, "openai-chat").await;
    let cs = codes(&rec);
    assert!(cs.contains(&"ctx_truncated"), "{cs:?}");
    assert!(cs.contains(&"ctx_near_limit"), "{cs:?}");
    // The record persists the engine's finish_reason so `why` separates
    // budget caps from real truncation at a glance.
    assert_eq!(rec.finish.as_deref(), Some("length"));
    assert_eq!(
        rec.to_json()["finish"].as_str(),
        Some("length"),
        "to_json must carry finish for why/watch"
    );
    ts.state.sup.shutdown_all().await.unwrap();
}

/// Old ring lines (pre-`finish` sentinel.jsonl) must keep deserializing:
/// serde treats a missing Option field as None, never an error.
#[test]
#[allow(non_snake_case)]
fn integration__sentinel__legacy_record_without_finish_deserializes() {
    let legacy = r#"{"trace":"t1","ts":1,"route":"openai-chat","model":"m","status":200,"stream":true,"detections":[],"prompt_tokens":9,"completion_tokens":8,"ctx":4096,"degraded":false,"ms":42}"#;
    let rec: blazar_gateway::sentinel::SentinelRecord =
        serde_json::from_str(legacy).expect("legacy line must load");
    assert_eq!(rec.finish, None);
    assert_eq!(rec.completion_tokens, Some(8));
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__sentinel__tool_args_and_parity_under_observation() {
    let ts = start(Config::default(), &[("STUB_BAD_TOOL_ARGS", "1")], false).await;
    let c = client();
    let body = serde_json::json!({
        "model": "m1",
        "stream": true,
        "messages": [{"role": "user", "content": "call the tool"}],
        "tools": [{"function": {"name": "echo", "parameters": {"type": "object"}}}],
    });
    let text1 = c
        .post(format!("{}/v1/chat/completions", ts.base))
        .json(&body)
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    let text2 = c
        .post(format!("{}/v1/chat/completions", ts.base))
        .json(&body)
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    // Parity under observation: identical requests, byte-identical streams.
    assert_eq!(text1, text2, "sentinel must not alter response bytes");
    let rec = await_record(&ts, "openai-chat").await;
    let cs = codes(&rec);
    assert!(cs.contains(&"tool_args_invalid_json"), "{cs:?}");
    // Template HAS tools in this fixture: no precheck false positive.
    assert!(!cs.contains(&"template_no_tools"), "{cs:?}");
    ts.state.sup.shutdown_all().await.unwrap();
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__sentinel__precheck_header_on_bare_template() {
    // Fixture GGUF carries NO chat template + tools in request:
    // x-blazar-warnings must name it BEFORE inference (header, not just why).
    let ts = start(Config::default(), &[], true).await;
    let c = client();
    let resp = c
        .post(format!("{}/v1/chat/completions", ts.base))
        .json(&serde_json::json!({
            "model": "m1",
            "stream": false,
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"function": {"name": "echo", "parameters": {"type": "object"}}}],
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert_eq!(
        resp.headers()
            .get("x-blazar-warnings")
            .and_then(|v| v.to_str().ok()),
        Some("template_no_tools")
    );
    let rec = await_record(&ts, "openai-chat").await;
    assert!(codes(&rec).contains(&"template_no_tools"));
    ts.state.sup.shutdown_all().await.unwrap();
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__sentinel__empty_and_schema_violation() {
    // Pinned to the legacy lane: the empty answer rides through
    // untouched for the sentinel to flag (the adaptive runtime repairs
    // it and changes the response shape - pinned on the adaptive suite).
    let cfg = Config {
        adaptive: blazar_core::AdaptiveConfig {
            mode: Some(blazar_core::AdaptiveMode::Off),
            ..Default::default()
        },
        ..Config::default()
    };
    let ts = start(cfg, &[("STUB_EMPTY", "1")], false).await;
    let c = client();
    let r: serde_json::Value = c
        .post(format!("{}/v1/chat/completions", ts.base))
        .json(&serde_json::json!({"model": "m1", "stream": false,
            "messages": [{"role": "user", "content": "hi"}]}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(r["choices"][0]["message"]["content"], "");
    let rec = await_record(&ts, "openai-chat").await;
    assert!(codes(&rec).contains(&"empty_response"), "{:?}", codes(&rec));
    ts.state.sup.shutdown_all().await.unwrap();

    let ts = start(Config::default(), &[("STUB_SCHEMA_VIOLATION", "1")], false).await;
    let c = client();
    let _: serde_json::Value = c
        .post(format!("{}/v1/chat/completions", ts.base))
        .json(&serde_json::json!({"model": "m1", "stream": false,
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "json_object"}}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let rec = await_record(&ts, "openai-chat").await;
    assert!(
        codes(&rec).contains(&"schema_violation"),
        "{:?}",
        codes(&rec)
    );
    ts.state.sup.shutdown_all().await.unwrap();
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__sentinel__stalled_stream_detected_and_stream_survives() {
    // Pinned to the legacy lane: the stall detector watches live stream
    // chunks, and the adaptive runtime's buffered rounds never produce
    // them on this request shape.
    let cfg = Config {
        sentinel_stall_secs: 5,
        adaptive: blazar_core::AdaptiveConfig {
            mode: Some(blazar_core::AdaptiveMode::Off),
            ..Default::default()
        },
        ..Config::default()
    }; // validation floor
    let ts = start(cfg, &[("STUB_DELAY_CHUNK_MS", "5500")], false).await;
    let c = client();
    let text = c
        .post(format!("{}/v1/chat/completions", ts.base))
        .json(&serde_json::json!({"model": "m1", "stream": true,
            "messages": [{"role": "user", "content": "slow"}]}))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    // The stall warn must NEVER break the stream itself.
    assert!(text.contains("[DONE]"), "stream completed: {text}");
    let rec = await_record(&ts, "openai-chat").await;
    assert!(codes(&rec).contains(&"stalled_stream"), "{:?}", codes(&rec));
    ts.state.sup.shutdown_all().await.unwrap();
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__sentinel__ollama_chat_path_observed() {
    let ts = start(Config::default(), &[("STUB_FINISH", "length")], false).await;
    let c = client();
    let r: serde_json::Value = c
        .post(format!("{}/api/chat", ts.base))
        .json(&serde_json::json!({"model": "m1", "stream": false,
            "messages": [{"role": "user", "content": "hi"}]}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(r["done_reason"], "length");
    let rec = await_record(&ts, "ollama-chat").await;
    assert!(codes(&rec).contains(&"ctx_truncated"), "{:?}", codes(&rec));
    // /api/why shape: sentinel flag + records with machine codes.
    let why: serde_json::Value = c
        .get(format!("{}/api/why", ts.base))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(why["sentinel"], true);
    assert!(why["records"].as_array().is_some_and(|a| !a.is_empty()));
    ts.state.sup.shutdown_all().await.unwrap();
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__why__flagged_filter_limit_and_code_reach() {
    // Every stub answer here is empty -> every record carries
    // empty_response: proves the query params actually reach the ring
    // query (flagged=1 keeps them, limit= caps them, code= selects).
    let ts = start(Config::default(), &[("STUB_EMPTY", "1")], false).await;
    let c = client();
    for _ in 0..3 {
        let _: serde_json::Value = c
            .post(format!("{}/v1/chat/completions", ts.base))
            .json(&serde_json::json!({"model": "m1", "stream": false,
                "messages": [{"role": "user", "content": "hi"}]}))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
    }
    let rec = await_record(&ts, "openai-chat").await;
    assert!(codes(&rec).contains(&"empty_response"), "{:?}", codes(&rec));

    let flagged: serde_json::Value = c
        .get(format!("{}/api/why?flagged=1&limit=2", ts.base))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let arr = flagged["records"].as_array().unwrap();
    assert_eq!(arr.len(), 2, "limit=2 must cap the result");
    assert!(
        arr.iter()
            .all(|r| { r["detections"].as_array().is_some_and(|d| !d.is_empty()) })
    );

    let by_code: serde_json::Value = c
        .get(format!("{}/api/why?code=empty_response&limit=256", ts.base))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let arr = by_code["records"].as_array().unwrap();
    assert_ne!(arr.len(), 0);
    assert!(arr.iter().all(|r| {
        r["detections"]
            .as_array()
            .is_some_and(|d| d.iter().any(|x| x["code"] == "empty_response"))
    }));

    let none: serde_json::Value = c
        .get(format!("{}/api/why?code=no_such_code", ts.base))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(none["records"].as_array().unwrap().len(), 0);
    ts.state.sup.shutdown_all().await.unwrap();
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__sentinel__responses_api_stream_and_nonstream() {
    // Responses grammar: streamed function_call fragments merge into an
    // invalid-args detection; non-stream incomplete maps to truncation.
    let ts = start(Config::default(), &[("STUB_BAD_TOOL_ARGS", "1")], false).await;
    let c = client();
    let text = c
        .post(format!("{}/v1/responses", ts.base))
        .json(&serde_json::json!({"model": "m1", "stream": true,
            "tools": [{"type": "function", "name": "echo",
                "parameters": {"type": "object"}}]}))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(text.contains("[DONE]"), "stream completed: {text}");
    let rec = await_record(&ts, "openai-responses").await;
    let cs = codes(&rec);
    assert!(cs.contains(&"tool_args_invalid_json"), "{cs:?}");
    ts.state.sup.shutdown_all().await.unwrap();

    // slots pinned: the stub reports usage from the compiled argv
    // --ctx-size, and auto slots scale that total - the mapping math this
    // test proves is orthogonal to slot sizing.
    let ts = start(
        Config {
            slots: 1,
            ..Config::default()
        },
        &[("STUB_FINISH", "length")],
        false,
    )
    .await;
    let c = client();
    let r: serde_json::Value = c
        .post(format!("{}/v1/responses", ts.base))
        .json(&serde_json::json!({"model": "m1", "stream": false, "input": "hi"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(r["status"], "incomplete");
    let rec = await_record(&ts, "openai-responses").await;
    assert!(codes(&rec).contains(&"ctx_truncated"), "{:?}", codes(&rec));
    assert_eq!(
        rec.prompt_tokens,
        Some(u64::from(Config::default().default_ctx) - 4),
        "usage mapped input_tokens->prompt"
    );
    ts.state.sup.shutdown_all().await.unwrap();
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__sentinel__ring_survives_restart_via_jsonl() {
    let tmp = tempfile::tempdir().unwrap();
    let run_dir = tmp.path().join("run");
    std::fs::create_dir_all(&run_dir).unwrap();
    let sentinel = blazar_gateway::sentinel::Sentinel::new(true, 0, Some(&run_dir));
    // Persistence is driven through the public judge (records + commits).
    let ctx = blazar_gateway::sentinel::RequestCtx {
        trace: "plm-persist-1".into(),
        route: "openai-chat".into(),
        model: "m1".into(),
        ..Default::default()
    };
    let body = serde_json::to_vec(&serde_json::json!({
        "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]
    }))
    .unwrap();
    let _ = sentinel.judge(&ctx, &body, 200);
    assert_eq!(sentinel.why(Some("plm-persist-1"), 10).len(), 1);
    drop(sentinel);

    // Fresh instance on the same run dir loads the history.
    let revived = blazar_gateway::sentinel::Sentinel::new(true, 0, Some(&run_dir));
    let loaded = revived.why(Some("plm-persist-1"), 10);
    assert_eq!(loaded.len(), 1, "record survived the restart");
    assert_eq!(loaded[0].model, "m1");
    // Corrupt trailing line: skipped, not fatal.
    {
        use std::io::Write as _;
        let mut f = std::fs::OpenOptions::new()
            .append(true)
            .open(run_dir.join("sentinel.jsonl"))
            .unwrap();
        writeln!(f, "{{not json").unwrap();
    }
    let tolerant = blazar_gateway::sentinel::Sentinel::new(true, 0, Some(&run_dir));
    assert_eq!(tolerant.why(Some("plm-persist-1"), 10).len(), 1);
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__sentinel__enforce_422_on_nonstream_only() {
    // Opt-in header: non-stream gets a named 422; stream stays 200
    // (bytes already on the wire); default (no header) stays warn-only.
    let ts = start(Config::default(), &[("STUB_BAD_TOOL_ARGS", "1")], false).await;
    let c = client();
    let tools = serde_json::json!({"model": "m1", "stream": false,
        "messages": [{"role": "user", "content": "call it"}],
        "tools": [{"function": {"name": "echo", "parameters": {"type": "object"}}}]});

    let enforced = c
        .post(format!("{}/v1/chat/completions", ts.base))
        .header("x-blazar-enforce", "1")
        .json(&tools)
        .send()
        .await
        .unwrap();
    assert_eq!(enforced.status(), 422);
    let ebody: serde_json::Value = enforced.json().await.unwrap();
    let msg = ebody["error"]["message"].as_str().unwrap_or_default();
    assert!(msg.contains("tool_args_invalid_json"), "{msg}");

    let warn_only = c
        .post(format!("{}/v1/chat/completions", ts.base))
        .json(&tools)
        .send()
        .await
        .unwrap();
    assert_eq!(warn_only.status(), 200, "default stays warn-only");

    let mut streamed = tools.clone();
    streamed["stream"] = serde_json::json!(true);
    let stream_enforced = c
        .post(format!("{}/v1/chat/completions", ts.base))
        .header("x-blazar-enforce", "1")
        .json(&streamed)
        .send()
        .await
        .unwrap();
    assert_eq!(
        stream_enforced.status(),
        200,
        "streaming is never hard-failed"
    );
    let stext = stream_enforced.text().await.unwrap();
    assert!(stext.contains("[DONE]"));
    ts.state.sup.shutdown_all().await.unwrap();
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__sentinel__enforce_config_global_and_ollama_path() {
    let cfg = Config {
        sentinel_enforce: true,
        ..Config::default()
    };
    let ts = start(cfg, &[("STUB_BAD_TOOL_ARGS", "1")], false).await;
    let c = client();
    // OpenAI path, no header: config enforces.
    let r = c
        .post(format!("{}/v1/chat/completions", ts.base))
        .json(&serde_json::json!({"model": "m1", "stream": false,
            "messages": [{"role": "user", "content": "x"}],
            "tools": [{"function": {"name": "echo"}}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 422);
    // Header 0 escapes the global enforce.
    let escape = c
        .post(format!("{}/v1/chat/completions", ts.base))
        .header("x-blazar-enforce", "0")
        .json(&serde_json::json!({"model": "m1", "stream": false,
            "messages": [{"role": "user", "content": "x"}],
            "tools": [{"function": {"name": "echo"}}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(escape.status(), 200, "explicit 0 overrides config true");
    // Ollama path honors it too (ollama-shaped error body).
    let o = c
        .post(format!("{}/api/chat", ts.base))
        .json(&serde_json::json!({"model": "m1", "stream": false,
            "messages": [{"role": "user", "content": "x"}],
            "tools": [{"function": {"name": "echo"}}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(o.status(), 422);
    let obody: serde_json::Value = o.json().await.unwrap();
    assert!(
        obody["error"]
            .as_str()
            .unwrap_or_default()
            .contains("sentinel enforce")
    );
    // Enforce decisions land in the ring (answerable via why).
    let rec = await_record(&ts, "ollama-chat").await;
    assert!(
        codes(&rec).contains(&"tool_args_invalid_json"),
        "{:?}",
        codes(&rec)
    );
    ts.state.sup.shutdown_all().await.unwrap();
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__watch_sse_streams_live_detections() {
    let ts = start(Config::default(), &[("STUB_FINISH", "length")], false).await;
    let c = client();
    // Open the live tail BEFORE triggering the request.
    let stream = c
        .get(format!("{}/api/watch", ts.base))
        .timeout(Duration::from_mins(1))
        .send()
        .await
        .unwrap();
    assert_eq!(stream.status(), 200);
    assert!(
        stream
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.contains("text/event-stream"))
    );
    let reader = stream;
    let (tx_lines, rx_lines) = tokio::sync::oneshot::channel::<String>();
    let handle = tokio::spawn(async move {
        let mut collected = String::new();
        let mut s = reader;
        while let Some(chunk) = s.chunk().await.unwrap_or(None) {
            collected.push_str(&String::from_utf8_lossy(&chunk));
            if collected.contains("ctx_truncated") {
                break;
            }
        }
        let _ = tx_lines.send(collected);
    });
    // Trigger a truncation-detected request.
    let _: serde_json::Value = c
        .post(format!("{}/v1/chat/completions", ts.base))
        .json(&serde_json::json!({"model": "m1", "stream": false,
            "messages": [{"role": "user", "content": "hi"}]}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let collected = tokio::time::timeout(Duration::from_secs(20), rx_lines)
        .await
        .expect("watch stream delivered the record")
        .expect("reader task alive");
    assert!(collected.contains("data: "), "{collected}");
    assert!(collected.contains("ctx_truncated"), "{collected}");
    handle.abort();
    ts.state.sup.shutdown_all().await.unwrap();
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__openai_num_ctx_header__restarts_at_requested_size() {
    // Gap-analysis row 15 closure: the OpenAI protocol has no ctx field;
    // the X-Blazar-Num-Ctx extension header fills it with the same
    // restart-once semantics as options.num_ctx.
    let ts = start(Config::default(), &[], false).await;
    let c = client();
    let first: serde_json::Value = c
        .post(format!("{}/v1/chat/completions", ts.base))
        .json(&serde_json::json!({"model": "m1", "stream": false,
            "messages": [{"role": "user", "content": "a"}]}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(first["choices"][0]["message"]["content"].as_str().is_some());
    assert_eq!(ts.state.sup.ps()[0].ctx, 16384);

    let r: serde_json::Value = c
        .post(format!("{}/v1/chat/completions", ts.base))
        .header("x-blazar-num-ctx", "32768")
        .json(&serde_json::json!({"model": "m1", "stream": false,
            "messages": [{"role": "user", "content": "b"}]}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(r["choices"][0]["message"]["content"].as_str().is_some());
    let ps = ts.state.sup.ps();
    assert!(!ps.is_empty(), "instance respawned at requested ctx");
    assert_eq!(ps[0].ctx, 32768, "header honored, never silently truncated");

    // Non-numeric value: named 400, never silent.
    let bad = c
        .post(format!("{}/v1/chat/completions", ts.base))
        .header("x-blazar-num-ctx", "big")
        .json(&serde_json::json!({"model": "m1", "stream": false,
            "messages": [{"role": "user", "content": "c"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(bad.status(), 400);
    ts.state.sup.shutdown_all().await.unwrap();
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__sentinel__disabled_is_a_full_kill_switch() {
    let cfg = Config {
        sentinel: false,
        ..Config::default()
    };
    let ts = start(cfg, &[("STUB_FINISH", "length")], true).await;
    let c = client();
    let resp = c
        .post(format!("{}/v1/chat/completions", ts.base))
        .json(&serde_json::json!({"model": "m1", "stream": false,
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"function": {"name": "echo"}}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert!(resp.headers().get("x-blazar-warnings").is_none());
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(
        ts.state.sentinel.why(None, 10).is_empty(),
        "kill switch must disable every hook"
    );
    let why: serde_json::Value = c
        .get(format!("{}/api/why", ts.base))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(why["sentinel"], false);
    ts.state.sup.shutdown_all().await.unwrap();
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__bestof__fanout_sums_usage_and_stamps_header() {
    // slots > 1 so the saturation guard has free decode slots to spend
    // on candidates (a slots=1 model can never afford a fan-out).
    let cfg = Config {
        slots: 4,
        ..Config::default()
    };
    let ts = start(cfg, &[], false).await;
    let c = client();
    let ask = serde_json::json!({
        "model": "m1",
        "stream": false,
        "messages": [{"role": "user", "content": "hello best-of world"}],
    });
    // Baseline: the same ask without the knob (single candidate).
    let base: serde_json::Value = c
        .post(format!("{}/api/chat", ts.base))
        .json(&ask)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    // Fan-out: two identical candidates -> winner + summed usage +
    // transparency header proving both ran and were billed.
    let resp = c
        .post(format!("{}/api/chat", ts.base))
        .json(&serde_json::json!({
            "model": "m1",
            "stream": false,
            "best_of": 2,
            "messages": [{"role": "user", "content": "hello best-of world"}],
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let hdr = resp
        .headers()
        .get("x-blazar-best-of")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_string();
    assert!(hdr.contains("asked=2"), "header: {hdr}");
    assert!(hdr.contains("used=2"), "header: {hdr}");
    let fan: serde_json::Value = resp.json().await.unwrap();
    let single = base["eval_count"].as_i64().unwrap_or(0);
    let doubled = fan["eval_count"].as_i64().unwrap_or(0);
    assert_eq!(
        doubled,
        single.saturating_mul(2),
        "usage must sum across candidates: single={single} fan={doubled:?} hdr={hdr} base={base} fan={fan}"
    );
    ts.state.sup.shutdown_all().await.unwrap();
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__bestof__headroom_degrade_stamps_reason_header() {
    // slots = 1: the child can never afford a second candidate, so the
    // guard must collapse the fan-out to the normal single-send path -
    // but the ask was heard, and the response must say why it shrank.
    let cfg = Config {
        slots: 1,
        ..Config::default()
    };
    let ts = start(cfg, &[], false).await;
    let c = client();
    let resp = c
        .post(format!("{}/api/chat", ts.base))
        .json(&serde_json::json!({
            "model": "m1",
            "stream": false,
            "best_of": 2,
            "messages": [{"role": "user", "content": "hello starved world"}],
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let hdr = resp
        .headers()
        .get("x-blazar-best-of")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_string();
    assert!(
        hdr.contains("asked=2 used=1 reason=headroom"),
        "degrade must be client-visible: {hdr}"
    );
    // The response itself is a normal single send: full body, no
    // doubled usage.
    let body: serde_json::Value = resp.json().await.unwrap();
    assert!(body["message"]["content"].is_string(), "{body}");
    // The squeeze was noted for the slot reaper and released with the
    // fan-out: nothing is parked, so the admission gauge reads zero.
    let parked: Vec<(String, u32)> = ts
        .state
        .sup
        .slots_gauge_snapshot()
        .into_iter()
        .map(|(model, pressure, _, _)| (model, pressure))
        .collect();
    assert!(
        parked.iter().all(|(_, pressure)| *pressure == 0),
        "a degraded fan-out must not park a phantom request: {parked:?}"
    );
    ts.state.sup.shutdown_all().await.unwrap();
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__bestof__a_partial_shrink_runs_the_free_candidates_without_a_reason() {
    // slots = 3: the request's own seat leaves two for candidates, so a
    // best_of of 4 runs two and says so with asked/used alone - a
    // shrink that still runs needs no degrade reason.
    let cfg = Config {
        slots: 3,
        ..Config::default()
    };
    let ts = start(cfg, &[], false).await;
    let c = client();
    let resp = c
        .post(format!("{}/api/chat", ts.base))
        .json(&serde_json::json!({
            "model": "m1",
            "stream": false,
            "best_of": 4,
            "messages": [{"role": "user", "content": "hello crowded world"}],
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let hdr = resp
        .headers()
        .get("x-blazar-best-of")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_string();
    assert!(hdr.contains("asked=4 used=2"), "header: {hdr}");
    assert!(!hdr.contains("reason="), "header: {hdr}");
    ts.state.sup.shutdown_all().await.unwrap();
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__bestof__stream_plus_bestof_is_rejected() {
    let ts = start(Config::default(), &[], false).await;
    let c = client();
    let resp = c
        .post(format!("{}/api/chat", ts.base))
        .json(&serde_json::json!({
            "model": "m1",
            "stream": true,
            "best_of": 2,
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 400);
    let body: serde_json::Value = resp.json().await.unwrap();
    assert!(
        body["error"].to_string().contains("stream=false"),
        "teaching error: {body}"
    );
    ts.state.sup.shutdown_all().await.unwrap();
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__bestof__passthrough_chat_lane_teaches_instead_of_ignoring() {
    let ts = start(Config::default(), &[], false).await;
    let c = client();
    let resp = c
        .post(format!("{}/v1/chat/completions", ts.base))
        .json(&serde_json::json!({
            "model": "m1",
            "stream": false,
            "best_of": 2,
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 400);
    let body: serde_json::Value = resp.json().await.unwrap();
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("/v1/responses"),
        "teaching error names the working lanes: {body}"
    );
    ts.state.sup.shutdown_all().await.unwrap();
}

#[allow(non_snake_case)] // suite convention: unit__scenario__expected
#[tokio::test]
async fn integration__startup_preload__listed_model_spawns_before_first_request() {
    // F1: a config preload list spawns the model WITHOUT any client
    // request - the daemon comes up warm. The stub engine serves as
    // the child; readiness is awaited by preload_listed itself.
    let cfg = Config {
        preload: vec!["m1".into()],
        ..Config::default()
    };
    let ts = start(cfg, &[], false).await;
    // No HTTP request is made: the supervisor's own startup list must
    // be the only spawn trigger.
    ts.state.sup.preload_listed().await;
    let rows = ts.state.sup.ps();
    assert!(
        rows.iter().any(|r| r.name.split('#').next() == Some("m1")),
        "m1 must be resident from the preload list alone, ps = {rows:?}"
    );
    ts.state.sup.shutdown_all().await.unwrap();
}

#[allow(non_snake_case)] // suite convention: unit__scenario__expected
#[tokio::test]
async fn integration__startup_preload__unknown_name_warns_and_lives_on() {
    // Warn-not-fail contract: a bogus name teaches `blazar pull` and
    // the supervisor stays empty but healthy.
    let cfg = Config {
        preload: vec!["no-such-model-x".into()],
        ..Config::default()
    };
    let ts = start(cfg, &[], false).await;
    ts.state.sup.preload_listed().await;
    assert!(ts.state.sup.ps().is_empty());
    // A later normal request still works end-to-end.
    let c = client();
    let r: serde_json::Value = c
        .post(format!("{}/v1/chat/completions", ts.base))
        .json(&serde_json::json!({
            "model": "m1",
            "stream": false,
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(r["choices"][0]["message"]["content"].is_string());
    ts.state.sup.shutdown_all().await.unwrap();
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__decode_rate__gauge_moves_after_a_completion() {
    // A2: one non-stream completion must blend into the model's decode
    // EWMA and surface as the per-model gauge line (the pure math and
    // guards carry their own unit pins; this proves the wiring end to
    // end through the ollama lane).
    let ts = start(Config::default(), &[], false).await;
    let c = client();
    let ask = serde_json::json!({
        "model": "m1",
        "stream": false,
        "messages": [{"role": "user", "content": "hello throughput world"}],
    });
    let resp = c
        .post(format!("{}/api/chat", ts.base))
        .json(&ask)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let metrics = c
        .get(format!("{}/metrics", ts.base))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(
        metrics.contains("blazar_model_decode_tokens_per_second{model=\"m1\"}"),
        "decode-rate gauge must carry the served model's label"
    );
    ts.state.sup.shutdown_all().await.unwrap();
}

// --- A3 cascade routing ------------------------------------------------

/// Stage a second stub-backed model sharing m1's gguf (the stub child
/// never reads it; the row is what routing resolves).
fn stage_second_model(ts: &TestServer) {
    let path = ts
        .state
        .with_store(|s| s.get_model("m1").ok().flatten().map(|r| r.path))
        .flatten()
        .expect("m1 staged by harness");
    ts.state
        .with_store(|s| {
            s.upsert_model(&blazar_core::ModelRow {
                name: "m2".into(),
                repo: "o/m2".into(),
                quant: "Q4_K_M".into(),
                path,
                bytes: 500_000_000,
                sha256: None,
                mmproj_path: None,
                components: vec![],
                shards: 1,
                arch: Some("qwen3".into()),
                params: Some(0.5),
                ctx_train: Some(40_960),
                pulled_at: 1,
                last_used_at: 1,

                license: None,
            })
            .unwrap();
        })
        .expect("store available");
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__cascade__first_pass_serves_small_model() {
    let ts = start(Config::default(), &[], false).await;
    stage_second_model(&ts);
    let c = client();
    let resp = c
        .post(format!("{}/api/chat", ts.base))
        .json(&serde_json::json!({
            "model": "m1",
            "stream": false,
            "cascade": ["m1", "m2"],
            "messages": [{"role": "user", "content": "hello cascade world"}],
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let hdr = resp
        .headers()
        .get("x-blazar-cascade")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_string();
    assert!(
        hdr.contains("tried=m1,m2")
            && hdr.contains("served=m1")
            && hdr.contains("reason=first-pass"),
        "header: {hdr}"
    );
    let body: serde_json::Value = resp.json().await.unwrap();
    assert!(
        body["message"]["content"].is_string(),
        "winner body passes through: {body}"
    );
    let metrics = c
        .get(format!("{}/metrics", ts.base))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(
        metrics.contains("blazar_cascade_runs_total"),
        "cascade counters exported"
    );
    ts.state.sup.shutdown_all().await.unwrap();
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__cascade__unknown_first_candidate_escalates() {
    let ts = start(Config::default(), &[], false).await;
    let c = client();
    let resp = c
        .post(format!("{}/api/chat", ts.base))
        .json(&serde_json::json!({
            "model": "m1",
            "stream": false,
            "cascade": ["no-such-model", "m1"],
            "messages": [{"role": "user", "content": "escalate me"}],
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let hdr = resp
        .headers()
        .get("x-blazar-cascade")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_string();
    assert!(
        hdr.contains("served=m1") && hdr.contains("reason=escalated"),
        "header: {hdr}"
    );
    ts.state.sup.shutdown_all().await.unwrap();
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__cascade__header_pins_the_order() {
    let ts = start(Config::default(), &[], false).await;
    stage_second_model(&ts);
    let c = client();
    let resp = c
        .post(format!("{}/api/chat", ts.base))
        .header("x-blazar-cascade", "m2, m1")
        .json(&serde_json::json!({
            "model": "m1",
            "stream": false,
            "messages": [{"role": "user", "content": "header order"}],
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let hdr = resp
        .headers()
        .get("x-blazar-cascade")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_string();
    assert!(
        hdr.contains("tried=m2,m1") && hdr.contains("served=m2"),
        "header must pin the chain order: {hdr}"
    );
    ts.state.sup.shutdown_all().await.unwrap();
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__cascade__stream_plus_cascade_is_rejected() {
    let ts = start(Config::default(), &[], false).await;
    let c = client();
    let resp = c
        .post(format!("{}/api/chat", ts.base))
        .json(&serde_json::json!({
            "model": "m1",
            "stream": true,
            "cascade": ["m1", "m2"],
            "messages": [{"role": "user", "content": "no streaming cascades"}],
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 400);
    let body: serde_json::Value = resp.json().await.unwrap();
    let msg = body["error"].as_str().unwrap_or_default();
    assert!(msg.contains("stream=false"), "teaching error: {msg}");
    ts.state.sup.shutdown_all().await.unwrap();
}
