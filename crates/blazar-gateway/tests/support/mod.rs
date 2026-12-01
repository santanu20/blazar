//! Shared harness for gateway integration tests: a real axum server over
//! a real supervisor spawning stub-llama-server children (same pattern
//! as gateway.rs, factored for the compat suite).

#![allow(dead_code)]

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use blazar_core::{ApiKey, BlazarDirs, Config};
use blazar_gateway::router;
use blazar_gateway::state::AppState;
use blazar_runtime::engine_impl::LlamaCppEngine;
use blazar_runtime::{EventBus, Supervisor};

pub struct TestServer {
    pub base: String,
    _tmp: tempfile::TempDir,
    pub dirs: BlazarDirs,
    pub state: Arc<AppState>,
    _sup_reaper: tokio::task::JoinHandle<()>,
}

fn find_stub() -> std::path::PathBuf {
    // Windows binaries carry the .exe suffix cargo appends at build time.
    let name = if cfg!(windows) {
        "stub-llama-server.exe"
    } else {
        "stub-llama-server"
    };
    let exe = std::env::current_exe().unwrap();
    for dir in exe.ancestors().skip(1) {
        let candidate = dir.join(name);
        if candidate.exists() {
            return candidate;
        }
    }
    panic!("stub-llama-server not found near {}", exe.display());
}

fn write_gguf(path: &std::path::Path) {
    let mut b: Vec<u8> = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes());
    let kvs: Vec<(&str, u8, Vec<u8>)> = vec![
        ("general.architecture", 8, pstr("qwen3")),
        ("qwen3.block_count", 4, 28u32.to_le_bytes().to_vec()),
        ("qwen3.context_length", 4, 40_960u32.to_le_bytes().to_vec()),
        ("qwen3.head_count", 4, 16u32.to_le_bytes().to_vec()),
        ("qwen3.head_count_kv", 4, 8u32.to_le_bytes().to_vec()),
        ("qwen3.embedding_length", 4, 1024u32.to_le_bytes().to_vec()),
        // ChatML template with a thinking marker: exercises the
        // evidence-based `thinking` capability in /api/show.
        (
            "tokenizer.chat_template",
            8,
            pstr("{% if enable_thinking %}{{ content }}{% endif %}"),
        ),
    ];
    b.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, t, v) in kvs {
        b.extend_from_slice(&(k.len() as u64).to_le_bytes());
        b.extend_from_slice(k.as_bytes());
        b.extend_from_slice(&u32::from(t).to_le_bytes());
        b.extend_from_slice(&v);
    }
    std::fs::write(path, b).unwrap();
}

fn pstr(s: &str) -> Vec<u8> {
    let mut v = (s.len() as u64).to_le_bytes().to_vec();
    v.extend_from_slice(s.as_bytes());
    v
}

/// Config with two keys: an unscoped admin + a scoped "ci" key.
#[must_use]
pub fn config_with_keys() -> Config {
    Config {
        keys: vec![
            ApiKey {
                name: "admin".into(),
                key: "plm_admin".into(),
                ..ApiKey::default()
            },
            ApiKey {
                name: "ci".into(),
                key: "plm_ci".into(),
                models: vec!["m1".into()],
                ..ApiKey::default()
            },
        ],
        ..Config::default()
    }
}

pub async fn start(config: Config) -> TestServer {
    start_env(config, &[]).await
}

/// `start` with extra env stamped onto every spawned stub child - the
/// sentinel suite's `engine.child_env` pattern, factored for tests that
/// need marker modes (`STUB_TOOL_CALL`, `STUB_EMPTY`, ...).
///
/// Returns a pinned box: the spawn sequence inside is large enough to push
/// every caller past clippy's 16 KiB `large_futures` line on Windows, and
/// boxing here keeps all callers unchanged.
pub fn start_env<'a>(
    config: Config,
    stub_env: &'a [(&'a str, &'a str)],
) -> Pin<Box<dyn Future<Output = TestServer> + Send + 'a>> {
    Box::pin(start_env_inner(config, stub_env))
}

/// One stub-shaped model row. `m1` is the resident lane; `m2` shares
/// its blob so an escalation e2e can warm a sibling on the same engine.
fn upsert_stub_model(store: &blazar_core::Store, gguf: &std::path::Path, name: &str, repo: &str) {
    store
        .upsert_model(&blazar_core::ModelRow {
            name: name.into(),
            repo: repo.into(),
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
}

async fn start_env_inner(config: Config, stub_env: &[(&str, &str)]) -> TestServer {
    let tmp = tempfile::tempdir().unwrap();
    let dirs = BlazarDirs {
        config_dir: tmp.path().join("c"),
        data_dir: tmp.path().join("d"),
    };
    dirs.ensure().unwrap();
    let gguf = dirs.models_dir().join("m1-q4_k_m.gguf");
    write_gguf(&gguf);
    let store = blazar_core::Store::open(&dirs).unwrap();
    upsert_stub_model(&store, &gguf, "m1", "o/m1");
    // A second model on the same blob: the escalation e2e warms this
    // lane as the sibling the first model hands a failed ask to.
    upsert_stub_model(&store, &gguf, "m2", "o/m2");
    // Production always has an active engine row (engine-manager); the
    // #20 identity manifest build reads it.
    store
        .upsert_engine(&blazar_core::EngineRow {
            tag: "stub".into(),
            asset: "stub".into(),
            sha256: "stub-sha".into(),
            installed_at: 1,
            active: true,
            manifest: "{}".into(),
            kind: blazar_core::engine_kind::EngineKind::default(),
        })
        .unwrap();
    store.set_active_engine("stub").unwrap();
    let manifest = blazar_runtime::probe_manifest(&find_stub(), "stub").unwrap();
    let mut engine = LlamaCppEngine::new(manifest);
    engine.child_env = stub_env
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    let mut s = Supervisor::new(
        dirs.clone(),
        config.clone(),
        EventBus::default(),
        blazar_core::hardware::Hardware {
            physical_cores: 4,
            total_ram_mib: 16_000,
            mem_available_mib: None,
            gpus: vec![blazar_core::hardware::GpuInfo {
                name: "g".into(),
                description: "STUB".into(),
                total_mib: 24_000,
                free_mib: 24_000,
            }],
        },
        Arc::new(engine),
    );
    s.reaper_interval = Duration::from_hours(1);
    // The host label otherwise follows the build box's free memory; a
    // pinned `normal` keeps every admission verdict hermetic.
    s.pin_host_pressure(Some(0));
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
        axum::serve(
            listener,
            app.into_make_service_with_connect_info::<std::net::SocketAddr>(),
        )
        .await
        .unwrap();
    });
    TestServer {
        base: format!("http://127.0.0.1:{port}"),
        _tmp: tmp,
        dirs,
        state,
        _sup_reaper: reaper,
    }
}

pub fn client() -> reqwest::Client {
    blazar_core::tls::ensure_tls_provider();
    // 30 s covers the in-band lane heal on unix. Windows cold-starts a
    // respawned engine child far slower (CreateProcess plus Defender
    // scanning the fresh stub exe), so the observation budget doubles
    // there - the self-heal contract under test is unchanged, only the
    // wait widens.
    let budget = if cfg!(windows) { 90 } else { 30 };
    reqwest::Client::builder()
        .timeout(Duration::from_secs(budget))
        .build()
        .unwrap()
}

/// A standalone stub-llama-server playing an OpenAI-compatible remote.
pub struct RemoteStub {
    pub base: String,
    child: tokio::process::Child,
}

impl RemoteStub {
    pub async fn shutdown(mut self) {
        self.child.start_kill().ok();
        let _ = self.child.wait().await;
    }
}

/// Spawn the stub on an ephemeral port with `--alias m1` (any `OpenAI`
/// server shape works as a remote); polls /health until ready.
pub async fn spawn_remote_stub() -> RemoteStub {
    spawn_remote_stub_as("m1").await
}

/// Same stub with a chosen `--alias` - lets one test run two stubs
/// serving DIFFERENT model names (pool-member identity tests).
pub async fn spawn_remote_stub_as(alias: &str) -> RemoteStub {
    // Race-free port handoff: the stub binds `--port 0` (OS picks) and
    // writes the bound port to $STUB_PORT_FILE only AFTER its listener
    // exists, so a present report always means THIS child owns the
    // port. The old dance (bind 0, read port, drop listener, spawn the
    // child onto that port) left the port unowned for a window that
    // other tests spawning stubs concurrently could steal: our child
    // died of EADDRINUSE with its panic nulled, readiness polled the
    // thief's /health, and the first forwarded post failed.
    let port_dir = std::env::temp_dir().join(format!(
        "blazar-stub-port-{}-{}",
        std::process::id(),
        alias.replace('/', "_")
    ));
    std::fs::create_dir_all(&port_dir).expect("stub port dir");
    let port_path = port_dir.join("port");
    let mut child = tokio::process::Command::new(find_stub())
        .args([
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--alias",
            alias,
            "-m",
            "/dev/null",
        ])
        .env("STUB_PORT_FILE", &port_path)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .expect("spawn remote stub");
    // The port report lands after the bind succeeds; a child that dies
    // first can never report - surface the exit instead of stalling.
    let mut port = None;
    for _ in 0..1000 {
        if let Ok(text) = std::fs::read_to_string(&port_path)
            && let Ok(p) = text.trim().parse::<u16>()
        {
            port = Some(p);
            break;
        }
        if let Some(status) = child.try_wait().expect("stub child poll") {
            panic!("remote stub exited before binding: {status}");
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let _ = std::fs::remove_file(&port_path);
    let _ = std::fs::remove_dir(&port_dir);
    let port = port.unwrap_or_else(|| panic!("remote stub never reported its port"));
    let base = format!("http://127.0.0.1:{port}");
    for _ in 0..100 {
        if {
            blazar_core::tls::ensure_tls_provider();
            reqwest::Client::new()
        }
        .get(format!("{base}/health"))
        .timeout(Duration::from_secs(1))
        .send()
        .await
        .is_ok_and(|r| r.status().is_success())
        {
            return RemoteStub { base, child };
        }
        if let Some(status) = child.try_wait().expect("stub child poll") {
            panic!("remote stub exited after binding: {status}");
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    panic!("remote stub never became ready at {base}");
}

/// Attach a [[remotes]] entry to a config.
#[must_use]
pub fn with_remote(mut cfg: Config, name: &str, url: &str) -> Config {
    cfg.remotes.push(blazar_core::Remote {
        name: name.to_string(),
        url: url.to_string(),
        key: String::new(),
        allow_insecure_http: false,
    });
    cfg
}

/// Attach a `[[model_pools]]` entry routing `name` to one member per
/// (peer, model) pair under the given strategy.
#[must_use]
pub fn with_pool(
    mut cfg: Config,
    name: &str,
    strategy: blazar_core::config::PoolStrategy,
    members: &[(&str, &str)],
) -> Config {
    cfg.model_pools.push(blazar_core::config::ModelPool {
        name: name.to_string(),
        strategy,
        members: members
            .iter()
            .map(|(peer, model)| blazar_core::config::PoolMember {
                peer: (*peer).to_string(),
                model: (*model).to_string(),
            })
            .collect(),
    });
    cfg
}
