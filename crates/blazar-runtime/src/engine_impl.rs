//! The `Engine` abstraction: everything Blazar needs from a serving
//! backend. Implementations: `LlamaCppEngine` (upstream llama-server)
//! and `MistralRsEngine` (upstream mistralrs `serve`). vLLM/SGLang
//! adapters later implement the same trait - gateway, supervisor and
//! lifecycle stay engine-agnostic.

use anyhow::{Result, anyhow};
use async_trait::async_trait;

use blazar_core::profile::{Endpoint, Profile};

/// Ring buffer of the child's last output lines (stdout + stderr share it),
/// so a child that dies mid-load can be diagnosed from its final words.
pub type LogTail = std::sync::Arc<std::sync::Mutex<std::collections::VecDeque<String>>>;

const TAIL_CAP: usize = 32;

fn new_tail() -> LogTail {
    std::sync::Arc::new(std::sync::Mutex::new(std::collections::VecDeque::new()))
}

/// A spawned engine child process: how to reach it and how to stop it.
#[derive(Debug)]
pub struct ChildHandle {
    pub endpoint: Endpoint,
    child: tokio::process::Child,
    log_tail: LogTail,
}

impl ChildHandle {
    #[must_use]
    pub fn new(endpoint: Endpoint, child: tokio::process::Child) -> Self {
        Self {
            endpoint,
            child,
            log_tail: new_tail(),
        }
    }

    /// `new` with a pre-created tail (spawn wires the pipe tasks into it).
    #[must_use]
    pub fn with_tail(endpoint: Endpoint, child: tokio::process::Child, log_tail: LogTail) -> Self {
        Self {
            endpoint,
            child,
            log_tail,
        }
    }

    /// Last child output lines, oldest first, joined for one-line logs.
    #[must_use]
    pub fn tail_joined(&self) -> String {
        let tail = self.log_tail.lock().expect("log tail lock");
        tail.iter().cloned().collect::<Vec<_>>().join(" | ")
    }

    pub async fn wait(&mut self) -> std::io::Result<std::process::ExitStatus> {
        self.child.wait().await
    }

    /// Non-blocking exit check.
    pub fn try_status(&mut self) -> std::io::Result<Option<std::process::ExitStatus>> {
        self.child.try_wait()
    }

    /// Hard kill (teardown last resort).
    pub async fn kill(&mut self) -> std::io::Result<()> {
        self.child.kill().await
    }

    /// Reap the exited process (alias of `wait`, kept for teardown
    /// call-site readability).
    pub async fn reap(&mut self) -> std::io::Result<std::process::ExitStatus> {
        self.wait().await
    }

    #[must_use]
    pub fn id(&self) -> Option<u32> {
        self.child.id()
    }
}

/// One running instance of a model, as the supervisor sees it.
#[derive(Debug, Clone, PartialEq)]
pub struct EngineEndpoint {
    pub host: String,
    pub port: u16,
}

/// The engine integration contract. Every lane implements the same five
/// semantics so the supervisor can treat children uniformly - a new
/// engine is "done" when all five hold:
///
/// 1. *Capability declaration* - `capabilities()` exposes the probed
///    [`Manifest`](crate::engine::manifest::Manifest) vocabulary (flags,
///    devices, spec/cache types, trust tier); argv compilation may only
///    emit flags that vocabulary advertises.
/// 2. *Spawn* - `spawn()` owns process-group setup, env layering
///    (`engine_env` first, per-spawn overrides after, overrides logged)
///    and preflight refusals (dead `--rpc` endpoints, unsupported
///    transports): refuse BEFORE any child exists rather than
///    crash-looping after the fact.
/// 3. *Health* - `health_check()` polls the engine's own ready signal
///    (llama: `{"status":"ok"}` body; sglang: probe-200; sdcpp:
///    `/v1/models`) within the caller's `model_load_timeout` deadline.
/// 4. *Cancellation* - children run via [`spawn_child`]: own process
///    group, kernel parent-death tie, `kill_on_drop`; termination is
///    single-pid by design.
/// 5. *Memory accounting* - weights on disk plus the admission floor
///    gate the spawn (`admission_floor_bytes`); the measured settle
///    delta is exposed observationally via `/api/admission-accuracy`.
#[async_trait]
pub trait Engine: Send + Sync {
    /// Capabilities of the active engine build (manifest).
    fn capabilities(&self) -> &crate::engine::manifest::Manifest;

    /// Dialect selector for the profile compiler: the engines.kind
    /// column's in-process mirror. No kind lives in the manifest -
    /// the store row is the single source of truth (b6 rev 1).
    fn kind(&self) -> blazar_core::engine_kind::EngineKind;

    /// Build the argv (without the binary) for one model instance.
    fn build_argv(
        &self,
        model: &blazar_core::ModelRow,
        profile: &Profile,
        endpoint: &Endpoint,
    ) -> Vec<String>;

    /// Spawn a child for the compiled argv. Implementations own process
    /// group setup and log piping. `spawn_env` is per-spawn env applied
    /// AFTER `engine_env` (same key = spawn wins, logged): the supervisor
    /// uses it to pin sharded children to specific GPUs; every ordinary
    /// spawn passes an empty slice and gets a byte-identical child env.
    async fn spawn(
        &self,
        argv: &[String],
        endpoint: &Endpoint,
        spawn_env: &[(String, String)],
    ) -> Result<ChildHandle>;

    /// Poll the child's /health until {"status":"ok"} or timeout.
    async fn health_check(&self, endpoint: &Endpoint, timeout: std::time::Duration) -> Result<()>;

    /// Devices the SERVING child context can see (`--list-devices` run
    /// exactly as a serving spawn would). `Ok(None)` = engine build has
    /// no `--list-devices` or listing failed - callers skip validation.
    async fn enumerate_devices(&self) -> Result<Option<Vec<crate::engine::manifest::DeviceDesc>>> {
        Ok(None)
    }
}

/// llama.cpp llama-server engine.
pub struct LlamaCppEngine {
    pub manifest: crate::engine::manifest::Manifest,
    /// HTTP client for health polls (children are loopback).
    http: reqwest::Client,
    /// Extra env injected into children (tests: STUB_* knobs).
    pub child_env: Vec<(String, String)>,
}

impl LlamaCppEngine {
    #[must_use]
    pub fn new(manifest: crate::engine::manifest::Manifest) -> Self {
        Self::with_env(manifest, Vec::new())
    }

    /// `env` pairs apply to every spawned child (config `engine_env`).
    #[must_use]
    pub fn with_env(
        manifest: crate::engine::manifest::Manifest,
        env: Vec<(String, String)>,
    ) -> Self {
        blazar_core::tls::ensure_tls_provider();
        let http = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(2))
            .build()
            .expect("health client");
        Self {
            manifest,
            http,
            child_env: env,
        }
    }
}

#[async_trait]
impl Engine for LlamaCppEngine {
    fn kind(&self) -> blazar_core::engine_kind::EngineKind {
        blazar_core::engine_kind::EngineKind::LlamaCpp
    }

    fn capabilities(&self) -> &crate::engine::manifest::Manifest {
        &self.manifest
    }

    fn build_argv(
        &self,
        _model: &blazar_core::ModelRow,
        profile: &Profile,
        endpoint: &Endpoint,
    ) -> Vec<String> {
        // The profile already carries the full argv for this endpoint
        // (it was compiled with the endpoint baked in).
        let _ = endpoint;
        profile.argv.clone()
    }

    async fn spawn(
        &self,
        argv: &[String],
        endpoint: &Endpoint,
        spawn_env: &[(String, String)],
    ) -> Result<ChildHandle> {
        // Preflight --rpc: upstream llama-server connects RPC backends
        // EAGERLY at argv-parse and SIGABRTs on a dead endpoint
        // (ggml-rpc.cpp rpc_dispatcher::start), which crash-loops the
        // child into 502s. Refuse the spawn with a teaching error naming
        // the dead endpoint(s) instead - the engine binary itself is
        // healthy, so this returns before any child exists (no
        // crash-loop, no engine rollback).
        let dead = probe_rpc_endpoints(argv).await;
        if !dead.is_empty() {
            return Err(anyhow::Error::new(RpcEndpointsUnreachable { dead }));
        }
        spawn_child(
            &self.manifest.server_path,
            argv,
            endpoint,
            &self.child_env,
            spawn_env,
        )
    }

    async fn enumerate_devices(&self) -> Result<Option<Vec<crate::engine::manifest::DeviceDesc>>> {
        if !self.manifest.flags.iter().any(|f| f == "--list-devices") {
            return Ok(None);
        }
        let mut cmd = tokio::process::Command::new(&self.manifest.server_path);
        cmd.arg("--list-devices")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null());
        for (k, v) in &self.child_env {
            cmd.env(k, v);
        }
        let listed = tokio::time::timeout(std::time::Duration::from_secs(10), cmd.output()).await;
        match listed {
            Ok(Ok(out)) => {
                let text = String::from_utf8_lossy(&out.stdout).to_string();
                let devs = crate::engine::manifest::parse_devices(&text);
                if devs.is_empty() {
                    Ok(None)
                } else {
                    Ok(Some(devs))
                }
            }
            // Listing failure must never block serving: skip validation.
            Ok(Err(_)) | Err(_) => Ok(None),
        }
    }

    async fn health_check(&self, endpoint: &Endpoint, timeout: std::time::Duration) -> Result<()> {
        // TCP probes ride the shared pool client; unix probes use an
        // ephemeral client pinned to the socket (probes run once per
        // spawn - no pool to warm) with a placeholder host the
        // connector ignores.
        let (client, url) = match endpoint {
            Endpoint::Tcp { host, port } => (self.http.clone(), format!("http://{host}:{port}")),
            Endpoint::Unix { socket } => {
                (crate::uds::client(socket), "http://localhost".to_string())
            }
        };
        let deadline = tokio::time::Instant::now() + timeout;
        let started = std::time::Instant::now();
        // Adaptive poll: fast at first (the child usually turns healthy
        // within a few hundred ms of its socket opening), backing off to
        // the steady 150ms cadence for long loads. Cuts the average
        // post-ready overshoot from ~75ms to ~12ms on cold first token.
        let mut poll = std::time::Duration::from_millis(25);
        loop {
            match client.get(format!("{url}/health")).send().await {
                Ok(resp) if resp.status().is_success() => {
                    let body: serde_json::Value = resp.json().await.unwrap_or_default();
                    if body["status"] == "ok" {
                        tracing::debug!("engine healthy at {url} after {:?}", started.elapsed());
                        return Ok(());
                    }
                }
                _ => {}
            }
            if tokio::time::Instant::now() >= deadline {
                return Err(anyhow!(
                    "engine at {url} did not become healthy within {timeout:?} (model_load_timeout)"
                ));
            }
            tokio::time::sleep(poll).await;
            poll = std::cmp::min(poll.mul_f64(1.6), std::time::Duration::from_millis(150));
        }
    }
}

/// How long each `--rpc` endpoint preflight probe may take. Probes run
/// in parallel; a live loopback/LAN worker answers in well under a
/// second, while a dead host with dropped SYNs burns the full budget
/// once - still cheaper than the child SIGABRT loop it prevents.
const RPC_PROBE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(2);

/// Preflight every `--rpc` endpoint in the FINAL child argv (all
/// occurrences - config knob, model overlay and `extra_args` can each
/// add one): upstream's eager connect would SIGABRT the child at
/// argv-parse. Returns the offending entries (`host:port (reason)`),
/// empty when every endpoint answered or no `--rpc` flag is present.
///
/// Typed spawn refusal for the same preflight: rides `anyhow` up to the
/// supervisor, which downcasts it into
/// `SupervisionError::RpcEndpointsUnreachable` (a 503-class teaching
/// refusal) instead of the generic 500 `Internal` lane.
#[derive(Debug, thiserror::Error)]
#[error(
    "--rpc endpoint(s) unreachable: {} - llama-server aborts at startup \
     when an RPC backend is down; start the RPC worker(s) or fix \
     `rpc_servers` in the config",
    self.dead.join(", ")
)]
pub struct RpcEndpointsUnreachable {
    /// Offending `host:port (reason)` entries, verbatim from the probe.
    pub dead: Vec<String>,
}

async fn probe_rpc_endpoints(argv: &[String]) -> Vec<String> {
    let targets: Vec<String> = argv
        .windows(2)
        .filter(|w| w[0] == "--rpc")
        .flat_map(|w| w[1].split(','))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();
    probe_rpc_targets(&targets).await
}

/// TCP-probe raw `host:port` RPC worker targets in parallel (2s
/// budget each - see [`RPC_PROBE_TIMEOUT`]). Shared by the spawn
/// preflight (argv form above) and CLI-side diagnostics such as
/// `blazar doctor`'s fleet check. Returns the offending entries
/// (`host:port (reason)`), empty when every target answered.
pub async fn probe_rpc_targets(targets: &[String]) -> Vec<String> {
    let probes = targets.iter().map(|target| async move {
        let (host, port) = match target.rsplit_once(':') {
            Some((h, p)) if !h.is_empty() => match p.parse::<u16>() {
                Ok(p) => (h.to_string(), p),
                Err(_) => return Some(format!("{target} (malformed port)")),
            },
            _ => return Some(format!("{target} (malformed host:port)")),
        };
        let connected = tokio::time::timeout(
            RPC_PROBE_TIMEOUT,
            tokio::net::TcpStream::connect((host.as_str(), port)),
        )
        .await;
        if matches!(connected, Ok(Ok(_))) {
            None
        } else {
            Some(format!("{target} (unreachable)"))
        }
    });
    futures::future::join_all(probes)
        .await
        .into_iter()
        .flatten()
        .collect()
}

/// Anchor directory for engine children. Upstream binaries resolve
/// relative paths against the inherited cwd (sd.cpp's video handler walks
/// "./" directories); a service daemon started at `/` sends those walks
/// into /run symlink loops (`Too many levels of symbolic links`). Seating
/// every child in its engine's install dir keeps relative lookups inside
/// blazar-owned territory. Bare binary names (no directory component)
/// keep the inherited cwd - same behavior as before this anchor existed.
fn child_cwd(server_path: &str) -> Option<std::path::PathBuf> {
    std::path::Path::new(server_path)
        .parent()
        .filter(|p| !p.as_os_str().is_empty() && p.as_os_str() != ".")
        .map(std::path::Path::to_path_buf)
}

/// Shared child-process mechanics for every engine kind: null stdin,
/// piped stdio into tracing + the log tail, kill-on-drop, own process
/// group (acquired = released by construction). `spawn_env`
/// applies AFTER `child_env` - a same-key override is logged, never a
/// silent clobber.
fn spawn_child(
    server_path: &str,
    argv: &[String],
    endpoint: &Endpoint,
    child_env: &[(String, String)],
    spawn_env: &[(String, String)],
) -> Result<ChildHandle> {
    let mut cmd = std::process::Command::new(server_path);
    cmd.args(argv)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    if let Some(dir) = child_cwd(server_path) {
        cmd.current_dir(dir);
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt as _;
        // Own process group: Ctrl-C on the daemon never reaches the
        // child. Termination is single-pid by design (terminate()
        // signals only this pid; never a group signal).
        cmd.process_group(0);
        // Kernel lifetime tie: if the owning PROCESS dies without
        // teardown (crash, SIGKILL, terminal-scope death), the child
        // gets SIGTERM from the kernel. kill_on_drop only covers
        // runtime teardown inside a still-living process.
        crate::probe::parent_death_tie(&mut cmd);
    }
    for (k, v) in child_env {
        cmd.env(k, v);
    }
    for (k, v) in spawn_env {
        if child_env.iter().any(|(ck, _)| ck == k) {
            tracing::warn!("spawn env {k} overrides the engine_env value for this child");
        }
        cmd.env(k, v);
    }
    let mut cmd = tokio::process::Command::from(cmd);
    // Runtime teardown in a live process (tests, graceful shutdown)
    // still drops the child.
    cmd.kill_on_drop(true);
    // Inline the io source (ENOENT/EACCES...) into the context: callers
    // that render only `Display` - the gateway's 500 body - would
    // otherwise show a bare `spawn <path>` with no reason for it.
    let mut child = cmd.spawn().map_err(|e| {
        anyhow!(
            "spawn {server_path}: {e} - engine binary missing or not executable; \
                 re-rooted engines adopt the live data dir, so this usually means \
                 `blazar engine update` is needed"
        )
    })?;

    // Pipe child logs into tracing; the shared tail keeps the last lines
    // around for death diagnostics.
    let tail = new_tail();
    let child_id = crate::degrades::endpoint_id(endpoint);
    if let Some(stdout) = child.stdout.take() {
        let t = tail.clone();
        let id = child_id.clone();
        tokio::spawn(pipe_logs(stdout, "stdout", t, id));
    }
    if let Some(stderr) = child.stderr.take() {
        let t = tail.clone();
        tokio::spawn(pipe_logs(stderr, "stderr", t, child_id));
    }
    Ok(ChildHandle::with_tail(endpoint.clone(), child, tail))
}

/// mistral.rs engine (`mistralrs serve`). Dialect differences from
/// llama.cpp that shaped this impl (verified against mistral.rs docs):
/// - no `--list-devices` equivalent (device enumeration unavailable)
/// - `/health` answers 200 as soon as HTTP is up, BEFORE the model is
///   served - readiness MUST come from `/v1/models` (per-model status
///   "loaded")
/// - child binds `0.0.0.0` by default and has NO auth; Blazar forces
///   `--host 127.0.0.1` and the gateway stays the only public face
/// - no unix-socket transport: endpoints are always TCP.
pub struct MistralRsEngine {
    pub manifest: crate::engine::manifest::Manifest,
    /// HTTP client for health polls (children are loopback).
    http: reqwest::Client,
    /// Extra env injected into children (config `engine_env`).
    pub child_env: Vec<(String, String)>,
    /// Per-model staging roots (`<run_dir>/mistralrs-staging`). mistralrs
    /// discovers projectors/draft GGUFs by scanning the model file's
    /// whole directory; Blazar's flat shared models dir would feed it
    /// every OTHER model's projector (observed live: a stray mmproj
    /// force-fed a multimodal load that crashed on qwen2). Staging gives
    /// each child a directory containing only its own files. `None` =
    /// no staging (argv uses raw store paths; unit-test convenience).
    staging_root: Option<std::path::PathBuf>,
}

impl MistralRsEngine {
    #[must_use]
    pub fn new(manifest: crate::engine::manifest::Manifest) -> Self {
        Self::with_env(manifest, Vec::new())
    }

    /// `env` pairs apply to every spawned child (config `engine_env`).
    #[must_use]
    pub fn with_env(
        manifest: crate::engine::manifest::Manifest,
        env: Vec<(String, String)>,
    ) -> Self {
        Self::with_staging(manifest, env, None)
    }

    /// Production constructor: `staging_root` is
    /// `<run_dir>/mistralrs-staging`.
    #[must_use]
    pub fn with_staging(
        manifest: crate::engine::manifest::Manifest,
        env: Vec<(String, String)>,
        staging_root: Option<std::path::PathBuf>,
    ) -> Self {
        blazar_core::tls::ensure_tls_provider();
        let http = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(2))
            .build()
            .expect("health client");
        Self {
            manifest,
            http,
            child_env: env,
            staging_root,
        }
    }

    /// Build the per-model view directory (symlink farm): the model's
    /// shard set plus its own projector, nothing else. Returns
    /// (`view_dir`, `staged_mmproj`); falls back to raw paths on any fs
    /// error by returning the un-staged originals.
    fn stage_model_view(
        &self,
        model: &blazar_core::ModelRow,
    ) -> (std::path::PathBuf, Option<std::path::PathBuf>) {
        let raw_mmproj = model.mmproj_path.as_deref().map(std::path::PathBuf::from);
        // HF-style directory rows (safetensors trees) serve from their raw
        // location: the shard-view farm below stages only *.gguf siblings,
        // so a directory row would produce an empty view and hand the
        // engine a nonexistent path.
        if std::path::Path::new(&model.path).is_dir() {
            return (std::path::PathBuf::from(&model.path), raw_mmproj);
        }
        let Some(root) = self.staging_root.as_deref() else {
            return (std::path::PathBuf::from(&model.path), raw_mmproj);
        };
        let Some(file_name) = std::path::Path::new(&model.path)
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
        else {
            return (std::path::PathBuf::from(&model.path), raw_mmproj);
        };
        let view = root.join(sanitize_dir_name(&model.name));
        let Some(src_dir) = std::path::Path::new(&model.path).parent() else {
            return (std::path::PathBuf::from(&model.path), raw_mmproj);
        };
        // Rebuild from scratch each spawn: replicas race benignly (same
        // content) and deleted source files cannot linger as stale links.
        if std::fs::remove_dir_all(&view).is_ok() || !view.exists() {
            if std::fs::create_dir_all(&view).is_err() {
                return (std::path::PathBuf::from(&model.path), raw_mmproj);
            }
        } else {
            return (std::path::PathBuf::from(&model.path), raw_mmproj);
        }
        let base = split_shard_base(&file_name);
        let mut staged_mmproj = None;
        let Ok(entries) = std::fs::read_dir(src_dir) else {
            return (std::path::PathBuf::from(&model.path), raw_mmproj);
        };
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if !shard_of(&name, &base) {
                continue;
            }
            if link_entry(&entry.path(), &view.join(&name)).is_err() {
                return (std::path::PathBuf::from(&model.path), raw_mmproj);
            }
        }
        if let Some(mm) = raw_mmproj.as_deref() {
            let Some(mm_name) = mm.file_name().map(|n| n.to_string_lossy().into_owned()) else {
                return (view, None);
            };
            let target = view.join(mm_name);
            if link_entry(mm, &target).is_ok() {
                staged_mmproj = Some(target);
            }
        }
        (view.join(&file_name), staged_mmproj)
    }
}

/// Filesystem link for staging: symlink on unix; Windows falls back
/// hardlink -> copy (symlinks need privileges there).
fn link_entry(src: &std::path::Path, dst: &std::path::Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(src, dst)
    }
    #[cfg(windows)]
    {
        let _ = std::fs::remove_file(dst);
        if std::fs::hard_link(src, dst).is_ok() {
            return Ok(());
        }
        std::fs::copy(src, dst).map(|_| ())
    }
}

/// Directory-safe model name (store names are unique per model).
fn sanitize_dir_name(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '.' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// Strip a split-GGUF `-00001-of-00002` suffix from a file stem so the
/// whole shard set shares one base (`x-00001-of-00003.gguf` ->
/// `x`). Non-split names pass through unchanged.
fn split_shard_base(file_name: &str) -> String {
    let stem = file_name.strip_suffix(".gguf").unwrap_or(file_name);
    let Some(of) = stem.rfind("-of-") else {
        return stem.to_string();
    };
    let (head, total) = (&stem[..of], &stem[of + 4..]);
    let is_digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    if !is_digits(total) {
        return stem.to_string();
    }
    if let Some(dash) = head.rfind('-')
        && is_digits(&head[dash + 1..])
    {
        return head[..dash].to_string();
    }
    stem.to_string()
}

/// Is `name` part of the shard set identified by `base`? Matches the
/// exact single file, or `<base>-<N>-of-<M>.gguf` siblings.
fn shard_of(name: &str, base: &str) -> bool {
    let stem = name.strip_suffix(".gguf").unwrap_or(name);
    if stem == base {
        return true;
    }
    stem.strip_prefix(&format!("{base}-")).is_some_and(|tail| {
        if let Some(of) = tail.find("-of-") {
            let (idx, total) = (&tail[..of], &tail[of + 4..]);
            !idx.is_empty()
                && idx.bytes().all(|b| b.is_ascii_digit())
                && !total.is_empty()
                && total.bytes().all(|b| b.is_ascii_digit())
        } else {
            false
        }
    })
}

/// Paged-execution step ceiling for the mistral.rs lane, scaled by the
/// card's VRAM: v0.9.5's executor reserves activation memory for the
/// FULL `--max-num-batched-tokens` x `--max-seqs` envelope up front, so
/// an unscaled envelope starves KV on small cards (live receipt
/// 2026-10-21: 16kx32 reserved ~2178 MiB and a 512 MiB explicit
/// `--kv-cache` still failed fit on 8 GB, while the engine's 4096-class
/// defaults served the same model). An explicit `--kv-cache` pin
/// (upstream #2502 workaround) tightens even big cards by one rung:
/// the pin buys KV with the same activation headroom.
fn paged_step_ceiling(step: u32, profile: &Profile) -> u32 {
    let kv_pinned = profile.argv.iter().any(|a| a == "--kv-cache");
    match profile.vram_mib {
        // No hardware in hand (no GPU detected): keep the legacy
        // envelope rather than guessing.
        0 => step,
        v if v >= 20_000 && !kv_pinned => step,
        v if v >= 12_000 => step.min(8_192),
        _ => step.min(4_096),
    }
}

/// Paged-execution sequence ceiling, same scaling rationale as
/// [`paged_step_ceiling`]: slots multiply the reserved activation
/// envelope.
fn paged_seqs_ceiling(seqs: u32, profile: &Profile) -> u32 {
    match profile.vram_mib {
        0 => seqs,
        v if v >= 12_000 => seqs,
        _ => seqs.min(16),
    }
}

/// A repo id the Hub would resolve: exactly one `org/name` slash pair,
/// plain identifier characters, no scheme/path/colon junk. Pull records
/// local imports and sidecar-adopted rows with filesystem paths or
/// placeholder repos - those must NOT become `--tok-model-id` values
/// (the child would 404 the Hub on boot).
#[must_use]
fn plausible_hf_repo_id(repo: &str) -> Option<String> {
    let mut parts = repo.split('/');
    let org = parts.next().unwrap_or_default();
    let name = parts.next().unwrap_or_default();
    if parts.next().is_some() || org.is_empty() || name.is_empty() {
        return None;
    }
    let plain = |s: &str| {
        !s.starts_with('.')
            && s.chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
    };
    (plain(org) && plain(name)).then(|| repo.to_string())
}

/// Translate a compiled llama.cpp-style profile into `mistralrs serve`
/// argv. Only the knobs with a clean semantic mapping carry over
/// (model file, port, ctx, parallelism, mmproj); llama.cpp-only tuning
/// flags are intentionally dropped, not approximated.
#[must_use]
pub fn mistralrs_argv(
    model: &blazar_core::ModelRow,
    profile: &Profile,
    endpoint: &Endpoint,
    flags: &std::collections::BTreeSet<String>,
) -> Vec<String> {
    let port = match endpoint {
        Endpoint::Tcp { port, .. } => *port,
        // Supervisor rejects unix endpoints for mistralrs engines before
        // argv assembly; a placeholder here cannot produce a valid child.
        Endpoint::Unix { .. } => 0,
    };
    // mistral.rs dialect: GGUF rows ride `-f` (the filename suffix selects
    // GGUF/GGML); HF-style safetensors directories ride `-m/--model-id`,
    // which accepts a local model directory (v0.9.3 `serve --help`:
    // "Hugging Face model ID or local model directory"). A directory under
    // `-f` aborts the child: "Cannot infer model format from
    // `--quantized-file`".
    let is_hf_dir = std::path::Path::new(&model.path).is_dir();
    let mut argv = vec![
        "serve".to_string(),
        if is_hf_dir { "-m" } else { "-f" }.to_string(),
        model.path.clone(),
        // Forced loopback: the child is unauthenticated by design; the
        // gateway is the only public face (binding revision 3).
        "--host".to_string(),
        "127.0.0.1".to_string(),
        "--port".to_string(),
        port.to_string(),
        "--no-ui".to_string(),
    ];
    // `--max-model-len` is a GGUF-loader knob in mistral.rs (v0.9.3): the
    // HF/safetensors loader aborts with "max_model_len=N is not supported
    // by this model loader" and serves the model's native context from
    // config.json instead. Only GGUF rows carry the flag.
    if profile.ctx > 0 && !is_hf_dir && flags.contains("--max-model-len") {
        argv.push("--max-model-len".into());
        argv.push(profile.ctx.to_string());
    }
    // mistral.rs's paged-attention scheduler processes at most
    // `--max-num-batched-tokens` tokens per step and defaults to 4096:
    // any prompt longer than that dies as an HTTP 200 with an empty
    // choices array and `error: service_unavailable` (live-proven on
    // v0.9.3 - a real-world ~4.3k-token system prompt tripped it). Raise the
    // step to the serving context so prefill is never chunk-starved,
    // scaled by the card: v0.9.5's paged executor reserves activation
    // memory for the FULL envelope, and a 16kx32 envelope reserved
    // ~2178 MiB, starving KV until even a 512 MiB explicit --kv-cache
    // failed fit on an 8 GB card (live receipt, 2026-10-21) while the
    // engine's own 4096-class defaults served the same model fine.
    if profile.ctx > 0 && flags.contains("--max-num-batched-tokens") {
        argv.push("--max-num-batched-tokens".into());
        argv.push(paged_step_ceiling(profile.ctx.max(4096), profile).to_string());
    }
    // Parallelism: mine the compiled llama.cpp argv for `-np N` /
    // `--parallel=N` (the profile's slot count), ceilinged by the same
    // envelope math.
    let np = profile
        .argv
        .windows(2)
        .find(|w| w[0] == "-np")
        .and_then(|w| w[1].parse::<u32>().ok())
        .or_else(|| {
            profile.argv.iter().find_map(|a| {
                a.strip_prefix("--parallel=")
                    .and_then(|v| v.parse::<u32>().ok())
            })
        });
    if let Some(n) = np.filter(|_| flags.contains("--max-seqs")) {
        argv.push("--max-seqs".into());
        argv.push(paged_seqs_ceiling(n, profile).to_string());
    }
    if let Some(mm) = model.mmproj_path.as_deref()
        && flags.contains("--mmproj")
    {
        argv.push("--mmproj".into());
        argv.push(mm.to_string());
    }
    // `--tok-model-id` precedence, strongest provenance first:
    // 1. the GGUF's own `general.*` metadata (the file's embedded
    //    identity - authoritative for repackaged multimodal GGUFs,
    //    live-proven on v0.9.4; overrides a stale user pin, matching
    //    the pinned contract in tests/mistralrs.rs);
    // 2. an explicit user extra_args pin (deliberate intent - wins
    //    over every guess);
    // 3. `row.repo` for text GGUFs (pull-time record; plausible-HF-id
    //    gate below refuses registry/local-path junk). Auto-fills the
    //    SWA/tokenizer refusal class without forcing the escape hatch.
    // Un-derivable files emit nothing and keep the engine's teaching
    // error.
    if !is_hf_dir && flags.contains("--tok-model-id") {
        let from_metadata = model
            .mmproj_path
            .is_some()
            .then(|| {
                blazar_core::gguf::read_metadata_file(std::path::Path::new(&model.path))
                    .ok()
                    .and_then(|meta| meta.hf_base_model_id())
            })
            .flatten();
        let derived = from_metadata.or_else(|| {
            (!profile.argv.contains(&"--tok-model-id".to_string()))
                .then(|| plausible_hf_repo_id(&model.repo))
                .flatten()
        });
        if let Some(id) = derived {
            argv.push("--tok-model-id".into());
            argv.push(id);
        }
    }
    // Engine-tuning passthrough: the mistral.rs profile dialect emits
    // tuning flags (pa-memory-fraction, paged-attn, scheduler/MTP/
    // vision/LoRA knobs, --lora pairs); forward them verbatim when the
    // binary advertises them. The profile compiler already warned when
    // the engine lacks one.
    for w in profile.argv.windows(2) {
        if (w[0] == "--pa-memory-fraction" && flags.contains("--pa-memory-fraction"))
            || (w[0] == "--paged-attn" && flags.contains("--paged-attn"))
        {
            argv.push(w[0].clone());
            argv.push(w[1].clone());
        }
    }
    mistralrs_tuning_passthrough(&profile.argv, flags, &mut argv);
    // User extra_args ride profile.argv after compile-time strict
    // validation (manifest-gated, reserved-flag refusal). Forward them
    // verbatim here, skipping every token this argv builder already
    // emitted - where the builder fired (ctx-scaled --max-model-len,
    // the derived multimodal --tok-model-id, the tuning passthrough)
    // its value wins. An owned flag the builder did NOT emit is
    // exactly the user escape hatch: a text GGUF cannot encode whether
    // sliding-window attention is required, the mistral.rs loader
    // demands `--tok-model-id <hf-repo>` for it, and dropping the
    // user's pair would strand an override compile-time validation
    // already accepted. The manifest check below stays as
    // belt-and-braces against stale profiles.
    let emitted: std::collections::HashSet<String> = argv
        .iter()
        .filter(|t| t.starts_with('-'))
        .cloned()
        .collect();
    for (i, tok) in profile.argv.iter().enumerate() {
        let t = tok.as_str();
        if !t.starts_with('-')
            || t.starts_with("--parallel=")
            || emitted.contains(t)
            || blazar_core::profile::MISTRALRS_TUNING_BOOL_FLAGS.contains(&t)
            || blazar_core::profile::MISTRALRS_TUNING_VALUE_FLAGS.contains(&t)
        {
            continue;
        }
        if flags.contains(t) {
            argv.push(t.to_string());
            if let Some(v) = profile.argv.get(i + 1)
                && !v.starts_with('-')
            {
                argv.push(v.clone());
            }
        }
    }
    argv
}

/// Forward the dialect's tuning tokens from the compiled profile argv
/// into the child argv, manifest-gated per flag. Pair flags carry a
/// value token; bool flags stand alone. The flag lists live in
/// blazar-core next to `compile_mistralrs` - one source of truth.
fn mistralrs_tuning_passthrough(
    dialect: &[String],
    flags: &std::collections::BTreeSet<String>,
    out: &mut Vec<String>,
) {
    use blazar_core::profile::{MISTRALRS_TUNING_BOOL_FLAGS, MISTRALRS_TUNING_VALUE_FLAGS};
    let mut i = 0;
    while i < dialect.len() {
        let tok = dialect[i].as_str();
        if MISTRALRS_TUNING_BOOL_FLAGS.contains(&tok) {
            if flags.contains(tok) {
                out.push(tok.to_string());
            }
            i += 1;
        } else if MISTRALRS_TUNING_VALUE_FLAGS.contains(&tok) && i + 1 < dialect.len() {
            if flags.contains(tok) {
                out.push(tok.to_string());
                out.push(dialect[i + 1].clone());
            }
            i += 2;
        } else {
            i += 1;
        }
    }
}

#[async_trait]
impl Engine for MistralRsEngine {
    fn kind(&self) -> blazar_core::engine_kind::EngineKind {
        blazar_core::engine_kind::EngineKind::MistralRs
    }

    fn capabilities(&self) -> &crate::engine::manifest::Manifest {
        &self.manifest
    }

    fn build_argv(
        &self,
        model: &blazar_core::ModelRow,
        profile: &Profile,
        endpoint: &Endpoint,
    ) -> Vec<String> {
        let (staged_path, staged_mmproj) = self.stage_model_view(model);
        let mut staged = model.clone();
        staged.path = staged_path.to_string_lossy().into_owned();
        staged.mmproj_path = staged_mmproj.map(|p| p.to_string_lossy().into_owned());
        mistralrs_argv(&staged, profile, endpoint, &self.manifest.flags)
    }

    async fn spawn(
        &self,
        argv: &[String],
        endpoint: &Endpoint,
        spawn_env: &[(String, String)],
    ) -> Result<ChildHandle> {
        if matches!(endpoint, Endpoint::Unix { .. }) {
            return Err(anyhow!(
                "mistralrs engines have no unix-socket transport; set \
                 child_transport = \"tcp\" in the blazar config"
            ));
        }
        spawn_child(
            &self.manifest.server_path,
            argv,
            endpoint,
            &self.child_env,
            spawn_env,
        )
    }

    async fn health_check(&self, endpoint: &Endpoint, timeout: std::time::Duration) -> Result<()> {
        let Endpoint::Tcp { host, port } = endpoint else {
            return Err(anyhow!("mistralrs engines require a TCP endpoint"));
        };
        let url = format!("http://{host}:{port}");
        let deadline = tokio::time::Instant::now() + timeout;
        let started = std::time::Instant::now();
        // Adaptive poll, mirroring the llamacpp health lane: fast first
        // probes, back off to 150ms steady state.
        let mut poll = std::time::Duration::from_millis(25);
        loop {
            if let Ok(resp) = self.http.get(format!("{url}/v1/models")).send().await
                && resp.status().is_success()
            {
                let body: serde_json::Value = resp.json().await.unwrap_or_default();
                // mistralrs reports per-model status; "loaded" is the
                // serving-ready state. Some builds omit the field -
                // treat a listed model as loaded then.
                let loaded = body["data"].as_array().is_some_and(|models| {
                    models
                        .iter()
                        .any(|m| m["status"].as_str().unwrap_or("loaded") == "loaded")
                });
                if loaded {
                    tracing::debug!("mistralrs healthy at {url} after {:?}", started.elapsed());
                    return Ok(());
                }
            }
            if tokio::time::Instant::now() >= deadline {
                return Err(anyhow!(
                    "mistralrs at {url} did not report a loaded model on /v1/models \
                     within {timeout:?} (model_load_timeout)"
                ));
            }
            tokio::time::sleep(poll).await;
            poll = std::cmp::min(poll.mul_f64(1.6), std::time::Duration::from_millis(150));
        }
    }
}

/// sd.cpp engine (`sd-server` from leejet/stable-diffusion.cpp). Dialect
/// differences that shaped this impl (verified against
/// stable-diffusion.cpp master-890-74988b2):
/// - the server refuses to boot without model arguments (`model_path/
///   diffusion_model` required) and binds its port only after the model
///   set loads - connection-refused during a health poll is the normal
///   loading phase, not a crash signal.
/// - no `/health` route (404): readiness is `GET /v1/models` answering
///   200 with an OpenAI-shaped `{"data":[...]}` body (a single synthetic
///   `sd-cpp-local` entry), and `POST /v1/images/generations` speaks the
///   `OpenAI` images dialect (`{"created", "data":[{"b64_json"}],
///   "output_format":"png"}`) with only `prompt` required.
/// - `--list-devices` prints `NAME<TAB>description` lines (no MiB), a
///   different shape from llama's - parsed by `parse_sd_devices`.
/// - release binaries carry RUNPATH `$ORIGIN` (verified via readelf),
///   so sibling `libggml*.so` resolve with no env wiring.
/// - no unix-socket transport: `--listen-ip`/`--listen-port` only.
pub struct SdCppEngine {
    pub manifest: crate::engine::manifest::Manifest,
    /// HTTP client for health polls (children are loopback).
    http: reqwest::Client,
    /// Extra env injected into children (config `engine_env`).
    pub child_env: Vec<(String, String)>,
}

impl SdCppEngine {
    #[must_use]
    pub fn new(manifest: crate::engine::manifest::Manifest) -> Self {
        Self::with_env(manifest, Vec::new())
    }

    #[must_use]
    pub fn with_env(
        manifest: crate::engine::manifest::Manifest,
        env: Vec<(String, String)>,
    ) -> Self {
        blazar_core::tls::ensure_tls_provider();
        let http = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(2))
            .build()
            .expect("health client");
        Self {
            manifest,
            http,
            child_env: env,
        }
    }

    fn base_url(endpoint: &Endpoint) -> String {
        match endpoint {
            Endpoint::Tcp { host, port } => format!("http://{host}:{port}"),
            Endpoint::Unix { .. } => String::new(),
        }
    }
}

#[async_trait]
impl Engine for SdCppEngine {
    fn kind(&self) -> blazar_core::engine_kind::EngineKind {
        blazar_core::engine_kind::EngineKind::SdCpp
    }

    fn capabilities(&self) -> &crate::engine::manifest::Manifest {
        &self.manifest
    }

    fn build_argv(
        &self,
        _model: &blazar_core::ModelRow,
        profile: &Profile,
        endpoint: &Endpoint,
    ) -> Vec<String> {
        let _ = endpoint;
        profile.argv.clone()
    }

    async fn spawn(
        &self,
        argv: &[String],
        endpoint: &Endpoint,
        spawn_env: &[(String, String)],
    ) -> Result<ChildHandle> {
        if matches!(endpoint, Endpoint::Unix { .. }) {
            return Err(anyhow!(
                "sdcpp engines have no unix-socket transport; set \
                 child_transport = \"tcp\" in the blazar config"
            ));
        }
        spawn_child(
            &self.manifest.server_path,
            argv,
            endpoint,
            &self.child_env,
            spawn_env,
        )
    }

    async fn enumerate_devices(&self) -> Result<Option<Vec<crate::engine::manifest::DeviceDesc>>> {
        if !self.manifest.flags.iter().any(|f| f == "--list-devices") {
            return Ok(None);
        }
        let mut cmd = tokio::process::Command::new(&self.manifest.server_path);
        cmd.arg("--list-devices")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null());
        for (k, v) in &self.child_env {
            cmd.env(k, v);
        }
        let listed = tokio::time::timeout(std::time::Duration::from_secs(10), cmd.output()).await;
        match listed {
            Ok(Ok(out)) => {
                let text = String::from_utf8_lossy(&out.stdout).to_string();
                let devs = crate::engine::manifest::parse_sd_devices(&text);
                if devs.is_empty() {
                    Ok(None)
                } else {
                    Ok(Some(devs))
                }
            }
            // Listing failure must never block serving: skip validation.
            Ok(Err(_)) | Err(_) => Ok(None),
        }
    }

    async fn health_check(&self, endpoint: &Endpoint, timeout: std::time::Duration) -> Result<()> {
        let url = Self::base_url(endpoint);
        if url.is_empty() {
            return Ok(());
        }
        let deadline = tokio::time::Instant::now() + timeout;
        let started = std::time::Instant::now();
        let mut poll = std::time::Duration::from_millis(25);
        loop {
            // sd-server has no /health route (404 - verified against
            // master-890-74988b2); the port binds only after the model set
            // loads, and GET /v1/models answers 200 with an OpenAI-shaped
            // {"data":[...]} once it does. That 200 IS the ready signal.
            match self.http.get(format!("{url}/v1/models")).send().await {
                Ok(resp) if resp.status().is_success() => {
                    let body: serde_json::Value = resp.json().await.unwrap_or_default();
                    if body["data"].as_array().is_some() {
                        tracing::debug!("sdcpp healthy at {url} after {:?}", started.elapsed());
                        return Ok(());
                    }
                }
                _ => {}
            }
            if tokio::time::Instant::now() >= deadline {
                return Err(anyhow!(
                    "sdcpp at {url} did not list models on /v1/models within {timeout:?} \
                     (model_load_timeout)"
                ));
            }
            tokio::time::sleep(poll).await;
            poll = std::cmp::min(poll.mul_f64(1.6), std::time::Duration::from_millis(150));
        }
    }
}

/// sglang engine (`python -m sglang.launch_server` behind an executable
/// shim). Dialect differences that shaped this impl (verified against
/// sglang v0.5.19 `http_server.py` + `server_args.py`):
/// - `/health` and `/health_generate` share one handler: 503 while the
///   server is `Starting`, 200 once serving (generate-backed). Readiness
///   is the STATUS alone - there is no `{"status":"ok"}` body contract.
/// - no `--list-devices` equivalent; device enumeration unavailable.
/// - no unix-socket transport: endpoints are always TCP.
/// - auth exists upstream (`--api-key`): the supervisor's minted
///   per-child secret rides the connection quintet like llamacpp.
pub struct SglangEngine {
    pub manifest: crate::engine::manifest::Manifest,
    /// HTTP client for health polls (children are loopback).
    http: reqwest::Client,
    /// Extra env injected into children (config `engine_env`).
    pub child_env: Vec<(String, String)>,
}

impl SglangEngine {
    #[must_use]
    pub fn new(manifest: crate::engine::manifest::Manifest) -> Self {
        Self::with_env(manifest, Vec::new())
    }

    /// `env` pairs apply to every spawned child (config `engine_env`).
    #[must_use]
    pub fn with_env(
        manifest: crate::engine::manifest::Manifest,
        env: Vec<(String, String)>,
    ) -> Self {
        // 5s, not the 2s the fast lanes use: sglang 0.5.19's default
        // /health is a GENERATE probe (SGLANG_ENABLE_HEALTH_ENDPOINT_
        // GENERATION defaults true, environ.py) that sleeps in 1s steps
        // waiting for a 1-token round trip - ~1.2s idle, >2s under load.
        // A 2s total timeout never completes one 200 and the poll reports
        // a healthy child as dead for the whole model_load_timeout window
        // (seen live: uvicorn access log full of 200s the daemon never
        // received within budget).
        blazar_core::tls::ensure_tls_provider();
        let http = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(5))
            .build()
            .expect("health client");
        Self {
            manifest,
            http,
            child_env: env,
        }
    }
}

/// sglang connection quintet + compiled profile. The profile argv is
/// already `launch_server` grammar (context-length, max-running-requests,
/// mem-fraction-static, ...), so this only PREPENDS what the supervisor
/// owns: model dir, loopback bind, port, public name. The per-child
/// `--api-key` secret is appended by the supervisor's child-auth mint
/// (same as llamacpp) - one choke point, not engine business.
/// Tool-call detector for the sglang lane, derived from the model's
/// architecture rather than upstream's `--tool-call-parser auto`.
///
/// `auto` resolves the detector by sniffing the chat template at server
/// start, but its qwen rule only fires on templates carrying an
/// `enable_thinking` toggle (sglang 0.5.21 `_is_qwen3`) - qwen2-family
/// templates have none, so the resolver disables the parser and the
/// model's `<tool_call>` markers ship as plain prose. The store's arch
/// row already names the family in either spelling (GGUF short form
/// `qwen2`/`qwen3vl`, HF class `Qwen2ForCausalLM`), and each family's
/// marker dialect is stable, so the detector is named here the way
/// upstream's own detection table maps it. Families without an
/// evidenced gap keep `auto` - their vocab-sentinel rules work.
///
/// The detector NAME is upstream's to rename: sglang 1.0 replaced
/// `qwen25` with `qwen` and rejects the old name at argparse, so a
/// hardcoded name kills every spawn on the new build before it
/// serves. Each family lists its spellings newest-first and the one
/// the installed build admits wins (`admitted` = the lane manifest's
/// probed `tool_call_parsers`). Nothing recorded or nothing admitted
/// falls back to `auto`, a choice every sglang version accepts.
fn family_parser_candidates(arch: Option<&str>) -> Option<&'static [&'static str]> {
    let arch = arch?.to_lowercase();
    if arch.starts_with("qwen3") {
        Some(if arch.contains("coder") {
            &["qwen3_coder"]
        } else {
            &["qwen", "qwen3"]
        })
    } else if arch.starts_with("qwen2") {
        Some(&["qwen25", "qwen"])
    } else {
        None
    }
}

fn sglang_tool_call_parser(arch: Option<&str>, admitted: Option<&[String]>) -> &'static str {
    let Some(candidates) = family_parser_candidates(arch) else {
        return "auto";
    };
    let Some(admitted) = admitted else {
        return "auto";
    };
    candidates
        .iter()
        .copied()
        .find(|name| admitted.iter().any(|a| a == name))
        .unwrap_or("auto")
}

#[must_use]
pub fn sglang_argv(
    model: &blazar_core::ModelRow,
    profile: &Profile,
    endpoint: &Endpoint,
    tool_call_parsers: Option<&[String]>,
) -> Vec<String> {
    let port = match endpoint {
        Endpoint::Tcp { port, .. } => *port,
        // Supervisor rejects unix endpoints for sglang engines before
        // argv assembly; a placeholder here cannot produce a valid child.
        Endpoint::Unix { .. } => 0,
    };
    let mut argv = vec![
        "--model-path".to_string(),
        model.path.clone(),
        // Forced loopback: even with the API key set, the child is not
        // the public face - the gateway is (binding revision 3).
        "--host".to_string(),
        "127.0.0.1".to_string(),
        "--port".to_string(),
        port.to_string(),
        // Native tool-call parsing: sglang ships with
        // tool_call_parser = None (verified against the installed
        // 0.5.21 ServerArgs default), which serves a tool-calling
        // model's `<tool_call>` markers as plain prose - the request
        // succeeds, the structured tool_calls never appear. The
        // detector is derived from the arch row because upstream's
        // `auto` template-sniff cannot see qwen2-family templates
        // (see sglang_tool_call_parser), and spelled with a name the
        // installed build admits.
        "--tool-call-parser".to_string(),
        sglang_tool_call_parser(model.arch.as_deref(), tool_call_parsers).to_string(),
        "--served-model-name".to_string(),
        // sglang asserts on ':' (its LoRA model:adapter syntax) before
        // the model loads; the gateway's request-body stamp derives
        // from the same core sanitizer so the pair can never diverge.
        blazar_core::engine_kind::sglang_child_model_name(&model.name),
    ];
    argv.extend(profile.argv.iter().cloned());
    argv
}

/// Locate the venv's bundled pip CUDA libraries (`nvidia/<pkg>/lib`) for a
/// venv-layout engine install (sglang, mlx).
///
/// The engine layout contract puts the interpreter at
/// `<engine-dir>/venv/bin/python` while `server_path` may point at either
/// the generated `<lane>-server` shell wrapper sitting NEXT TO the venv
/// or the interpreter itself - so the venv is found by the layout probe
/// (nearest ancestor owning `venv/bin/python`), never by loose `bin/` +
/// `lib/` matching, which happily mis-roots on host dirs like `~/.local`.
///
/// Why this matters: venv-lane helper processes (sglang schedulers,
/// mlx's `libmlxcuda` extension) link pip-provided CUDA libraries
/// directly; without the venv's nvidia lib dirs on the linker path they
/// die with exit 127 (sglang receipt: "Rank 0 scheduler died during
/// initialization", 2026-09-29; mlx-cuda wheels carry the identical
/// nvidia-cublas/nvrtc/cudnn layout, so the same class applies).
/// Returning the dirs here lets the spawn put them on `LD_LIBRARY_PATH`,
/// which every descendant inherits.
///
/// No-op for non-venv layouts (native engine dirs, out-of-tree bins):
/// the probe finds no venv and the list comes back empty.
fn venv_nvidia_lib_dirs(server_path: &str) -> Vec<std::path::PathBuf> {
    let path = std::path::Path::new(server_path);
    let venv_root = path
        .ancestors()
        .find(|a| a.join("venv").join("bin").join("python").is_file())
        .map(|a| a.join("venv"));
    let Some(venv_root) = venv_root else {
        return Vec::new();
    };
    let mut dirs = Vec::new();
    let Some(lib) = std::fs::read_dir(venv_root.join("lib")).ok() else {
        return dirs;
    };
    for py in lib.flatten() {
        // lib/python3.12/site-packages/nvidia/<pkg>/lib
        let nvidia_dir = py.path().join("site-packages").join("nvidia");
        let Some(packages) = nvidia_dir.read_dir().ok().map(|rd| {
            rd.flatten()
                .filter(|e| e.path().is_dir())
                .map(|e| e.path())
                .collect::<Vec<_>>()
        }) else {
            continue;
        };
        for pkg in packages {
            let lib_dir = pkg.join("lib");
            if lib_dir.is_dir() {
                dirs.push(lib_dir);
            }
        }
    }
    dirs.sort();
    dirs.dedup();
    dirs
}

/// Prepend the venv's pip CUDA lib dirs (see `venv_nvidia_lib_dirs`)
/// onto `LD_LIBRARY_PATH` inside `env`. An explicit user `[engine_env]`
/// `LD_LIBRARY_PATH` keeps its entries - ours prepend so the venv that
/// owns the binary wins for its own libs; a venv-less layout is a
/// no-op. Shared by the venv serving lanes (sglang, vllm) whose helper
/// processes link pip-provided CUDA libraries directly.
fn prepend_venv_cuda_libs(env: &mut Vec<(String, String)>, server_path: &str) {
    const LD_LIB: &str = "LD_LIBRARY_PATH";
    let cuda_dirs = venv_nvidia_lib_dirs(server_path);
    if cuda_dirs.is_empty() {
        return;
    }
    let user_val = env
        .iter()
        .find(|(k, _)| k == LD_LIB)
        .map(|(_, v)| v.clone())
        .or_else(|| std::env::var(LD_LIB).ok())
        .unwrap_or_default();
    let ours: Vec<String> = cuda_dirs
        .iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect();
    let mut entries = ours;
    for part in user_val.split(':') {
        if !part.is_empty() && !entries.iter().any(|e| e == part) {
            entries.push(part.to_string());
        }
    }
    let merged = entries.join(":");
    env.retain(|(k, _)| k != LD_LIB);
    env.push((LD_LIB.to_string(), merged));
}

#[async_trait]
impl Engine for SglangEngine {
    fn kind(&self) -> blazar_core::engine_kind::EngineKind {
        blazar_core::engine_kind::EngineKind::Sglang
    }

    fn capabilities(&self) -> &crate::engine::manifest::Manifest {
        &self.manifest
    }

    fn build_argv(
        &self,
        model: &blazar_core::ModelRow,
        profile: &Profile,
        endpoint: &Endpoint,
    ) -> Vec<String> {
        let admitted = self.manifest.tool_call_parsers.as_deref();
        let arch = model.arch.as_deref();
        if family_parser_candidates(arch).is_some() {
            match admitted {
                None => tracing::info!(
                    tag = %self.manifest.tag,
                    model = %model.name,
                    "sglang parser list not recorded for this build - passing --tool-call-parser auto (blazar engine reprobe {} records it)",
                    self.manifest.tag
                ),
                Some(list) if sglang_tool_call_parser(arch, admitted) == "auto" => {
                    tracing::warn!(
                        tag = %self.manifest.tag,
                        model = %model.name,
                        parsers = list.join(","),
                        "no tool-call parser for this model's family is admitted by this sglang build - passing auto"
                    );
                }
                _ => {}
            }
        }
        sglang_argv(model, profile, endpoint, admitted)
    }

    async fn spawn(
        &self,
        argv: &[String],
        endpoint: &Endpoint,
        spawn_env: &[(String, String)],
    ) -> Result<ChildHandle> {
        if matches!(endpoint, Endpoint::Unix { .. }) {
            return Err(anyhow!(
                "sglang engines have no unix-socket transport; set \
                 child_transport = \"tcp\" in the blazar config"
            ));
        }
        let mut env: Vec<(String, String)> = self.child_env.clone();
        // Provision the venv's pip CUDA libs onto the linker path before
        // spawning: sglang helper processes link libcudart directly (see
        // `venv_nvidia_lib_dirs`) and there is no ambient
        // LD_LIBRARY_PATH carrying the venv layout.
        prepend_venv_cuda_libs(&mut env, &self.manifest.server_path);
        // No --rpc preflight: sglang has no rpc-worker flag surface.
        // spawn_env applies last: a pinned CUDA_VISIBLE_DEVICES pair
        // survives the LD_LIBRARY_PATH surgery above.
        spawn_child(&self.manifest.server_path, argv, endpoint, &env, spawn_env)
    }

    async fn health_check(&self, endpoint: &Endpoint, timeout: std::time::Duration) -> Result<()> {
        let Endpoint::Tcp { host, port } = endpoint else {
            return Err(anyhow!("sglang engines require a TCP endpoint"));
        };
        let url = format!("http://{host}:{port}");
        let deadline = tokio::time::Instant::now() + timeout;
        let started = std::time::Instant::now();
        // Same adaptive poll as the other engines. Readiness = HTTP 200
        // on /health: sglang answers 503 while `Starting` (weights
        // loading, warmup generate) and 200 once it serves - the body is
        // not a contract (v0.5.19 http_server.py:662).
        let mut poll = std::time::Duration::from_millis(25);
        loop {
            if let Ok(resp) = self.http.get(format!("{url}/health")).send().await
                && resp.status().is_success()
            {
                tracing::debug!("sglang healthy at {url} after {:?}", started.elapsed());
                return Ok(());
            }
            if tokio::time::Instant::now() >= deadline {
                return Err(anyhow!(
                    "sglang at {url} did not turn healthy (HTTP 200 on /health) \
                     within {timeout:?} (model_load_timeout)"
                ));
            }
            tokio::time::sleep(poll).await;
            // 1s cap, not the 150ms the fast lanes use: every sglang
            // /health poll costs the child a 1-token generate on the GPU
            // (generate-probe default), so a 150ms hammer queues ~7
            // probes/second against a booting scheduler and self-congests
            // the exact responses the poll is waiting for.
            poll = std::cmp::min(poll.mul_f64(1.6), std::time::Duration::from_secs(1));
        }
    }
}

/// vLLM engine: the `vllm-server` venv shim execs the venv's own `vllm`
/// console script on `serve`, an OpenAI-compatible HTTP server
/// (`PagedAttention`) for HF safetensors directories. Same lane contract
/// as the sglang engine it mirrors, with these verified divergences:
/// - `/health` is a plain readiness endpoint (no generate probe): 200
///   once the model is loaded; connection-refused while uvicorn is
///   still binding.
/// - no unix-socket transport: endpoints are always TCP.
/// - auth exists upstream (`--api-key`): the supervisor's minted
///   per-child secret rides the connection quintet like llamacpp.
/// - no `--list-devices` equivalent; device enumeration unavailable.
pub struct VllmEngine {
    pub manifest: crate::engine::manifest::Manifest,
    /// HTTP client for health polls (children are loopback).
    http: reqwest::Client,
    /// Extra env injected into children (config `engine_env`).
    pub child_env: Vec<(String, String)>,
}

impl VllmEngine {
    #[must_use]
    pub fn new(manifest: crate::engine::manifest::Manifest) -> Self {
        Self::with_env(manifest, Vec::new())
    }

    /// `env` pairs apply to every spawned child (config `engine_env`).
    #[must_use]
    pub fn with_env(
        manifest: crate::engine::manifest::Manifest,
        env: Vec<(String, String)>,
    ) -> Self {
        // 5s like the sglang lane: /health here is plain readiness (no
        // generate probe), but model-load warmup can hold the event
        // loop briefly - the extra budget costs nothing on loopback.
        blazar_core::tls::ensure_tls_provider();
        let http = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(5))
            .build()
            .expect("health client");
        Self {
            manifest,
            http,
            child_env: env,
        }
    }
}

/// vllm connection quintet + compiled profile. The profile argv is
/// already `vllm serve` grammar (max-model-len, gpu-memory-utilization,
/// max-num-seqs, ...), so this only PREPENDS what the supervisor owns:
/// model dir, loopback bind, port, public name. The `serve`
/// subcommand lives in the `vllm-server` shim itself (it execs
/// `vllm serve "$@"`), pinning the lane to serving - the console
/// script's sibling subcommands (chat, complete, bench, ...) are not
/// reachable through this engine. The per-child `--api-key` secret is
/// appended by the supervisor's child-auth mint (same choke point as
/// llamacpp/sglang).
#[must_use]
pub fn vllm_argv(
    model: &blazar_core::ModelRow,
    profile: &Profile,
    endpoint: &Endpoint,
) -> Vec<String> {
    let port = match endpoint {
        Endpoint::Tcp { port, .. } => *port,
        // Supervisor rejects unix endpoints for vllm engines before
        // argv assembly; a placeholder here cannot produce a valid child.
        Endpoint::Unix { .. } => 0,
    };
    let mut argv = vec![
        model.path.clone(),
        // Forced loopback: even with the API key set, the child is not
        // the public face - the gateway is (same policy as sglang).
        "--host".to_string(),
        "127.0.0.1".to_string(),
        "--port".to_string(),
        port.to_string(),
        "--served-model-name".to_string(),
        // vLLM has no ':'-syntax assert like sglang's LoRA path, but the
        // served name must still match the gateway's request-body stamp
        // exactly - both derive from the same core sanitizer, so the
        // pair can never diverge.
        blazar_core::engine_kind::sglang_child_model_name(&model.name),
    ];
    argv.extend(profile.argv.iter().cloned());
    argv
}

#[async_trait]
impl Engine for VllmEngine {
    fn kind(&self) -> blazar_core::engine_kind::EngineKind {
        blazar_core::engine_kind::EngineKind::Vllm
    }

    fn capabilities(&self) -> &crate::engine::manifest::Manifest {
        &self.manifest
    }

    fn build_argv(
        &self,
        model: &blazar_core::ModelRow,
        profile: &Profile,
        endpoint: &Endpoint,
    ) -> Vec<String> {
        vllm_argv(model, profile, endpoint)
    }

    async fn spawn(
        &self,
        argv: &[String],
        endpoint: &Endpoint,
        spawn_env: &[(String, String)],
    ) -> Result<ChildHandle> {
        if matches!(endpoint, Endpoint::Unix { .. }) {
            return Err(anyhow!(
                "vllm engines have no unix-socket transport; set \
                 child_transport = \"tcp\" in the blazar config"
            ));
        }
        // Same venv CUDA-lib provisioning as the sglang lane: vllm's
        // worker processes link the torch wheels' pip-provided CUDA
        // libraries directly (identical nvidia/<pkg>/lib layout).
        let mut env: Vec<(String, String)> = self.child_env.clone();
        prepend_venv_cuda_libs(&mut env, &self.manifest.server_path);
        spawn_child(&self.manifest.server_path, argv, endpoint, &env, spawn_env)
    }

    async fn health_check(&self, endpoint: &Endpoint, timeout: std::time::Duration) -> Result<()> {
        let Endpoint::Tcp { host, port } = endpoint else {
            return Err(anyhow!("vllm engines require a TCP endpoint"));
        };
        let url = format!("http://{host}:{port}");
        let deadline = tokio::time::Instant::now() + timeout;
        let started = std::time::Instant::now();
        // Same adaptive poll as the other engines. Readiness = HTTP 200
        // on /health; connection-refused while uvicorn is still binding
        // and loading weights is expected startup noise, not failure.
        // Unlike sglang, /health costs no GPU work (plain readiness, no
        // generate probe), so the fast-lane 150ms poll cap is safe.
        let mut poll = std::time::Duration::from_millis(25);
        loop {
            if let Ok(resp) = self.http.get(format!("{url}/health")).send().await
                && resp.status().is_success()
            {
                tracing::debug!("vllm healthy at {url} after {:?}", started.elapsed());
                return Ok(());
            }
            if tokio::time::Instant::now() >= deadline {
                return Err(anyhow!(
                    "vllm at {url} did not turn healthy (HTTP 200 on /health) \
                     within {timeout:?} (model_load_timeout)"
                ));
            }
            tokio::time::sleep(poll).await;
            poll = std::cmp::min(poll.mul_f64(1.6), std::time::Duration::from_millis(150));
        }
    }
}

/// mlx-lm engine: the `mlx-server` venv shim execs
/// `python -m mlx_lm.server`, an OpenAI-compatible HTTP server that
/// serves MLX-quant directories (mlx-community layout: safetensors +
/// `config.json` with an `mlx` quantization block). On Linux/NVIDIA the
/// venv carries `mlx-cuda` (CUDA backend wheels); on Apple Silicon the
/// plain `mlx` build - same lane, platform-chosen backend.
pub struct MlxEngine {
    pub manifest: crate::engine::manifest::Manifest,
    /// HTTP client for health polls (children are loopback).
    http: reqwest::Client,
    /// Extra env injected into children (config `engine_env`).
    pub child_env: Vec<(String, String)>,
}

impl MlxEngine {
    #[must_use]
    pub fn new(manifest: crate::engine::manifest::Manifest) -> Self {
        Self::with_env(manifest, Vec::new())
    }

    /// `env` pairs apply to every spawned child (config `engine_env`).
    #[must_use]
    pub fn with_env(
        manifest: crate::engine::manifest::Manifest,
        env: Vec<(String, String)>,
    ) -> Self {
        // Same 5s budget class as sglang: mlx_lm.server is a plain
        // python HTTP server whose /v1/models probe is cheap, but the
        // interpreter itself is torch-class slow to import - a 2s
        // timeout risks eating the first (or only) successful response
        // during boot.
        blazar_core::tls::ensure_tls_provider();
        let http = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(5))
            .build()
            .expect("health client");
        Self {
            manifest,
            http,
            child_env: env,
        }
    }
}

/// mlx connection trio + compiled profile. The profile argv is already
/// `mlx_lm.server` grammar; this prepends what the supervisor owns:
/// model dir, loopback bind, port. The per-child auth secret (when the
/// installed mlx-lm build supports `--api-key` - probed at install) is
/// appended by the supervisor's child-auth mint, same as the other
/// lanes: one choke point, not engine business.
#[must_use]
pub fn mlx_argv(
    model: &blazar_core::ModelRow,
    profile: &Profile,
    endpoint: &Endpoint,
) -> Vec<String> {
    let port = match endpoint {
        Endpoint::Tcp { port, .. } => *port,
        // Supervisor rejects unix endpoints for mlx engines before
        // argv assembly; a placeholder here cannot produce a valid child.
        Endpoint::Unix { .. } => 0,
    };
    let mut argv = vec![
        "--model".to_string(),
        model.path.clone(),
        // Forced loopback: the child is never the public face - the
        // gateway is (binding revision 3), and unlike sglang the mlx-lm
        // server has no built-in API key on every build, so the bind is
        // the load-bearing isolation.
        "--host".to_string(),
        "127.0.0.1".to_string(),
        "--port".to_string(),
        port.to_string(),
    ];
    argv.extend(profile.argv.iter().cloned());
    argv
}

#[async_trait]
impl Engine for MlxEngine {
    fn kind(&self) -> blazar_core::engine_kind::EngineKind {
        blazar_core::engine_kind::EngineKind::Mlx
    }

    fn capabilities(&self) -> &crate::engine::manifest::Manifest {
        &self.manifest
    }

    fn build_argv(
        &self,
        model: &blazar_core::ModelRow,
        profile: &Profile,
        endpoint: &Endpoint,
    ) -> Vec<String> {
        mlx_argv(model, profile, endpoint)
    }

    async fn spawn(
        &self,
        argv: &[String],
        endpoint: &Endpoint,
        spawn_env: &[(String, String)],
    ) -> Result<ChildHandle> {
        // mlx_lm resolves an unrecognized request-body `model` through
        // the HF hub at REQUEST time (live-proven 2026-10-09: a bare
        // name made it fetch huggingface.co/api/models/<name> -> 401 ->
        // every chat 404s). blazar only ever serves local model dirs
        // here, so a hub round-trip mid-request is never useful - pin
        // offline so any stray name fails fast and locally instead of
        // phoning home. A user-set value always survives.
        const HF_HUB_OFFLINE: &str = "HF_HUB_OFFLINE";
        if matches!(endpoint, Endpoint::Unix { .. }) {
            return Err(anyhow!(
                "mlx engines have no unix-socket transport; set \
                 child_transport = \"tcp\" in the blazar config"
            ));
        }
        // Same venv CUDA-lib surgery as sglang: on Linux the mlx-cuda
        // backend links the venv's pip nvidia libs (cublas/nvrtc/cudnn)
        // directly, and no ambient LD_LIBRARY_PATH carries the venv
        // layout. User [engine_env] entries survive - ours prepend so
        // the venv that owns the shim wins for its own libs. On Apple
        // Silicon the probe finds no nvidia dirs and this is a no-op.
        let mut env: Vec<(String, String)> = self.child_env.clone();
        let cuda_dirs = venv_nvidia_lib_dirs(&self.manifest.server_path);
        if !cuda_dirs.is_empty() {
            const LD_LIB: &str = "LD_LIBRARY_PATH";
            let user_val = env
                .iter()
                .find(|(k, _)| k == LD_LIB)
                .map(|(_, v)| v.clone())
                .or_else(|| std::env::var(LD_LIB).ok())
                .unwrap_or_default();
            let ours: Vec<String> = cuda_dirs
                .iter()
                .map(|p| p.to_string_lossy().into_owned())
                .collect();
            let mut entries = ours;
            for part in user_val.split(':') {
                if !part.is_empty() && !entries.iter().any(|e| e == part) {
                    entries.push(part.to_string());
                }
            }
            let merged = entries.join(":");
            env.retain(|(k, _)| k != LD_LIB);
            env.push((LD_LIB.to_string(), merged));
        }
        // mlx's CUDA backend JIT-compiles kernels at generation time via
        // NVRTC and resolves headers through CUDA_HOME/CUDA_PATH. System
        // toolkits are routinely older than the headers mlx 0.32's CCCL
        // needs (fp8 types), so the lane installs an engine-local
        // cuda-home farm (mlx_install::link_cuda_home) - point an unset
        // CUDA_HOME at it. A user-provided CUDA_HOME/CUDA_PATH always
        // wins. Live-proven 2026-10-02: without this the first chat dies
        // with "generation thread died" on a CUDA 12.0 apt host.
        #[cfg(target_os = "linux")]
        {
            const CUDA_HOME: &str = "CUDA_HOME";
            let have_user = env.iter().any(|(k, _)| k == CUDA_HOME || k == "CUDA_PATH")
                || std::env::var(CUDA_HOME).is_ok()
                || std::env::var("CUDA_PATH").is_ok();
            if !have_user
                && let Some(engine_dir) = std::path::Path::new(&self.manifest.server_path).parent()
            {
                let farm = engine_dir.join("cuda-home");
                if farm.is_dir() {
                    let farm_str = farm.to_string_lossy().into_owned();
                    env.retain(|(k, _)| k != CUDA_HOME && k != "CUDA_PATH");
                    env.push((CUDA_HOME.to_string(), farm_str.clone()));
                    env.push(("CUDA_PATH".to_string(), farm_str));
                    tracing::debug!("mlx spawn: CUDA_HOME -> engine-local cuda-home");
                }
            }
        }
        // A stray bare model name now fails fast and locally (const
        // pinned at the top of this spawn).
        let have_user =
            env.iter().any(|(k, _)| k == HF_HUB_OFFLINE) || std::env::var(HF_HUB_OFFLINE).is_ok();
        if !have_user {
            env.push((HF_HUB_OFFLINE.to_string(), "1".to_string()));
        }
        // spawn_env applies last: a pinned CUDA_VISIBLE_DEVICES pair
        // survives the LD_LIBRARY_PATH surgery above.
        // Staged mlx warm-start (`blazar kv import --stage-mlx`): the
        // supervisor arms the stage through spawn_env and materializes a
        // wrapper beside this shim; when that wrapper exists, spawn it
        // instead - it execs the identical server after pre-loading the
        // staged prompt cache into the LRU.
        let mut server_path = std::path::PathBuf::from(&self.manifest.server_path);
        if spawn_env
            .iter()
            .any(|(k, _)| k == crate::kv::mlx_preload::STAGE_ENV)
        {
            let wrapper = std::path::Path::new(&self.manifest.server_path)
                .parent()
                .map(|dir| dir.join(crate::kv::mlx_preload::WRAPPER_NAME));
            if let Some(wrapper) = wrapper
                && wrapper.is_file()
            {
                tracing::debug!(
                    "mlx spawn: preload wrapper engaged at {}",
                    wrapper.display()
                );
                server_path = wrapper;
            }
        }
        let server_path = server_path.to_string_lossy().into_owned();
        spawn_child(&server_path, argv, endpoint, &env, spawn_env)
    }

    async fn health_check(&self, endpoint: &Endpoint, timeout: std::time::Duration) -> Result<()> {
        let Endpoint::Tcp { host, port } = endpoint else {
            return Err(anyhow!("mlx engines require a TCP endpoint"));
        };
        let url = format!("http://{host}:{port}");
        let deadline = tokio::time::Instant::now() + timeout;
        let started = std::time::Instant::now();
        // Health = HTTP 200 on /v1/models: mlx_lm.server speaks the
        // OpenAI surface and answers model listings once weights are
        // loaded; there is no dedicated /health route (verified against
        // the mlx-lm server implementation at lane bring-up). Unlike
        // sglang's generate-probe /health this costs the child nothing,
        // but the 1s poll cap stays: the python import chain makes the
        // boot window long and hammering serves nothing.
        let mut poll = std::time::Duration::from_millis(25);
        loop {
            if let Ok(resp) = self.http.get(format!("{url}/v1/models")).send().await
                && resp.status().is_success()
            {
                tracing::debug!("mlx healthy at {url} after {:?}", started.elapsed());
                return Ok(());
            }
            if tokio::time::Instant::now() >= deadline {
                return Err(anyhow!(
                    "mlx at {url} did not turn healthy (HTTP 200 on /v1/models) \
                     within {timeout:?} (model_load_timeout)"
                ));
            }
            tokio::time::sleep(poll).await;
            poll = std::cmp::min(poll.mul_f64(1.6), std::time::Duration::from_secs(1));
        }
    }
}

/// OpenAI-compatible host engine (`litert-lm serve`, pip venv lane).
/// The child is a registry-wide server: ONE shared serve process per
/// installed engine row serves every `.litertlm` bundle the supervisor
/// collapses onto it (router-key pattern) - there is no per-model argv,
/// so `build_argv` owns the whole launch grammar (`serve --host --port`
/// from the supervisor's endpoint pick) and the compiled profile only
/// contributes flag-gated user `extra_args`.
///
/// Lane contract:
/// - health = HTTP 200 with an `OpenAI` JSON model-list body on
///   `/v1/models` (litert-lm has no `/health` route; the port binds
///   after the registry loads, same ready-signal shape as sd-server)
/// - no unix-socket transport: endpoints are always TCP
/// - devices are opaque (the runtime picks CPU/GPU/NPU delegates
///   internally), so `enumerate_devices` stays the default `None` -
///   reporting hardware here would double-count VRAM blazar never
///   budgets for this lane
pub struct OpenAiHostEngine {
    pub manifest: crate::engine::manifest::Manifest,
    /// HTTP client for health polls (children are loopback).
    http: reqwest::Client,
    /// Extra env injected into children (config `engine_env`).
    pub child_env: Vec<(String, String)>,
}

impl OpenAiHostEngine {
    #[must_use]
    pub fn new(manifest: crate::engine::manifest::Manifest) -> Self {
        Self::with_env(manifest, Vec::new())
    }

    /// `env` pairs apply to every spawned child (config `engine_env`).
    #[must_use]
    pub fn with_env(
        manifest: crate::engine::manifest::Manifest,
        env: Vec<(String, String)>,
    ) -> Self {
        // Same 5s budget class as sglang/mlx: litert-lm is a python
        // entry point whose interpreter import chain is slow to boot -
        // a 2s timeout risks eating the first (or only) successful
        // /v1/models response during the boot window.
        blazar_core::tls::ensure_tls_provider();
        let http = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(5))
            .build()
            .expect("health client");
        Self {
            manifest,
            http,
            child_env: env,
        }
    }

    fn base_url(endpoint: &Endpoint) -> String {
        match endpoint {
            Endpoint::Tcp { host, port } => format!("http://{host}:{port}"),
            Endpoint::Unix { .. } => String::new(),
        }
    }
}

#[async_trait]
impl Engine for OpenAiHostEngine {
    fn kind(&self) -> blazar_core::engine_kind::EngineKind {
        blazar_core::engine_kind::EngineKind::OpenAiHost
    }

    fn capabilities(&self) -> &crate::engine::manifest::Manifest {
        &self.manifest
    }

    fn build_argv(
        &self,
        _model: &blazar_core::ModelRow,
        profile: &Profile,
        endpoint: &Endpoint,
    ) -> Vec<String> {
        // The launch grammar lives here, not in the profile: the child
        // is registry-wide, so the endpoint (not any model row) names
        // the listen pair. User extra_args ride after it.
        let Endpoint::Tcp { host, port } = endpoint else {
            // Unix transport is refused at spawn; an argv nobody gets to
            // run stays empty rather than carrying a bogus listen pair.
            return Vec::new();
        };
        let mut argv = vec![
            "serve".to_string(),
            "--host".to_string(),
            host.clone(),
            "--port".to_string(),
            port.to_string(),
        ];
        argv.extend(profile.argv.iter().cloned());
        argv
    }

    async fn spawn(
        &self,
        argv: &[String],
        endpoint: &Endpoint,
        spawn_env: &[(String, String)],
    ) -> Result<ChildHandle> {
        if matches!(endpoint, Endpoint::Unix { .. }) {
            return Err(anyhow!(
                "openaihost engines have no unix-socket transport; set \
                 child_transport = \"tcp\" in the blazar config"
            ));
        }
        spawn_child(
            &self.manifest.server_path,
            argv,
            endpoint,
            &self.child_env,
            spawn_env,
        )
    }

    async fn health_check(&self, endpoint: &Endpoint, timeout: std::time::Duration) -> Result<()> {
        let url = Self::base_url(endpoint);
        if url.is_empty() {
            return Err(anyhow!(
                "openaihost engines have no unix-socket transport; set \
                 child_transport = \"tcp\" in the blazar config"
            ));
        }
        let deadline = tokio::time::Instant::now() + timeout;
        let started = std::time::Instant::now();
        // Health = 200 with an OpenAI model listing: litert-lm serve has
        // no /health route (verified against v0.19.1 serve --help); the
        // port binds once the registry is ready and /v1/models answers
        // the registry contents, same ready-signal shape as sd-server.
        let mut poll = std::time::Duration::from_millis(25);
        loop {
            match self.http.get(format!("{url}/v1/models")).send().await {
                Ok(resp) if resp.status().is_success() => {
                    let body: serde_json::Value = resp.json().await.unwrap_or_default();
                    if body["data"].as_array().is_some() {
                        tracing::debug!(
                            "openaihost healthy at {url} after {:?}",
                            started.elapsed()
                        );
                        return Ok(());
                    }
                }
                _ => {}
            }
            if tokio::time::Instant::now() >= deadline {
                return Err(anyhow!(
                    "openaihost at {url} did not list models on /v1/models within {timeout:?} \
                     (model_load_timeout)"
                ));
            }
            tokio::time::sleep(poll).await;
            poll = std::cmp::min(poll.mul_f64(1.6), std::time::Duration::from_millis(150));
        }
    }
}

async fn pipe_logs<R: tokio::io::AsyncRead + Unpin + Send + 'static>(
    r: R,
    stream: &str,
    tail: LogTail,
    child: String,
) {
    use tokio::io::AsyncBufReadExt;
    // Raw-byte reads + lossy decode (F102): `lines()` aborts the whole
    // pipe task on one invalid-UTF-8 line and the child goes dark.
    let mut reader = tokio::io::BufReader::new(r);
    let mut raw = Vec::new();
    loop {
        raw.clear();
        match reader.read_until(b'\n', &mut raw).await {
            Ok(0) | Err(_) => break,
            Ok(_) => {
                let line = String::from_utf8_lossy(&raw);
                let line = line.trim_end_matches(['\n', '\r']);
                if line.starts_with("[blazar]") {
                    // Child-side blazar tooling (the mlx preload wrapper,
                    // future codecs) reports outcomes through this pipe;
                    // those receipts are user-visible, not chatter.
                    tracing::info!(target: "blazar::engine", stream, "{line}");
                } else {
                    tracing::debug!(target: "blazar::engine", stream, "{line}");
                }
                if let Some(note) = classify_child_degrade(line) {
                    // Upstream prints these once per process at plain
                    // log level; at blazar they are user-visible degrades
                    // with a remedy - warn, not debug - and they land in
                    // the degrade registry so the sentinel can stamp
                    // requests served by this child (see degrades.rs).
                    tracing::warn!(target: "blazar::engine", stream, "{line} - {note}");
                    crate::degrades::record(child.clone(), line.to_string(), note.to_string());
                }
                if let Ok(mut t) = tail.lock() {
                    if t.len() >= TAIL_CAP {
                        t.pop_front();
                    }
                    t.push_back(line.to_string());
                }
            }
        }
    }
}

/// Known upstream child-log lines that describe a silent performance
/// degrade (work still succeeds, just slower - often dramatically).
/// Matched lines are re-emitted at warn with a teaching note so the
/// degrade is visible without log-level archaeology.
fn classify_child_degrade(line: &str) -> Option<&'static str> {
    // llama.cpp/ggml CUDA fattn (verified in b12015 fattn.cu): when the
    // KV cache type pair has no compiled GPU flash-attention kernel, the
    // engine converts K/V to f16 per step and carries on - on older
    // default builds (issue #28455, build 10791) the whole attention op
    // silently moved to the CPU (~35x slower prefill). Official ggml
    // CUDA release binaries Blazar installs measure full-speed on all
    // cache quant pairs (receipt: bench-artifacts/20261031-kv-fa-quant-audit),
    // so this firing means a custom/older engine build - the remedy is a
    // supported pair or a rebuild, not a config change on our side.
    if line.contains("no FlashAttention vector kernel compiled for K/V types") {
        return Some(
            "quantized KV pair has no GPU flash-attention kernel in this engine \
                build; every attention step converts K/V through f16 (slow). Prefer \
                f16/q8_0/q4_0 cache pairs, rebuild the engine with the missing \
                GGML_CUDA_FA_QUANTS pair, or run `blazar tune` to measure pairs",
        );
    }
    None
}

#[cfg(test)]
#[allow(non_snake_case)] // repo convention: unit__scenario__expected
mod tests {
    use super::*;

    #[test]
    fn unit__classify_child_degrade__matches_fattn_conversion_warning_verbatim() {
        // Exact upstream wording from b12015 fattn.cu (GGML_LOG_WARN),
        // including the K/V types interpolation of a vulnerable pair.
        let line = "ggml_cuda_fattn_forward: no FlashAttention vector kernel compiled \
                    for K/V types q5_1-q5_1, converting K and V to f16 instead (slow). \
                    Add \"q5_1-q5_1\" to GGML_CUDA_FA_QUANTS to compile it.";
        let note = classify_child_degrade(line).expect("must match the upstream warning");
        assert!(note.contains("GGML_CUDA_FA_QUANTS"), "{note}");
        assert!(note.contains("tune"), "{note}");
        // Ordinary log lines never escalate.
        assert!(classify_child_degrade("main: server is listening on port 8080").is_none());
        assert!(classify_child_degrade("").is_none());
    }

    #[test]
    fn unit__child_cwd__anchors_to_engine_dir_and_skips_bare_names() {
        assert_eq!(
            child_cwd("/opt/blazar/engines/master-890/sd-server"),
            Some("/opt/blazar/engines/master-890".into())
        );
        // A bare name resolves via PATH; no owned dir exists, so the
        // child keeps the inherited cwd (pre-anchor behavior).
        assert_eq!(child_cwd("sd-server"), None);
        // "./sd-server" has an empty parent - same inherit rule.
        assert_eq!(child_cwd("./sd-server"), None);
    }

    #[cfg(unix)]
    #[tokio::test]
    #[allow(non_snake_case)]
    async fn unit__spawn_child_env__spawn_env_overrides_engine_env_last_wins() {
        // Real child, real env merge: the spawn-time value must reach
        // the process for a shared key while engine_env-only keys
        // survive untouched - the supervisor's GPU pinning rides on
        // exactly this ordering (H5: overrides are visible in logs,
        // never a silent clobber).
        let child_env = vec![
            ("BZ_TEST_SHARED".to_string(), "engine".to_string()),
            ("BZ_TEST_ENGINE_ONLY".to_string(), "kept".to_string()),
        ];
        let spawn_env = vec![("BZ_TEST_SHARED".to_string(), "spawn".to_string())];
        let argv = vec![
            "-c".to_string(),
            "printenv BZ_TEST_SHARED; printenv BZ_TEST_ENGINE_ONLY".to_string(),
        ];
        let endpoint = Endpoint::Tcp {
            host: "127.0.0.1".into(),
            port: 0,
        };
        let mut child = spawn_child("/bin/sh", &argv, &endpoint, &child_env, &spawn_env)
            .expect("spawn /bin/sh");
        // printenv lines land in the piped stdout -> log tail; give the
        // pipes a moment, then read the joined tail before reaping.
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        let tail = child.tail_joined();
        let _ = child.kill().await;
        let _ = child.reap().await;
        assert!(tail.contains("spawn"), "override lost in tail: {tail}");
        assert!(
            tail.contains("kept"),
            "engine-only key lost in tail: {tail}"
        );
        assert!(
            !tail.lines().any(|l| l == "engine"),
            "spawn value must win the shared key: {tail}"
        );
    }

    #[test]
    fn unit__venv_nvidia_lib_dirs__discovers_pip_cuda_layout() {
        // Receipt: the sglang memory-saver helper execs a python that
        // links libcudart directly and died with exit 127 ("cannot open
        // shared object file") until the spawn put the venv's
        // nvidia/<pkg>/lib dirs on LD_LIBRARY_PATH.
        let tmp = std::env::temp_dir().join(format!("blazar-venv-test-{}", std::process::id()));
        // Engine-install layout: the sglang-server shell wrapper sits
        // NEXT TO the venv. This is the shape the live repro exposed -
        // probing the wrapper with a loose bin/+lib/ ancestor rule found
        // nothing and the memory-saver child kept dying at exit 127.
        let engine_dir = tmp.join("sglang-0.5.19");
        let wrapper = engine_dir.join("sglang-server");
        let venv = engine_dir.join("venv");
        let nvidia = venv
            .join("lib")
            .join("python3.12")
            .join("site-packages")
            .join("nvidia");
        let cu13 = nvidia.join("cu13").join("lib");
        let cudnn = nvidia.join("cudnn").join("lib");
        let plain = nvidia.join("nccl"); // package without a lib/ child
        std::fs::create_dir_all(&cu13).unwrap();
        std::fs::create_dir_all(&cudnn).unwrap();
        std::fs::create_dir_all(&plain).unwrap();
        std::fs::write(cu13.join("libcudart.so.13"), b"").unwrap();
        std::fs::create_dir_all(venv.join("bin")).unwrap();
        std::fs::write(venv.join("bin").join("python"), b"").unwrap();
        std::fs::create_dir_all(&wrapper).unwrap();

        let dirs = venv_nvidia_lib_dirs(wrapper.to_str().unwrap());
        assert_eq!(
            dirs,
            vec![cu13.clone(), cudnn.clone()],
            "lib-bearing nvidia packages are discovered, sorted; lib-less ones skipped"
        );

        // The interpreter path itself resolves to the same dirs.
        let python = venv.join("bin").join("python");
        assert_eq!(
            venv_nvidia_lib_dirs(python.to_str().unwrap()),
            vec![cu13, cudnn]
        );

        // Non-venv binaries (native engine layout) find nothing.
        assert_eq!(
            venv_nvidia_lib_dirs("/opt/blazar/engines/b1/llama-server").len(),
            0
        );
        std::fs::remove_dir_all(&tmp).unwrap();
    }

    fn rpc_argv(value: &str) -> Vec<String> {
        vec![
            "llama-server".to_string(),
            "--rpc".to_string(),
            value.to_string(),
        ]
    }

    /// A loopback port that is VERIFIED unreachable at hand-off. The
    /// naive bind-drop pattern races the suite's parallel port-0 binds:
    /// another test can rebind the just-released port mid-test and the
    /// "dead" endpoint quietly turns alive (seen live: `probe_rpc` and
    /// `dead_rpc` spawn tests failed ~1-in-10 full runs, a different one
    /// each time). Here the port is re-checked by an actual connect and
    /// swapped out if anyone grabbed it.
    async fn dead_port() -> u16 {
        for _ in 0..64 {
            let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
                .await
                .expect("bind");
            let port = listener.local_addr().unwrap().port();
            drop(listener);
            match tokio::time::timeout(
                std::time::Duration::from_millis(250),
                tokio::net::TcpStream::connect(("127.0.0.1", port)),
            )
            .await
            {
                // timeout (still closed) or refused: verifiably dead
                Err(_) | Ok(Err(_)) => return port,
                // someone rebound it: try another port
                Ok(Ok(_)) => {}
            }
        }
        panic!("could not secure a dead loopback port in 64 tries");
    }

    /// Probe a dead port whose failures must SURFACE as report lines
    /// (`probe_rpc_endpoints`). An empty report means the port was stolen
    /// by a parallel test binary between `dead_port` and the probe:
    /// redraw and retry rather than fail the assertion (the race seen
    /// live ~1-in-10 full-parallel runs).
    async fn dead_port_reported<F, Fut>(probe: F) -> Vec<String>
    where
        F: Fn(u16) -> Fut,
        Fut: std::future::Future<Output = Vec<String>>,
    {
        for _ in 0..5 {
            let reported = probe(dead_port().await).await;
            if !reported.is_empty() {
                return reported;
            }
        }
        panic!("dead port kept getting stolen (5 tries) - parallel fleet too noisy");
    }

    /// Probe a dead port that must FAIL. An Ok means the port was
    /// stolen by a parallel test binary: redraw and retry rather than
    /// flake. Returns the error the caller asserts on.
    async fn dead_port_refused<F, Fut, T>(probe: F) -> anyhow::Error
    where
        F: Fn(u16) -> Fut,
        Fut: std::future::Future<Output = anyhow::Result<T>>,
    {
        for _ in 0..5 {
            if let Err(e) = probe(dead_port().await).await {
                return e;
            }
        }
        panic!("dead port kept answering (5 tries) - parallel fleet too noisy");
    }

    #[tokio::test]
    async fn unit__probe_rpc__no_flag_is_noop() {
        let argv = vec![
            "llama-server".to_string(),
            "-np".to_string(),
            "1".to_string(),
        ];
        assert_eq!(probe_rpc_endpoints(&argv).await.len(), 0);
    }

    #[tokio::test]
    async fn unit__probe_rpc__alive_endpoint_passes() {
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let port = listener.local_addr().unwrap().port();
        let argv = rpc_argv(&format!("127.0.0.1:{port}"));
        assert_eq!(probe_rpc_endpoints(&argv).await.len(), 0);
    }

    #[tokio::test]
    async fn unit__probe_rpc__dead_endpoint_reported() {
        // Bind then drop: the port is (almost certainly) closed again.
        let dead = dead_port_reported(|port| {
            let argv = rpc_argv(&format!("127.0.0.1:{port}"));
            async move { probe_rpc_endpoints(&argv).await }
        })
        .await;
        assert_eq!(dead.len(), 1, "{dead:?}");
        assert!(dead[0].contains("(unreachable)"), "{dead:?}");
    }

    #[tokio::test]
    async fn unit__probe_rpc_targets__malformed_entries_reported_without_connect() {
        // Doctor feeds raw config strings to the target-level probe -
        // malformed entries must be named, not parsed loosely or skipped.
        let alive = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let port = alive.local_addr().unwrap().port();
        let targets = vec![
            format!("127.0.0.1:{port}"),
            "no-colon-here".to_string(),
            "host:notaport".to_string(),
        ];
        let dead = probe_rpc_targets(&targets).await;
        assert_eq!(dead.len(), 2, "{dead:?}");
        assert!(
            dead[0].contains("no-colon-here (malformed host:port)"),
            "{dead:?}"
        );
        assert!(
            dead[1].contains("host:notaport (malformed port)"),
            "{dead:?}"
        );
    }

    #[tokio::test]
    async fn unit__probe_rpc__mixed_list_reports_only_dead() {
        let alive = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let alive_port = alive.local_addr().unwrap().port();
        let reported = dead_port_reported(|dead_port| {
            let argv = rpc_argv(&format!("127.0.0.1:{alive_port},127.0.0.1:{dead_port}"));
            async move { probe_rpc_endpoints(&argv).await }
        })
        .await;
        assert_eq!(reported.len(), 1, "{reported:?}");
        assert!(
            reported[0].starts_with("127.0.0.1:")
                && reported[0] != format!("127.0.0.1:{alive_port}"),
            "{reported:?}"
        );
    }

    #[tokio::test]
    async fn unit__probe_rpc__all_flag_occurrences_probed() {
        // Config knob + extra_args can each emit --rpc; every occurrence
        // must be checked, not just the first.
        let alive = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let alive_port = alive.local_addr().unwrap().port();
        let reported = dead_port_reported(|dead_port| {
            let argv = vec![
                "llama-server".to_string(),
                "--rpc".to_string(),
                format!("127.0.0.1:{alive_port}"),
                "--rpc".to_string(),
                format!("127.0.0.1:{dead_port}"),
            ];
            async move { probe_rpc_endpoints(&argv).await }
        })
        .await;
        assert_eq!(reported.len(), 1, "{reported:?}");
        assert!(
            reported[0].starts_with("127.0.0.1:")
                && reported[0] != format!("127.0.0.1:{alive_port}"),
            "{reported:?}"
        );
    }

    #[tokio::test]
    async fn unit__probe_rpc__malformed_entries_reported_without_probe() {
        let argv = rpc_argv("nohostport,box1:notaport, ,127.0.0.1:1");
        let reported = probe_rpc_endpoints(&argv).await;
        // 127.0.0.1:1 parses as host:port and connect is refused on
        // loopback -> unreachable; the other two are malformed; the
        // empty entry is dropped.
        assert_eq!(reported.len(), 3, "{reported:?}");
        assert!(
            reported
                .iter()
                .any(|r| r.contains("nohostport (malformed host:port)"))
        );
        assert!(
            reported
                .iter()
                .any(|r| r.contains("box1:notaport (malformed port)"))
        );
        assert!(
            reported
                .iter()
                .any(|r| r.contains("127.0.0.1:1 (unreachable)"))
        );
    }

    #[tokio::test]
    async fn unit__llamacpp_spawn__dead_rpc_refuses_before_exec() {
        let err = dead_port_refused(|port| {
            let manifest = crate::engine::manifest::Manifest {
                tag: "fake".into(),
                build_number: 1,
                version_raw: "b1".into(),
                devices: vec![],
                flags: std::collections::BTreeSet::new(),
                spec_types: vec![],
                cache_types: Vec::new(),
                // Deliberately a nonexistent binary: the preflight must bail
                // BEFORE any exec, so this path is never touched.
                server_path: "/nonexistent/llama-server".into(),
                ..Default::default()
            };
            let engine = LlamaCppEngine::new(manifest);
            let argv = rpc_argv(&format!("127.0.0.1:{port}"));
            let endpoint = Endpoint::Tcp {
                host: "127.0.0.1".into(),
                port: 0,
            };
            async move { engine.spawn(&argv, &endpoint, &[]).await }
        })
        .await;
        let msg = format!("{err:#}");
        assert!(msg.contains("--rpc endpoint(s) unreachable"), "{msg}");
        assert!(msg.contains("rpc_servers"), "{msg}");
        // The refusal rides a typed marker so the supervisor can map it
        // to a 503-class code instead of the generic 500 Internal.
        let typed = err
            .downcast_ref::<RpcEndpointsUnreachable>()
            .expect("dead-rpc refusal must be the typed marker");
        assert!(
            typed.dead.iter().all(|d| d.contains("127.0.0.1")),
            "marker carries the dead endpoint list: {:?}",
            typed.dead
        );
    }

    /// sglang 0.5.19 /health is a generate probe: the handler sleeps in
    /// 1s steps waiting for a 1-token round trip, so a 200 takes ~1.2s
    /// idle and 2s+ under load. A stub answers every /health with 200
    /// AFTER a probe-like latency - the health client's total timeout
    /// must outlive it or the poll declares a healthy child dead (the
    /// live failure: uvicorn logged a steady stream of 200s the daemon
    /// never completed within its old 2s budget, so every spawn was
    /// killed at `model_load_timeout`).
    async fn probe_latency_health_stub(latency: std::time::Duration) -> u16 {
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .expect("bind stub");
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    return;
                };
                tokio::spawn(async move {
                    use tokio::io::{AsyncReadExt, AsyncWriteExt};
                    let mut buf = [0u8; 4096];
                    loop {
                        let Ok(n) = sock.read(&mut buf).await else {
                            return;
                        };
                        if n == 0 || buf[..n].windows(4).any(|w| w == b"\r\n\r\n") {
                            break;
                        }
                    }
                    tokio::time::sleep(latency).await;
                    let _ = sock
                        .write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 0\r\n\r\n")
                        .await;
                });
            }
        });
        port
    }

    #[tokio::test]
    async fn unit__sglang_health__slow_generate_probe_200_still_passes() {
        let port = probe_latency_health_stub(std::time::Duration::from_millis(2500)).await;
        let engine = SglangEngine::new(crate::engine::manifest::Manifest {
            tag: "fake".into(),
            build_number: 1,
            version_raw: "b1".into(),
            devices: vec![],
            flags: std::collections::BTreeSet::new(),
            spec_types: vec![],
            cache_types: Vec::new(),
            server_path: String::new(),
            ..Default::default()
        });
        let endpoint = Endpoint::Tcp {
            host: "127.0.0.1".into(),
            port,
        };
        // 2.5s response latency: the old 2s-total client timed out on
        // EVERY attempt and never returned Ok within any budget.
        engine
            .health_check(&endpoint, std::time::Duration::from_secs(30))
            .await
            .expect("probe-latency 200 must count as healthy");
    }

    #[tokio::test]
    async fn unit__sglang_health__deadline_still_bounded() {
        let err = dead_port_refused(|port| {
            let engine = SglangEngine::new(crate::engine::manifest::Manifest {
                tag: "fake".into(),
                build_number: 1,
                version_raw: "b1".into(),
                devices: vec![],
                flags: std::collections::BTreeSet::new(),
                spec_types: vec![],
                cache_types: Vec::new(),
                server_path: String::new(),
                ..Default::default()
            });
            let endpoint = Endpoint::Tcp {
                host: "127.0.0.1".into(),
                port,
            };
            async move {
                engine
                    .health_check(&endpoint, std::time::Duration::from_secs(2))
                    .await
            }
        })
        .await;
        assert!(err.to_string().contains("model_load_timeout"), "{err:#}");
    }

    /// llama.cpp readiness is the /health BODY, not the HTTP status line:
    /// a loading child answers 200 with `{"status":"loading"}` for the whole
    /// model-load window. The stub answers `loading_responses` requests
    /// with the loading body, then switches to ok (`usize::MAX` = never).
    async fn status_body_health_stub(loading_responses: usize) -> u16 {
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .expect("bind stub");
        let port = listener.local_addr().unwrap().port();
        let remaining = std::sync::atomic::AtomicUsize::new(loading_responses);
        tokio::spawn(async move {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    return;
                };
                let mut buf = [0u8; 4096];
                while let Ok(n) = sock.read(&mut buf).await {
                    if n == 0 || buf[..n].windows(4).any(|w| w == b"\r\n\r\n") {
                        break;
                    }
                }
                let left = remaining.load(std::sync::atomic::Ordering::SeqCst);
                let body = if left > 0 {
                    remaining.store(left - 1, std::sync::atomic::Ordering::SeqCst);
                    r#"{"status":"loading"}"#
                } else {
                    r#"{"status":"ok"}"#
                };
                let head = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                    body.len()
                );
                let _ = sock.write_all(head.as_bytes()).await;
                let _ = sock.write_all(body.as_bytes()).await;
            }
        });
        port
    }

    fn llama_engine() -> LlamaCppEngine {
        LlamaCppEngine::new(crate::engine::manifest::Manifest::default())
    }

    #[tokio::test]
    async fn unit__llama_health__http_200_without_ok_status_is_not_ready() {
        // usize::MAX loading bodies: a steady stream of plain 200s must
        // never satisfy readiness - only the ok status field does.
        let port = status_body_health_stub(usize::MAX).await;
        let engine = llama_engine();
        let endpoint = Endpoint::Tcp {
            host: "127.0.0.1".into(),
            port,
        };
        let err = engine
            .health_check(&endpoint, std::time::Duration::from_millis(500))
            .await
            .expect_err("200-without-ok must keep polling until the deadline");
        let msg = format!("{err:#}");
        assert!(msg.contains("did not become healthy"), "{msg}");
        assert!(msg.contains("model_load_timeout"), "{msg}");
    }

    #[tokio::test]
    async fn unit__llama_health__ok_status_body_completes_readiness() {
        // One loading response, then ok: readiness lands exactly when the
        // body flips - the earlier loading 200 is retried, not trusted.
        let port = status_body_health_stub(1).await;
        let engine = llama_engine();
        let endpoint = Endpoint::Tcp {
            host: "127.0.0.1".into(),
            port,
        };
        engine
            .health_check(&endpoint, std::time::Duration::from_secs(3))
            .await
            .expect("ok status body must complete readiness");
    }

    fn sdcpp_engine() -> SdCppEngine {
        SdCppEngine::new(crate::engine::manifest::Manifest {
            tag: "master-890-74988b2".into(),
            build_number: 890,
            version_raw: "stable-diffusion.cpp".into(),
            devices: vec![],
            flags: std::collections::BTreeSet::new(),
            spec_types: vec![],
            cache_types: Vec::new(),
            server_path: String::new(),
            ..Default::default()
        })
    }

    #[tokio::test]
    async fn unit__sdcpp_spawn__unix_endpoint_rejected_with_teaching() {
        let engine = sdcpp_engine();
        let err = engine
            .spawn(
                &["sd-server".to_string()],
                &Endpoint::Unix {
                    socket: "/run/blazar/sdcpp.sock".into(),
                },
                &[],
            )
            .await
            .expect_err("unix endpoint must be rejected");
        let msg = err.to_string();
        assert!(msg.contains("no unix-socket transport"), "{msg}");
        assert!(msg.contains("child_transport"), "{msg}");
    }

    /// Minimal sd-server dialect stub: `/v1/models` answers the `OpenAI`
    /// shape, every other route (notably `/health`) 404s - the live
    /// master-890 contract.
    async fn sdcpp_dialect_stub() -> u16 {
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .expect("bind");
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    return;
                };
                tokio::spawn(async move {
                    use tokio::io::{AsyncReadExt, AsyncWriteExt};
                    let mut buf = [0u8; 4096];
                    let _ = sock.read(&mut buf).await;
                    let head = String::from_utf8_lossy(&buf).to_string();
                    let (status, body) = if head.starts_with("GET /v1/models") {
                        (
                            "200 OK",
                            r#"{"data":[{"id":"sd-cpp-local","object":"model","owned_by":"local"}]}"#,
                        )
                    } else {
                        ("404 Not Found", r#"{"error":"no route"}"#)
                    };
                    let resp = format!(
                        "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                });
            }
        });
        port
    }

    #[tokio::test]
    async fn unit__sdcpp_health__v1_models_200_is_the_ready_signal() {
        // sd-server has no /health route: readiness = GET /v1/models 200
        // with a {"data":[...]} body. A plain TCP/HTTP listener whose
        // /v1/models 404s (the llama dialect) must NOT pass.
        let port = sdcpp_dialect_stub().await;
        let engine = sdcpp_engine();
        let endpoint = Endpoint::Tcp {
            host: "127.0.0.1".into(),
            port,
        };
        engine
            .health_check(&endpoint, std::time::Duration::from_secs(5))
            .await
            .expect("sd dialect stub must read healthy");
    }

    #[tokio::test]
    async fn unit__sdcpp_health__llama_health_route_alone_is_not_ready() {
        // The probe-latency stub answers 200 to everything EXCEPT it is
        // not used here: craft the inverse - /health 200 exists but
        // /v1/models does not. That is a llama-server, not an sd-server.
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .expect("bind");
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    return;
                };
                tokio::spawn(async move {
                    use tokio::io::{AsyncReadExt, AsyncWriteExt};
                    let mut buf = [0u8; 4096];
                    let _ = sock.read(&mut buf).await;
                    let head = String::from_utf8_lossy(&buf).to_string();
                    let (status, body) = if head.starts_with("GET /health") {
                        ("200 OK", r#"{"status":"ok"}"#)
                    } else {
                        ("404 Not Found", "{}")
                    };
                    let resp = format!(
                        "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                });
            }
        });
        let engine = sdcpp_engine();
        let endpoint = Endpoint::Tcp {
            host: "127.0.0.1".into(),
            port,
        };
        let err = engine
            .health_check(&endpoint, std::time::Duration::from_secs(1))
            .await
            .expect_err("llama /health dialect must not satisfy sdcpp readiness");
        assert!(
            err.to_string()
                .contains("did not list models on /v1/models"),
            "{err:#}"
        );
    }

    #[tokio::test]
    async fn unit__sdcpp_health__deadline_still_bounded() {
        let err = dead_port_refused(|port| {
            let engine = sdcpp_engine();
            let endpoint = Endpoint::Tcp {
                host: "127.0.0.1".into(),
                port,
            };
            async move {
                engine
                    .health_check(&endpoint, std::time::Duration::from_secs(1))
                    .await
            }
        })
        .await;
        let msg = err.to_string();
        assert!(msg.contains("/v1/models"), "{msg}");
        assert!(msg.contains("model_load_timeout"), "{msg}");
    }

    fn mistralrs_row(path: &str) -> blazar_core::ModelRow {
        blazar_core::ModelRow {
            name: "qwen2.5-0.5b-instruct".into(),
            repo: "registry.ollama.ai/library/qwen2.5-0.5b-instruct".into(),
            quant: "BF16".into(),
            path: path.into(),
            bytes: 988_000_000,
            sha256: None,
            mmproj_path: None,
            components: vec![],
            shards: 1,
            arch: Some("Qwen2ForCausalLM".into()),
            params: None,
            ctx_train: Some(32_768),
            pulled_at: 0,
            last_used_at: 0,

            license: None,
        }
    }

    fn mistralrs_profile() -> Profile {
        Profile::default()
    }

    fn mistralrs_flags() -> std::collections::BTreeSet<String> {
        std::collections::BTreeSet::new()
    }

    fn vllm_row() -> blazar_core::ModelRow {
        // A colon-bearing name exercises the sanitizer: the served name
        // and the gateway's body stamp must derive from the same core
        // fn, so a colon can never leak into the registration.
        blazar_core::ModelRow {
            name: "qwen2.5:0.5b".into(),
            repo: "registry.ollama.ai/library/qwen2.5".into(),
            quant: "BF16".into(),
            path: "/store/qwen2.5-0.5b-instruct.d".into(),
            bytes: 988_000_000,
            sha256: None,
            mmproj_path: None,
            components: vec![],
            shards: 1,
            arch: Some("Qwen2ForCausalLM".into()),
            params: None,
            ctx_train: Some(32_768),
            pulled_at: 0,
            last_used_at: 0,

            license: None,
        }
    }

    fn vllm_profile(argv: Vec<String>) -> Profile {
        Profile {
            argv,
            ..Profile::default()
        }
    }

    #[test]
    fn unit__vllm_argv__model_leads_quintet_then_profile_knobs() {
        let row = vllm_row();
        let profile = vllm_profile(vec![
            "--max-model-len".into(),
            "32768".into(),
            "--gpu-memory-utilization".into(),
            "0.85".into(),
        ]);
        let argv = vllm_argv(
            &row,
            &profile,
            &Endpoint::Tcp {
                host: "127.0.0.1".into(),
                port: 8123,
            },
        );
        // The supervisor-owned quintet comes first, verbatim - with the
        // MODEL PATH leading: the vllm-server shim prepends the `serve`
        // subcommand itself (exec `vllm serve "$@"`), so an argv-level
        // `serve` token would double up and crash the child with
        // "unrecognized arguments" (live-proven 2026-11-18).
        assert_eq!(argv[0], row.path);
        assert_eq!(argv[1], "--host");
        assert_eq!(argv[2], "127.0.0.1");
        assert_eq!(argv[3], "--port");
        assert_eq!(argv[4], "8123");
        assert_eq!(argv[5], "--served-model-name");
        // Sanitized registration name - identical to what the gateway
        // stamps into request bodies (child_model_stamp). The core
        // sanitizer maps ':' to "--" (ollama-style tags stay legal).
        assert_eq!(argv[6], "qwen2.5--0.5b");
        // Compiled profile knobs ride AFTER the quintet, order intact.
        assert_eq!(
            &argv[7..],
            &[
                "--max-model-len",
                "32768",
                "--gpu-memory-utilization",
                "0.85"
            ]
        );
    }

    #[test]
    fn unit__vllm_argv__unix_endpoint_gets_port_zero_placeholder() {
        // The supervisor rejects unix endpoints for vllm engines before
        // argv assembly; the placeholder keeps argv assembly total so a
        // wiring regression surfaces as port 0, not a panic.
        let argv = vllm_argv(
            &vllm_row(),
            &vllm_profile(vec![]),
            &Endpoint::Unix {
                socket: "/tmp/blazar-x.sock".into(),
            },
        );
        let i = argv
            .iter()
            .position(|a| a == "--port")
            .expect("--port always present");
        assert_eq!(argv[i + 1], "0");
    }

    #[test]
    fn unit__mistralrs_argv__gguf_file_rides_dash_f() {
        let row = mistralrs_row("/store/qwen2.5-0.5b Q4_K_M.gguf");
        let argv = mistralrs_argv(
            &row,
            &mistralrs_profile(),
            &Endpoint::Tcp {
                host: "127.0.0.1".into(),
                port: 8123,
            },
            &mistralrs_flags(),
        );
        assert_eq!(argv[0], "serve");
        assert_eq!(argv[1], "-f");
        assert_eq!(argv[2], row.path);
        // GGUF loader keeps the ctx knob (mirror of the HF-dir pin).
        let mut p = mistralrs_profile();
        p.ctx = 32768;
        let flags = [
            "--max-model-len".to_string(),
            "--max-num-batched-tokens".to_string(),
        ]
        .into_iter()
        .collect();
        let argv = mistralrs_argv(
            &row,
            &p,
            &Endpoint::Tcp {
                host: "127.0.0.1".into(),
                port: 8123,
            },
            &flags,
        );
        let i = argv
            .iter()
            .position(|a| a == "--max-model-len")
            .expect("GGUF rows keep --max-model-len");
        assert_eq!(argv[i + 1], "32768");
        // The batch-step floor rides both loaders: v0.9.3 defaults to
        // 4096 tokens per paged-attention step, so any longer prompt
        // returns an empty-choices 200 (live-proven on the matrix run).
        let b = argv
            .iter()
            .position(|a| a == "--max-num-batched-tokens")
            .expect("GGUF rows raise the scheduler batch step");
        assert_eq!(argv[b + 1], "32768");
    }

    #[test]
    fn unit__mistralrs_tok_model_id__text_gguf_derives_from_row_repo() {
        // The SWA refusal class: a text GGUF (no mmproj) whose loader
        // needs the original tokenizer config. The pull-time repo IS
        // the HF id - auto-derive instead of forcing the extra_args
        // escape hatch.
        let mut row = mistralrs_row("/store/qwen2.5-7b-q4.gguf");
        row.repo = "Qwen/Qwen2.5-7B-Instruct-GGUF".into();
        let flags = ["--tok-model-id".to_string()].into_iter().collect();
        let argv = mistralrs_argv(
            &row,
            &mistralrs_profile(),
            &Endpoint::Tcp {
                host: "127.0.0.1".into(),
                port: 8123,
            },
            &flags,
        );
        let i = argv
            .iter()
            .position(|a| a == "--tok-model-id")
            .expect("text GGUF derives --tok-model-id from row.repo");
        assert_eq!(argv[i + 1], "Qwen/Qwen2.5-7B-Instruct-GGUF");
    }

    #[test]
    fn unit__mistralrs_tok_model_id__user_pin_wins_and_junk_repos_refused() {
        let flags = ["--tok-model-id".to_string()].into_iter().collect();
        // An explicit extra_args pin is never overridden - auto-derive
        // fills absences only.
        let mut row = mistralrs_row("/store/qwen2.5-7b-q4.gguf");
        row.repo = "Qwen/Qwen2.5-7B-Instruct-GGUF".into();
        let mut pinned = mistralrs_profile();
        pinned.argv = vec!["--tok-model-id".into(), "custom/repo".into()];
        let argv = mistralrs_argv(
            &row,
            &pinned,
            &Endpoint::Tcp {
                host: "127.0.0.1".into(),
                port: 8123,
            },
            &flags,
        );
        let mut hits = argv
            .windows(2)
            .filter(|w| w[0] == "--tok-model-id")
            .map(|w| w[1].clone())
            .collect::<Vec<_>>();
        hits.dedup();
        assert_eq!(hits, vec!["custom/repo".to_string()]);

        // Registry-sourced rows (ollama-style three-part repos) and
        // filesystem placeholders never become Hub ids - the child
        // would 404 the Hub on boot. No derivation, teaching error
        // stays the engine's own.
        for junk in [
            "registry.ollama.ai/library/qwen2.5",
            "../user/models",
            "local-file.gguf",
            "",
        ] {
            let mut row = mistralrs_row("/store/m.gguf");
            row.repo = junk.into();
            let argv = mistralrs_argv(
                &row,
                &mistralrs_profile(),
                &Endpoint::Tcp {
                    host: "127.0.0.1".into(),
                    port: 8123,
                },
                &flags,
            );
            assert!(
                !argv.contains(&"--tok-model-id".to_string()),
                "repo {junk:?} must not derive"
            );
        }
    }

    #[test]
    fn unit__paged_envelope__small_card_steps_down_seq_cap() {
        // The 8 GB receipt: a 16kx32 envelope reserved ~2178 MiB of
        // activations and starved KV until even a pinned 512 MiB
        // --kv-cache failed fit; 4096-class defaults served the same
        // model. Small cards must step down to that class and cap
        // slots at 16.
        let row = mistralrs_row("/store/mistral-7b.gguf");
        let flags = [
            "--max-num-batched-tokens".to_string(),
            "--max-seqs".to_string(),
        ]
        .into_iter()
        .collect();
        let mut p = mistralrs_profile();
        p.ctx = 16_384;
        p.vram_mib = 8_192;
        p.argv = vec!["-np".into(), "32".into()];
        let argv = mistralrs_argv(
            &row,
            &p,
            &Endpoint::Tcp {
                host: "127.0.0.1".into(),
                port: 8123,
            },
            &flags,
        );
        let b = argv
            .iter()
            .position(|a| a == "--max-num-batched-tokens")
            .unwrap();
        assert_eq!(argv[b + 1], "4096", "stepped down to the serving class");
        let s = argv.iter().position(|a| a == "--max-seqs").unwrap();
        assert_eq!(argv[s + 1], "16", "slot count ceilinged");
    }

    #[test]
    fn unit__paged_envelope__big_card_keeps_envelope() {
        // >= 20 GB without an explicit KV pin: the compiled envelope
        // rides unchanged (mid cards land on the 8192 rung).
        let row = mistralrs_row("/store/mistral-7b.gguf");
        let flags = ["--max-num-batched-tokens".to_string()]
            .into_iter()
            .collect();
        let mut p = mistralrs_profile();
        p.ctx = 16_384;
        p.vram_mib = 24_000;
        let argv = mistralrs_argv(
            &row,
            &p,
            &Endpoint::Tcp {
                host: "127.0.0.1".into(),
                port: 8123,
            },
            &flags,
        );
        let b = argv
            .iter()
            .position(|a| a == "--max-num-batched-tokens")
            .unwrap();
        assert_eq!(argv[b + 1], "16384", "big card keeps the full envelope");
        let mut mid = p.clone();
        mid.vram_mib = 12_000;
        let argv_mid = mistralrs_argv(
            &row,
            &mid,
            &Endpoint::Tcp {
                host: "127.0.0.1".into(),
                port: 8123,
            },
            &flags,
        );
        let b = argv_mid
            .iter()
            .position(|a| a == "--max-num-batched-tokens")
            .unwrap();
        assert_eq!(argv_mid[b + 1], "8192", "mid card rides the 8192 rung");
    }

    #[test]
    fn unit__paged_envelope__kv_pin_tightens_big_card() {
        // An explicit --kv-cache (upstream #2502 workaround) buys KV
        // with the same activation headroom: even a big card steps
        // down one rung so the pin has room to land.
        let row = mistralrs_row("/store/mistral-7b.gguf");
        let flags = ["--max-num-batched-tokens".to_string()]
            .into_iter()
            .collect();
        let mut p = mistralrs_profile();
        p.ctx = 16_384;
        p.vram_mib = 24_000;
        p.argv = vec!["--kv-cache".into(), "1GiB".into()];
        let argv = mistralrs_argv(
            &row,
            &p,
            &Endpoint::Tcp {
                host: "127.0.0.1".into(),
                port: 8123,
            },
            &flags,
        );
        let b = argv
            .iter()
            .position(|a| a == "--max-num-batched-tokens")
            .unwrap();
        assert_eq!(argv[b + 1], "8192", "KV pin tightens the envelope one rung");
    }

    #[test]
    fn unit__paged_envelope__unknown_hardware_keeps_legacy() {
        // vram_mib = 0 (no GPU detected / no hardware in hand): the
        // legacy envelope rides unchanged rather than guessing.
        let row = mistralrs_row("/store/mistral-7b.gguf");
        let flags = ["--max-num-batched-tokens".to_string()]
            .into_iter()
            .collect();
        let mut p = mistralrs_profile();
        p.ctx = 16_384;
        p.vram_mib = 0;
        p.argv = vec!["-np".into(), "32".into()];
        let argv = mistralrs_argv(
            &row,
            &p,
            &Endpoint::Tcp {
                host: "127.0.0.1".into(),
                port: 8123,
            },
            &flags,
        );
        let b = argv
            .iter()
            .position(|a| a == "--max-num-batched-tokens")
            .unwrap();
        assert_eq!(argv[b + 1], "16384", "legacy envelope preserved");
    }

    #[test]
    fn unit__mistralrs_argv__hf_directory_rides_model_id() {
        // The exact live failure: a safetensors directory under `-f`
        // aborted the child with "Cannot infer model format from
        // `--quantized-file`" (first live mistralrs serve, matrix pilot).
        let tmp = std::env::temp_dir().join(format!("blazar-mistralrs-hf-{}", std::process::id()));
        std::fs::create_dir_all(&tmp).expect("hf dir");
        let row = mistralrs_row(tmp.to_str().unwrap_or("/tmp/x"));
        let argv = mistralrs_argv(
            &row,
            &mistralrs_profile(),
            &Endpoint::Tcp {
                host: "127.0.0.1".into(),
                port: 8123,
            },
            &mistralrs_flags(),
        );
        assert_eq!(argv[1], "-m", "HF dirs must ride --model-id, not -f");
        assert_eq!(argv[2], row.path);
        // The second live failure: the HF loader rejects the GGUF-only
        // `--max-model-len` ("not supported by this model loader").
        let mut p = mistralrs_profile();
        p.ctx = 32768;
        let flags = ["--max-model-len".to_string()].into_iter().collect();
        let argv = mistralrs_argv(
            &row,
            &p,
            &Endpoint::Tcp {
                host: "127.0.0.1".into(),
                port: 8123,
            },
            &flags,
        );
        assert!(
            !argv.contains(&"--max-model-len".to_string()),
            "HF loader must not receive --max-model-len"
        );
        // The batch-step raise is loader-independent (same paged
        // scheduler serves HF weights).
        let flags = ["--max-num-batched-tokens".to_string()]
            .into_iter()
            .collect();
        let argv = mistralrs_argv(
            &row,
            &p,
            &Endpoint::Tcp {
                host: "127.0.0.1".into(),
                port: 8123,
            },
            &flags,
        );
        let b = argv
            .iter()
            .position(|a| a == "--max-num-batched-tokens")
            .expect("HF rows raise the scheduler batch step too");
        assert_eq!(argv[b + 1], "32768");
        // Small contexts never LOWER the engine default below the floor.
        let mut tiny = mistralrs_profile();
        tiny.ctx = 1024;
        let argv = mistralrs_argv(
            &row,
            &tiny,
            &Endpoint::Tcp {
                host: "127.0.0.1".into(),
                port: 8123,
            },
            &flags,
        );
        let b = argv
            .iter()
            .position(|a| a == "--max-num-batched-tokens")
            .expect("tiny ctx still raises the floor");
        assert_eq!(argv[b + 1], "4096");
        std::fs::remove_dir_all(&tmp).ok();
    }

    #[test]
    fn unit__mistralrs_staging__hf_directory_bypasses_shard_view() {
        // With a staging root set (production shape), a directory row must
        // come back UNTOUCHED: the shard-view farm would stage an empty
        // view (only *.gguf siblings match) and hand the engine a
        // nonexistent path.
        let tmp =
            std::env::temp_dir().join(format!("blazar-mistralrs-stage-{}", std::process::id()));
        let hf = tmp.join("model.d");
        let staging = tmp.join("staging-root");
        std::fs::create_dir_all(&hf).expect("hf dir");
        std::fs::create_dir_all(&staging).expect("staging root");
        let mut manifest = crate::engine::manifest::Manifest {
            tag: "v0.9.3".into(),
            build_number: 0,
            version_raw: "v0.9.3".into(),
            devices: vec![],
            flags: std::collections::BTreeSet::new(),
            spec_types: vec![],
            cache_types: Vec::new(),
            server_path: String::new(),
            ..Default::default()
        };
        manifest.server_path = "/nonexistent/mistralrs".into();
        let engine = MistralRsEngine::with_staging(manifest, Vec::new(), Some(staging));
        let (staged, mmproj) = engine.stage_model_view(&mistralrs_row(hf.to_str().unwrap_or("")));
        assert_eq!(staged, hf, "HF dir must serve from its raw location");
        assert!(mmproj.is_none());
        assert!(
            !staged.starts_with(tmp.join("staging-root")),
            "no view must be built for directory rows"
        );
        std::fs::remove_dir_all(&tmp).ok();
    }
}
