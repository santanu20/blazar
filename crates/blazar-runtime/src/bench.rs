//! Bench runner + measured autotune.
//!
//! `llama-bench` runs the cartesian product of comma-list args itself
//! (verified: -p/-n/-c/-t/-ctk/-ctv accept lists, `-o json` emits result
//! objects), so `tune --search` is ONE invocation. The parser is
//! header/field-name driven (json objects), order-independent.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use blazar_core::config::Config;
use blazar_core::hardware::Hardware;
use blazar_core::kv_quality;
use blazar_core::profile::{self, Endpoint, Profile, ProfileInput, TuningOverrides};
use blazar_core::store::{ProfileRow, Store};
use blazar_core::{BlazarDirs, ModelOverride};

/// One `llama-bench` result row. Accepts both dialects:
/// - real `-o json` (verified b10816): `avg_ts`, `n_prompt`/`n_gen`
/// - stub / older: `t/s`, `test`
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub struct BenchRow {
    #[serde(rename = "t/s", alias = "avg_ts", default)]
    pub ts: f64,
    #[serde(default)]
    pub test: String,
    #[serde(default)]
    pub n_ctx: Option<u64>,
    #[serde(default)]
    pub n_threads: Option<u64>,
    #[serde(default, rename = "type_k")]
    pub type_k: Option<String>,
    #[serde(default, rename = "type_v")]
    pub type_v: Option<String>,
    #[serde(default)]
    pub n_prompt: Option<u64>,
    #[serde(default)]
    pub n_gen: Option<u64>,
    /// llama-bench encodes fa as -1 auto / 0 off / 1 on.
    #[serde(default)]
    pub flash_attn: Option<i64>,
    #[serde(default)]
    pub n_batch: Option<u64>,
}

impl BenchRow {
    /// Test name: explicit, or derived (`n_gen == 0` -> `pp`, else `tg`).
    #[must_use]
    pub fn test_name(&self) -> String {
        if !self.test.is_empty() {
            return self.test.clone();
        }
        match (self.n_prompt, self.n_gen) {
            (Some(p), Some(0)) => format!("pp{p}"),
            (Some(0), Some(g)) => format!("tg{g}"),
            (Some(p), Some(_)) => format!("pp{p} @ tg"),
            _ => String::new(),
        }
    }
}

/// Everything `tune` needs to compile+benchmark+persist a profile.
pub struct Tuner<'a> {
    pub dirs: &'a BlazarDirs,
    /// Path to llama-bench binary (usually next to llama-server in the
    /// engine dir).
    pub bench_bin: PathBuf,
}

/// One measured arm of a spec-mode race ([`Tuner::race_one_mode`]):
/// single-stream wall tok/s plus, when the caller asked for parity
/// probes, the greedy completion text per probe prompt (empty on the
/// manual `tune --spec-race` lane, which passes no prompts).
#[derive(Debug, Clone, PartialEq)]
pub struct RaceArmOutcome {
    pub tok_per_s: f64,
    pub greedy_outputs: Vec<String>,
}

/// Generation cap for the parity probes: long enough that a diverging
/// arm has room to show it, short enough to keep the race bounded.
pub const PARITY_PROBE_TOKENS: u32 = 32;

/// One `tune --load` A/B measurement: wall seconds (spawn->ready +
/// first-chat) for the warmup and no-warmup variants of the same argv.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoadProbe {
    pub warmup_secs: f64,
    pub no_warmup_secs: f64,
}

/// Aggregate generation tok/s with one vs two identical children
/// (`tune --replicas`). Adoption is the caller's policy (>1.3x).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReplicaSearch {
    pub r1_tps: f64,
    pub r2_tps: f64,
}

/// `--cache-reuse` grid result (`tune --cache-reuse`): measured warm
/// second-chat wall seconds per N value, plus the grid's best N.
/// Adoption is the caller's policy (best < 0.95x the current default).
#[derive(Debug, Clone, PartialEq)]
pub struct CacheReuseSearch {
    /// ((`cache_reuse` N, warm chat wall secs)) per grid point, in grid order.
    pub grid: Vec<(u32, f64)>,
    /// N with the lowest warm-chat wall time.
    pub best: u32,
}

/// `MoE` cache grid result (`tune --moe-cache`, llama.cpp #30966): decode
/// tok/s of the no-cache baseline plus one measurement per
/// (`--moe-cache-mib` x `--moe-cache-cpu-share`) grid point. Adoption is
/// the caller's policy (`moe_cache_recommend`'s >5% gate).
#[derive(Debug, Clone, PartialEq)]
pub struct MoeCacheSearch {
    /// Decode tok/s with neither MoE-cache flag set.
    pub baseline_tps: f64,
    /// (`--moe-cache-mib` MiB, `--moe-cache-cpu-share` share, decode tok/s)
    /// per grid point, in grid order.
    pub rows: Vec<(u64, f32, f64)>,
}

/// Argmax over the measured grid with deterministic tie-breaking
/// (equal tok/s prefers the smaller cache first, then the smaller CPU
/// share - both cheaper) and a >5% noise gate against the measured
/// baseline, mirroring the spec-decode race policy: a cache config that
/// does not CLEARLY beat running without it is not adopted.
#[must_use]
pub fn moe_cache_recommend(baseline_tps: f64, rows: &[(u64, f32, f64)]) -> Option<(u64, f32)> {
    let best = rows.iter().max_by(|a, b| {
        a.2.total_cmp(&b.2)
            .then_with(|| b.0.cmp(&a.0))
            .then_with(|| b.1.total_cmp(&a.1))
    })?;
    if rows.is_empty() || best.2 <= baseline_tps * 1.05 {
        return None;
    }
    Some((best.0, best.1))
}

/// Base argv for the warmup A/B: drop endpoint/session/persisted-state
/// PAIRS and any explicit warmup flags so the two variants differ ONLY
/// in the warmup axis.
#[must_use]
pub fn strip_for_load(base_argv: &[String]) -> Vec<String> {
    let mut argv: Vec<String> = Vec::new();
    let mut it = base_argv.iter().peekable();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--host" | "--port" | "--slot-save-path" | "--lookup-cache-dynamic" => {
                let _ = it.next(); // consume the value
            }
            "--no-warmup" | "--warmup" => {}
            _ => argv.push(a.clone()),
        }
    }
    argv
}

/// Base argv for the spec-axis searches: drop endpoint/session pairs and
/// ALL persisted speculation PAIRS (spec type, typed ngram knobs, lookup
/// cache). The lookup cache would leak drafts between candidates and any
/// inherited spec type would cross-contaminate the compared axis.
#[must_use]
pub fn strip_spec_axis(base_argv: &[String]) -> Vec<String> {
    let mut argv: Vec<String> = Vec::new();
    let mut it = base_argv.iter().peekable();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--host"
            | "--port"
            | "--slot-save-path"
            | "--lookup-cache-dynamic"
            | "--spec-type"
            | "--spec-ngram-simple-size-m"
            | "--spec-ngram-simple-size-n"
            | "--spec-ngram-simple-min-hits"
            | "--spec-ngram-map-k-size-m"
            | "--spec-ngram-map-k-size-n"
            | "--spec-ngram-map-k-min-hits"
            | "--spec-ngram-map-k4v-size-m"
            | "--spec-ngram-map-k4v-size-n"
            | "--spec-ngram-map-k4v-min-hits"
            | "--spec-ngram-mod-n-match"
            | "--spec-ngram-mod-n-max"
            | "--spec-ngram-mod-n-min" => {
                let _ = it.next(); // consume the value
            }
            _ => argv.push(a.clone()),
        }
    }
    argv
}

/// Locate a llama-bench in an installed engine directory. Engine assets
/// unpack into either the classic `llama-<tag>` dir or vendor-suffixed
/// per-arch dirs (`llama-bNNNN-bin-ubuntu-cuda-13.0-sm89-x64`), so the
/// search walks the engine dir for the real layout instead of assuming
/// one path shape (shallowest match = deterministic). Only llamacpp
/// rows are scanned (mistralrs/sglang engines ship no llama-bench), the
/// active engine wins. A candidate only counts when `llama-server` sits
/// in the SAME dir - the Tuner spawns load/replica probes from
/// `bench_bin.parent()` and a tool-only dir would break them with a
/// confusing error later. A manually registered `local` engine may
/// lack llama-bench entirely; no external fallback paths - blazar is
/// self-contained, and the error names remedies that actually produce
/// a bench binary.
pub fn find_bench_bin(dirs: &BlazarDirs) -> Result<PathBuf> {
    let store = Store::open(dirs)?;
    let engines = store.list_engines()?;
    let llamacpp: Vec<_> = engines
        .iter()
        .filter(|e| e.kind == blazar_core::engine_kind::EngineKind::LlamaCpp)
        .collect();
    if llamacpp.is_empty() {
        return Err(anyhow!(
            "no engine installed; run `blazar engine update` (prebuilt \
             per-arch CUDA assets ship llama-server only - `blazar engine \
             build cuda` builds the full tool set, incl. llama-bench)"
        ));
    }
    let ordered: Vec<_> = llamacpp
        .iter()
        .filter(|e| e.active)
        .chain(llamacpp.iter().filter(|e| !e.active))
        .collect();
    for e in ordered {
        let bench_name = crate::tool_file_name("llama-bench");
        let server_name = crate::tool_file_name("llama-server");
        let engine_dir = dirs.engines_dir().join(&e.tag);
        // Reuse the engine module's symlink-safe walk (F86): it finds the
        // binary under any unpack layout and picks the shallowest match.
        let Ok(bench) = crate::engine::find_engine_binary(&engine_dir, &[bench_name.as_str()])
        else {
            continue;
        };
        if bench
            .parent()
            .is_some_and(|d| d.join(&server_name).exists())
        {
            return Ok(bench);
        }
    }
    Err(anyhow!(
        "no llama-bench found in any installed engine. Prebuilt per-arch \
         CUDA assets ship llama-server only; `blazar engine build cuda` \
         builds the full tool set (incl. llama-bench), or register a full \
         bundle: `blazar engine local <dir>`"
    ))
}

/// Default bench grid: prompt processing + generation, 2 reps.
#[must_use]
pub fn default_bench_args() -> Vec<String> {
    vec![
        "-p".into(),
        "512,2048".into(),
        "-n".into(),
        "128".into(),
        "-r".into(),
        "2".into(),
    ]
}

/// Sequential requests every client thread sends during one `-np` race
/// candidate; three keeps a 64-token chat from making the aggregate a
/// one-shot timing.
const SLOT_RACE_ROUNDS: u32 = 3;

impl Tuner<'_> {
    /// Run llama-bench once with the given grid args; returns parsed rows.
    pub fn run(&self, model: &Path, grid_args: &[String]) -> Result<Vec<BenchRow>> {
        let out = std::process::Command::new(&self.bench_bin)
            .arg("-o")
            .arg("json")
            .arg("-m")
            .arg(model)
            .args(grid_args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .with_context(|| format!("spawn {}", self.bench_bin.display()))?;
        if !out.status.success() {
            return Err(anyhow!(
                "llama-bench exited {}: {}",
                out.status,
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        let stdout = String::from_utf8_lossy(&out.stdout);
        parse_bench_json(&stdout)
    }

    /// Live-serving slots search: for each `-np` candidate, spawn the
    /// real llama-server (argv cloned from the compiled profile, ports
    /// ephemeral), drive `clients` concurrent non-stream chats, and
    /// measure aggregate wall tokens/s. llama-bench cannot see slot
    /// concurrency - this is the only honest axis for `-np`.
    pub fn slots_search(
        &self,
        base_argv: &[String],
        clients: u32,
        candidates: &[u32],
        idle_secs: u64,
    ) -> Result<Vec<(u32, f64)>> {
        let server_bin = self
            .bench_bin
            .parent()
            .map(|p| p.join("llama-server"))
            .filter(|p| p.exists())
            .ok_or_else(|| anyhow!("llama-server not found next to llama-bench"))?;
        let mut out = Vec::new();
        for np in candidates {
            if *np > clients.max(1) {
                continue; // more slots than clients measures nothing
            }
            let port = ephemeral_port()?;
            // Strip endpoint/slot PAIRS (flag + value), then set ours.
            let mut argv: Vec<String> = Vec::new();
            let mut it = base_argv.iter().peekable();
            while let Some(a) = it.next() {
                match a.as_str() {
                    "--host" | "--port" | "-np" | "--slot-save-path" => {
                        let _ = it.next(); // consume the value
                    }
                    _ => argv.push(a.clone()),
                }
            }
            argv.extend([
                "--host".to_string(),
                "127.0.0.1".to_string(),
                "--port".to_string(),
                port.to_string(),
                "-np".to_string(),
                np.to_string(),
            ]);
            let err_log = search_stderr_log(port);
            let mut child = spawn_search_server(&server_bin, &argv, &err_log)?;
            let ok = wait_ready(&mut child, port, 120.0);
            let tps = if ok {
                drive_concurrent_multi(&[port], clients.max(1), SLOT_RACE_ROUNDS)
                    .map(|report| report.tok_per_s)
                    .ok()
            } else {
                None
            };
            // Single pid we spawned; never a group.
            let _ = child.kill();
            let _ = child.wait();
            match tps {
                Some(t) => out.push((*np, t)),
                None => {
                    anyhow::bail!("slots search: server at -np {np} never became ready or served")
                }
            }
            std::thread::sleep(std::time::Duration::from_secs(idle_secs.max(1)));
        }
        if out.is_empty() {
            return Err(anyhow!(
                "no -np candidates ran (clients={clients}, candidates={candidates:?})"
            ));
        }
        Ok(out)
    }

    /// Live n-gram tuning search: for each (`size_m`, `min_hits`) candidate,
    /// spawn the real llama-server with `--spec-type ngram-simple` and the
    /// candidate's typed tuning flags, drive ONE non-stream chat (spec
    /// decoding is a single-stream win; concurrency would mask it), and
    /// measure wall tokens/s. llama-bench has no spec axis - this is the
    /// only honest measurement lane for ngram knobs.
    pub fn ngram_search(
        &self,
        base_argv: &[String],
        candidates: &[(u32, u32)],
        idle_secs: u64,
    ) -> Result<Vec<((u32, u32), f64)>> {
        let server_bin = self
            .bench_bin
            .parent()
            .map(|p| p.join("llama-server"))
            .filter(|p| p.exists())
            .ok_or_else(|| anyhow!("llama-server not found next to llama-bench"))?;
        let mut out = Vec::new();
        for &(m, h) in candidates {
            let port = ephemeral_port()?;
            let mut argv = strip_spec_axis(base_argv);
            argv.extend([
                "--host".to_string(),
                "127.0.0.1".to_string(),
                "--port".to_string(),
                port.to_string(),
                "--spec-type".to_string(),
                "ngram-simple".to_string(),
                "--spec-ngram-simple-size-m".to_string(),
                m.to_string(),
                "--spec-ngram-simple-size-n".to_string(),
                "8".to_string(),
                "--spec-ngram-simple-min-hits".to_string(),
                h.to_string(),
            ]);
            let err_log = search_stderr_log(port);
            let mut child = spawn_search_server(&server_bin, &argv, &err_log)?;
            let ok = wait_ready(&mut child, port, 120.0);
            let tps = if ok {
                drive_concurrent(port, 1).ok()
            } else {
                None
            };
            // Single pid we spawned; never a group.
            let _ = child.kill();
            let _ = child.wait();
            match tps {
                Some(t) => {
                    println!("  ngram size_m={m} min_hits={h}: {t:.1} tok/s");
                    out.push(((m, h), t));
                }
                None => anyhow::bail!(
                    "ngram search: server at size_m={m} min_hits={h} never became ready or served"
                ),
            }
            std::thread::sleep(std::time::Duration::from_secs(idle_secs.max(1)));
        }
        if out.is_empty() {
            anyhow::bail!("no ngram candidates ran ({candidates:?})");
        }
        Ok(out)
    }

    /// Spec-mode race (`tune --spec-race`): spawn the real llama-server
    /// once per candidate mode - dense (no speculation), ngram
    /// (`--spec-type ngram-simple` at engine defaults), dflash
    /// (`--spec-type draft-dflash` with the catalog's typed draft
    /// model), draft (`--spec-type draft-simple` with the catalog's
    /// draft model and the profile's n-max) - and measure single-stream
    /// wall tokens/s. Phase one of the two-phase spec search: the
    /// winning mode (if ngram) goes to [`Self::ngram_search`] for
    /// (`size_m`, `min_hits`) refinement; dflash and dense carry no
    /// refinable knobs on this axis. Only modes the engine's manifest
    /// advertises may race - the caller filters before invoking.
    /// `draft` additionally requires the caller to pass the draft
    /// pair (`path`, `n_max`) and the catalog's typed draft-dflash
    /// model resolved from the store; an advertised-but-unpaired
    /// dflash must not race (spawn-side compile would refuse to serve
    /// the resulting receipt).
    #[allow(clippy::too_many_arguments)]
    pub fn spec_mode_race(
        &self,
        base_argv: &[String],
        modes: &[String],
        idle_secs: u64,
        draft: Option<(&str, u32)>,
        dflash_draft: Option<&str>,
        ngram_knobs: Option<(u32, u32, u32)>,
        slo_ms: Option<f64>,
    ) -> Result<Vec<(String, f64)>> {
        let mut out = Vec::new();
        for mode in modes {
            let arm = self.race_one_mode(
                base_argv,
                mode,
                draft,
                dflash_draft,
                ngram_knobs,
                slo_ms,
                &[],
            )?;
            out.push((mode.clone(), arm.tok_per_s));
            std::thread::sleep(std::time::Duration::from_secs(idle_secs.max(1)));
        }
        if out.is_empty() {
            anyhow::bail!("no spec modes ran ({modes:?})");
        }
        Ok(out)
    }

    /// One arm of a spec-mode race: spawn the real llama-server in
    /// `mode`, measure single-stream wall tokens/s, then - when
    /// `parity_prompts` is non-empty - capture one greedy completion
    /// per prompt BEFORE the child dies. The parity outputs feed the
    /// scheduled autotune loop's quality gate: verified speculation is
    /// output-equivalent by construction, so a divergence between a
    /// speculation arm and the dense reference is a numerical
    /// regression the adoption decision must refuse. The manual
    /// `tune --spec-race` lane passes no prompts and gets exactly the
    /// historical behavior.
    // Natural race-config surface: one parameter per speculation axis
    // (dense/draft pair/dflash/ngram shape) plus the SLO and parity
    // capture - bundling would invent a config struct only this seam
    // reads.
    #[allow(clippy::too_many_arguments)]
    pub fn race_one_mode(
        &self,
        base_argv: &[String],
        mode: &str,
        draft: Option<(&str, u32)>,
        dflash_draft: Option<&str>,
        ngram_knobs: Option<(u32, u32, u32)>,
        slo_ms: Option<f64>,
        parity_prompts: &[&str],
    ) -> Result<RaceArmOutcome> {
        let server_bin = self
            .bench_bin
            .parent()
            .map(|p| p.join("llama-server"))
            .filter(|p| p.exists())
            .ok_or_else(|| anyhow!("llama-server not found next to llama-bench"))?;
        let port = ephemeral_port()?;
        let mut argv = strip_spec_axis(base_argv);
        argv.extend([
            "--host".to_string(),
            "127.0.0.1".to_string(),
            "--port".to_string(),
            port.to_string(),
        ]);
        match mode {
            "dense" => {}
            "ngram" => {
                argv.extend(["--spec-type".to_string(), "ngram-simple".to_string()]);
                // Tuned n-gram shape (from `tune --ngram` /
                // ngram_* config): without it the arm races engine
                // defaults, which measured as a dead tie against
                // dense and biased every later spec=auto resolution.
                if let Some((size_m, size_n, min_hits)) = ngram_knobs.filter(|(m, _, _)| *m > 0) {
                    argv.extend([
                        "--spec-ngram-simple-size-m".to_string(),
                        size_m.to_string(),
                        "--spec-ngram-simple-size-n".to_string(),
                        size_n.to_string(),
                        "--spec-ngram-simple-min-hits".to_string(),
                        min_hits.to_string(),
                    ]);
                }
            }
            "dflash" => {
                // The typed draft-dflash arm must run the catalog's
                // draft model exactly as a spawn would: without it the
                // engine boots a draft-free shape spawn-side compile
                // refuses, and the receipt could never be served.
                let path = dflash_draft.ok_or_else(|| {
                    anyhow!("spec race: dflash mode requested but no draft-dflash pair resolved")
                })?;
                argv.extend([
                    "--spec-type".to_string(),
                    "draft-dflash".to_string(),
                    "--spec-draft-model".to_string(),
                    path.to_string(),
                ]);
            }
            "draft" => {
                let (path, n_max) = draft.ok_or_else(|| {
                    anyhow!("spec race: draft mode requested but no draft pair resolved")
                })?;
                argv.extend([
                    "--spec-type".to_string(),
                    "draft-simple".to_string(),
                    "--spec-draft-model".to_string(),
                    path.to_string(),
                    "--spec-draft-n-max".to_string(),
                    n_max.to_string(),
                ]);
            }
            other => anyhow::bail!("spec race: unknown mode {other:?}"),
        }
        let err_log = search_stderr_log(port);
        let mut child = spawn_search_server(&server_bin, &argv, &err_log)?;
        let ok = wait_ready(&mut child, port, 120.0);
        let report = if ok {
            drive_concurrent_multi(&[port], 1, 1).ok()
        } else {
            None
        };
        // Parity probes ride the still-warm child (after the timing
        // drive, before the kill): each probe is one greedy completion
        // whose text the caller compares against the dense reference.
        // A probe failure fails the arm - an unreadable output is not
        // parity evidence.
        let greedy_outputs = if report.is_some() && !parity_prompts.is_empty() {
            parity_prompts
                .iter()
                .map(|p| chat_greedy_text(port, p, PARITY_PROBE_TOKENS))
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        // Single pid we spawned; never a group.
        let _ = child.kill();
        let _ = child.wait();
        let Some(report) = report else {
            // Quote the child's own stderr (captured per-port): an
            // early death is usually OOM or a rejected flag, and the
            // child's words beat a generic readiness timeout.
            let tail: String = std::fs::read_to_string(&err_log)
                .map(|s| {
                    s.lines()
                        .rev()
                        .take(8)
                        .collect::<Vec<_>>()
                        .into_iter()
                        .rev()
                        .collect::<Vec<_>>()
                        .join("\n")
                })
                .unwrap_or_default();
            anyhow::bail!(
                "spec race: server in mode {mode} never became ready or served; \
                 child stderr tail:\n{tail}"
            );
        };
        let t = report.tok_per_s;
        println!("  spec mode {mode}: {t:.1} tok/s");
        if let Some(slo_ms) = slo_ms {
            print_slo_receipt(&report.request_ms, report.wall_secs, slo_ms);
        }
        Ok(RaceArmOutcome {
            tok_per_s: t,
            greedy_outputs,
        })
    }

    /// `--cache-reuse N` grid search (`tune --cache-reuse`): for each N in
    /// {0, 256, 512} spawn the real llama-server, send the SAME long prompt
    /// twice, and measure the WALL seconds of the SECOND (warm, cache-hit)
    /// chat. The prompt is built from one repeated sentence so the engine's
    /// chunked-prompt cache can reuse it. N=0 omits the flag (upstream
    /// default: cache reuse disabled); Blazar's shipped default is 256, so
    /// adoption must beat 256 by >5% - printing the whole grid keeps the
    /// verdict honest even when nothing wins.
    pub fn cache_reuse_search(
        &self,
        base_argv: &[String],
        idle_secs: u64,
    ) -> Result<CacheReuseSearch> {
        let server_bin = self
            .bench_bin
            .parent()
            .map(|p| p.join("llama-server"))
            .filter(|p| p.exists())
            .ok_or_else(|| anyhow!("llama-server not found next to llama-bench"))?;
        // ~800+ tokens of deterministic filler: one sentence repeated far
        // past the 256-token chunk watermark so partial-chunk reuse cannot
        // fake a hit.
        let long_prompt =
            "The lighthouse keeper logged the tide twice a day and mailed the ledger monthly. "
                .repeat(64);
        let mut grid = Vec::new();
        for n in [0u32, 256, 512] {
            let port = ephemeral_port()?;
            // Strip endpoint/session/persisted-cache PAIRS plus any prior
            // --cache-reuse so candidates differ ONLY in the reuse axis.
            let mut argv: Vec<String> = Vec::new();
            let mut it = base_argv.iter().peekable();
            while let Some(a) = it.next() {
                match a.as_str() {
                    "--host" | "--port" | "--slot-save-path" | "--cache-reuse" => {
                        let _ = it.next(); // consume the value
                    }
                    _ => argv.push(a.clone()),
                }
            }
            argv.extend([
                "--host".to_string(),
                "127.0.0.1".to_string(),
                "--port".to_string(),
                port.to_string(),
            ]);
            if n > 0 {
                argv.extend(["--cache-reuse".to_string(), n.to_string()]);
            }
            let err_log = search_stderr_log(port);
            let mut child = spawn_search_server(&server_bin, &argv, &err_log)?;
            let warm_secs = if wait_ready(&mut child, port, 180.0) {
                // Prime, then measure the warm pass (the cache-hit lane).
                chat_secs(port, &long_prompt)
                    .ok()
                    .and_then(|_| chat_secs(port, &long_prompt).ok())
            } else {
                None
            };
            // Single pid we spawned; never a group.
            let _ = child.kill();
            let _ = child.wait();
            let Some(secs) = warm_secs else {
                anyhow::bail!("cache-reuse search: server at N={n} never became ready or served");
            };
            println!("  cache-reuse {n}: warm chat {secs:.2}s");
            grid.push((n, secs));
            std::thread::sleep(std::time::Duration::from_secs(idle_secs.max(1)));
        }
        let best = grid
            .iter()
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(n, _)| *n)
            .ok_or_else(|| anyhow!("cache-reuse grid ran empty"))?;
        Ok(CacheReuseSearch { grid, best })
    }

    /// Last few error-looking lines from a search arm's stderr log, joined for a
    /// teaching tail. Missing log or a silent crash yields an empty string - the
    /// caller's message stays useful either way.
    fn last_error_lines(path: &std::path::Path, take: usize) -> String {
        std::fs::read_to_string(path)
            .unwrap_or_default()
            .lines()
            .filter(|l| {
                l.contains(" E ")
                    || l.to_lowercase().contains("error")
                    || l.to_lowercase().contains("failed")
            })
            .rev()
            .take(take)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect::<Vec<_>>()
            .join(" | ")
    }

    /// `MoE` cache grid (`tune --moe-cache`, llama.cpp #30966): spawn the
    /// real llama-server once per grid point - baseline (no flags), then
    /// every (`--moe-cache-mib` x `--moe-cache-cpu-share`) combination -
    /// and measure single-client decode tok/s on each. The CPU share
    /// routes missed experts to host experts instead of uploading them,
    /// so the grid exposes the upload-vs-CPU tradeoff on THIS box rather
    /// than the upstream simulator's replay of it.
    pub fn moe_cache_search(
        &self,
        base_argv: &[String],
        mibs: &[u64],
        shares: &[f32],
        idle_secs: u64,
    ) -> Result<MoeCacheSearch> {
        // One spawn+measure per arm; the struct keeps the grid readable.
        struct MoeArm {
            point: Option<(u64, f32)>,
            argv: Vec<String>,
        }
        let server_bin = self
            .bench_bin
            .parent()
            .map(|p| p.join("llama-server"))
            .filter(|p| p.exists())
            .ok_or_else(|| anyhow!("llama-server not found next to llama-bench"))?;
        if mibs.is_empty() || shares.is_empty() {
            anyhow::bail!("moe-cache grid ran empty - pass at least one mib and one share");
        }
        // Strip endpoint/session/persisted-state PAIRS plus any prior
        // moe-cache flags so candidates differ ONLY in the cache axes.
        let mut base = Vec::new();
        let mut it = base_argv.iter().peekable();
        while let Some(a) = it.next() {
            match a.as_str() {
                "--host"
                | "--port"
                | "--slot-save-path"
                | "--moe-cache-mib"
                | "--moe-cache-cpu-share" => {
                    let _ = it.next(); // consume the value
                }
                _ => base.push(a.clone()),
            }
        }
        // Baseline arm first, then the grid.
        let mut arms = vec![MoeArm {
            point: None,
            argv: base.clone(),
        }];
        for &mib in mibs {
            for &share in shares {
                let mut argv = base.clone();
                argv.push("--moe-cache-mib".to_string());
                argv.push(mib.to_string());
                argv.push("--moe-cache-cpu-share".to_string());
                argv.push(share.to_string());
                arms.push(MoeArm {
                    point: Some((mib, share)),
                    argv,
                });
            }
        }
        let mut baseline_tps = 0.0;
        let mut rows = Vec::new();
        for MoeArm { point, argv } in &arms {
            let port = ephemeral_port()?;
            let mut argv = argv.clone();
            argv.extend([
                "--host".to_string(),
                "127.0.0.1".to_string(),
                "--port".to_string(),
                port.to_string(),
            ]);
            let err_log = search_stderr_log(port);
            let mut child = spawn_search_server(&server_bin, &argv, &err_log)?;
            let tps = if wait_ready(&mut child, port, 180.0) {
                // Warm the graph + caches, then measure steady decode.
                let _ = chat_secs(port, "hi");
                drive_concurrent_multi(&[port], 1, 3)
                    .map(|report| report.tok_per_s)
                    .ok()
            } else {
                None
            };
            // Single pid we spawned; never a group.
            let _ = child.kill();
            let _ = child.wait();
            let Some(tps) = tps else {
                // Surface the engine's own last words: a refusal like
                // "MoE cache requires a GPU backend" is the actual verdict.
                let tail = Self::last_error_lines(&err_log, 2);
                anyhow::bail!(
                    "moe-cache search: server at {point:?} never became ready or served{}",
                    if tail.is_empty() {
                        String::new()
                    } else {
                        format!(" - engine said: {tail}")
                    }
                );
            };
            match point {
                None => {
                    println!("  moe-cache baseline (no cache): {tps:.1} tok/s");
                    baseline_tps = tps;
                }
                Some((mib, share)) => {
                    println!("  moe-cache mib={mib} cpu-share={share}: {tps:.1} tok/s");
                    rows.push((*mib, *share, tps));
                }
            }
            std::thread::sleep(std::time::Duration::from_secs(idle_secs.max(1)));
        }
        Ok(MoeCacheSearch { baseline_tps, rows })
    }

    /// Warmup-axis A/B probe (`tune --load`): spawn the real llama-server
    /// twice, differing ONLY in `--no-warmup`, and measure spawn->ready
    /// plus the first chat round-trip. Warmup trades startup seconds for
    /// first-token latency; the metric prices both into one number. The
    /// no-warmup variant runs FIRST so the second (warmup) spawn enjoys
    /// the warm page cache - biasing AGAINST adoption, which is the safe
    /// direction for a knob that disables an engine default.
    pub fn load_search(&self, base_argv: &[String], idle_secs: u64) -> Result<LoadProbe> {
        let server_bin = self
            .bench_bin
            .parent()
            .map(|p| p.join("llama-server"))
            .filter(|p| p.exists())
            .ok_or_else(|| anyhow!("llama-server not found next to llama-bench"))?;
        let base = strip_for_load(base_argv);
        let mut probe = LoadProbe {
            warmup_secs: 0.0,
            no_warmup_secs: 0.0,
        };
        for warmup in [false, true] {
            let port = ephemeral_port()?;
            let mut argv = base.clone();
            argv.extend([
                "--host".to_string(),
                "127.0.0.1".to_string(),
                "--port".to_string(),
                port.to_string(),
            ]);
            if !warmup {
                argv.push("--no-warmup".to_string());
            }
            let t0 = std::time::Instant::now();
            let err_log = search_stderr_log(port);
            let mut child = spawn_search_server(&server_bin, &argv, &err_log)?;
            let total = if let (true, Ok(first)) =
                (wait_ready(&mut child, port, 180.0), first_chat_secs(port))
            {
                t0.elapsed().as_secs_f64() + first
            } else {
                // Single pid we spawned; never a group.
                let _ = child.kill();
                let _ = child.wait();
                anyhow::bail!("load search: server (warmup={warmup}) never became ready or served");
            };
            // Single pid we spawned; never a group.
            let _ = child.kill();
            let _ = child.wait();
            if warmup {
                probe.warmup_secs = total;
            } else {
                probe.no_warmup_secs = total;
            }
            std::thread::sleep(std::time::Duration::from_secs(idle_secs.max(1)));
        }
        Ok(probe)
    }

    /// `tune --replicas`: measure aggregate generation throughput with one
    /// vs two identical children; the caller decides adoption (>1.3x).
    pub fn replica_search(&self, base_argv: &[String], idle_secs: u64) -> Result<ReplicaSearch> {
        let server_bin = self
            .bench_bin
            .parent()
            .map(|p| p.join("llama-server"))
            .filter(|p| p.exists())
            .ok_or_else(|| anyhow!("llama-server not found next to llama-bench"))?;
        let base = strip_for_load(base_argv);
        let spawn_on = |port: u16| -> Result<std::process::Child> {
            let mut argv = base.clone();
            argv.extend([
                "--host".to_string(),
                "127.0.0.1".to_string(),
                "--port".to_string(),
                port.to_string(),
            ]);
            spawn_search_server(&server_bin, &argv, &search_stderr_log(port))
        };

        // Run A: single child.
        let p1 = ephemeral_port()?;
        let mut a = spawn_on(p1)?;
        if !wait_ready(&mut a, p1, 180.0) {
            let _ = a.kill();
            let _ = a.wait();
            anyhow::bail!("replica search: baseline child never became ready");
        }
        let r1_tps = drive_concurrent_multi(&[p1], 8, 3).map(|report| report.tok_per_s);
        // Single pid we spawned; never a group.
        let _ = a.kill();
        let _ = a.wait();
        let r1_tps = r1_tps?;
        std::thread::sleep(std::time::Duration::from_secs(idle_secs.max(1)));

        // Run B: two identical children (same argv, distinct ports).
        let p2 = ephemeral_port()?;
        let p3 = ephemeral_port()?;
        let mut b1 = spawn_on(p2)?;
        let mut b2 = spawn_on(p3)?;
        let ready2 = wait_ready(&mut b1, p2, 180.0);
        let ready3 = wait_ready(&mut b2, p3, 180.0);
        if !(ready2 && ready3) {
            let _ = b1.kill();
            let _ = b1.wait();
            let _ = b2.kill();
            let _ = b2.wait();
            anyhow::bail!(
                "replica search: second child never became ready - the card likely \
                 cannot hold two copies (VRAM/ RAM); keep replicas = 1"
            );
        }
        let r2_tps = drive_concurrent_multi(&[p2, p3], 8, 3).map(|report| report.tok_per_s);
        // Single pids we spawned; never a group.
        let _ = b1.kill();
        let _ = b1.wait();
        let _ = b2.kill();
        let _ = b2.wait();
        let r2_tps = r2_tps?;
        Ok(ReplicaSearch { r1_tps, r2_tps })
    }

    /// Plain `blazar bench <model>`: one deterministic profile, no grid.
    pub fn bench_default(&self, model: &Path) -> Result<Vec<BenchRow>> {
        self.bench_default_threads(model, None)
    }

    /// `bench_default` with the serving profile's thread pin: receipts
    /// must measure the same thread shape the daemon serves with - an
    /// unpinned llama-bench run reports its own default (8) while the
    /// adopted profile may serve on all cores, and the stored numbers
    /// then mislead every later tune decision.
    pub fn bench_default_threads(
        &self,
        model: &Path,
        threads: Option<u32>,
    ) -> Result<Vec<BenchRow>> {
        let mut args = default_bench_args();
        if let Some(t) = threads {
            args.extend(["--threads".to_string(), t.to_string()]);
        }
        self.run(model, &args)
    }

    /// Compile + persist a profile with explicit overrides (tune --ctx).
    pub fn adopt(
        &self,
        store: &Store,
        input: &ProfileInput<'_>,
        overrides: &TuningOverrides,
    ) -> Result<blazar_core::Profile> {
        let profile =
            profile::compile(input, overrides).map_err(|e| anyhow::anyhow!("profile: {e}"))?;
        persist_profile(store, input, overrides, &profile, &[], 0.0)?;
        Ok(profile)
    }

    /// Grid axis names (`ctx`/`nthreads`/`threads`) mirror each other on
    /// purpose: one is the loop variable, the other the winning knob.
    #[allow(clippy::similar_names, clippy::too_many_lines)]
    /// `blazar tune <model> --search`: grid {ctx, kv-quant, threads} and
    /// adopt the argmax by mean generation (tg) throughput. Returns the
    /// winning profile plus all rows for display.
    pub fn tune_search(
        &self,
        store: &Store,
        input: &ProfileInput<'_>,
    ) -> Result<(Profile, TuningOverrides, Vec<BenchRow>)> {
        let (profile, winning, grid_rows, score) = self.tune_search_screen(input)?;
        persist_profile(store, input, &winning, &profile, &grid_rows, score)?;
        Ok((profile, winning, grid_rows))
    }

    // the tune grid is one linear pipeline (validate -> gate ->
    // argmax -> compile); stages share locals, extraction would
    // thread five params through each
    #[allow(clippy::too_many_lines)]
    /// The measurement half of `tune_search`: run the llama-bench grid
    /// under the KV quality gate and pick the winner, but persist
    /// nothing. `optimize --run` uses this to SCREEN a candidate before
    /// the gateway A/B decides adoption, so screening never writes
    /// profile rows, bench receipts, or ledger events by itself.
    pub fn tune_search_screen(
        &self,
        input: &ProfileInput<'_>,
    ) -> Result<(Profile, TuningOverrides, Vec<BenchRow>, f64)> {
        // Validation gate: profile must compile before we spawn anything.
        // The compiled default also fixes the TARGET context every KV
        // candidate must be quality-evidenced at (the grid never varies
        // ctx, so one compile answers for all combos below).
        let base_profile = profile::compile(input, &TuningOverrides::default())
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let threads = input.hardware.physical_cores.max(1);
        // Grid axes llama-bench actually supports (verified b10816):
        // threads x KV-quant x flash-attn x batch. (No -c axis: ctx is a
        // server-launch knob.)
        //
        // Hardware-shaped grid, budget-neutral: a GPU lane spends its
        // cells on the 4-grade KV ladder (decode is bandwidth-bound, so
        // the deeper grades are real candidates) and drops the
        // threads/batch axes, which barely move tg there; a CPU lane
        // keeps the legacy axes - threads move tg on CPU and exotic KV
        // grades are spottier there.
        //
        // The engine refuses a quantized V cache unless flash-attn is on
        // (hard context-creation error that aborts the WHOLE llama-bench
        // run - receipt: b11946 CUDA, qwen3-0.6b), so the legal search
        // space is conditional per fa leg instead of a cartesian product:
        //   fa=on  -> full KV ladder on both sides
        //   fa=off -> f16 V (mandatory) x the K-side ladder (K quantizes
        //             fine without fa - the same differential the
        //             profile's fa-off rule keeps)
        // One llama-bench run per leg, rows merged before the argmax; the
        // KV axis is never silently dropped for a legal combo again.
        let kv_ladder = if input.hardware.has_gpu() {
            "f16,q8_0,q5_0,q4_0"
        } else {
            "f16,q8_0"
        };
        let cpu_axes = |kv_k: &str, kv_v: &str, fa: &str| {
            vec![
                "-t".into(),
                format!("{},{}", threads, threads.saturating_sub(2).max(1)),
                "-ctk".into(),
                kv_k.into(),
                "-ctv".into(),
                kv_v.into(),
                "-fa".into(),
                fa.into(),
                "-b".into(),
                "2048,1024".into(),
            ]
        };
        let gpu_axes = |kv_k: &str, kv_v: &str, fa: &str| {
            vec![
                "-t".into(),
                threads.to_string(),
                "-ctk".into(),
                kv_k.into(),
                "-ctv".into(),
                kv_v.into(),
                "-fa".into(),
                fa.into(),
                "-b".into(),
                "2048".into(),
            ]
        };
        let mut legs: Vec<Vec<String>> = if input.hardware.has_gpu() {
            vec![
                gpu_axes(kv_ladder, kv_ladder, "on"),
                gpu_axes(kv_ladder, "f16", "off"),
            ]
        } else {
            vec![
                cpu_axes(kv_ladder, kv_ladder, "on"),
                cpu_axes(kv_ladder, "f16", "off"),
            ]
        };
        for leg in &mut legs {
            leg.extend(default_bench_args());
        }
        // Some engine/device combos still reject specific configurations
        // (e.g. q8_0 KV on some Vulkan drivers). Degrade a failed leg
        // instead of dying: collapse its KV axes to the first grade
        // (f16), then the batch axis. A leg that fails even then
        // contributes no rows; the argmax proceeds on what measured.
        let mut grid_rows: Vec<BenchRow> = Vec::new();
        for leg in &legs {
            for reduction in 0..=2 {
                let mut g = leg.clone();
                if reduction == 1 {
                    // KV-quant axis off - collapse every KV-axis value
                    // (the arg right after -ctk/-ctv) to its first leg;
                    // the flag name is the axis identity, so ladder
                    // width does not matter here.
                    for i in 0..g.len() {
                        if let Some(v) = (g[i] == "-ctk" || g[i] == "-ctv")
                            .then(|| g.get_mut(i + 1))
                            .flatten()
                        {
                            *v = v.split(',').next().unwrap_or(v).to_string();
                        }
                    }
                    tracing::warn!("tune: retrying fa leg without KV-quant axis");
                }
                if reduction == 2
                    && let Some(p) = g.iter().position(|v| v == "2048,1024")
                {
                    g[p] = "2048".into();
                    tracing::warn!("tune: retrying fa leg with default batch only");
                }
                match self.run(Path::new(input.model_path), &g) {
                    Ok(rows) => {
                        grid_rows.extend(rows);
                        break;
                    }
                    Err(e) => {
                        tracing::warn!("tune: fa-leg run failed: {e:#}");
                    }
                }
            }
        }
        if grid_rows.is_empty() {
            return Err(anyhow!("llama-bench rejected every fa leg"));
        }

        // Argmax by mean tg t/s across (threads, quant, fa, batch)
        // combos - restricted to combos whose KV grades carry measured
        // quality evidence at the profile's serving context. Throughput
        // alone must never adopt a degrading grade: the ppl registry is
        // the eligibility evidence, a grade without a measured rung for
        // THIS model at >= the compiled ctx stays out of the running,
        // and f16 is the always-eligible baseline. A model with no
        // receipts at all tunes over f16 only - the conservative
        // stance until a campaign measures more grades. The gate
        // decides only what the tuner adopts on its own; an explicit
        // `cache_type` model override remains the human override.
        let kv_eligible = |kv: &(String, String)| {
            (kv.0 == "f16"
                || kv_quality::grade_evidenced_at_ctx(input.model_name, &kv.0, base_profile.ctx))
                && (kv.1 == "f16"
                    || kv_quality::grade_evidenced_at_ctx(
                        input.model_name,
                        &kv.1,
                        base_profile.ctx,
                    ))
        };
        let mut skipped_grades: BTreeSet<String> = BTreeSet::new();
        let mut best: Option<(f64, Combo)> = None;
        for combo in combos(&grid_rows) {
            if !kv_eligible(&combo.kv) {
                for grade in [&combo.kv.0, &combo.kv.1] {
                    if grade != "f16" {
                        skipped_grades.insert(grade.clone());
                    }
                }
                continue;
            }
            let score = mean_tg(&grid_rows, &combo);
            if best.as_ref().is_none_or(|(b, ..)| score > *b) {
                best = Some((score, combo));
            }
        }
        if !skipped_grades.is_empty() {
            tracing::warn!(
                model = input.model_name,
                ctx = base_profile.ctx,
                grades = skipped_grades.iter().cloned().collect::<Vec<_>>().join(","),
                "tune: excluded faster KV grades lacking quality evidence at this context \
                 (measure them via the kv-quality campaign to widen eligibility; \
                 an explicit cache_type override is unaffected by this gate)"
            );
        }
        let Some((score, win)) = best else {
            return Err(anyhow!("llama-bench produced no tg rows"));
        };
        let winning = TuningOverrides {
            ctx: None,
            threads: Some(u32::try_from(win.threads).context("thread count overflow")?),
            kv_pair: Some(win.kv.clone()),
            // Legacy mirror for callers reading the bool; `kv_pair` above
            // is the authoritative grade pair at compile time.
            kv_quant: Some(win.kv.0 == "q8_0" && win.kv.1 == "q8_0"),
            fa: Some(win.fa_on),
            batch: Some(u32::try_from(win.batch).context("batch overflow")?),
            ubatch: None,
        };
        let profile = profile::compile(input, &winning).map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok((profile, winning, grid_rows, score))
    }
}

/// One measured combo: (threads, kv grade pair, fa-on?, batch).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Combo {
    pub threads: u64,
    /// (`type_k`, `type_v`) grades - "f16" when the row omits them.
    pub kv: (String, String),
    pub fa_on: bool,
    pub batch: u64,
}

/// Grade pair of a bench row (`f16` for absent `type_k`/`type_v`).
fn row_kv(r: &BenchRow) -> (String, String) {
    (
        r.type_k.clone().unwrap_or_else(|| "f16".into()),
        r.type_v.clone().unwrap_or_else(|| "f16".into()),
    )
}

fn combos(rows: &[BenchRow]) -> Vec<Combo> {
    let mut seen = BTreeSet::new();
    for r in rows {
        if !r.test_name().starts_with("tg") {
            continue;
        }
        seen.insert(Combo {
            threads: r.n_threads.unwrap_or(0),
            kv: row_kv(r),
            fa_on: r.flash_attn.unwrap_or(-1) == 1,
            batch: r.n_batch.unwrap_or(0),
        });
    }
    seen.into_iter().collect()
}

fn mean_tg(rows: &[BenchRow], want: &Combo) -> f64 {
    let hits: Vec<f64> = rows
        .iter()
        .filter(|r| {
            let cur = Combo {
                threads: r.n_threads.unwrap_or(0),
                kv: row_kv(r),
                fa_on: r.flash_attn.unwrap_or(-1) == 1,
                batch: r.n_batch.unwrap_or(0),
            };
            r.test_name().starts_with("tg") && &cur == want
        })
        .map(|r| r.ts)
        .collect();
    if hits.is_empty() {
        0.0
    } else {
        #[allow(clippy::cast_precision_loss)] // benchmark row counts are tiny
        return hits.iter().sum::<f64>() / hits.len() as f64;
    }
}

pub fn parse_bench_json(stdout: &str) -> Result<Vec<BenchRow>> {
    let trimmed = stdout.trim();
    if trimmed.starts_with('[') {
        return serde_json::from_str(trimmed).context("parse llama-bench json array");
    }
    // jsonl fallback
    let mut rows = Vec::new();
    for line in trimmed.lines() {
        if line.trim().starts_with('{') {
            rows.push(serde_json::from_str(line).context("parse llama-bench jsonl line")?);
        }
    }
    Ok(rows)
}

#[allow(clippy::similar_names)] // rows/bench_rows distinguished deliberately
fn persist_profile(
    store: &Store,
    input: &ProfileInput<'_>,
    tuning: &TuningOverrides,
    profile: &Profile,
    bench_rows: &[BenchRow],
    score: f64,
) -> Result<()> {
    let hash = args_hash(input, profile);
    // Tuning knobs are recorded via the winning argv (they ARE the
    // argv); `tuning` is not serialized separately - it is only quoted
    // in the ledger's adoption event below.
    let row = ProfileRow {
        model_name: input.model_name.to_string(),
        engine_tag: input.engine_tag.to_string(),
        args_hash: hash.clone(),
        args_json: serde_json::to_string(&profile.argv)?,
        benchmark_json: Some(serde_json::to_string(&BenchmarkPayload {
            score,
            rows: bench_rows.to_vec(),
        })?),
        updated_at: now_secs(),
    };
    store.upsert_profile(&row)?;
    // The winning config's llama-bench rows are also a valid engine-tagged
    // bench receipt: without this, `tune --search` adoptions leave the
    // bench_results table at the previous engine tag and doctor's
    // staleness row fires for a model that was JUST tuned. `workload`
    // distinguishes tune receipts from plain `blazar bench` ones.
    let quant = store
        .get_model(input.model_name)
        .ok()
        .flatten()
        .map(|m| m.quant);
    // Hardware provenance: a tune receipt without its hw fingerprint
    // cannot be told apart from another machine's numbers later, which
    // is exactly what the evidence-axes audit flagged. Derived from the
    // engine manifest (the binary that actually ran the grid).
    let hw = blazar_core::store::row_or_warn("engines.active", store.active_engine())
        .flatten()
        .and_then(|e| blazar_core::store::EvidenceAxes::hw_fingerprint_from_manifest(&e.manifest));
    store.put_bench_result_with_axes(
        input.model_name,
        input.engine_tag,
        &serde_json::to_string(bench_rows)?,
        &blazar_core::store::EvidenceAxes {
            quant: quant.clone(),
            hw_fingerprint: hw.clone(),
            workload: Some("tune-search".to_string()),
            profile_hash: Some(hash.clone()),
        },
    )?;
    // Optimization ledger: this persist IS an adoption. Record the
    // experiment identity (immutable), the raw grid measurements
    // (append-only), the adoption event with its justification, and
    // repoint active_profiles at the winning experiment. Errors
    // propagate on purpose - a profile without its evidence trail is
    // not silently adoptable; the ledger is the trust base every
    // future auto-optimization decision will be judged against.
    let experiment_id = store.insert_experiment(
        input.model_name,
        input.engine_tag,
        hw.as_deref(),
        quant.as_deref(),
        &row.args_json,
        &hash,
        "Throughput",
    )?;
    if !bench_rows.is_empty() {
        store.append_measurement(
            experiment_id,
            "llama-bench-grid",
            row.benchmark_json.as_deref().unwrap_or("[]"),
        )?;
    }
    let reason = if bench_rows.is_empty() {
        "manual overrides adopted (no grid measured on this path)".to_string()
    } else {
        let (k, v) = tuning
            .kv_pair
            .clone()
            .unwrap_or_else(|| ("f16".into(), "f16".into()));
        format!(
            "tune-search winner adopted: kv={k}/{v}, fa={}, threads={}, batch={}, \
             mean_tg={score:.1} tok/s (non-f16 grades quality-evidenced at the serving ctx)",
            tuning.fa.unwrap_or(false),
            tuning.threads.unwrap_or(0),
            tuning.batch.unwrap_or(0),
        )
    };
    store.append_event(experiment_id, "adopted", &reason)?;
    store.set_active_profile(input.model_name, input.engine_tag, experiment_id)?;
    Ok(())
}

#[derive(Debug, Serialize, Deserialize)]
pub struct BenchmarkPayload {
    pub score: f64,
    pub rows: Vec<BenchRow>,
}

/// sha256 over (`engine_tag` + overlay + config-relevant fields + model
/// mtime) - recompile when any input drifts.
#[must_use]
pub fn args_hash(input: &ProfileInput<'_>, profile: &Profile) -> String {
    let mtime = std::fs::metadata(input.model_path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    let mut h = Sha256::new();
    h.update(input.engine_tag.as_bytes());
    h.update(format!("{:?}", input.overlay).as_bytes());
    h.update(
        format!(
            "{}|{}|{}|{}|{}|{}",
            input.config.default_ctx,
            input.config.cache_reuse,
            input.config.cache_ram_mb,
            input.config.idle_sleep_secs,
            input.config.rpc_servers,
            input.config.spec,
        )
        .as_bytes(),
    );
    h.update(mtime.to_le_bytes());
    h.update(profile.argv.join("\x1f").as_bytes());
    hex::encode(h.finalize())
}

fn now_secs() -> i64 {
    i64::try_from(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs(),
    )
    .unwrap_or(i64::MAX)
}

/// Convenience: build a `ProfileInput` from stored state (used by CLI and
/// supervisor). `draft_path` resolution stays with the caller.
/// `engine_kind` picks the compile lane the profile is scored against -
/// the CLI bench tune paths pass `LlamaCpp`, doctor's fit preview passes
/// the engine lane it previews.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn build_input<'a>(
    model_name: &'a str,
    model_path: &'a str,
    model_bytes: u64,
    meta: blazar_core::ModelMeta<'a>,
    hardware: &'a Hardware,
    config: &'a Config,
    overlay: &'a ModelOverride,
    loras: &'a [(String, f64)],
    draft_path: Option<&'a str>,
    engine_tag: &'a str,
    supported_flags: &'a BTreeSet<String>,
    spec_types: &'a [String],
    cache_types: &'a [String],
    endpoint: Endpoint,
    data_dir: &'a str,
    engine_kind: blazar_core::engine_kind::EngineKind,
) -> ProfileInput<'a> {
    ProfileInput {
        model_name,
        instance_key: model_name,
        model_path,
        model_bytes,
        meta,
        hardware,
        config,
        overlay,
        // Bench scores the overlay??config resolution exactly as the
        // pre-input-threading compile did (no request/governor context
        // exists on the CLI bench lane).
        spec_mode: overlay.spec.as_deref().unwrap_or(config.spec.as_str()),
        loras,
        draft_path,
        // bench scores one argv in isolation; no co-residency planning
        draft_gguf: None,
        draft_hold_note: None,
        mmproj_path: None,
        components: &[],
        mmproj_force: false,
        engine_tag,
        supported_flags,
        spec_types,
        cache_types,
        // llama-bench scoring is llama-server-only (the mistral.rs lane
        // prints a gate skip instead of benching).
        engine_kind,
        sibling_devices: Vec::new(),
        auto_tensor_split: None,
        auto_tp_size: None,
        endpoint,
        data_dir,
        cache_hit_rate: None, // CLI bench: static clamp, no live hint
        resident_ram_mib: 0,  // bench scores one argv in isolation
        device_hint: None,
        engine_census: hardware.gpus.clone(),
    }
}

/// Grab a free TCP port the OS assigns (bind to :0, read it, close).
fn ephemeral_port() -> Result<u16> {
    use std::net::TcpListener;
    let l = TcpListener::bind(("127.0.0.1", 0)).context("bind ephemeral")?;
    Ok(l.local_addr().context("local addr")?.port())
}

/// Strip-and-rebind for the sglang spec race: the compiled base argv
/// carries the connection quintet plus any user spec pins, and every arm
/// must own its speculation axis outright - dense re-keeps the user's
/// attention pin (their real dense config), ngram carries the working
/// recipe (`NGRAM` + triton attention; the flashinfer verify kernels JIT
/// and die at graph capture with the default backend - live receipt
/// 2026-10-09, sglang 0.5.21 bundle). Port and served name are rebound
/// per arm so each child owns its ephemeral endpoint and answers to the
/// search lane's fixed model id.
fn sglang_race_argv(
    base: &[String],
    mode: &str,
    port: u16,
    flags: &std::collections::BTreeSet<String>,
) -> Result<Vec<String>> {
    const STRIP_PAIRS: [&str; 6] = [
        "--port",
        "--served-model-name",
        "--speculative-algorithm",
        "--speculative-num-steps",
        "--speculative-num-draft-tokens",
        "--speculative-draft-model-path",
    ];
    let mut attention_pin: Option<[String; 2]> = None;
    let mut out: Vec<String> = Vec::with_capacity(base.len() + 6);
    let mut i = 0;
    while i < base.len() {
        let flag = base[i].as_str();
        let value = base.get(i + 1);
        if flag == "--attention-backend"
            && let Some(v) = value
        {
            attention_pin = Some([flag.to_string(), v.clone()]);
            i += 2;
            continue;
        }
        if STRIP_PAIRS.contains(&flag) && value.is_some() {
            i += 2;
            continue;
        }
        out.push(base[i].clone());
        i += 1;
    }
    match mode {
        "dense" => {
            if let Some([flag, value]) = attention_pin {
                out.extend([flag, value]);
            }
        }
        "ngram" => {
            anyhow::ensure!(
                flags.contains("--speculative-algorithm"),
                "sglang spec race: engine lacks --speculative-algorithm"
            );
            anyhow::ensure!(
                flags.contains("--attention-backend"),
                "sglang spec race: engine lacks --attention-backend (triton pin impossible)"
            );
            out.push("--speculative-algorithm".into());
            out.push("NGRAM".into());
            out.extend(["--attention-backend".to_string(), "triton".to_string()]);
        }
        other => anyhow::bail!("sglang spec race: unknown mode {other:?}"),
    }
    out.extend([
        "--port".to_string(),
        port.to_string(),
        "--served-model-name".to_string(),
        "replica-search".to_string(),
    ]);
    Ok(out)
}

/// sglang-lane sibling of [`Tuner::spec_mode_race`]: dense vs draft-free
/// NGRAM on real `sglang-server` spawns, single-stream greedy wall tok/s.
/// Free function on purpose - the llamacpp race derives its server from
/// `bench_bin`; here the caller hands the engine wrapper
/// (`manifest.server_path`) directly. Ready wait is longer than the
/// llama lane: a cold sglang child pays torch import plus CUDA-graph
/// capture before /health (measured 31-43 s on the 0.5.21 bundle).
#[allow(clippy::missing_panics_doc)] // no panics; clippy sees through the helper only
pub fn sglang_spec_mode_race(
    server_bin: &std::path::Path,
    base_argv: &[String],
    modes: &[String],
    flags: &std::collections::BTreeSet<String>,
    idle_secs: u64,
    slo_ms: Option<f64>,
) -> Result<Vec<(String, f64)>> {
    let mut out = Vec::new();
    for mode in modes {
        let port = ephemeral_port()?;
        let argv = sglang_race_argv(base_argv, mode, port, flags)?;
        let err_log = search_stderr_log(port);
        let mut child = spawn_search_server(server_bin, &argv, &err_log)?;
        let ok = wait_ready(&mut child, port, 240.0);
        let report = if ok {
            drive_concurrent_multi(&[port], 1, 1).ok()
        } else {
            None
        };
        // Single pid we spawned; never a group.
        let _ = child.kill();
        let _ = child.wait();
        let Some(report) = report else {
            // Quote the child's own stderr (captured per-port), mirroring
            // the llamacpp race lane: an early death is usually OOM or a
            // rejected flag, and the child's words beat a generic
            // readiness timeout.
            let tail: String = std::fs::read_to_string(&err_log)
                .map(|s| {
                    s.lines()
                        .rev()
                        .take(8)
                        .collect::<Vec<_>>()
                        .into_iter()
                        .rev()
                        .collect::<Vec<_>>()
                        .join("\n")
                })
                .unwrap_or_default();
            anyhow::bail!(
                "sglang spec race: server in mode {mode} never became ready or served; \
                 child stderr tail:\n{tail}"
            );
        };
        let t = report.tok_per_s;
        println!("  sglang spec mode {mode}: {t:.1} tok/s");
        if let Some(slo_ms) = slo_ms {
            print_slo_receipt(&report.request_ms, report.wall_secs, slo_ms);
        }
        out.push((mode.clone(), t));
        std::thread::sleep(std::time::Duration::from_secs(idle_secs.max(1)));
    }
    if out.is_empty() {
        anyhow::bail!("no sglang spec modes ran ({modes:?})");
    }
    Ok(out)
}

/// SLO receipt line for a drive run: met/total, attainment, p95/p99
/// request ms, and goodput (SLO-met req/s). No-op without measurements.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)] // display-only percentiles
fn print_slo_receipt(request_ms: &[f64], wall_secs: f64, slo_ms: f64) {
    if request_ms.is_empty() {
        return;
    }
    let (met, total, goodput) = slo_attainment(request_ms, wall_secs, slo_ms);
    let pct = met as f64 * 100.0 / total as f64;
    let mut sorted = request_ms.to_vec();
    sorted.sort_by(f64::total_cmp);
    let pick = |q: f64| sorted[((q * sorted.len() as f64) as usize).min(sorted.len() - 1)];
    let (p95, p99) = (pick(0.95), pick(0.99));
    println!(
        "    SLO {slo_ms:.0}ms: met {met}/{total} ({pct:.0}%) | p95 {p95:.0}ms p99 {p99:.0}ms | goodput {goodput:.2} req/s"
    );
}

/// Spawn a search-lane llama-server: stdio-silent and tied to THIS
/// process's lifetime. Every normal loop path kills the child it
/// spawned; the kernel tie covers the abnormal ones - the CLI dying
/// mid-search (terminal close, kill) must not leak a VRAM-holding
/// server (live-verified failure mode: an orphaned llama-server held
/// 5.3 GiB after its owner died).
/// Per-port child stderr capture path for the search lanes: the file
/// is overwritten on every spawn attempt at that port and read back
/// only when a child fails, so it never grows unbounded.
#[must_use]
fn search_stderr_log(port: u16) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("blazar-search-{port}.log"))
}

fn spawn_search_server(
    server_bin: &std::path::Path,
    argv: &[String],
    stderr_log: &std::path::Path,
) -> Result<std::process::Child> {
    let mut cmd = std::process::Command::new(server_bin);
    // Child stderr lands in a per-port file instead of /dev/null: a
    // child that dies before readiness (OOM, rejected flag) leaves the
    // reason on disk for the failure path to quote - a nulled stderr
    // turned every early death into an opaque readiness timeout.
    let f = std::fs::File::create(stderr_log)
        .with_context(|| format!("create {}", stderr_log.display()))?;
    cmd.args(argv).stdout(Stdio::null()).stderr(Stdio::from(f));
    crate::probe::parent_death_tie(&mut cmd);
    cmd.spawn()
        .with_context(|| format!("spawn {}", server_bin.display()))
}

/// Poll GET /health until 200 or timeout.
#[allow(clippy::items_after_statements)] // io trait imports sit near their single use
fn wait_ready(child: &mut std::process::Child, port: u16, timeout_secs: f64) -> bool {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs_f64(timeout_secs);
    while std::time::Instant::now() < deadline {
        // F95: a crashed server fails fast instead of spinning the full
        // timeout against a dead port.
        if matches!(child.try_wait(), Ok(Some(_))) {
            return false;
        }
        if let Ok(mut s) = std::net::TcpStream::connect(("127.0.0.1", port)) {
            use std::io::{Read, Write};
            let _ = s.write_all(b"GET /health HTTP/1.1\r\nhost: x\r\nconnection: close\r\n\r\n");
            let mut buf = [0u8; 256];
            if let Ok(n) = s.read(&mut buf) {
                // F100: judge the STATUS LINE, not "200" anywhere (a
                // content-length or body digit would false-positive).
                let head = String::from_utf8_lossy(&buf[..n]);
                if head.starts_with("HTTP/1.1 200") || head.starts_with("HTTP/1.0 200") {
                    return true;
                }
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(250));
    }
    false
}

/// First `n` bytes of `text` cut at a char boundary - lossy-decoded socket
/// buffers can end mid-char and a raw slice would panic (F100).
fn head_bytes(text: &str, n: usize) -> &str {
    let mut cut = text.len().min(n);
    while !text.is_char_boundary(cut) {
        cut -= 1;
    }
    &text[..cut]
}

/// Wall seconds for ONE tiny non-stream chat round-trip. `tune --load`
/// adds this to spawn->ready so the no-warmup variant's first-request
/// lazy-init penalty is priced into its metric instead of silently
/// vanishing into the user's first prompt.
fn first_chat_secs(port: u16) -> Result<f64> {
    chat_secs(port, "hi")
}

/// Wall seconds for one non-stream chat with the given user content.
/// Shared by the load probe (tiny "hi") and the cache-reuse probe
/// (long repeated prefix - see `cache_reuse_search`).
#[allow(clippy::items_after_statements)] // io trait imports sit near their single use
fn chat_secs(port: u16, content: &str) -> Result<f64> {
    let t0 = std::time::Instant::now();
    let body = serde_json::json!({
        "model": "load-probe", "max_tokens": 8, "stream": false,
        "messages": [{"role": "user", "content": content}],
    });
    let payload = serde_json::to_vec(&body)?;
    let mut s = std::net::TcpStream::connect(("127.0.0.1", port))
        .with_context(|| format!("connect :{port}"))?;
    use std::io::{Read, Write};
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
        payload.len()
    );
    s.write_all(req.as_bytes())?;
    s.write_all(&payload)?;
    let mut buf = Vec::new();
    s.read_to_end(&mut buf)?;
    let text = String::from_utf8_lossy(&buf);
    if !(text.starts_with("HTTP/1.1 200") || text.starts_with("HTTP/1.0 200")) {
        anyhow::bail!("load probe: first chat failed: {}", head_bytes(&text, 120));
    }
    Ok(t0.elapsed().as_secs_f64())
}

/// `clients` concurrent non-stream chats; aggregate tokens/s across all
/// walls (blocking threads - this runs in a CLI, not the runtime).
#[allow(clippy::items_after_statements)] // io trait imports sit near their single use
#[allow(clippy::cast_precision_loss)] // throughput display only
fn drive_concurrent(port: u16, clients: u32) -> Result<f64> {
    Ok(drive_concurrent_multi(&[port], clients, 1)?.tok_per_s)
}

/// One blocking non-stream chat; returns completion tokens from usage.
/// Greedy on purpose: deterministic receipts for every search lane, and
/// a speculating engine's verify path only stays kernel-prebuilt for
/// greedy decode on some bundles (a sampled first request can JIT-fail
/// the whole child - live receipt, sglang 0.5.21, 2026-10-09).
#[allow(clippy::items_after_statements)] // io trait imports sit near their single use
fn chat_completion_tokens(port: u16, content: &str) -> Result<u64> {
    let body = serde_json::json!({
        "model": "replica-search", "max_tokens": 64, "stream": false,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": content}],
    });
    let mut s = std::net::TcpStream::connect(("127.0.0.1", port))
        .with_context(|| format!("connect :{port}"))?;
    let payload = serde_json::to_vec(&body)?;
    use std::io::{Read, Write};
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
        payload.len()
    );
    s.write_all(req.as_bytes())?;
    s.write_all(&payload)?;
    let mut buf = Vec::new();
    s.read_to_end(&mut buf)?;
    let text = String::from_utf8_lossy(&buf);
    if !(text.starts_with("HTTP/1.1 200") || text.starts_with("HTTP/1.0 200")) {
        anyhow::bail!(
            "replica search: chat failed on :{port}: {}",
            head_bytes(&text, 120)
        );
    }
    text.split("\"completion_tokens\":")
        .nth(1)
        .and_then(|rest| {
            // Tolerate pretty-printed JSON (`"completion_tokens": 64`
            // - a space after the colon), and refuse to guess when the
            // field is absent or non-numeric: a silent 0 would let the
            // wrong arm win the A/B race without any error.
            let digits: String = rest
                .trim_start()
                .chars()
                .take_while(char::is_ascii_digit)
                .collect();
            digits.parse::<u64>().ok()
        })
        .ok_or_else(|| {
            anyhow!(
                "replica search: no completion_tokens in the :{port} response: {}",
                head_bytes(&text, 120)
            )
        })
}

/// One greedy non-stream chat returning the assistant text - the
/// parity probe for scheduled spec races. The same prompt under dense
/// and a speculation arm must produce the SAME greedy text (verified
/// speculation is output-equivalent by construction), so the text -
/// not just the wall time - is the measurement. Deterministic by
/// design: temperature 0, no sampling knobs.
#[allow(clippy::items_after_statements)] // io trait imports sit near their single use
fn chat_greedy_text(port: u16, content: &str, max_tokens: u32) -> Result<String> {
    let body = serde_json::json!({
        "model": "spec-parity", "max_tokens": max_tokens, "stream": false,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": content}],
    });
    let payload = serde_json::to_vec(&body)?;
    let mut s = std::net::TcpStream::connect(("127.0.0.1", port))
        .with_context(|| format!("connect :{port}"))?;
    use std::io::{Read, Write};
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
        payload.len()
    );
    s.write_all(req.as_bytes())?;
    s.write_all(&payload)?;
    let mut buf = Vec::new();
    s.read_to_end(&mut buf)?;
    let text = String::from_utf8_lossy(&buf);
    if !(text.starts_with("HTTP/1.1 200") || text.starts_with("HTTP/1.0 200")) {
        anyhow::bail!(
            "spec parity probe: chat failed on :{port}: {}",
            head_bytes(&text, 120)
        );
    }
    let body = text
        .split("\r\n\r\n")
        .nth(1)
        .ok_or_else(|| anyhow!("spec parity probe: no HTTP body on :{port}"))?;
    let v: serde_json::Value =
        serde_json::from_str(body.trim()).context("spec parity probe: body is not JSON")?;
    v["choices"][0]["message"]["content"]
        .as_str()
        .map(str::to_string)
        .ok_or_else(|| {
            anyhow!(
                "spec parity probe: no choices[0].message.content on :{port}: {}",
                head_bytes(&text, 120)
            )
        })
}

/// Per-request wall latency of one `drive_concurrent_multi` run, so receipts
/// can report SLO attainment (goodput) next to raw throughput.
#[derive(Debug, Clone, PartialEq)]
pub struct DriveReport {
    /// Aggregate tokens/second across every client thread.
    pub tok_per_s: f64,
    /// Wall-clock seconds spanning ALL clients (start of the first spawn to
    /// the last join), the window goodput is measured over.
    pub wall_secs: f64,
    /// Wall milliseconds of each individual request, unordered.
    pub request_ms: Vec<f64>,
}

/// SLO attainment over a drive run: how many requests finished under
/// `slo_ms`, and the goodput (SLO-met requests per second of wall time).
/// An empty run reports zero met, zero total, zero goodput.
#[must_use]
pub fn slo_attainment(request_ms: &[f64], wall_secs: f64, slo_ms: f64) -> (u64, usize, f64) {
    if request_ms.is_empty() {
        return (0, 0, 0.0);
    }
    let met = request_ms.iter().filter(|ms| **ms <= slo_ms).count() as u64;
    #[allow(clippy::cast_precision_loss)] // display math on bounded counts
    let goodput = (met as f64) / wall_secs.max(1e-6);
    (met, request_ms.len(), goodput)
}

/// Aggregate tok/s of `clients` blocking threads round-robin across `ports`,
/// `gens` sequential requests each. The wall clock spans ALL clients, so a
/// saturated single child and a parallel pair are directly comparable.
#[allow(clippy::cast_precision_loss)] // throughput display only
fn drive_concurrent_multi(ports: &[u16], clients: u32, gens: u32) -> Result<DriveReport> {
    if ports.is_empty() {
        anyhow::bail!("no ports to drive");
    }
    let mut handles = Vec::new();
    let start = std::time::Instant::now();
    for i in 0..clients {
        let port = ports[(i as usize) % ports.len()];
        handles.push(std::thread::spawn(move || -> Result<(u64, Vec<f64>)> {
            let mut total = 0u64;
            let mut request_ms = Vec::new();
            for g in 0..gens {
                let t0 = std::time::Instant::now();
                total += chat_completion_tokens(
                    port,
                    &format!("count slowly: {g} one two three four five"),
                )?;
                request_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            Ok((total, request_ms))
        }));
    }
    let mut total = 0u64;
    let mut request_ms = Vec::new();
    for h in handles {
        let (tokens, mut ms) = h.join().map_err(|_| anyhow!("client thread panicked"))??;
        total += tokens;
        request_ms.append(&mut ms);
    }
    let wall_secs = start.elapsed().as_secs_f64();
    let tok_per_s = total as f64 / wall_secs.max(1e-6);
    Ok(DriveReport {
        tok_per_s,
        wall_secs,
        request_ms,
    })
}

#[cfg(test)]
#[allow(non_snake_case)]
mod tests {
    use super::*;
    use blazar_core::engine_kind::EngineKind;
    use blazar_core::store::EngineRow;

    #[test]
    fn unit__moe_cache_recommend__argmax_ties_and_noise_gate() {
        let rows = vec![
            (512u64, 0.25f32, 10.0f64),
            (1024, 0.9, 20.0),
            (2048, 0.9, 15.0),
        ];
        // Clear winner beats baseline by >5%.
        assert_eq!(moe_cache_recommend(10.0, &rows), Some((1024, 0.9)));
        // Equal tok/s ties prefer the smaller cache, then the smaller share.
        let tied = vec![(2048, 0.9, 20.0), (1024, 0.9, 20.0), (1024, 0.25, 20.0)];
        assert_eq!(moe_cache_recommend(10.0, &tied), Some((1024, 0.25)));
        // Below the +5% noise gate nothing is adopted.
        assert_eq!(moe_cache_recommend(19.5, &rows), None);
        // Empty grid adopts nothing.
        assert_eq!(moe_cache_recommend(10.0, &[]), None);
    }

    fn test_dirs() -> (tempfile::TempDir, BlazarDirs) {
        let tmp = tempfile::tempdir().unwrap();
        let dirs = BlazarDirs {
            config_dir: tmp.path().join("cfg"),
            data_dir: tmp.path().join("data"),
        };
        dirs.ensure().unwrap();
        (tmp, dirs)
    }

    fn engine_row(tag: &str, active: bool, kind: EngineKind) -> EngineRow {
        EngineRow {
            tag: tag.into(),
            asset: "test".into(),
            sha256: String::new(),
            installed_at: 0,
            active,
            manifest: String::new(),
            kind,
        }
    }

    fn touch(path: &Path) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(path, b"#!/bin/sh\n").unwrap();
    }

    #[test]
    fn unit__find_bench_bin__vendor_suffixed_layout_and_sibling_rule() {
        let (tmp, dirs) = test_dirs();
        let store = Store::open(&dirs).unwrap();
        store
            .upsert_engine(&engine_row("b1-cuda", true, EngineKind::LlamaCpp))
            .unwrap();
        store
            .upsert_engine(&engine_row("b2-cuda", false, EngineKind::LlamaCpp))
            .unwrap();

        // Active engine ships the per-arch slim layout: server only - its
        // lone llama-bench sits in a TOOL-ONLY dir without a sibling
        // llama-server and must NOT be picked.
        let eng1 = dirs.engines_dir().join("b1-cuda");
        touch(
            &eng1
                .join("llama-b1-cuda-bin-ubuntu-cuda-13.0-sm89-x64")
                .join(crate::tool_file_name("llama-server")),
        );
        touch(
            &eng1
                .join("toolsonly")
                .join(crate::tool_file_name("llama-bench")),
        );

        // Second engine: full bundle in a vendor-suffixed dir - the pick.
        let want = dirs
            .engines_dir()
            .join("b2-cuda")
            .join("llama-b2-cuda-bin-ubuntu-vulkan-x64")
            .join(crate::tool_file_name("llama-bench"));
        touch(&want);
        touch(
            &want
                .parent()
                .unwrap()
                .join(crate::tool_file_name("llama-server")),
        );

        let got = find_bench_bin(&dirs).unwrap();
        assert_eq!(got, want);
        drop(store);
        drop(tmp);
    }

    #[test]
    fn unit__find_bench_bin__slim_llamacpp_store_teaches_build_cuda() {
        let (tmp, dirs) = test_dirs();
        let store = Store::open(&dirs).unwrap();
        // Slim llamacpp: server only. A mistralrs engine MAY carry a bench
        // pair but is never scanned (wrong engine family).
        store
            .upsert_engine(&engine_row("b1-cuda", true, EngineKind::LlamaCpp))
            .unwrap();
        store
            .upsert_engine(&engine_row("mistral", false, EngineKind::MistralRs))
            .unwrap();
        let eng1 = dirs.engines_dir().join("b1-cuda");
        touch(
            &eng1
                .join("llama-b1-cuda-bin-ubuntu-cuda-13.0-sm89-x64")
                .join(crate::tool_file_name("llama-server")),
        );
        let bench = dirs
            .engines_dir()
            .join("mistral")
            .join(crate::tool_file_name("llama-bench"));
        touch(&bench);
        touch(
            &bench
                .parent()
                .unwrap()
                .join(crate::tool_file_name("llama-server")),
        );

        let err = find_bench_bin(&dirs).unwrap_err().to_string();
        assert!(err.contains("blazar engine build cuda"), "got: {err}");
        assert!(err.contains("blazar engine local"), "got: {err}");
        drop(store);
        drop(tmp);
    }

    #[test]
    fn unit__find_bench_bin__empty_store_teaches_engine_update() {
        let (tmp, dirs) = test_dirs();
        let err = find_bench_bin(&dirs).unwrap_err().to_string();
        assert!(err.contains("no engine installed"), "got: {err}");
        assert!(err.contains("blazar engine update"), "got: {err}");
        drop(tmp);
    }

    fn row(test: &str, ts: f64, ctx: u64, threads: u64, k: &str, v: &str) -> BenchRow {
        BenchRow {
            ts,
            test: test.into(),
            n_ctx: Some(ctx),
            n_threads: Some(threads),
            type_k: Some(k.into()),
            type_v: Some(v.into()),
            n_prompt: None,
            n_gen: None,
            flash_attn: None,
            n_batch: None,
        }
    }

    #[test]
    fn unit__strip_spec_axis__drops_endpoint_and_all_spec_pairs() {
        let base = [
            "--model",
            "/m.gguf",
            "--host",
            "0.0.0.0",
            "--port",
            "1",
            "--lookup-cache-dynamic",
            "/c",
            "--spec-type",
            "ngram-simple",
            "--spec-ngram-simple-size-m",
            "16",
            "--spec-ngram-simple-size-n",
            "8",
            "--spec-ngram-simple-min-hits",
            "2",
            "--spec-ngram-mod-n-match",
            "24",
            "--spec-ngram-map-k4v-size-m",
            "12",
            "--threads",
            "4",
        ]
        .iter()
        .map(std::string::ToString::to_string)
        .collect::<Vec<_>>();
        let out = strip_spec_axis(&base);
        assert_eq!(out, ["--model", "/m.gguf", "--threads", "4"]);
    }

    fn race_flags() -> std::collections::BTreeSet<String> {
        [
            "--speculative-algorithm",
            "--speculative-num-steps",
            "--speculative-num-draft-tokens",
            "--speculative-draft-model-path",
            "--attention-backend",
        ]
        .iter()
        .map(std::string::ToString::to_string)
        .collect()
    }

    #[test]
    fn unit__sglang_race_argv__ngram_forces_triton_strips_spec_pins() {
        let base = [
            "--model-path",
            "/m.d",
            "--host",
            "127.0.0.1",
            "--port",
            "1",
            "--served-model-name",
            "qwen",
            "--speculative-algorithm",
            "EAGLE3",
            "--speculative-draft-model-path",
            "/draft.d",
            "--speculative-num-steps",
            "3",
            "--attention-backend",
            "flashinfer",
            "--mem-fraction-static",
            "0.45",
        ]
        .iter()
        .map(std::string::ToString::to_string)
        .collect::<Vec<_>>();
        let out = sglang_race_argv(&base, "ngram", 4242, &race_flags()).unwrap();
        assert_eq!(
            out,
            [
                "--model-path",
                "/m.d",
                "--host",
                "127.0.0.1",
                "--mem-fraction-static",
                "0.45",
                "--speculative-algorithm",
                "NGRAM",
                "--attention-backend",
                "triton",
                "--port",
                "4242",
                "--served-model-name",
                "replica-search",
            ]
        );
    }

    #[test]
    fn unit__sglang_race_argv__dense_keeps_user_attention_pin() {
        let base = [
            "--model-path",
            "/m.d",
            "--port",
            "1",
            "--served-model-name",
            "qwen",
            "--speculative-algorithm",
            "NGRAM",
            "--speculative-num-draft-tokens",
            "4",
            "--attention-backend",
            "triton",
        ]
        .iter()
        .map(std::string::ToString::to_string)
        .collect::<Vec<_>>();
        let out = sglang_race_argv(&base, "dense", 4243, &race_flags()).unwrap();
        // Dense drops every speculation flag but must keep the user's
        // real attention pin - that IS their dense config.
        assert_eq!(
            out,
            [
                "--model-path",
                "/m.d",
                "--attention-backend",
                "triton",
                "--port",
                "4243",
                "--served-model-name",
                "replica-search",
            ]
        );
        assert!(!out.contains(&"--speculative-algorithm".to_string()));
    }

    #[test]
    fn unit__sglang_race_argv__ngram_refused_without_manifest_flags() {
        let base: Vec<String> = vec!["--model-path".into(), "/m.d".into()];
        let mut flags = race_flags();
        flags.remove("--attention-backend");
        let err = sglang_race_argv(&base, "ngram", 1, &flags).unwrap_err();
        assert!(
            err.to_string().contains("--attention-backend"),
            "error must name the missing flag: {err}"
        );
    }

    #[test]
    fn unit__strip_for_load_drops_warmup_and_state_pairs() {
        let base = [
            "--model",
            "/m.gguf",
            "--host",
            "0.0.0.0",
            "--port",
            "1",
            "--slot-save-path",
            "/s",
            "--lookup-cache-dynamic",
            "/c",
            "--no-warmup",
            "--threads",
            "4",
        ]
        .iter()
        .map(std::string::ToString::to_string)
        .collect::<Vec<_>>();
        let out = strip_for_load(&base);
        assert_eq!(out, ["--model", "/m.gguf", "--threads", "4"]);
    }

    #[test]
    fn unit__drive_concurrent_multi__rejects_empty_ports() {
        assert!(drive_concurrent_multi(&[], 4, 1).is_err());
    }

    #[test]
    fn unit__slo_attainment__counts_met_and_goodput() {
        // 3 of 4 requests under the 1000ms SLO over a 2s wall -> 1.5 req/s.
        let ms = [800.0, 1200.0, 950.0, 1000.0];
        let (met, total, goodput) = slo_attainment(&ms, 2.0, 1000.0);
        assert_eq!((met, total), (3, 4));
        assert!((goodput - 1.5).abs() < 1e-9);
        // Nothing met -> zero goodput, totals intact.
        assert_eq!(slo_attainment(&ms, 2.0, 100.0), (0, 4, 0.0));
        // Empty run -> zeros (never a divide-by-zero).
        assert_eq!(slo_attainment(&[], 2.0, 1000.0), (0, 0, 0.0));
    }

    #[test]
    fn unit__parse_json_array() {
        let json = r#"[{"model":"m","test":"tg128","t/s":123.5,"n_ctx":8192,"n_threads":8,"type_k":"q8_0","type_v":"q8_0"}]"#;
        let rows = parse_bench_json(json).unwrap();
        assert_eq!(rows.len(), 1);
        assert!((rows[0].ts - 123.5).abs() < 1e-9);
    }

    #[test]
    fn unit__parse_jsonl_fallback() {
        let jsonl = "{\"test\":\"pp512\",\"t/s\":900}\n{\"test\":\"tg128\",\"t/s\":100}\n";
        let rows = parse_bench_json(jsonl).unwrap();
        assert_eq!(rows.len(), 2);
    }

    #[test]
    fn unit__mean_tg__filters_by_combo() {
        let rows = vec![
            row("tg128", 100.0, 8192, 8, "f16", "f16"),
            row("tg128", 140.0, 8192, 8, "q8_0", "q8_0"),
            row("tg128", 110.0, 4096, 6, "q8_0", "q8_0"),
            row("pp512", 900.0, 8192, 8, "f16", "f16"),
        ];
        let find = |t: u64, q: &str| {
            combos(&rows)
                .into_iter()
                .find(|c| c.threads == t && c.kv == (q.to_string(), q.to_string()))
                .unwrap()
        };
        assert!((mean_tg(&rows, &find(8, "q8_0")) - 140.0).abs() < 1e-9);
        assert!((mean_tg(&rows, &find(8, "f16")) - 100.0).abs() < 1e-9);
        assert!((mean_tg(&rows, &find(6, "q8_0")) - 110.0).abs() < 1e-9);
        assert!(
            (mean_tg(
                &rows,
                &Combo {
                    threads: 1,
                    kv: ("f16".into(), "f16".into()),
                    fa_on: false,
                    batch: 0
                }
            ) - 0.0)
                .abs()
                < 1e-9
        );
        assert_eq!(combos(&rows).len(), 3);
    }
}
