//! Blazar runtime: async engine management, HF client, process
//! supervision, event bus, bench runner.

/// File name of a llama.cpp tool binary on the current platform
/// (`llama-quantize` vs `llama-quantize.exe`) - F91: every discovery
/// site must go through this, not hand-join the unix name.
#[must_use]
pub fn tool_file_name(base: &str) -> String {
    if cfg!(windows) {
        format!("{base}.exe")
    } else {
        base.to_string()
    }
}

/// CPU time the calling thread has consumed so far. Stage-cost test pins
/// measure what the stage itself burns, not the wall-clock wait a loaded
/// test box adds by descheduling the thread; a wall pin on a parallel
/// CI run fails without the stage doing any more work. Unix only (std
/// offers no thread-CPU clock elsewhere); compiled under `test-util`
/// because production code has no business reading this clock.
#[cfg(all(unix, feature = "test-util"))]
#[must_use]
#[allow(unsafe_code)] // one clock_gettime read into a timespec this thread owns
pub fn thread_cpu_now() -> std::time::Duration {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: clock_gettime writes only into `ts`, a plain struct this
    // thread owns for the whole call.
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &raw mut ts) };
    assert_eq!(rc, 0, "CLOCK_THREAD_CPUTIME_ID unavailable on this unix");
    let secs = u64::try_from(ts.tv_sec).expect("thread cpu clock read negative seconds");
    let nanos = u32::try_from(ts.tv_nsec).expect("thread cpu clock read negative nanoseconds");
    std::time::Duration::new(secs, nanos)
}

pub mod adoption;
pub mod bench;
pub mod clip;
pub mod daemon;
pub mod degrades;
pub mod diffusion;
pub mod discovery;
pub mod draft_registry;
pub mod effective;
pub mod engine;
pub mod engine_impl;
pub mod events;
pub mod fleet;
pub mod gpu_census;
pub mod hf;
pub mod hf_parallel;
pub mod knob_registry;
pub mod kokoro;
pub mod kv;
pub mod lmcache;
pub mod models;
pub mod net_health;
pub mod optimize_run;
pub mod piper;
pub mod probe;
pub mod quantize;
pub mod registry;
pub mod rpc_fleet;
pub mod scan;
pub mod sessionreg;
pub mod shm_sweep;
pub mod siglip;
pub mod speech;
pub mod storage;
pub mod supervisor;
pub mod throttle;
pub mod uds;
pub mod upgrade;
pub mod verify;
pub mod whisper;

#[cfg(test)]
mod test_env;

pub use bench::{BenchRow, Tuner, parse_bench_json};
pub use daemon::{
    DaemonLock, LockHeld, process_alive_by_pid, reclaim_marker_orphans, set_orphan_marker,
    validate_parent_death_guard, wait_for_shutdown_signal,
};
pub use engine::gh::GhClient;
pub use engine::manifest::{
    EngineView, Manifest, Vendor, lane_flag_sets, lane_only_capability_card, predicted_rescue_lane,
    probe as probe_manifest,
};
pub use engine::{EngineManager, EngineVerifyReport, LOCAL_TAG, system_vendor_hint};
pub use engine_impl::{
    ChildHandle, Engine, LlamaCppEngine, MistralRsEngine, MlxEngine, OpenAiHostEngine, SdCppEngine,
    SglangEngine, VllmEngine,
};
pub use events::{BlazarEvent, EventBus, InstanceState};
pub use hf::{
    PullOutcome, PullTarget, Puller, chat_template_hint, parse_pull_target, registry_name,
};
pub use models::{instance_running, remove_model};
pub use probe::parent_death_tie;
pub use probe::probe_hardware;
pub use supervisor::{
    BurstClaim, DraftLane, DraftPick, EngineRef, KvLease, PrefixKey, PsRow, ROUTER_KEY,
    SupervisionError, Supervisor, lane_for, pick_draft, pool_admits, resolve_draft_path,
    resolve_draft_row, resolve_spec_mode,
};
pub use verify::{VerifyReport, verify_model};
