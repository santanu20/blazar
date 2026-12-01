//! Crash-respawn contract at the GATEWAY boundary: a request whose
//! forward dies in the crash window (child killed between health gate
//! and send) must revive the exact lane and retry ITSELF in-band -
//! single-shot clients never observe the 502. The harness disables the
//! reaper tick (1h interval), so any recovery observed here is the
//! on-demand lane triage + in-band retry path alone.
#![allow(unsafe_code)] // SAFETY: only libc::kill against our own child pid below (unix)

mod support;

use std::time::{Duration, Instant};

use blazar_core::Config;

fn chat_body(n: u32) -> serde_json::Value {
    serde_json::json!({
        "model": "m1",
        "max_tokens": 8,
        "stream": false,
        "messages": [{"role": "user", "content": format!("Say ok. ({n})")}],
    })
}

async fn chat_response(base: &str, n: u32) -> reqwest::Response {
    support::client()
        .post(format!("{base}/v1/chat/completions"))
        .json(&chat_body(n))
        .send()
        .await
        .expect("request sent")
}

async fn chat(base: &str, n: u32) -> u16 {
    chat_response(base, n).await.status().as_u16()
}

async fn ollama_chat(base: &str, n: u32) -> reqwest::Response {
    support::client()
        .post(format!("{base}/api/chat"))
        .json(&serde_json::json!({
            "model": "m1",
            "stream": false,
            "messages": [{"role": "user", "content": format!("Say ok. ({n})")}],
        }))
        .send()
        .await
        .expect("request sent")
}

/// Kill -9 the engine child by exact pid (simulates an engine crash)
/// and return the pid that died. taskkill /T on Windows:
/// `TerminateProcess` has no posix-signal equivalent, and the pid is
/// owned by the server, not this test.
fn kill_engine_child(server: &support::TestServer) -> u32 {
    let pid = server.state.sup.ps()[0].pid;
    #[cfg(unix)]
    unsafe {
        libc::kill(i32::try_from(pid).unwrap_or(-1), libc::SIGKILL)
    };
    #[cfg(windows)]
    let _ = std::process::Command::new("taskkill")
        .args(["/F", "/T", "/PID", &pid.to_string()])
        .status();
    pid
}

fn retry_after_secs(response: &reqwest::Response) -> Option<u64> {
    response
        .headers()
        .get("retry-after")?
        .to_str()
        .ok()?
        .parse()
        .ok()
}

/// Poll the child's endpoint until it stops accepting connections
/// (bounded: a child that keeps serving fails the pin instead of
/// hanging it).
async fn wait_until_listener_is_gone(addr: &str) {
    let began = Instant::now();
    loop {
        if tokio::net::TcpStream::connect(addr).await.is_err() {
            return;
        }
        assert!(
            began.elapsed() < Duration::from_secs(5),
            "the child kept accepting on {addr}"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

#[cfg(unix)]
fn process_alive(pid: u32) -> bool {
    // signal 0 only probes for existence; it never delivers anything.
    unsafe { libc::kill(i32::try_from(pid).unwrap_or(-1), 0) == 0 }
}

#[tokio::test]
#[allow(non_snake_case)]
async fn integration__crash__in_band_respawn_retry_serves_first_post_crash_request() {
    let server = support::start(Config::default()).await;
    // Warm: child up and serving.
    assert_eq!(chat(&server.base, 0).await, 200);

    // Kill -9 the engine child by exact pid (simulates an engine crash).
    let pid = kill_engine_child(&server);
    tokio::time::sleep(Duration::from_millis(200)).await;

    // Contract (upgraded from bridging-502s): the FIRST request after
    // the crash self-heals - the failed forward triages the lane, reaps
    // the corpse, respawns the exact instance lane, and retries once
    // in-band. A 502 here means the crash-window retry regressed to
    // next-request-only recovery. The reaper tick is 1h here, so
    // nothing else can save it.
    let t0 = Instant::now();
    let st = chat(&server.base, 1).await;
    let took = t0.elapsed();
    let new_pid = server.state.sup.ps().first().map(|r| r.pid);

    assert_eq!(st, 200, "first post-crash request must self-heal, got {st}");
    assert!(
        took < Duration::from_secs(8),
        "in-band respawn+retry too slow: {took:?}"
    );
    assert_ne!(new_pid, Some(pid), "must serve from a respawned child");

    // And the lane stays healthy for the next client (no half-state).
    assert_eq!(chat(&server.base, 2).await, 200);
}

/// The stale-Ready window: after a crash the instance still reads Ready
/// with a dead endpoint behind it until something settles it. Every
/// request arriving in that window must be served - the requesters join
/// the one triage and respawn instead of each burning their retry on
/// the endpoint they already saw fail.
#[tokio::test]
#[allow(non_snake_case)]
async fn integration__crash__concurrent_requests_over_one_dead_lane_all_self_heal() {
    let server = support::start(Config::default()).await;
    assert_eq!(chat(&server.base, 0).await, 200);
    let dead = kill_engine_child(&server);

    // No sleep on purpose: the requests below resolve the lane while the
    // instance is still the stale Ready one.
    let statuses = futures::future::join_all((1..=16).map(|n| chat(&server.base, n))).await;
    assert!(
        statuses.iter().all(|st| *st == 200),
        "every requester must be served, got {statuses:?}"
    );

    let rows = server.state.sup.ps();
    assert_eq!(rows.len(), 1, "the requesters share one respawn");
    assert_ne!(rows[0].pid, dead, "served by the respawned child");
}

/// The window behind a live 502 storm: an engine dying under GPU
/// teardown closes its socket a good while before its process exits.
/// Until the exit lands, the instance still reads ready and the process
/// still polls as alive, so neither a reap nor the last known state can
/// tell that the lane is gone. Every request arriving in that window
/// must be served - the retry settles the lane instead of handing back
/// the endpoint that just failed.
#[tokio::test]
#[allow(non_snake_case)]
async fn integration__crash__listener_gone_but_child_alive_is_settled_not_retrusted() {
    const MARKER: &str = "stub-die-now";
    let claim = tempfile::tempdir().expect("claim dir");
    let once = claim.path().join("died");
    let server = support::start_env(
        Config::default(),
        &[
            ("STUB_DIE_ON", MARKER),
            (
                "STUB_DIE_ONCE_FILE",
                once.to_str().expect("utf-8 claim path"),
            ),
            ("STUB_DIE_LINGER_MS", "800"),
        ],
    )
    .await;
    assert_eq!(chat(&server.base, 0).await, 200);
    let dying = server.state.sup.ps()[0].pid;
    let addr = server.state.sup.ps()[0].endpoint.clone();

    // The marked request is the last one that child serves. Its answer
    // reaches the caller untouched (no gateway retry of its own).
    let last = support::client()
        .post(format!("{}/v1/chat/completions", server.base))
        .json(&serde_json::json!({
            "model": "m1",
            "max_tokens": 8,
            "stream": false,
            "messages": [{"role": "user", "content": format!("Say ok. {MARKER}")}],
        }))
        .send()
        .await
        .expect("request sent");
    assert_eq!(
        last.status().as_u16(),
        501,
        "the marked request gets the child's answer and nothing else"
    );

    // Pin the scenario shape: the listener is gone, the process lives,
    // and the supervisor still lists the lane as ready.
    wait_until_listener_is_gone(&addr).await;
    #[cfg(unix)]
    assert!(process_alive(dying), "the child outlives its own listener");
    let rows = server.state.sup.ps();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].pid, dying, "the dead lane is still the listed one");
    assert_eq!(rows[0].state, "ready", "and still reads ready");

    let began = Instant::now();
    let statuses = futures::future::join_all((1..=16).map(|n| chat(&server.base, n))).await;
    assert!(
        statuses.iter().all(|st| *st == 200),
        "every requester must be served, got {statuses:?}"
    );
    // The settle+respawn contract is pinned tight on unix; windows CI
    // measures ~33 s for the same path (CreateProcess plus Defender
    // rescanning the fresh stub exe), matching the client timeout budget
    // in tests/support/mod.rs.
    #[cfg(windows)]
    let settle_budget = Duration::from_secs(90);
    #[cfg(not(windows))]
    let settle_budget = Duration::from_secs(8);
    assert!(
        began.elapsed() < settle_budget,
        "settle + respawn too slow: {:?}",
        began.elapsed()
    );
    let rows = server.state.sup.ps();
    assert_eq!(rows.len(), 1, "the requesters share one respawn");
    assert_ne!(rows[0].pid, dying, "served by the respawned child");
}

/// A lane the circuit breaker refuses to revive is unavailable, not a
/// bad gateway: typed status, typed `blazar_code`, cause and remedy in
/// the message, and `Retry-After` set to the time the breaker closes.
#[tokio::test]
#[allow(non_snake_case)]
async fn integration__crash__lane_the_breaker_refused_is_a_typed_503_with_retry_after() {
    let server = support::start(Config::default()).await;
    assert_eq!(chat(&server.base, 0).await, 200);

    // max_restarts is 3: four crash-restarts inside the 60 s window arm
    // the breaker, and each of these requests still self-heals.
    for n in 1..=4 {
        kill_engine_child(&server);
        let st = chat(&server.base, n).await;
        assert_eq!(st, 200, "restart {n} must self-heal, got {st}");
    }

    // The fifth crash: the lane cannot come back while the breaker is open.
    kill_engine_child(&server);
    let response = chat_response(&server.base, 5).await;
    assert_eq!(response.status().as_u16(), 503);
    let retry_after = retry_after_secs(&response)
        .expect("an open circuit tells the caller how long it stays open");
    assert!(
        (1..=60).contains(&retry_after),
        "Retry-After must be the remaining window, got {retry_after}s"
    );
    let body: serde_json::Value = response.json().await.expect("json body");
    assert_eq!(body["error"]["blazar_code"], "ENGINE_CIRCUIT_OPEN");
    let message = body["error"]["message"]
        .as_str()
        .expect("message is a string");
    assert!(
        message.contains("the lane could not be revived")
            && message.contains("engine request failed")
            && message.contains("blazar ps --reset"),
        "message names the failure, the cause and the remedy: {message}"
    );
}

/// Same refusal on the Ollama lane: Ollama-shaped body (`{"error": ..}`),
/// typed 503, `Retry-After`.
#[tokio::test]
#[allow(non_snake_case)]
async fn integration__crash__ollama_lane_reports_the_unrevivable_lane_as_a_typed_503() {
    let server = support::start(Config::default()).await;
    assert_eq!(ollama_chat(&server.base, 0).await.status().as_u16(), 200);

    for n in 1..=4 {
        kill_engine_child(&server);
        let st = ollama_chat(&server.base, n).await.status().as_u16();
        assert_eq!(st, 200, "restart {n} must self-heal, got {st}");
    }

    kill_engine_child(&server);
    let response = ollama_chat(&server.base, 5).await;
    assert_eq!(response.status().as_u16(), 503);
    assert!(retry_after_secs(&response).is_some(), "Retry-After is set");
    let body: serde_json::Value = response.json().await.expect("json body");
    let message = body["error"].as_str().expect("Ollama error is a string");
    assert!(
        message.contains("the lane could not be revived"),
        "message names the cause: {message}"
    );
}
