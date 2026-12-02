//! Client-compatibility pins: the exact request shapes real agent CLIs
//! send. Each test pins a named client's dialect so a gateway change
//! that breaks one fails loudly with the client's name in the test id.
//! Served by the stub engine (no live model needed).

#![allow(non_snake_case)] // client__dialect__behavior naming

mod support;

use support::{client, start};

#[tokio::test]
async fn client__claude_code__anthropic_dialect_via_x_api_key() {
    // Claude Code: POST /v1/messages, `x-api-key` (never Authorization),
    // `anthropic-version` header, system as a top-level array, streaming
    // by default; also non-stream JSON responses.
    let cfg = support::config_with_keys();
    let ts = start(cfg).await;
    let c = client();
    let url = format!("{}/v1/messages", ts.base);

    // No auth -> 401 (auth middleware must understand x-api-key).
    let no_auth = c
        .post(&url)
        .header("anthropic-version", "2023-06-01")
        .json(&serde_json::json!({"model": "m1", "max_tokens": 8, "messages": []}))
        .send()
        .await
        .unwrap();
    assert_eq!(no_auth.status(), 401);

    let r: serde_json::Value = c
        .post(&url)
        .header("x-api-key", "plm_admin")
        .header("anthropic-version", "2023-06-01")
        .json(&serde_json::json!({
            "model": "m1", "max_tokens": 16, "stream": false,
            "system": [{"type": "text", "text": "be brief"}],
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    // The child speaks the anthropic messages shape on this route.
    assert!(
        r.get("content").is_some() || r.get("id").is_some(),
        "anthropic-shaped response: {r}"
    );
    ts.state.sup.shutdown_all().await.unwrap();
}

#[tokio::test]
async fn client__codex__responses_strict_tools_and_chaining() {
    // Codex-CLI class: /v1/responses with strict function definitions
    // (internally tagged, strict-by-default per OpenAI docs) and
    // previous_response_id chaining through the gateway registry.
    let ts = start(support::config_with_keys()).await;
    let c = client();
    let url = format!("{}/v1/responses", ts.base);
    let body = serde_json::json!({
        "model": "m1", "stream": false,
        "instructions": "call the tool",
        "input": [{"role": "user", "content": "weather?"}],
        "tools": [{
            "type": "function",
            "name": "get_weather",           // internal tagging (Responses)
            "strict": true,
            "parameters": {"type": "object", "properties": {}, "additionalProperties": false},
        }],
    });
    let r1: serde_json::Value = c
        .post(&url)
        .bearer_auth("plm_admin")
        .json(&body)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let id = r1["id"].as_str().unwrap_or_default().to_string();
    assert!(id.starts_with("resp_"), "gateway-issued id: {id}");

    let chained = serde_json::json!({
        "model": "m1", "stream": false,
        "previous_response_id": id,
        "input": [{"role": "user", "content": "again"}],
    });
    let r2: serde_json::Value = c
        .post(&url)
        .bearer_auth("plm_admin")
        .json(&chained)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(
        r2["debug_input_items"]
            .as_array()
            .is_some_and(|a| a.len() == 3),
        "chained history reached the child: {r2}"
    );
    ts.state.sup.shutdown_all().await.unwrap();
}

#[tokio::test]
async fn client__continue_vscode__chat_stream_and_usage_chunk() {
    // Continue/Cline class: /v1/chat/completions SSE with
    // stream_options.include_usage (final chunk carries usage for
    // accounting), model field, standard OpenAI headers.
    let ts = start(support::config_with_keys()).await;
    let c = client();
    let resp = c
        .post(format!("{}/v1/chat/completions", ts.base))
        .bearer_auth("plm_admin")
        .header("accept", "text/event-stream")
        .json(&serde_json::json!({
            "model": "m1", "stream": true,
            "stream_options": {"include_usage": true},
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .send()
        .await
        .unwrap();
    assert!(
        resp.headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.contains("text/event-stream"))
    );
    let body = resp.text().await.unwrap();
    assert!(body.contains("data:"), "SSE framing: {body}");
    ts.state.sup.shutdown_all().await.unwrap();
}

#[tokio::test]
async fn client__remote_instance__routes_by_prefix() {
    // A second stub-llama-server plays the remote (vLLM/MLX/another
    // blazar would look the same: OpenAI-compatible).
    let stub = support::spawn_remote_stub().await;
    let cfg = support::config_with_keys();
    let cfg = support::with_remote(cfg, "far", &stub.base);
    let ts = start(cfg).await;
    let c = client();

    // OpenAI lane: model "far:m1" hits the remote, model rewritten.
    let r: serde_json::Value = c
        .post(format!("{}/v1/chat/completions", ts.base))
        .bearer_auth("plm_admin")
        .json(&serde_json::json!({
            "model": "far:m1", "stream": false,
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(r["model"], "m1", "prefix stripped for the remote: {r}");
    assert!(r["choices"].as_array().is_some());

    // ollama lane: /api/chat with far:m1 translates through the remote.
    let o: serde_json::Value = c
        .post(format!("{}/api/chat", ts.base))
        .bearer_auth("plm_admin")
        .json(&serde_json::json!({
            "model": "far:m1", "stream": false,
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(o["done"], true);
    assert!(o["message"]["content"].as_str().is_some());

    // Unknown prefix stays a local 404 (never silently routed).
    let miss = c
        .post(format!("{}/v1/chat/completions", ts.base))
        .bearer_auth("plm_admin")
        .json(&serde_json::json!({"model": "ghost:x", "messages": []}))
        .send()
        .await
        .unwrap();
    assert_eq!(miss.status(), 404);

    // ps carries the remote probe.
    let ps: serde_json::Value = c
        .get(format!("{}/api/ps", ts.base))
        .bearer_auth("plm_admin")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let rem = ps["remotes"].as_array().cloned().unwrap_or_default();
    assert_eq!(rem.len(), 1);
    assert_eq!(rem[0]["name"], "far");
    assert_eq!(rem[0]["ok"], true);
    stub.shutdown().await;
    ts.state.sup.shutdown_all().await.unwrap();
}

#[tokio::test]
async fn client__remote_ollama_lane__scoped_key_rejected() {
    // F11 pin: the ollama /api/chat remote lane pays key admission - a
    // key scoped to `m1` must NOT reach `far:m1` (pre-fix the remote
    // split returned before keys.check entirely).
    let stub = support::spawn_remote_stub().await;
    let cfg = support::config_with_keys();
    let cfg = support::with_remote(cfg, "far", &stub.base);
    let ts = start(cfg).await;
    let c = client();
    let resp = c
        .post(format!("{}/api/chat", ts.base))
        .bearer_auth("plm_ci")
        .json(&serde_json::json!({
            "model": "far:m1", "stream": false,
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 403, "scoped key must not reach the remote");
    let resp = c
        .post(format!("{}/api/chat", ts.base))
        .bearer_auth("plm_admin")
        .json(&serde_json::json!({
            "model": "far:m1", "stream": false,
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200, "unscoped key still reaches the remote");
    ts.state.sup.shutdown_all().await.unwrap();
    stub.shutdown().await;
}

/// Remote-lane token accounting: a streamed response that never carries
/// a usage payload (client did not ask `stream_options.include_usage`)
/// still settles the key's budget from the observed token frames -
/// role + 2 content + finish chunks count, `[DONE]` does not. Also
/// pins that the remote forward now charges key budgets at all (the
/// `OpenAI` remote lane previously returned the forward uncharged).
#[tokio::test]
async fn client__remote_stream_without_usage__charges_token_frames() {
    let stub = support::spawn_remote_stub().await;
    let cfg = blazar_core::Config {
        keys: vec![
            blazar_core::ApiKey {
                name: "admin".into(),
                key: "plm_admin".into(),
                ..blazar_core::ApiKey::default()
            },
            blazar_core::ApiKey {
                name: "frames".into(),
                key: "plm_frames".into(),
                daily_tokens: 1000,
                ..blazar_core::ApiKey::default()
            },
        ],
        ..blazar_core::Config::default()
    };
    let cfg = support::with_remote(cfg, "far", &stub.base);
    let ts = start(cfg).await;
    let c = client();

    let resp = c
        .post(format!("{}/v1/chat/completions", ts.base))
        .bearer_auth("plm_frames")
        .json(&serde_json::json!({
            "model": "far:m1", "stream": true,
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    // Drain the FULL stream so the accounting wrapper's Drop runs.
    let body = resp.text().await.unwrap();
    assert!(body.contains("data: "), "SSE stream forwarded: {body}");
    assert!(
        !body.contains("\"usage\""),
        "stub omits the usage chunk without include_usage: {body}"
    );

    let usage: serde_json::Value = c
        .get(format!("{}/api/keys", ts.base))
        .bearer_auth("plm_admin")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let frames = usage["keys"]
        .as_array()
        .unwrap()
        .iter()
        .find(|k| k["name"] == "frames")
        .expect("frames key listed")
        .clone();
    assert_eq!(
        frames["usage"]["tokens"], 4,
        "role + 2 content + finish chunks counted; [DONE] not: {frames}"
    );
    ts.state.sup.shutdown_all().await.unwrap();
    stub.shutdown().await;
}

/// Model pools (`[[model_pools]]`): a pool name routes to the
/// strategy-picked member. The stub 404s unknown model ids, so a 200
/// on a pool ask proves the body rewrite reached the member; scope
/// semantics follow the expanded member string (a key scoped to the
/// pool name does not bypass the member's scope - same posture as
/// failover aliases); `/api/route` shows the pool table; the
/// Anthropic translate lane refuses remote picks.
// one sandbox, one scenario: five observations of one pool
#[allow(clippy::too_many_lines)]
#[tokio::test]
async fn client__model_pool__routes_member_scope_and_route_table() {
    let stub = support::spawn_remote_stub().await;
    let cfg = blazar_core::Config {
        keys: vec![
            blazar_core::ApiKey {
                name: "admin".into(),
                key: "plm_admin".into(),
                ..blazar_core::ApiKey::default()
            },
            blazar_core::ApiKey {
                name: "member_scoped".into(),
                key: "plm_member".into(),
                models: vec!["far:m1".into()],
                ..blazar_core::ApiKey::default()
            },
            blazar_core::ApiKey {
                name: "pool_scoped".into(),
                key: "plm_pool".into(),
                models: vec!["svc".into()],
                ..blazar_core::ApiKey::default()
            },
        ],
        ..blazar_core::Config::default()
    };
    let cfg = support::with_remote(cfg, "far", &stub.base);
    let cfg = support::with_pool(
        cfg,
        "svc",
        blazar_core::config::PoolStrategy::Ordered,
        &[("far", "m1")],
    );
    let ts = start(cfg).await;
    let c = client();

    // Admin ask through the pool: 200 proves the member rewrite landed
    // (the stub rejects unknown model ids).
    let resp = c
        .post(format!("{}/api/chat", ts.base))
        .bearer_auth("plm_admin")
        .json(&serde_json::json!({
            "model": "svc", "stream": false,
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200, "pool ask must reach the member");
    let body: serde_json::Value = resp.json().await.unwrap();
    assert!(
        body["message"]["content"]
            .as_str()
            .is_some_and(|t| !t.is_empty()),
        "stub answer translated: {body}"
    );

    // Member-scoped key: admitted (scope covers the expanded member).
    let resp = c
        .post(format!("{}/api/chat", ts.base))
        .bearer_auth("plm_member")
        .json(&serde_json::json!({
            "model": "svc", "stream": false,
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200, "member-scoped key serves the pool");

    // Pool-name-scoped key: the scope check runs on the expanded
    // member string, so it refuses (no bypass through pool identity).
    let resp = c
        .post(format!("{}/api/chat", ts.base))
        .bearer_auth("plm_pool")
        .json(&serde_json::json!({
            "model": "svc", "stream": false,
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        resp.status(),
        403,
        "pool-name scope does not bypass member scope"
    );

    // Route introspection: pool envelope with the member table and the
    // decision target.
    let route: serde_json::Value = c
        .get(format!("{}/api/route/svc", ts.base))
        .bearer_auth("plm_admin")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(route["object"], "blazar.route");
    assert_eq!(route["decision"]["target"], "far:m1", "route: {route}");
    assert_eq!(
        route["pool"]["members"].as_array().map(Vec::len),
        Some(1),
        "member table listed: {route}"
    );

    // Anthropic translate lane: a remote pick refuses with the pool
    // named (local-only lane contract).
    let resp = c
        .post(format!("{}/v1/messages", ts.base))
        .bearer_auth("plm_admin")
        .json(&serde_json::json!({
            "model": "svc", "max_tokens": 8,
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 400, "translate lane refuses remote picks");
    let body: serde_json::Value = resp.json().await.unwrap();
    assert!(
        body["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("svc") && m.contains("far:m1")),
        "refusal names pool and member: {body}"
    );

    ts.state.sup.shutdown_all().await.unwrap();
    stub.shutdown().await;
}

/// `x-blazar-workflow-id` steers pool continuity: two chat requests
/// in one workflow but with DIFFERENT conversation openers (which the
/// opener-hash lane would never link) land on the same pool member,
/// the affinity map carries the workflow-namespaced key, and the
/// audit trail records id + turn. The turn header is telemetry only -
/// it never joins the key (turn 1 vs turn 2 below must not fork it).
#[tokio::test]
async fn client__model_pool__workflow_header_pins_member_across_openers() {
    let stub_a = support::spawn_remote_stub_as("m1").await;
    let stub_b = support::spawn_remote_stub_as("m2").await;
    let cfg = blazar_core::Config {
        keys: vec![blazar_core::ApiKey {
            name: "admin".into(),
            key: "plm_admin".into(),
            ..blazar_core::ApiKey::default()
        }],
        ..blazar_core::Config::default()
    };
    let cfg = support::with_remote(cfg, "a", &stub_a.base);
    let cfg = support::with_remote(cfg, "b", &stub_b.base);
    // Ordered strategy (first healthy member): the member-constancy
    // contract holds trivially under it - the MECHANISM proof is the
    // workflow-namespaced map key below (the opener hash can never
    // produce `svc:wf:...`), the pin then honoring that key both turns.
    let cfg = support::with_pool(
        cfg,
        "svc",
        blazar_core::config::PoolStrategy::Ordered,
        &[("a", "m1"), ("b", "m2")],
    );
    let ts = start(cfg).await;
    let c = client();

    let ask = |opener: &str, turn: &str| {
        c.post(format!("{}/api/chat", ts.base))
            .bearer_auth("plm_admin")
            .header("x-blazar-workflow-id", "wf-e2e")
            .header("x-blazar-workflow-turn", turn)
            .json(&serde_json::json!({
                "model": "svc", "stream": false,
                "messages": [{"role": "user", "content": opener}],
            }))
    };
    let resp = ask("first turn of the workflow", "1").send().await.unwrap();
    assert_eq!(resp.status(), 200, "workflow turn 1 serves");
    let first = resp
        .headers()
        .get("x-blazar-effective-model")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_else(|| {
            panic!(
                "effective-model header on workflow turn 1; headers: {:?}",
                resp.headers()
            )
        })
        .to_string();
    // Different opener text AND a different turn: the opener-hash lane
    // would key this as a new conversation and RoundRobin would rotate
    // to the other member - only the workflow pin holds the member.
    let resp = ask("a completely different opener follows up", "2")
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200, "workflow turn 2 serves");
    let second = resp
        .headers()
        .get("x-blazar-effective-model")
        .and_then(|v| v.to_str().ok())
        .expect("effective-model header on workflow turn 2")
        .to_string();
    assert_eq!(
        first, second,
        "same workflow id must pin one member across openers"
    );

    // The map carries the workflow-namespaced key (pool:wf:id) - the
    // structural proof the header, not the opener hash, keyed it.
    {
        let map = ts.state.pools_affinity.lock().unwrap();
        assert!(
            map.contains_key("svc:wf:wf-e2e"),
            "workflow key seeded: {map:?}"
        );
    }

    // Audit trail: both audited POSTs carry the workflow id (and their
    // own turn) - the writer is async, so poll briefly for the second
    // line before asserting.
    let audit_path = ts.dirs.data_dir.join("log").join("audit.jsonl");
    let mut raw = String::new();
    for _ in 0..40 {
        if let Ok(text) = std::fs::read_to_string(&audit_path)
            && text.matches("\"workflow\":\"wf-e2e\"").count() >= 2
        {
            raw = text;
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    let turns: Vec<&str> = raw
        .lines()
        .filter(|l| l.contains("\"workflow\":\"wf-e2e\""))
        .collect();
    assert_eq!(turns.len(), 2, "both workflow turns audited: {raw}");
    assert!(turns[0].contains("\"workflow_turn\":1"), "{}", turns[0]);
    assert!(turns[1].contains("\"workflow_turn\":2"), "{}", turns[1]);

    ts.state.sup.shutdown_all().await.unwrap();
    stub_a.shutdown().await;
    stub_b.shutdown().await;
}

/// Pool member operator overrides: drain skips a member while an
/// alternative exists, undrain restores it, pin outranks the strategy,
/// and both verbs are admin-plane (scoped keys get 403).
#[allow(clippy::too_many_lines)]
#[tokio::test]
async fn client__model_pool__drain_and_pin_operator_overrides() {
    let stub = support::spawn_remote_stub().await;
    let cfg = blazar_core::Config {
        keys: vec![
            blazar_core::ApiKey {
                name: "admin".into(),
                key: "plm_admin".into(),
                ..blazar_core::ApiKey::default()
            },
            blazar_core::ApiKey {
                name: "scoped".into(),
                key: "plm_scoped".into(),
                models: vec!["far:m1".into()],
                ..blazar_core::ApiKey::default()
            },
        ],
        ..blazar_core::Config::default()
    };
    let cfg = support::with_remote(cfg, "far", &stub.base);
    let cfg = support::with_pool(
        cfg,
        "svc",
        blazar_core::config::PoolStrategy::Ordered,
        &[("local", "m1"), ("far", "m1")],
    );
    let ts = start(cfg).await;
    let c = client();

    let route = |c: &reqwest::Client| {
        c.get(format!("{}/api/route/svc", ts.base))
            .bearer_auth("plm_admin")
    };
    let op = |c: &reqwest::Client, action: &str, member: &str, bearer: &str| {
        c.post(format!("{}/api/pools/svc/{action}", ts.base))
            .bearer_auth(bearer)
            .json(&serde_json::json!({ "member": member }))
    };

    // Baseline: ordered picks the first declared (local) member.
    let r: serde_json::Value = route(&c).send().await.unwrap().json().await.unwrap();
    assert_eq!(r["decision"]["target"], "m1", "baseline: {r}");

    // Drain the local member: the decision moves to the remote one and
    // the table flags the drained state.
    let r: serde_json::Value = op(&c, "drain", "m1", "plm_admin")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        r["decision"]["target"], "far:m1",
        "drain moves the pick: {r}"
    );
    assert!(
        r["note"].as_str().is_some_and(|n| !n.is_empty()),
        "operator response carries a note: {r}"
    );
    let drained = r["pool"]["members"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["effective"].as_str() == Some("m1"))
        .expect("local member listed");
    assert_eq!(drained["drained"], true, "table flags the drain");

    // Operator verbs are admin-plane: a scoped inference key gets 403.
    let resp = op(&c, "drain", "m1", "plm_scoped").send().await.unwrap();
    assert_eq!(resp.status(), 403, "scoped key cannot steer the pool");

    // Pinning a drained member teaches instead of contradicting drain.
    let resp = op(&c, "pin", "m1", "plm_admin").send().await.unwrap();
    assert_eq!(resp.status(), 400, "pin on drained member refuses");

    // Undrain restores declaration order.
    let r: serde_json::Value = op(&c, "undrain", "m1", "plm_admin")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(r["decision"]["target"], "m1", "undrain restores: {r}");

    // Pin outranks the strategy (ordered would pick the local member).
    let r: serde_json::Value = op(&c, "pin", "far:m1", "plm_admin")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        r["decision"]["target"], "far:m1",
        "pin outranks ordered: {r}"
    );
    assert!(
        r["decision"]["reason"]
            .as_str()
            .is_some_and(|s| s.contains("operator pinned")),
        "decision reason names the override: {r}"
    );

    // Unpin returns the pool to strategy order.
    let r: serde_json::Value = op(&c, "unpin", "far:m1", "plm_admin")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(r["decision"]["target"], "m1", "unpin restores: {r}");

    // Unknown member and unknown pool teach back what exists.
    let resp = op(&c, "drain", "nope", "plm_admin").send().await.unwrap();
    assert_eq!(resp.status(), 404, "unknown member refused");
    let resp = c
        .post(format!("{}/api/pools/ghost/drain", ts.base))
        .bearer_auth("plm_admin")
        .json(&serde_json::json!({ "member": "m1" }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 404, "unknown pool refused");

    // Rolling maintenance: drain --all with a staggered TTL budget
    // drains BOTH members with spaced return windows; every member is
    // excluded, so the all-excluded fallback still serves (raw order).
    let r: serde_json::Value = c
        .post(format!("{}/api/pools/svc/drain", ts.base))
        .bearer_auth("plm_admin")
        .json(&serde_json::json!({ "all": true, "ttl_secs": 60, "stagger_secs": 30 }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(r["member"], "(all)", "all-mode echoes (all): {r}");
    let table = r["pool"]["members"].as_array().unwrap().clone();
    for m in &table {
        assert_eq!(m["drained"], true, "all-mode drains every member: {r}");
    }
    let local = table
        .iter()
        .find(|m| m["effective"].as_str() == Some("m1"))
        .unwrap();
    let remote = table
        .iter()
        .find(|m| m["effective"].as_str() == Some("far:m1"))
        .unwrap();
    let local_ttl = local["drained_for_secs"]
        .as_u64()
        .expect("local ttl present");
    let remote_ttl = remote["drained_for_secs"]
        .as_u64()
        .expect("remote ttl present");
    assert!(
        remote_ttl > local_ttl,
        "stagger spaces the windows (local {local_ttl}s < remote {remote_ttl}s): {r}"
    );

    // pin + all is rejected: pinning is per-member by design.
    let resp = c
        .post(format!("{}/api/pools/svc/pin", ts.base))
        .bearer_auth("plm_admin")
        .json(&serde_json::json!({ "all": true }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 400, "pin refuses all-mode");

    // stagger without a ttl budget is rejected.
    let resp = c
        .post(format!("{}/api/pools/svc/drain", ts.base))
        .bearer_auth("plm_admin")
        .json(&serde_json::json!({ "all": true, "stagger_secs": 30 }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 400, "stagger needs a ttl budget");

    // A dry run previews the stagger plan WITHOUT draining anything:
    // same math, same teaching note, zero mutation (both members stay
    // drained from the real drain above until the undrain below).
    let r: serde_json::Value = c
        .post(format!("{}/api/pools/svc/drain", ts.base))
        .bearer_auth("plm_admin")
        .json(&serde_json::json!({
            "all": true,
            "ttl_secs": 120,
            "stagger_secs": 30,
            "dry_run": true
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(r["dry_run"], true, "dry run marks itself: {r}");
    assert!(
        r["note"].as_str().unwrap().contains("DRY RUN"),
        "dry run note teaches: {r}"
    );
    let schedule = r["schedule"].as_array().unwrap().clone();
    assert_eq!(schedule.len(), 2, "one line per member: {r}");
    assert!(
        schedule
            .iter()
            .any(|s| s.as_str().unwrap().contains("far:m1 returns after 150s")),
        "stagger math lands in the schedule (120 + 30): {r}"
    );
    // Nothing was mutated: the members keep the REAL drain state from
    // above (drained: true), not a dry-run flip.
    for m in r["pool"]["members"].as_array().unwrap() {
        assert_eq!(m["drained"], true, "dry run must not touch overrides: {r}");
    }
    // dry_run is a drain preview only.
    let resp = c
        .post(format!("{}/api/pools/svc/undrain", ts.base))
        .bearer_auth("plm_admin")
        .json(&serde_json::json!({ "all": true, "dry_run": true }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 400, "dry_run previews drains only");

    // member + all together is rejected.
    let resp = c
        .post(format!("{}/api/pools/svc/drain", ts.base))
        .bearer_auth("plm_admin")
        .json(&serde_json::json!({ "all": true, "member": "m1" }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 400, "member and all are exclusive");

    // Undrain --all restores the whole pool.
    let r: serde_json::Value = c
        .post(format!("{}/api/pools/svc/undrain", ts.base))
        .bearer_auth("plm_admin")
        .json(&serde_json::json!({ "all": true }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    for m in r["pool"]["members"].as_array().unwrap() {
        assert_eq!(m["drained"], false, "undrain --all restores: {r}");
    }
    assert_eq!(r["decision"]["target"], "m1", "declaration order back: {r}");

    ts.state.sup.shutdown_all().await.unwrap();
    stub.shutdown().await;
}

/// Local member service EWMA: completing one chat through a
/// local-member pool stamps the per-model EWMA, and the route table
/// reflects `service_measured: true` for that member (the local twin
/// of the remote lane's per-peer EWMA).
#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn client__model_pool__local_member_stamps_service_ewma() {
    let cfg = blazar_core::Config {
        keys: vec![blazar_core::ApiKey {
            name: "admin".into(),
            key: "plm_admin".into(),
            ..blazar_core::ApiKey::default()
        }],
        ..blazar_core::Config::default()
    };
    let cfg = support::with_pool(
        cfg,
        "svc_local",
        blazar_core::config::PoolStrategy::Adaptive,
        &[("local", "m1")],
    );
    let ts = start(cfg).await;
    let c = client();

    // Before any traffic: the member carries the declared default and
    // no measurement.
    let route: serde_json::Value = c
        .get(format!("{}/api/route/svc_local", ts.base))
        .bearer_auth("plm_admin")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        route["pool"]["members"][0]["service_measured"], false,
        "{route}"
    );

    // One completed generation through the pool (expansion rewrites
    // the model to the local member "m1").
    let resp = c
        .post(format!("{}/api/chat", ts.base))
        .bearer_auth("plm_admin")
        .json(&serde_json::json!({
            "model": "svc_local", "stream": false,
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200, "local member serves the pool ask");
    // Pool attribution: the serving member rides the response so the
    // usage meter (and clients) can see past the requested alias.
    assert_eq!(
        resp.headers()
            .get("x-blazar-effective-model")
            .and_then(|v| v.to_str().ok()),
        Some("m1"),
        "effective member stamped on the pool response"
    );

    let route: serde_json::Value = c
        .get(format!("{}/api/route/svc_local", ts.base))
        .bearer_auth("plm_admin")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        route["pool"]["members"][0]["service_measured"], true,
        "route table after one completed chat: {route}"
    );
    // Affinity observability: the opener key recorded by the request
    // is visible per member and pooled into the live total.
    assert!(
        route["pool"]["members"][0]["affinity_keys"]
            .as_u64()
            .unwrap_or(0)
            >= 1,
        "route affinity keys after one pool chat: {route}"
    );
    assert!(
        route["pool"]["members"][0]["affinity_freshest_ms"].is_u64(),
        "freshest affinity age rendered: {route}"
    );
    assert!(
        route["pool"]["affinity"]["live_keys"].as_u64().unwrap_or(0) >= 1,
        "pool-level live key total: {route}"
    );
    // First chat seeded affinity but nothing steered yet.
    assert_eq!(
        route["pool"]["members"][0]["affinity_hits"].as_u64(),
        Some(0),
        "no steering hits before a repeat opener: {route}"
    );

    // A second turn of the SAME conversation: the recorded affinity
    // hint now points at the member that serves - a steering hit.
    let resp = c
        .post(format!("{}/api/chat", ts.base))
        .bearer_auth("plm_admin")
        .json(&serde_json::json!({
            "model": "svc_local", "stream": false,
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let route: serde_json::Value = c
        .get(format!("{}/api/route/svc_local", ts.base))
        .bearer_auth("plm_admin")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        route["pool"]["members"][0]["affinity_hits"].as_u64(),
        Some(1),
        "repeat opener steered to the recorded member: {route}"
    );
    assert_eq!(
        route["pool"]["affinity"]["requests"].as_u64(),
        Some(2),
        "both pool chats counted as routed requests: {route}"
    );
    assert_eq!(
        route["pool"]["affinity"]["hit_rate_pct"].as_f64(),
        Some(50.0),
        "1 steering hit out of 2 routed requests: {route}"
    );
    assert_eq!(
        route["pool"]["affinity"]["hit_rate_window_secs"].as_u64(),
        Some(300),
        "the rate declares its rolling window: {route}"
    );
    let history = route["pool"]["affinity"]["history"].as_array();
    assert!(
        history.is_some_and(|h| h.len() == 15),
        "sparkline history carries 15 buckets: {route}"
    );
    let last = &history.expect("checked above")[14];
    assert_eq!(
        (last["reqs"].as_u64(), last["hits"].as_u64()),
        (Some(2), Some(1)),
        "newest bucket holds both routed chats and the one steering hit: {route}"
    );
    let member_hist = route["pool"]["members"][0]["hit_history"].as_array();
    assert!(
        member_hist.is_some_and(|h| h.len() == 15 && h[14].as_u64() == Some(1)),
        "the steered-to member carries its own per-member trend with the hit in the newest bucket: {route}"
    );
    assert!(
        route["pool"]["members"][0]["service_ms"]
            .as_u64()
            .is_some_and(|ms| ms > 0),
        "measured service time is positive: {route}"
    );

    ts.state.sup.shutdown_all().await.unwrap();
}

/// C4: same-named remotes form a POOL; a conversation prefix sticks to
/// the member that served it (its KV holds the prefix), surfaced via
/// `x-blazar-remote`.
#[tokio::test]
async fn client__remote_pool__prefix_sticky_and_remote_header() {
    let a = support::spawn_remote_stub().await;
    let b = support::spawn_remote_stub().await;
    let cfg = support::config_with_keys();
    let cfg = support::with_remote(cfg, "far", &a.base);
    let cfg = support::with_remote(cfg, "far", &b.base);
    let ts = start(cfg).await;
    let c = client();
    let url = format!("{}/v1/chat/completions", ts.base);
    let convo = serde_json::json!({
        "model": "far:m1", "stream": false,
        "messages": [
            {"role": "system", "content": "You are a terse oracle."},
            {"role": "user", "content": "raven facts"}
        ],
    });
    let r1 = c
        .post(&url)
        .bearer_auth("plm_admin")
        .json(&convo)
        .send()
        .await
        .unwrap();
    assert_eq!(r1.status(), 200);
    let who1 = r1
        .headers()
        .get("x-blazar-remote")
        .expect("serving member named")
        .to_str()
        .unwrap()
        .to_string();
    assert!(who1.starts_with("far|"), "health-key shape: {who1}");

    // Same prefix (system + first-user head identical): sticky.
    let r2 = c
        .post(&url)
        .bearer_auth("plm_admin")
        .json(&convo)
        .send()
        .await
        .unwrap();
    assert_eq!(r2.status(), 200);
    let who2 = r2
        .headers()
        .get("x-blazar-remote")
        .unwrap()
        .to_str()
        .unwrap()
        .to_string();
    assert_eq!(who1, who2, "same conversation prefix sticks to its member");

    // A DIFFERENT prefix: still served, header still present.
    let other = serde_json::json!({
        "model": "far:m1", "stream": false,
        "messages": [{"role": "user", "content": "completely different topic"}],
    });
    let r3 = c
        .post(&url)
        .bearer_auth("plm_admin")
        .json(&other)
        .send()
        .await
        .unwrap();
    assert_eq!(r3.status(), 200);
    assert!(r3.headers().get("x-blazar-remote").is_some());
    a.shutdown().await;
    b.shutdown().await;
    ts.state.sup.shutdown_all().await.unwrap();
}

/// E4: `audit_log = true` appends one JSON line per generation request
/// with identity + outcome (key, model, status) - never content.
#[tokio::test]
async fn client__audit_log__generation_lines_written() {
    let mut cfg = support::config_with_keys();
    cfg.audit_log = true;
    let ts = support::start(cfg).await;
    let c = client();
    let r = c
        .post(format!("{}/api/chat", ts.base))
        .bearer_auth("plm_ci")
        .json(
            &serde_json::json!({"model": "m1", "stream": false, "messages": [
                {"role": "user", "content": "hi"}
            ]}),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
    let trace = r
        .headers()
        .get("x-blazar-trace-id")
        .unwrap()
        .to_str()
        .unwrap()
        .to_string();

    // Writer is async: poll for the line (bounded).
    let audit_path = ts.dirs.data_dir.join("log").join("audit.jsonl");
    let mut line = String::new();
    for _ in 0..40 {
        if let Ok(raw) = std::fs::read_to_string(&audit_path)
            && let Some(l) = raw.lines().find(|l| l.contains(&trace))
        {
            line = l.to_string();
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    assert!(!line.is_empty(), "audit line for {trace} in {audit_path:?}");
    let v: serde_json::Value = serde_json::from_str(&line).unwrap();
    assert_eq!(v["key"], "ci", "key name recorded: {line}");
    assert_eq!(v["model"], "m1", "model recorded: {line}");
    assert_eq!(v["status"], 200);
    assert_eq!(v["path"], "/api/chat");
    assert!(v["ms"].as_u64().is_some(), "latency recorded");
    assert!(v["ts"].as_u64().is_some(), "timestamp recorded");
    // Content is never audited.
    assert!(!line.contains("hi"), "prompt bytes must not appear: {line}");
    ts.state.sup.shutdown_all().await.unwrap();
}

#[tokio::test]
async fn client__ollama_native__env_dialect_untouched() {
    // ollama-native CLIs (OLLAMA_HOST) speak /api/*; auth still applies
    // when keys exist, via EITHER header style.
    let ts = start(support::config_with_keys()).await;
    let c = client();
    let r = c
        .post(format!("{}/api/chat", ts.base))
        .header("x-api-key", "plm_admin")
        .json(&serde_json::json!({
            "model": "m1", "stream": false,
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
    let v: serde_json::Value = r.json().await.unwrap();
    assert_eq!(v["done"], true);
    ts.state.sup.shutdown_all().await.unwrap();
}

#[tokio::test]
// Capability discovery asserts one thing per surface; splitting it
// would scatter the census contract this test pins in one place.
#[allow(clippy::too_many_lines)]
async fn client__well_known__capability_discovery() {
    let cfg = support::config_with_keys();
    let ts = start(cfg).await;
    blazar_core::tls::ensure_tls_provider();
    let v: serde_json::Value = reqwest::Client::new()
        .get(format!("{}/.well-known/blazar", ts.base))
        .bearer_auth("plm_admin")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(v["name"], "blazar");
    assert_eq!(v["features"]["keys"], true);
    // Reports the runtime switch, not feature presence: single-flight
    // is opt-in since the C>=2 serialization finding (default false).
    assert_eq!(v["features"]["singleflight"], false);
    assert!(
        v["endpoints"]["openai"]
            .as_array()
            .unwrap()
            .iter()
            .any(|e| e == "/v1/chat/completions")
    );
    // Audit MM15: the census must advertise EVERY media generation
    // route (plus the engine-scoped surfaces) - a client discovering
    // capabilities needs them as much as the text lanes.
    let openai_eps: Vec<&str> = v["endpoints"]["openai"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|e| e.as_str())
        .collect();
    for path in [
        "/v1/images/generations",
        "/v1/images/edits",
        "/v1/images/jobs/{id}",
        "/v1/images/jobs/{id}/cancel",
        "/v1/images/capabilities",
        "/v1/images/dgl/scripts",
        "/v1/images/dgl/script",
        "/v1/images/dgl/jobs",
        "/v1/images/dgl/jobs/{id}",
        "/v1/images/dgl/jobs/{id}/cancel",
        "/v1/videos/generations",
        "/v1/videos/jobs/{id}",
        "/v1/videos/jobs/{id}/cancel",
        "/v1/videos/capabilities",
        "/v1/audio/transcriptions",
        "/v1/audio/translations",
        "/v1/audio/speech",
        "/v1/audio/jobs/{id}",
        "/v1/audio/jobs/{id}/cancel",
        "/v1/audio/capabilities",
        "/v1/realtime",
        "/v1/realtime/capabilities",
        "/audio/transcriptions",
        "/audio/translations",
        "/props",
        "/v1/stream",
        "/v1/chat/completions/input_tokens",
        "/v1/systemone",
        "/completion",
        "/embeddings",
        "/rerank",
        "/reranking",
        "/v1/chat/completions/{id}",
    ] {
        assert!(openai_eps.contains(&path), "census missing {path}");
    }
    // Audit MM16: the non-/v1 audio aliases are real routes, not just
    // census entries - they must route (auth refusal, not 404).
    for path in ["/audio/transcriptions", "/audio/translations"] {
        blazar_core::tls::ensure_tls_provider();
        let r = reqwest::Client::new()
            .post(format!("{}{}", ts.base, path))
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), 401, "{path} must be a mounted route");
    }
    assert!(
        v["headers"]
            .as_array()
            .unwrap()
            .iter()
            .any(|h| h == "x-blazar-num-ctx")
    );
    // Auth applies: anonymous discovery is refused when keys exist.
    blazar_core::tls::ensure_tls_provider();
    let anon = reqwest::Client::new()
        .get(format!("{}/.well-known/blazar", ts.base))
        .send()
        .await
        .unwrap();
    assert_eq!(anon.status(), 401);
    // F4 census rule: /api/usage is advertised in the ollama lane AND
    // is a mounted route serving the rollup shape (empty is honest -
    // no traffic has flown through this test server).
    let ollama_eps: Vec<&str> = v["endpoints"]["ollama"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|e| e.as_str())
        .collect();
    assert!(
        ollama_eps.contains(&"/api/usage"),
        "census missing /api/usage"
    );
    blazar_core::tls::ensure_tls_provider();
    let usage: serde_json::Value = reqwest::Client::new()
        .get(format!("{}/api/usage", ts.base))
        .bearer_auth("plm_admin")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(usage["object"], "blazar.usage.daily");
    assert_eq!(usage["days_window"], 7);
    assert!(
        usage["days"].as_array().is_some(),
        "days must be an array even when empty"
    );
    ts.state.sup.shutdown_all().await.unwrap();
}

#[tokio::test]
async fn client__keys_rotate__old_secret_dies_new_works() {
    let ts = start(support::config_with_keys()).await;
    let c = support::client();
    let created: serde_json::Value = c
        .post(format!("{}/api/keys", ts.base))
        .bearer_auth("plm_admin")
        .json(&serde_json::json!({"name": "rot-me", "models": ["m1"]}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let old = created["key"].as_str().unwrap().to_string();
    let rotated: serde_json::Value = c
        .post(format!("{}/api/keys/rotate?name=rot-me", ts.base))
        .bearer_auth("plm_admin")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let new = rotated["key"].as_str().unwrap().to_string();
    assert_ne!(old, new);
    assert!(new.starts_with("plm_"));
    assert_eq!(
        c.get(format!("{}/api/tags", ts.base))
            .bearer_auth(old)
            .send()
            .await
            .unwrap()
            .status(),
        401,
        "old secret revoked"
    );
    assert_eq!(
        c.get(format!("{}/api/tags", ts.base))
            .bearer_auth(&new)
            .send()
            .await
            .unwrap()
            .status(),
        200,
        "new secret valid"
    );
    ts.state.sup.shutdown_all().await.unwrap();
}

#[tokio::test]
async fn client__ollama_options_spec__invalid_mode_teaches_vocabulary() {
    // `options.spec` is the per-request spec-mode override (REPL
    // --no-draft rides it). A typo must 400 with the full valid-mode
    // list - NOT fall through to the generic catalog pair, which would
    // silently serve the wrong spawn shape.
    let ts = start(support::config_with_keys()).await;
    let c = client();
    let r: serde_json::Value = c
        .post(format!("{}/api/chat", ts.base))
        .bearer_auth("plm_admin")
        .json(&serde_json::json!({
            "model": "m1", "stream": false,
            "messages": [{"role": "user", "content": "hi"}],
            "options": {"spec": "eagle"},
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let err = r["error"].as_str().unwrap_or_default();
    assert!(
        err.contains("options.spec must be one of") && err.contains("\"eagle3\""),
        "teaching 400 must list the vocabulary: {r}"
    );
    ts.state.sup.shutdown_all().await.unwrap();
}

#[tokio::test]
async fn client__ollama_options_spec__off_shapes_the_spawn_and_ps_reports_it() {
    // A valid `options.spec` rides the request: the instance spawns
    // dense for it, and /api/ps surfaces the effective mode so the
    // shape is never a guess.
    let ts = start(support::config_with_keys()).await;
    let c = client();
    let r: serde_json::Value = c
        .post(format!("{}/api/chat", ts.base))
        .bearer_auth("plm_admin")
        .json(&serde_json::json!({
            "model": "m1", "stream": false,
            "messages": [{"role": "user", "content": "hi"}],
            "options": {"spec": "off"},
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(r.get("message").is_some(), "chat answered: {r}");
    let ps: serde_json::Value = c
        .get(format!("{}/api/ps", ts.base))
        .bearer_auth("plm_admin")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let row = ps["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["name"].as_str() == Some("m1"))
        .expect("m1 instance row");
    assert_eq!(row["blazar_spec"].as_str(), Some("off"));
    // Cache-hit surface: the key exists on every row (null until the
    // gateway has classified a completed response for the model -
    // the earlier chat in this test may or may not have carried
    // usage, so only the key shape is pinned here).
    assert!(row.get("blazar_cache_hit").is_some());
    ts.state.sup.shutdown_all().await.unwrap();
}

#[tokio::test]
async fn client__audio_speech__teaches_install_and_unknown_formats() {
    // Hermetic harness dir carries no piper install: the route must
    // name the exact remedy. Lossy formats are first-class (ffmpeg
    // lane), so an accepted format rides through to the same install
    // teaching, while a genuinely unknown format must teach the full
    // vocabulary instead of silently falling back to WAV.
    let ts = start(support::config_with_keys()).await;
    let c = client();
    let resp = c
        .post(format!("{}/v1/audio/speech", ts.base))
        .bearer_auth("plm_admin")
        .json(&serde_json::json!({
            "model": "en_US-amy-medium", "input": "hello"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 404);
    let body = resp.text().await.unwrap();
    assert!(
        body.contains("blazar tts --install"),
        "missing-lane teaching: {body}"
    );
    let resp = c
        .post(format!("{}/v1/audio/speech", ts.base))
        .bearer_auth("plm_admin")
        .json(&serde_json::json!({
            "model": "en_US-amy-medium", "input": "hi",
            "response_format": "mp3"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 404);
    let body = resp.text().await.unwrap();
    assert!(
        body.contains("blazar tts --install"),
        "accepted lossy format reaches the install teaching, not a format rejection: {body}"
    );
    let resp = c
        .post(format!("{}/v1/audio/speech", ts.base))
        .bearer_auth("plm_admin")
        .json(&serde_json::json!({
            "model": "en_US-amy-medium", "input": "hi",
            "response_format": "wma"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 400);
    let body = resp.text().await.unwrap();
    assert!(
        body.contains("wav") && body.contains("mp3") && body.contains("pcm16"),
        "unknown-format teaching lists the full vocabulary: {body}"
    );
    let resp = c
        .post(format!("{}/v1/audio/speech", ts.base))
        .bearer_auth("plm_admin")
        .json(&serde_json::json!({
            "model": "en_US-amy-medium", "input": "hi", "speed": 9.0
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 400);
    let body = resp.text().await.unwrap();
    assert!(body.contains("0.25..=4.0"), "speed range teaching: {body}");
}

/// Native llama-server surface parity (upstream audit 2026-10-05):
/// /infill, /v1/systemone, /completion, and /embeddings bodies carry no
/// `model` field upstream - direct-server clients post them bare.
/// Blazar must resolve a target (X-Blazar-Model > ?model= > single hot
/// child) and forward, not answer the OpenAI-dialect hard 400.
#[tokio::test]
async fn client__native_modelless_surfaces__header_target_forwards() {
    let stub = support::spawn_remote_stub().await;
    let cfg = support::config_with_keys();
    let cfg = support::with_remote(cfg, "far", &stub.base);
    let ts = start(cfg).await;
    let c = client();
    for path in ["/infill", "/v1/systemone", "/completion", "/embeddings"] {
        let r = c
            .post(format!("{}{path}", ts.base))
            .bearer_auth("plm_admin")
            .header("x-blazar-model", "far:m1")
            .json(&serde_json::json!({"input_prefix": "fn main() {"}))
            .send()
            .await
            .unwrap();
        assert_eq!(
            r.status(),
            200,
            "{path}: model-less native body must forward via X-Blazar-Model"
        );
    }
    ts.state.sup.shutdown_all().await.unwrap();
    stub.shutdown().await;
}

/// Same native surfaces, `?model=` query resolution - the second rung
/// of the `scoped_proxy` chain.
#[tokio::test]
async fn client__native_modelless_surfaces__query_target_forwards() {
    let stub = support::spawn_remote_stub().await;
    let cfg = support::config_with_keys();
    let cfg = support::with_remote(cfg, "far", &stub.base);
    let ts = start(cfg).await;
    let c = client();
    let r = c
        .post(format!("{}/completion?model=far:m1", ts.base))
        .bearer_auth("plm_admin")
        .json(&serde_json::json!({"prompt": "the quick brown"}))
        .send()
        .await
        .unwrap();
    assert_eq!(
        r.status(),
        200,
        "?model= must resolve the native /completion target"
    );
    ts.state.sup.shutdown_all().await.unwrap();
    stub.shutdown().await;
}

/// llama-server treats /rerank, /reranking, /v1/rerank and /v1/reranking
/// as ONE endpoint; every spelling must forward to the child (rerank
/// bodies carry the model, so resolution is the normal body-model path).
#[tokio::test]
async fn client__rerank_alias_spellings__forward_to_child() {
    let stub = support::spawn_remote_stub().await;
    let cfg = support::config_with_keys();
    let cfg = support::with_remote(cfg, "far", &stub.base);
    let ts = start(cfg).await;
    let c = client();
    for path in ["/rerank", "/reranking", "/v1/rerank", "/v1/reranking"] {
        let r = c
            .post(format!("{}{path}", ts.base))
            .bearer_auth("plm_admin")
            .json(&serde_json::json!({
                "model": "far:m1",
                "query": "what is a panda?",
                "documents": ["hi", "it is a bear"],
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(
            r.status(),
            200,
            "{path}: upstream rerank spelling must forward"
        );
    }
    ts.state.sup.shutdown_all().await.unwrap();
    stub.shutdown().await;
}

/// Pin the OTHER side of the audit fix: OpenAI-dialect paths have no
/// fallback - their clients always name the model, and a silent
/// fallback would route a typo to the wrong lane.
#[tokio::test]
async fn client__openai_dialect__missing_model_still_400() {
    let ts = start(support::config_with_keys()).await;
    let c = client();
    for path in ["/v1/chat/completions", "/v1/completions"] {
        let r = c
            .post(format!("{}{path}", ts.base))
            .bearer_auth("plm_admin")
            .json(&serde_json::json!({"prompt": "hi"}))
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), 400, "{path}: missing model stays a hard 400");
        let body = r.text().await.unwrap();
        assert!(
            body.contains("missing `model` field"),
            "{path}: teaching text preserved: {body}"
        );
    }
    ts.state.sup.shutdown_all().await.unwrap();
}
