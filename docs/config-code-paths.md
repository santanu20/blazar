---
layout: doc
title: "Configuration Code Paths"
description: "Every configuration key traced to the code that reads it."
doc_kind: "Documentation"
---

# Config code-path map (exhaustive)

Generated 2026-12-27 against working tree `regen via scripts/regen_config_code_paths.py`+ (blazar-core/src/config.rs).
Every serializable field of every config.rs struct, cross-referenced to its real
consumption site(s) under `crates/` (comment-only matches excluded; test functions
are not consumption sites - a test exercises a key, it does not read it at runtime -
so their citations are dropped and a row left with no citation is a knob with no
proven runtime reader). Line numbers
drift with the tree; the function anchors are the stable reference.

Lanes: **engine-argv** = the profile.rs compiler turns the field into an engine CLI
flag or sizing decision; **runtime/gateway** = supervisor / blazar-runtime behavior
(scheduler, spawn, governor); **gateway-http** = the gateway HTTP surface (routes,
scrub, TLS, telemetry); **cli** = blazar-cli surface.

Companion harness: `scripts/bench_matrix.py` config-knob A/B cells measure the

> Edit-path note: the validated set/unset grammar every knob goes through
> (dotted keys, quoted model names, ambiguity teaching, hint-twin scalars)
> lives in `crates/blazar-core/src/config_edit.rs` - single-sourced for
> `blazar config set`/`unset` (blazar-cli) and the HTTP write planes
> `POST /api/config/set`/`unset` (blazar-gateway config_api.rs), so GUI,
> CLI, and file edits can never drift apart.
perf-relevant subset on/off through the real gateway; the golden-QC gate
(`qc_sha256`) fingerprints each cell's greedy output so speed-only regressions in
token quality are surfaced as drift.


## Config (top-level keys) - 284 fields, 0 dead

| field | default | lane | consumption site (fn) |
|---|---|---|---|
| host | "127.0.0.1".to_string() | other + gateway-http + runtime/gateway + engine-argv + cli | `crates/blazar-core/examples/slots_probe.rs:64` in `main`; `crates/blazar-core/examples/slots_probe.rs:64` in `main`; `blazar-gateway/src/proxy.rs:28` in `?`; `crates/blazar-gateway/src/proxy.rs:48` in `child_base`; `crates/blazar-runtime/src/whisper.rs:1440` in `server_args`; `blazar-core/src/profile.rs:24` in `?`; `crates/blazar-core/src/profile.rs:277` in `compile`; `crates/blazar-cli/tests/upgrade.rs:44` in `preferred_asset`; `crates/blazar-cli/tests/upgrade.rs:219` in `hermetic_daemon_env` |
| port | 11435 | other + engine-argv + cli + gateway-http + runtime/gateway | `crates/blazar-core/examples/slots_probe.rs:64` in `main`; `crates/blazar-core/examples/slots_probe.rs:64` in `main`; `blazar-core/src/profile.rs:24` in `?`; `crates/blazar-core/src/profile.rs:277` in `compile`; `crates/blazar-cli/tests/config_set.rs:26` in `seed`; `crates/blazar-cli/tests/upgrade.rs:219` in `hermetic_daemon_env`; `crates/blazar-runtime/src/whisper.rs:853` in `pull`; `crates/blazar-runtime/src/whisper.rs:1073` in `ensure` |
| allow_unauthenticated_remote | false | gateway-http + other + cli | `crates/blazar-gateway/src/lib.rs` in `bind_guard_refusal` (serve-time keyless non-loopback refusal); `crates/blazar-gateway/src/host_guard.rs` in `guard_scope`; `crates/blazar-cli/src/main.rs` in `doctor_exposure` |
| legacy_open_records | true | gateway-http | `crates/blazar-gateway/src/keys.rs` in `owner_allows` (null-owner tenancy posture, BLZ-1); threaded from `state.cfg()` at the durable-row gates: `crates/blazar-gateway/src/jobs.rs` in `jobs_get`/`jobs_cancel`/`jobs_events`/`jobs_artifact`; `crates/blazar-gateway/src/whisper.rs` in `audio_jobs_get`/`audio_jobs_cancel`; `crates/blazar-gateway/src/batch.rs` in `meta_allows`; `crates/blazar-gateway/src/openai.rs` in `responses_get`/`responses_api`; `crates/blazar-gateway/src/images.rs` in `video_get`/`video_content`/`video_delete` |
| pools_ops_persist | false | gateway-http | `crates/blazar-gateway/src/federation.rs` in `pool_member_op` (write-through on every operator drain/pin mutation); `crates/blazar-gateway/src/lib.rs` in `serve` (boot-time load of persisted overrides, expired rows self-clear); `crates/blazar-core/src/store.rs` in `put_pool_op`/`clear_pool_op`/`load_pool_ops` (schema v20 `pools_ops` table) |
| reserve_budgets | false | gateway-http | `crates/blazar-gateway/src/proxy.rs` in `proxy_request` (openai chat/completions/completions/responses-streaming reserve); `crates/blazar-gateway/src/ollama.rs` in `chat`/`generate` (pre-generation reservation, unload ping exempt); `crates/blazar-gateway/src/openai.rs` in `buffered_response_roundtrip`; `crates/blazar-gateway/src/anthropic.rs` in `messages` |
| reserve_default_tokens | 1024 | gateway-http | `crates/blazar-gateway/src/keys.rs` in `completion_ceiling` (fallback when no explicit generation cap); default passed from `proxy.rs` in `proxy_request`, `ollama.rs` in `chat`/`generate`, `openai.rs` in `buffered_response_roundtrip`, `anthropic.rs` in `messages` |
| default_ctx | 16384 | other + cli + runtime/gateway + engine-argv + gateway-http | `crates/blazar-cli/src/main.rs:29811` in `fit`; `crates/blazar-runtime/src/bench.rs:1387` in `args_hash`; `crates/blazar-runtime/src/hf.rs:1742` in `kv_ladder`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-core/src/profile.rs:9703` in `resolve_ctx` |
| idle_sleep_secs | 300 | engine-argv + runtime/gateway | `blazar-core/src/profile.rs:595` in `the`; `crates/blazar-runtime/src/bench.rs:1387` in `args_hash` |
| idle_timeout_secs | 1800 | gateway-http + runtime/gateway | `crates/blazar-gateway/src/whisper.rs:2193` in `audio_capabilities`; `crates/blazar-gateway/src/ollama.rs:752` in `ps`; `crates/blazar-runtime/src/supervisor.rs:11007` in `reap_once` |
| max_loaded_models | 0 | runtime/gateway | `crates/blazar-runtime/src/supervisor.rs:3557` in `instance_cap`; `crates/blazar-runtime/src/supervisor.rs:3557` in `instance_cap` |
| slots_policy | SlotsPolicy::default() | runtime/gateway + gateway-http | `crates/blazar-runtime/src/supervisor.rs:7437` in `seed_slots_from_history` (history-seeded slot growth runs under the `demand` policy: a `slots = 0` spawn starts at one slot with the full ctx and grows on sustained queueing; `capacity` pre-sizes slots by headroom at spawn); `crates/blazar-gateway/src/explain.rs:148` in `explain` (the policy and its note ride the routing explanation). Serde enum: `demand`, `capacity`; any other string fails to parse |
| child_transport | "tcp".to_string() | runtime/gateway + engine-argv + gateway-http | `crates/blazar-runtime/src/uds.rs:32` in `validate_socket_path`; `crates/blazar-runtime/src/uds.rs:32` in `validate_socket_path`; `crates/blazar-core/src/profile.rs:5022` in `compile_sdcpp` |
| child_auth | None | gateway-http + runtime/gateway + cli | `blazar-gateway/src/latechunk.rs:24` in `?`; `crates/blazar-runtime/src/supervisor.rs:6191` in `mint_child_auth`; `crates/blazar-runtime/src/supervisor.rs:6191` in `mint_child_auth` |
| child_webui | false | engine-argv | `crates/blazar-core/src/profile.rs:2595` in `the` |
| log_level | None | other + cli | `crates/blazar-core/src/telemetry.rs:302` in `init_tracing`; `crates/blazar-core/src/telemetry.rs:302` in `init_tracing`; `crates/blazar-cli/src/main.rs:1796` in `main`; `crates/blazar-cli/src/main.rs:1796` in `main` |
| update_channel | UpdateChannel::default() | runtime/gateway + cli | `crates/blazar-runtime/src/whisper.rs:117` in `release_for_channel`; `crates/blazar-cli/src/main.rs:10108` in `doctor_engine`; `crates/blazar-cli/src/main.rs:10475` in `live_engine_currency` |
| engine_asset | "auto".to_string() | runtime/gateway + cli | `crates/blazar-runtime/src/engine/mod.rs:1617` in `try_keep_cuda_skip`; `crates/blazar-runtime/src/engine/mod.rs:2126` in `install_with_retries`; `crates/blazar-cli/src/main.rs:26617` in `engine_update`; `crates/blazar-cli/src/main.rs:26617` in `engine_update` |
| download_connections | 8 | runtime/gateway + gateway-http + cli | `crates/blazar-runtime/src/hf.rs:849` in `est_params`; `crates/blazar-runtime/src/hf.rs:883` in `with_download_connections`; `crates/blazar-gateway/src/ollama.rs:1142` in `pull`; `crates/blazar-cli/src/main.rs:12952` in `pull_model`; `crates/blazar-cli/src/main.rs:20159` in `tts_cmd` |
| download_speed_limit_mb | 0.0 | runtime/gateway + gateway-http + cli | `blazar-runtime/src/throttle.rs` in `Throttle` (token bucket, 1 s burst); `blazar-runtime/src/hf.rs` in `download_to` + `with_download_speed_limit`; `blazar-runtime/src/engine/gh.rs` in `download_asset_file` (engine binaries); `blazar-runtime/src/registry.rs` in `pull_ollama` (registry lane inherits cap); `blazar-gateway/src/ollama.rs` in `pull`; `blazar-runtime/src/supervisor.rs` in `autopull_draft`; `blazar-cli/src/main.rs` in `pull_model`/`tts_cmd`/`whisper_cmd`/engine lanes |
| whisper_stream_chunk_ms | 30000 | runtime/gateway | `blazar-runtime/src/whisper.rs` in `split_wav` (PCM frame-aligned window math, RIFF size re-patch); `blazar-gateway/src/whisper.rs` in `forward_local_stream` (window loop, SSE `chunk.completed`/`transcript.completed`, 15 s keep-alive) |
| spec | "auto".to_string() | other + runtime/gateway + engine-argv + gateway-http + cli | `crates/blazar-core/examples/slots_probe.rs:64` in `main`; `crates/blazar-runtime/src/hf_parallel.rs:922` in `range_server`; `crates/blazar-runtime/src/hf_parallel.rs:922` in `range_server`; `blazar-core/src/profile.rs:772` in `the`; `blazar-core/src/profile.rs:775` in `the`; `crates/blazar-gateway/src/ollama.rs:1383` in `chat`; `crates/blazar-gateway/src/ollama.rs:1383` in `chat`; `blazar-cli/src/main.rs:217` in `?`; `crates/blazar-cli/src/main.rs:2624` in `run` |
| spec_autopull | false | runtime/gateway | `crates/blazar-runtime/src/supervisor.rs:7500` in `spawn_instance_forced`; `crates/blazar-runtime/src/supervisor.rs:13625` in `autopull_draft` |
| spec_auto_ngram | true | engine-argv | `blazar-core/src/profile.rs:824` in `the`; `crates/blazar-core/src/profile.rs:10618` in `ngram_fallback_applies` |
| spec_auto_manage | true | runtime/gateway | `crates/blazar-runtime/src/supervisor.rs:2229` in `spec_governor_window` |
| spec_default | false | engine-argv | `crates/blazar-core/src/profile.rs:1402` in `the` |
| lazy_mode | "auto".to_string() | engine-argv | `blazar-core/src/profile.rs:1206` in `the`; `blazar-core/src/profile.rs:1207` in `the` |
| server_tools | None | engine-argv | `blazar-core/src/profile.rs:1231` in `the` |
| server_tools_runtime | None | engine-argv | `blazar-core/src/profile.rs:1232` in `the` |
| mcp_max_request_secs | default_mcp_max_request_secs() | gateway-http | `crates/blazar-gateway/src/state.rs` in `new` (deadline wired into `mcp::Registry::from_config`); `crates/blazar-gateway/src/mcp.rs` in the mediated tool loop (aggregate wall-clock ceiling - 504 teaching on breach) |
| mcp_servers_config | None | engine-argv | `blazar-core/src/profile.rs:1233` in `the`; `blazar-core/src/profile.rs:1239` in `the` |
| mcp_servers_json | None | engine-argv | `blazar-core/src/profile.rs:1234` in `the` |
| cache_reuse | 0 | engine-argv + runtime/gateway + cli | `blazar-core/src/profile.rs:547` in `the`; `blazar-core/src/profile.rs:550` in `the`; `crates/blazar-runtime/src/bench.rs:1387` in `args_hash`; `blazar-cli/src/main.rs:242` in `?`; `crates/blazar-cli/src/main.rs:2624` in `run` |
| keys | Vec::new() | gateway-http + other + runtime/gateway + cli | `blazar-core/src/store.rs:63` in `?`; `crates/blazar-core/src/store.rs:2462` in `upsert_model`; `blazar-runtime/src/hf.rs:3440` in `must`; `crates/blazar-runtime/src/supervisor.rs:10345` in `evict_model`; `blazar-cli/src/main.rs:737` in `?`; `blazar-cli/src/main.rs:780` in `?` |
| rpc_servers | String::new() | engine-argv + runtime/gateway | `blazar-core/src/profile.rs:607` in `the`; `blazar-core/src/profile.rs:608` in `the`; `crates/blazar-runtime/src/bench.rs:1387` in `args_hash`; `crates/blazar-runtime/src/supervisor.rs:9732` in `classify_rpc_handshake_failure` |
| cache_ram_mb | DEFAULT_CACHE_RAM_MB | engine-argv + runtime/gateway | `crates/blazar-core/src/profile.rs:277` in `compile`; `crates/blazar-core/src/profile.rs:277` in `compile`; `crates/blazar-runtime/src/bench.rs:1387` in `args_hash` |
| cpu_range | String::new() | engine-argv + cli | `blazar-core/src/profile.rs:1371` in `the`; `blazar-core/src/profile.rs:1376` in `the` |
| poll | 0 | engine-argv + gateway-http + runtime/gateway + cli | `blazar-core/src/profile.rs:1016` in `the`; `blazar-core/src/profile.rs:1026` in `the`; `crates/blazar-gateway/src/images.rs:2008` in `await_native_job`; `crates/blazar-gateway/src/ollama.rs:2932` in `proxy_core_chat`; `crates/blazar-runtime/src/engine_impl.rs:143` in `health_check`; `crates/blazar-runtime/src/engine_impl.rs:143` in `health_check` |
| reasoning_format | String::new() | engine-argv + gateway-http | `blazar-core/src/profile.rs:1391` in `the`; `blazar-core/src/profile.rs:1396` in `the`; `crates/blazar-gateway/src/sentinel.rs:158` in `retry_hint` |
| slots | default_slots() | other + runtime/gateway + engine-argv + cli + gateway-http | `crates/blazar-core/examples/slots_probe.rs:64` in `main`; `blazar-core/src/session_identity.rs:33` in `?`; `blazar-runtime/src/events.rs:45` in `?`; `blazar-runtime/src/events.rs:54` in `?`; `blazar-core/src/profile.rs:463` in `the`; `blazar-core/src/profile.rs:475` in `the`; `blazar-cli/src/main.rs:222` in `?`; `blazar-cli/src/main.rs:732` in `?` |
| deterministic | false | engine-argv + runtime/gateway + cli | `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs`; `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs`; `crates/blazar-runtime/src/supervisor.rs:12322` in `adaptive_slots_tick`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| cache_type | String::new() | other + engine-argv + gateway-http + cli | `blazar-core/src/session_identity.rs:30` in `?`; `crates/blazar-core/src/session_identity.rs:97` in `build`; `blazar-core/src/profile.rs:482` in `the`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `blazar-gateway/src/ollama.rs:1387` in `scale_kv_by_cache_type`; `blazar-gateway/src/ollama.rs:1388` in `scale_kv_by_cache_type`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| prompt_recipe | default_prompt_recipe() | gateway-http + engine-argv | `blazar-gateway/src/lib.rs:18` in `?`; `crates/blazar-gateway/src/ollama.rs:1383` in `chat`; `crates/blazar-core/src/profile.rs:11394` in `input_named_with_spec` |
| decode_policy | default_decode_policy() | engine-argv | `crates/blazar-core/src/profile.rs:11394` in `input_named_with_spec` |
| raw_lane_max_tokens | 2048 | engine-argv | `crates/blazar-core/src/profile.rs:11394` in `input_named_with_spec` |
| kv_unified | None | other + engine-argv + cli | `blazar-core/src/session_identity.rs:32` in `?`; `crates/blazar-core/src/session_identity.rs:97` in `build`; `crates/blazar-core/src/profile.rs:277` in `compile`; `blazar-core/src/profile.rs:1288` in `the` |
| kv_unified_per_slot | 0 | engine-argv | `blazar-core/src/profile.rs:1298` in `the`; `blazar-core/src/profile.rs:1301` in `the` |
| swa_full | false | engine-argv | `blazar-core/src/profile.rs:1306` in `the`; `blazar-core/src/profile.rs:1310` in `the` |
| ctx_checkpoints | 0 | engine-argv | `blazar-core/src/profile.rs:1313` in `the`; `blazar-core/src/profile.rs:1316` in `the` |
| no_kv_offload | false | engine-argv | `blazar-core/src/profile.rs:1321` in `the`; `blazar-core/src/profile.rs:1325` in `the` |
| offline | true | engine-argv | `blazar-core/src/profile.rs:1578` in `12c`; `blazar-core/src/config.rs` in `effective_offline` |
| moe_cache_mib | 0 | engine-argv | `blazar-core/src/profile.rs:1587` in `12d`; `blazar-core/src/config.rs` in `effective_moe_cache_mib` |
| moe_cache_cpu_share | 0.0 | engine-argv | `blazar-core/src/config.rs` in `effective_moe_cache_cpu_share`; manifest-gated expert-CPU share knob ridden by `blazar tune <model> --moe-cache` |
| load_mode | String::new() | engine-argv | `blazar-core/src/profile.rs:1328` in `the`; `blazar-core/src/profile.rs:1331` in `the` |
| spawn_mem_guard | true | runtime/gateway | `crates/blazar-runtime/src/supervisor.rs:7500` in `spawn_instance_forced` (host floor + ledger admission: refuses when effective MemAvailable - after resident charges + in-flight reservations - falls below the floor); `crates/blazar-core/src/profile.rs:3780` in `host_floor_mib` (the shared floor formula); `false` disables the floor check only - the host ledger stays visible in `/api/capacity`, `/api/explain`, `blazar plan`; pressure thresholds are documented constants (`HOST_PRESSURE_*_MIB` in supervisor.rs), not config knobs |
| session_bank | true | runtime/gateway + gateway-http | `crates/blazar-runtime/src/supervisor.rs:10419` in `bank_restore_sync`; `crates/blazar-runtime/src/supervisor.rs:10598` in `bank_save`; `crates/blazar-gateway/src/lib.rs:1464` in `well_known` |
| singleflight | false | gateway-http | `crates/blazar-gateway/src/lib.rs:1464` in `well_known`; `crates/blazar-gateway/src/state.rs:147` in `miss` |
| prompt_preflight | true | gateway-http | `crates/blazar-gateway/src/lib.rs:1464` in `well_known`; `crates/blazar-gateway/src/preflight.rs:336` in `enforce_prompt_fits` |
| spec_cache | true | engine-argv | `blazar-core/src/profile.rs:823` in `the`; `blazar-core/src/profile.rs:1754` in `the` |
| warm_peg | WarmPeg::default() | runtime/gateway | `crates/blazar-runtime/src/supervisor.rs:7500` in `spawn_instance_forced` |
| model_load_timeout_secs | None | runtime/gateway | `crates/blazar-runtime/src/supervisor.rs:3456` in `new` |
| engine_routing | EngineRouting::default() | gateway-http + cli + runtime/gateway | `crates/blazar-gateway/src/proxy.rs:3115` in `resolve_serving`; `crates/blazar-gateway/src/proxy.rs:3115` in `resolve_serving`; `crates/blazar-cli/src/main.rs:5987` in `routed_engine_lane`; `crates/blazar-cli/src/main.rs:5987` in `routed_engine_lane`; `crates/blazar-runtime/src/supervisor.rs:857` in `remedy_suffix`; `crates/blazar-runtime/src/supervisor.rs:7081` in `resolve_routed_engine` |
| ctx_extend | 0.0 | engine-argv + cli | `blazar-core/src/profile.rs:1792` in `the`; `blazar-core/src/profile.rs:1793` in `the` |
| cpu_moe_n | 0 | engine-argv | `blazar-core/src/profile.rs:1829` in `the`; `blazar-core/src/profile.rs:1830` in `the` |
| cpu_ffn_n | 0 | engine-argv | `blazar-core/src/profile.rs:1834` in `the`; `blazar-core/src/profile.rs:1835` in `the` |
| override_tensor | Vec::new() | engine-argv | `crates/blazar-core/src/profile.rs:11394` in `input_named_with_spec` |
| agent | false | engine-argv + gateway-http + cli + runtime/gateway | `blazar-core/src/profile.rs:1848` in `the`; `blazar-core/src/profile.rs:1849` in `the`; `crates/blazar-cli/src/main.rs:6625` in `doctor`; `crates/blazar-cli/src/main.rs:6625` in `doctor`; `crates/blazar-runtime/src/engine/gh.rs:458` in `with_base` |
| sessions | true | other + gateway-http + engine-argv + runtime/gateway + cli | `crates/blazar-core/src/dirs.rs:89` in `sessions_dir`; `blazar-gateway/src/lib.rs:26` in `?`; `crates/blazar-gateway/src/lib.rs:598` in `router`; `blazar-core/src/profile.rs:1773` in `the`; `blazar-core/src/profile.rs:1777` in `the`; `crates/blazar-runtime/src/supervisor.rs:2499` in `spec_governor_snapshot`; `crates/blazar-runtime/src/supervisor.rs:3456` in `new`; `crates/blazar-cli/src/main.rs:4297` in `session_cmd`; `crates/blazar-cli/src/main.rs:4297` in `session_cmd` |
| router | false | runtime/gateway + gateway-http + cli | `crates/blazar-runtime/src/supervisor.rs:4757` in `ensure_routed_opts`; `crates/blazar-runtime/src/supervisor.rs:4757` in `ensure_routed_opts`; `crates/blazar-gateway/src/proxy.rs:421` in `ensure_router_detached`; `crates/blazar-gateway/src/lib.rs:598` in `router`; `crates/blazar-cli/src/main.rs:12198` in `serve`; `crates/blazar-cli/src/main.rs:12198` in `serve` |
| router_max_models | 0 | gateway-http + runtime/gateway | `crates/blazar-runtime/src/supervisor.rs:6283` in `spawn_router_instance`; `crates/blazar-runtime/src/supervisor.rs:6283` in `spawn_router_instance` |
| late_chunking_max_tokens | default_late_chunking_max_tokens() | gateway-http | `crates/blazar-gateway/src/latechunk.rs:206` in `guard_token_budget`; `crates/blazar-gateway/src/latechunk.rs:206` in `guard_token_budget` |
| session_keep_secs | default_session_keep_secs() | gateway-http + runtime/gateway | `crates/blazar-gateway/src/lib.rs:1464` in `well_known`; `crates/blazar-gateway/src/sessions.rs:77` in `pin_mw`; `crates/blazar-runtime/src/supervisor.rs:4297` in `session_ttl` |
| whisper_idle_secs | default_whisper_idle_secs() | gateway-http | `crates/blazar-gateway/src/whisper.rs:2193` in `audio_capabilities`; `crates/blazar-gateway/src/state.rs:51` in `new` |
| capability_registry_url | None | runtime/gateway + cli | `crates/blazar-runtime/src/engine/capability_registry.rs:115` in `read_body_bounded`; `crates/blazar-runtime/src/supervisor.rs:9788` in `registry_offer`; `crates/blazar-cli/src/main.rs:27874` in `engine_offers`; `crates/blazar-cli/src/main.rs:27874` in `engine_offers` |
| capability_lane_auto_install | true | runtime/gateway | `crates/blazar-runtime/src/supervisor.rs` in `schedule_curated_auto_install` (registry-only background source build after an unsupported architecture failure) |
| capability_registry_pubkey | None | runtime/gateway | `crates/blazar-runtime/src/engine/capability_registry.rs:258` in `effective_pubkey` (config pin wins over the compiled-in anchor; shape-gated in `crates/blazar-core/src/config.rs` `Config::validate`) |
| fork_retire_days | default_fork_retire_days() | runtime/gateway + cli | `crates/blazar-runtime/src/engine/mod.rs:4065` in `refresh_supersede_state`; `crates/blazar-runtime/src/engine/mod.rs:4065` in `refresh_supersede_state`; `crates/blazar-cli/src/main.rs:27384` in `refresh_after_lane_change`; `crates/blazar-cli/src/main.rs:27949` in `engine_install_lane` |
| fork_retire_hand_built | false (serde default) | runtime + cli | `crates/blazar-runtime/src/engine/mod.rs:1345` in `from`; `crates/blazar-runtime/src/engine/mod.rs:1345` in `from` |
| keep_tags | default_keep_tags() (= DEFAULT_KEEP_TAGS, 2) | runtime + cli | `blazar-runtime/src/engine/mod.rs` in `effective_keep_tags` (validated read at prune time); consumed by `EngineManager::prune`, `whisper.rs`/`piper.rs` `prune`, `main.rs` `doctor_engine_retention` |
| semantic_cache | SemanticCacheConfig::default() | gateway-http | `crates/blazar-gateway/src/lib.rs:1464` in `well_known`; `crates/blazar-gateway/src/lib.rs:1464` in `well_known` |
| batch | BatchLimits::default() | gateway-http | `crates/blazar-gateway/src/batch.rs:416` in `upload_file`; `crates/blazar-gateway/src/batch.rs:568` in `create_batch`; `crates/blazar-gateway/src/batch.rs:1387` in `anthropic_batches_create` |
| devices | Vec::new() | runtime/gateway + engine-argv + cli | `crates/blazar-runtime/src/engine_impl.rs:148` in `enumerate_devices`; `blazar-core/src/profile.rs:626` in `the`; `blazar-core/src/profile.rs:627` in `the`; `crates/blazar-cli/src/main.rs:10108` in `doctor_engine`; `crates/blazar-cli/src/main.rs:10108` in `doctor_engine` |
| engine_check_secs | default_engine_check_secs() | cli | `crates/blazar-cli/src/main.rs:11252` in `currency_verdict`; `crates/blazar-cli/src/main.rs:12198` in `serve` |
| mistralrs_pa_memory_fraction | None | engine-argv + cli | `crates/blazar-core/src/profile.rs:4203` in `derive_pa_fraction`; `crates/blazar-core/src/profile.rs:4203` in `derive_pa_fraction` |
| mistralrs_paged_attn | None | engine-argv | `crates/blazar-core/src/profile.rs:4203` in `derive_pa_fraction`; `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs` |
| mistralrs | MistralrsTuning::default() | engine-argv + other + gateway-http + runtime/gateway + cli | `crates/blazar-core/src/profile.rs:277` in `compile`; `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs`; `crates/blazar-core/src/engine_kind.rs:93` in `as_str`; `crates/blazar-core/src/engine_kind.rs:333` in `fmt`; `crates/blazar-runtime/src/hf.rs:2426` in `pull_locked`; `crates/blazar-runtime/tests/mistralrs.rs:71` in `manifest`; `blazar-cli/src/main.rs:750` in `?`; `crates/blazar-cli/src/main.rs:7181` in `doctor_group` |
| sglang | SglangTuning::default() | other + runtime/gateway + engine-argv + gateway-http + cli | `crates/blazar-core/src/engine_kind.rs:93` in `as_str`; `crates/blazar-core/src/engine_kind.rs:333` in `fmt`; `crates/blazar-runtime/src/engine_impl.rs:135` in `spawn`; `crates/blazar-runtime/src/engine_impl.rs:143` in `health_check`; `crates/blazar-core/src/profile.rs:277` in `compile`; `crates/blazar-core/src/profile.rs:277` in `compile`; `blazar-cli/src/main.rs:737` in `?`; `blazar-cli/src/main.rs:738` in `?` |
| slot_prompt_similarity | 0.0 | engine-argv | `blazar-core/src/profile.rs:1858` in `the`; `blazar-core/src/profile.rs:1860` in `the` |
| sentinel | true | cli + runtime/gateway + gateway-http | `crates/blazar-cli/src/main.rs:7181` in `doctor_group`; `crates/blazar-gateway/src/openai.rs:677` in `openai_proxy`; `crates/blazar-gateway/src/openai.rs:677` in `openai_proxy` |
| sentinel_stall_secs | 30 | gateway-http | `crates/blazar-gateway/src/state.rs:51` in `new` |
| preemption | off | gateway-http | `crates/blazar-gateway/src/preempt.rs:54` in `enabled`; `crates/blazar-gateway/src/proxy.rs:4218` in `admission_gate_slo` |
| preempt_after_ms | 250 | gateway-http | `crates/blazar-gateway/src/preempt.rs:726` in `arm` |
| child_header_timeout_secs | 120 | gateway-http | `crates/blazar-gateway/src/proxy.rs:1426` in `child_send`; `crates/blazar-gateway/src/proxy.rs:1426` in `child_send` |
| sdcpp_child_header_timeout_secs | 900 | gateway-http | `crates/blazar-gateway/src/proxy.rs:1426` in `child_send`; `crates/blazar-gateway/src/proxy.rs:1426` in `child_send` |
| admission_drain_secs | 30 | runtime | `crates/blazar-runtime/src/supervisor.rs:10188` in `evict_for_admission`; holds admissions for the victim and waits for its in-flight requests before the teardown |
| sdcpp_cache_mode | None | engine-argv | `crates/blazar-core/src/profile.rs:5171` in `push_sdcpp_tuning` |
| sdcpp_flash_attention | true | engine-argv | `crates/blazar-core/src/profile.rs:5171` in `push_sdcpp_tuning` |
| sdcpp_vae_tiling | false | engine-argv | `crates/blazar-core/src/profile.rs:5171` in `push_sdcpp_tuning` |
| sdcpp_rpc_servers | Vec::new() | engine-argv | `crates/blazar-core/src/profile.rs:5171` in `push_sdcpp_tuning`; `crates/blazar-core/src/profile.rs:5171` in `push_sdcpp_tuning` |
| sdcpp_sage_attn | false | engine-argv | `crates/blazar-core/src/profile.rs:5171` in `push_sdcpp_tuning` |
| sdcpp_cache_option | None | engine-argv | `crates/blazar-core/src/profile.rs:5171` in `push_sdcpp_tuning` |
| sdcpp_max_vram | None | engine-argv | `crates/blazar-core/src/profile.rs:5171` in `push_sdcpp_tuning` |
| sdcpp_params_backend | None | engine-argv | `crates/blazar-core/src/profile.rs:5171` in `push_sdcpp_tuning` |
| sdcpp_split_mode | None | engine-argv | `crates/blazar-core/src/profile.rs:5171` in `push_sdcpp_tuning` |
| sdcpp_tae | None | engine-argv | `crates/blazar-core/src/profile.rs:5171` in `push_sdcpp_tuning` |
| sdcpp_conditioning_cache_size | None | engine-argv | `crates/blazar-core/src/profile.rs:5171` in `push_sdcpp_tuning` |
| sdcpp_model_args | None | engine-argv | `crates/blazar-core/src/profile.rs:5171` in `push_sdcpp_tuning` |
| sdcpp_tensor_type_rules | None | engine-argv | `crates/blazar-core/src/profile.rs:5171` in `push_sdcpp_tuning` |
| media_job_wait_secs | 900 | gateway-http | `crates/blazar-gateway/src/images.rs:2008` in `await_native_job`; `crates/blazar-gateway/src/images.rs:2008` in `await_native_job` |
| sentinel_enforce | false | gateway-http | `crates/blazar-gateway/src/sentinel.rs:1587` in `enforce_enabled` |
| audit_log | true | gateway-http | `crates/blazar-gateway/tests/compat.rs:1082` in `client__audit_log__generation_lines_written`; `crates/blazar-gateway/src/state.rs:51` in `new` |
| gemini_translate | true | gateway-http | `crates/blazar-gateway/src/lib.rs` in `router` (conditional route mount of the `/v1beta` translate lane); `crates/blazar-gateway/src/gemini.rs` in `generate_content`; `crates/blazar-gateway/tests/gateway.rs` in `e2e__gemini_flag_off_unmounts_the_route` |
| tls_cert | String::new() | gateway-http | `crates/blazar-gateway/src/lib.rs:1464` in `well_known`; `crates/blazar-gateway/src/lib.rs:1635` in `serve` |
| tls_key | String::new() | gateway-http | `crates/blazar-gateway/src/lib.rs:2261` in `rustls_server_config`; `crates/blazar-gateway/src/lib.rs:2261` in `rustls_server_config` |
| cors_origins | Vec::new() | gateway-http | `crates/blazar-gateway/src/lib.rs:598` in `router` |
| otlp_endpoint | String::new() | gateway-http | `crates/blazar-gateway/src/otlp.rs:44` in `new`; `crates/blazar-gateway/src/otlp.rs:44` in `new` |
| otlp_service | String::new() | gateway-http | `crates/blazar-gateway/src/otlp.rs:44` in `new`; `crates/blazar-gateway/src/otlp.rs:44` in `new` |
| remotes | Vec::new() | gateway-http + cli | `crates/blazar-gateway/src/ollama.rs:752` in `ps`; `crates/blazar-gateway/src/ollama.rs:752` in `ps`; `crates/blazar-cli/src/main.rs:9791` in `doctor_remotes`; `crates/blazar-cli/src/main.rs:9791` in `doctor_remotes` |
| reasoning_prm | None | gateway-http | `crates/blazar-gateway/src/adaptive.rs` in `configured_process_reward_model`; `crates/blazar-gateway/src/reasoning_search.rs` in `HttpProcessRewardModel::new` (HTTPS/loopback endpoint, environment-held bearer token and calibration ID) |
| reasoning_verifier | None | gateway-http | `crates/blazar-gateway/src/adaptive/verifier.rs` in `HttpVerifier::new` (HTTPS/loopback endpoint, environment-held bearer token; blazar-answer-verifier-v1 verdicts and feedback) |
| code_checker | None | gateway-http | `crates/blazar-gateway/src/adaptive/router.rs:405` in `escalation` (section presence arms the code trusted-check family); `crates/blazar-gateway/src/adaptive/checks.rs` in the `Check::Code` verdict (fenced Python blocks run in an isolated child process via the configured interpreter; a block that exits non-zero or outruns `timeout_ms` fails the answer) |
| adaptive | AdaptiveConfig::default() | gateway-http | `crates/blazar-gateway/src/adaptive/budget.rs:38` in `from_config` (server ceilings the per-request budget starts from); `crates/blazar-gateway/src/adaptive/router.rs:290` in `plan` (stage switches); per-field sites in the AdaptiveConfig table |
| engine_env | BTreeMap::new() | runtime/gateway + cli | `crates/blazar-runtime/src/supervisor.rs:7081` in `resolve_routed_engine`; `crates/blazar-cli/tests/config_set.rs:26` in `seed` |
| model_overrides | BTreeMap::new() | runtime/gateway + engine-argv + gateway-http + cli | `crates/blazar-runtime/tests/replicas.rs:88` in `supervisor`; `crates/blazar-runtime/src/supervisor.rs:7500` in `spawn_instance_forced`; `crates/blazar-core/src/profile.rs:277` in `compile`; `blazar-core/src/profile.rs:1718` in `the`; `crates/blazar-gateway/src/latechunk.rs:206` in `guard_token_budget`; `crates/blazar-gateway/src/preflight.rs:336` in `enforce_prompt_fits`; `blazar-cli/src/main.rs:750` in `?`; `crates/blazar-cli/src/main.rs:19020` in `create_cmd` |
| spec_draft_cpu_range | String::new() | engine-argv | `blazar-core/src/profile.rs:958` in `the`; `blazar-core/src/profile.rs:963` in `the` |
| spec_draft_cpu_strict | false | engine-argv | `blazar-core/src/profile.rs:948` in `the`; `blazar-core/src/profile.rs:953` in `the` |
| spec_draft_device | String::new() | engine-argv | `blazar-core/src/profile.rs:930` in `the`; `blazar-core/src/profile.rs:935` in `the` |
| spec_draft_ngl | String::new() | engine-argv | `blazar-core/src/profile.rs:968` in `the`; `blazar-core/src/profile.rs:973` in `the` |
| spec_draft_threads | 0 | engine-argv | `blazar-core/src/profile.rs:978` in `the`; `blazar-core/src/profile.rs:983` in `the` |
| spec_draft_n_ubatch | 0 | engine-argv | `blazar-core/src/profile.rs:1227` in `11b` |
| spec_draft_n_min | 0 | engine-argv | `crates/blazar-core/src/profile.rs:1492` in `the` |
| spec_draft_p_min | None | engine-argv | `blazar-core/src/profile.rs:988` in `the`; `blazar-core/src/profile.rs:993` in `the` |
| spec_draft_p_split | None | engine-argv | `blazar-core/src/profile.rs:998` in `the`; `blazar-core/src/profile.rs:1003` in `the` |
| spec_draft_poll | None | engine-argv | `blazar-core/src/profile.rs:1008` in `the`; `blazar-core/src/profile.rs:1010` in `the` |
| spec_draft_prio | 0 | engine-argv | `blazar-core/src/profile.rs:1031` in `the`; `blazar-core/src/profile.rs:1036` in `the` |
| spec_draft_prio_batch | 0 | engine-argv | `blazar-core/src/profile.rs:1041` in `the`; `blazar-core/src/profile.rs:1046` in `the` |
| spec_draft_poll_batch | None | engine-argv | `blazar-core/src/profile.rs:1008` in `the`; `blazar-core/src/profile.rs:1020` in `the` |
| spec_draft_cpu_strict_batch | false | engine-argv | `blazar-core/src/profile.rs:1051` in `the`; `blazar-core/src/profile.rs:1056` in `the` |
| spec_draft_cpu_mask | String::new() | engine-argv | `crates/blazar-core/src/profile.rs:1575` in `the` |
| spec_draft_cpu_mask_batch | String::new() | engine-argv | `crates/blazar-core/src/profile.rs:1585` in `the` |
| spec_draft_threads_batch | 0 | engine-argv | `blazar-core/src/profile.rs:1061` in `the`; `blazar-core/src/profile.rs:1066` in `the` |
| spec_draft_type_k | String::new() | engine-argv | `blazar-core/src/profile.rs:1071` in `the`; `blazar-core/src/profile.rs:1076` in `the` |
| spec_draft_type_v | String::new() | engine-argv | `blazar-core/src/profile.rs:1081` in `the`; `blazar-core/src/profile.rs:1086` in `the` |
| spec_draft_override_tensor | Vec::new() | engine-argv | `blazar-core/src/profile.rs:1091` in `the`; `blazar-core/src/profile.rs:1096` in `the` |
| spec_draft_n_cpu_moe | 0 | engine-argv | `blazar-core/src/profile.rs:1101` in `the`; `blazar-core/src/profile.rs:1106` in `the` |
| spec_draft_cpu_moe | false | engine-argv | `blazar-core/src/profile.rs:1111` in `the`; `blazar-core/src/profile.rs:1116` in `the` |
| spec_draft_backend_sampling | true | engine-argv | `blazar-core/src/profile.rs:1121` in `the`; `blazar-core/src/profile.rs:1126` in `the` |
| adaptive_decay | 0 | engine-argv + gateway-http | `blazar-core/src/profile.rs:1131` in `the`; `blazar-core/src/profile.rs:1136` in `the`; `crates/blazar-gateway/src/translate.rs:24` in `apply_ollama_options` |
| adaptive_target | 0.0 | engine-argv + gateway-http | `blazar-core/src/profile.rs:1141` in `the`; `blazar-core/src/profile.rs:1146` in `the`; `crates/blazar-gateway/src/translate.rs:24` in `apply_ollama_options` |
| ngram_size_m | 0 | cli + engine-argv | `blazar-cli/src/main.rs:8798` in `tail`; `blazar-cli/src/main.rs:8802` in `tail`; `blazar-core/src/profile.rs:1163` in `the`; `blazar-core/src/profile.rs:1168` in `the` |
| ngram_size_n | 0 | engine-argv | `blazar-core/src/profile.rs:1164` in `the`; `blazar-core/src/profile.rs:1169` in `the` |
| ngram_min_hits | 0 | cli + engine-argv | `blazar-cli/src/main.rs:8799` in `tail`; `blazar-cli/src/main.rs:8802` in `tail`; `blazar-core/src/profile.rs:1165` in `the`; `blazar-core/src/profile.rs:1170` in `the` |
| ngram_mod_n_match | 0 | engine-argv | `blazar-core/src/profile.rs:1178` in `the` |
| ngram_mod_n_max | 0 | engine-argv | `blazar-core/src/profile.rs:1179` in `the` |
| ngram_mod_n_min | 0 | engine-argv | `blazar-core/src/profile.rs:1180` in `the` |
| reasoning_budget | default_reasoning_budget() | engine-argv | `blazar-core/src/profile.rs:1408` in `the`; `blazar-core/src/profile.rs:1415` in `the` |
| reasoning_budget_message | String::new() | engine-argv | `blazar-core/src/profile.rs:1420` in `the`; `blazar-core/src/profile.rs:1425` in `the` |
| reasoning_effort | String::new() | engine-argv + gateway-http | `blazar-core/src/profile.rs:1431` in `the`; `blazar-core/src/profile.rs:1440` in `the`; `crates/blazar-gateway/src/openai.rs:591` in `inject_reasoning_effort_kwarg`; `crates/blazar-gateway/src/openai.rs:591` in `inject_reasoning_effort_kwarg` |
| reasoning_preserve | None | engine-argv | `blazar-core/src/profile.rs:1462` in `the`; `blazar-core/src/profile.rs:1468` in `the` |
| reasoning | String::new() | gateway-http + engine-argv | `crates/blazar-gateway/src/translate.rs:530` in `openai_chat_to_ollama`; `crates/blazar-gateway/src/translate.rs:530` in `openai_chat_to_ollama`; `blazar-core/src/profile.rs:1397` in `the`; `blazar-core/src/profile.rs:1416` in `the` |
| image_max_tokens | 0 | engine-argv | `blazar-core/src/profile.rs:1610` in `the`; `blazar-core/src/profile.rs:1615` in `the` |
| image_min_tokens | 0 | engine-argv | `blazar-core/src/profile.rs:1620` in `the`; `blazar-core/src/profile.rs:1625` in `the` |
| mtmd_batch_max_tokens | 0 | engine-argv | `blazar-core/src/profile.rs:1630` in `the`; `blazar-core/src/profile.rs:1635` in `the` |
| mmproj_offload | true | engine-argv | `blazar-core/src/profile.rs:1640` in `the`; `blazar-core/src/profile.rs:1645` in `the` |
| mmproj_auto | true | engine-argv | `blazar-core/src/profile.rs:1650` in `the`; `blazar-core/src/profile.rs:1655` in `the` |
| mmproj_device | String::new() | engine-argv | `blazar-core/src/profile.rs:1660` in `the`; `blazar-core/src/profile.rs:1662` in `the` |
| embd_normalize | 0 | engine-argv | `blazar-core/src/profile.rs:1675` in `the`; `blazar-core/src/profile.rs:1677` in `the` |
| media_path | None | engine-argv | `crates/blazar-core/src/profile.rs:2350` in `the` |
| yarn_orig_ctx | 0 | engine-argv | `blazar-core/src/profile.rs:1806` in `the`; `blazar-core/src/profile.rs:1808` in `the` |
| yarn_ext_factor | default_yarn_ext_factor() | engine-argv | `blazar-core/src/profile.rs:1810` in `the`; `blazar-core/src/profile.rs:1812` in `the` |
| yarn_attn_factor | 0.0 | engine-argv | `blazar-core/src/profile.rs:1814` in `the`; `blazar-core/src/profile.rs:1816` in `the` |
| yarn_beta_fast | 0.0 | engine-argv | `blazar-core/src/profile.rs:1818` in `the`; `blazar-core/src/profile.rs:1820` in `the` |
| yarn_beta_slow | 0.0 | engine-argv | `blazar-core/src/profile.rs:1822` in `the`; `blazar-core/src/profile.rs:1824` in `the` |
| cpu_strict | false | engine-argv | `blazar-core/src/profile.rs:1486` in `the`; `blazar-core/src/profile.rs:1491` in `the` |
| cpu_mask | String::new() | engine-argv | `crates/blazar-core/src/profile.rs:2075` in `the` |
| cpu_mask_batch | String::new() | engine-argv | `crates/blazar-core/src/profile.rs:2085` in `the` |
| cpu_range_batch | String::new() | engine-argv | `crates/blazar-core/src/profile.rs:2095` in `the` |
| cpu_strict_batch | false | engine-argv | `crates/blazar-core/src/profile.rs:2065` in `the` |
| prio | 0 | engine-argv | `blazar-core/src/profile.rs:1037` in `the`; `blazar-core/src/profile.rs:1047` in `the` |
| prio_batch | 0 | engine-argv | `blazar-core/src/profile.rs:1506` in `the`; `blazar-core/src/profile.rs:1511` in `the` |
| poll_batch | None | engine-argv | `blazar-core/src/profile.rs:1516` in `the`; `blazar-core/src/profile.rs:1521` in `the` |
| threads_http | 0 | engine-argv | `blazar-core/src/profile.rs:1526` in `the`; `blazar-core/src/profile.rs:1531` in `the` |
| sse_ping_interval | None | cli + engine-argv | `blazar-cli/src/main.rs:748` in `?`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block`; `blazar-core/src/profile.rs:1539` in `the`; `blazar-core/src/profile.rs:1544` in `the` |
| server_timeout_secs | None | engine-argv + cli | `blazar-core/src/profile.rs:1549` in `the`; `blazar-core/src/profile.rs:1554` in `the`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| chat_template_kwargs | None | engine-argv + gateway-http + cli | `blazar-core/src/profile.rs:1559` in `the`; `blazar-core/src/profile.rs:1564` in `the`; `crates/blazar-gateway/src/anthropic.rs:805` in `translate_request`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| cont_batching | None | engine-argv + cli | `blazar-core/src/profile.rs:1569` in `the`; `blazar-core/src/profile.rs:1574` in `the`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| cache_prompt | None | engine-argv | `crates/blazar-core/src/profile.rs:2207` in `the` |
| prefill_assistant | None | engine-argv | `crates/blazar-core/src/profile.rs:2226` in `the` |
| skip_chat_parsing | None | engine-argv | `crates/blazar-core/src/profile.rs:2237` in `the` |
| flash_attention | None | engine-argv + runtime/gateway | `blazar-core/src/profile.rs:492` in `the` (TuningOverrides.fa -> on/off/auto); `blazar-runtime/src/supervisor.rs` spawn + router-preset sites feed `self.config.flash_attention` into `TuningOverrides.fa`; live-proven 2026-09-27 via /proc child argv (true -> `--flash-attn on`, false -> `--flash-attn off`, absent -> auto no-value form) |
| reuse_port | false | engine-argv + cli | `blazar-core/src/profile.rs:1588` in `the`; `blazar-core/src/profile.rs:1593` in `the`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| lora_init_without_apply | false | cli + engine-argv | `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block`; `blazar-core/src/profile.rs:1598` in `the`; `blazar-core/src/profile.rs:1603` in `the` |
| warmup | true | runtime/gateway + engine-argv + cli | `crates/blazar-runtime/src/bench.rs:152` in `strip_for_load`; `crates/blazar-runtime/src/bench.rs:848` in `load_search`; `blazar-core/src/profile.rs:1867` in `the`; `blazar-core/src/profile.rs:1870` in `the`; `blazar-cli/src/main.rs:8838` in `tail`; `blazar-cli/src/main.rs:8840` in `tail` |
| mmproj_policy | None | engine-argv | `crates/blazar-core/src/profile.rs:11023` in `mmproj_policy_effective` |
| repack | true | engine-argv | `blazar-core/src/profile.rs:1872` in `the`; `blazar-core/src/profile.rs:1873` in `the` |
| cache_idle_slots | true | engine-argv | `blazar-core/src/profile.rs:1875` in `the` |
| lookup_cache_static | None | engine-argv | `blazar-core/src/profile.rs:1878` in `the` |
| lookup_cache_dynamic | None | engine-argv | `blazar-core/src/profile.rs:1882` in `the` |
| predictive_preload | false | runtime/gateway | `crates/blazar-runtime/src/supervisor.rs:12015` in `maybe_preload` |
| adaptive_slots | true | runtime/gateway | `crates/blazar-runtime/src/supervisor.rs:12322` in `adaptive_slots_tick` |
| adaptive_decode_gate | true | runtime/gateway | `crates/blazar-runtime/src/supervisor.rs` D5 gate in `adaptive_slots_tick` (decode_scaling_ratio < DECODE_SCALE_ADOPT_MIN suppresses adoption + `SlotsDecodeBound` teach); class EWMAs via `note_model_throughput` routing |
| no_host | false | engine-argv | `blazar-core/src/profile.rs:1886` in `the` |
| op_offload | None | engine-argv | `blazar-core/src/profile.rs:1889` in `the` |
| keep_tokens | 0 | engine-argv | `blazar-core/src/profile.rs:1896` in `the`; `blazar-core/src/profile.rs:1898` in `the` |
| override_kv | Vec::new() | engine-argv | `blazar-core/src/profile.rs:1900` in `the` |
| control_vectors | Vec::new() | engine-argv + gateway-http | `blazar-core/src/profile.rs:1904` in `the` |
| control_vectors_scaled | Vec::new() | engine-argv | `blazar-core/src/profile.rs:1908` in `the` |
| control_vector_layer_range | String::new() | engine-argv | `blazar-core/src/profile.rs:1912` in `the`; `blazar-core/src/profile.rs:1914` in `the` |
| tensor_preset | String::new() | engine-argv | `crates/blazar-core/src/config.rs:5815` in `effective_override_tensor` |
| pii_scrub | true | gateway-http | `crates/blazar-gateway/src/ollama.rs:96` in `watch`; `crates/blazar-gateway/src/ollama.rs:174` in `why` |
| video_ffmpeg_dir | String::new() | engine-argv | `blazar-core/src/profile.rs:1945` in `the`; `blazar-core/src/profile.rs:1947` in `the` |
| video_fps | 0.0 | engine-argv | `blazar-core/src/profile.rs:1949` in `the`; `blazar-core/src/profile.rs:1951` in `the` |
| video_timestamp_interval | 0.0 | engine-argv | `blazar-core/src/profile.rs:1953` in `the`; `blazar-core/src/profile.rs:1955` in `the` |
| numa | String::new() | gateway-http + engine-argv | `crates/blazar-gateway/src/translate.rs:24` in `apply_ollama_options`; `blazar-core/src/profile.rs:1919` in `the`; `blazar-core/src/profile.rs:1920` in `the` |
| check_tensors | false | engine-argv | `blazar-core/src/profile.rs:1923` in `the` |
| context_shift | false | engine-argv | `blazar-core/src/profile.rs:1926` in `the` |
| samplers | String::new() | engine-argv + gateway-http | `blazar-core/src/profile.rs:1929` in `the`; `blazar-core/src/profile.rs:1934` in `the`; `crates/blazar-gateway/src/translate.rs:24` in `apply_ollama_options`; `crates/blazar-gateway/src/translate.rs:24` in `apply_ollama_options` |
| logit_bias | Vec::new() | engine-argv | `crates/blazar-core/src/profile.rs:2683` in `the` |
| ignore_eos | false | engine-argv | `crates/blazar-core/src/profile.rs:2696` in `the` |
| batch_size | 0 | engine-argv | `blazar-core/src/profile.rs:517` in `the`; `blazar-core/src/profile.rs:519` in `the` |
| ubatch_size | 0 | engine-argv + cli + gateway-http | `blazar-core/src/profile.rs:524` in `the`; `blazar-core/src/profile.rs:526` in `the`; `crates/blazar-cli/src/main.rs:7845` in `doctor_chunking`; `crates/blazar-cli/src/main.rs:7845` in `doctor_chunking`; `crates/blazar-gateway/src/latechunk.rs:206` in `guard_token_budget`; `crates/blazar-gateway/src/latechunk.rs:206` in `guard_token_budget` |
| threads_batch | 0 | engine-argv | `blazar-core/src/profile.rs:528` in `the`; `blazar-core/src/profile.rs:530` in `the` |
| main_gpu | -1 | engine-argv + runtime/gateway | `blazar-core/src/profile.rs:651` in `the`; `blazar-core/src/profile.rs:654` in `the`; `crates/blazar-runtime/src/supervisor.rs:7500` in `spawn_instance_forced` |
| split_mode | String::new() | engine-argv | `blazar-core/src/profile.rs:662` in `the`; `blazar-core/src/profile.rs:665` in `the` |
| tensor_split | String::new() | engine-argv + runtime/gateway | `blazar-core/src/profile.rs:673` in `the`; `blazar-core/src/profile.rs:676` in `the`; `crates/blazar-runtime/src/supervisor.rs:7500` in `spawn_instance_forced` |
| models_autoload | None | runtime/gateway | `crates/blazar-runtime/src/supervisor.rs:6283` in `spawn_router_instance`; `crates/blazar-runtime/src/supervisor.rs:6283` in `spawn_router_instance` |

| ubatch_auto | false | engine-argv + runtime/gateway | `crates/blazar-core/src/config.rs:4144` in `apply_env` (`BLAZAR_UBATCH_AUTO`); `crates/blazar-core/src/profile.rs:8224` in `llama_vocab_knobs_set`; `crates/blazar-gateway/src/ollama.rs:4102` (shown in /api/show only when on) |
| deterministic_isolate | false | runtime/gateway + gateway-http | `crates/blazar-runtime/src/supervisor.rs:13229` in `deterministic_isolate` (override merge); `crates/blazar-gateway/src/proxy.rs:2401` (parks normal traffic while a temp-0 seeded run holds the lane) |
| cache_type_k | "f16".to_string() | engine-argv + gateway-http | `crates/blazar-core/src/config.rs:5721` in `effective_cache_type_kv` -> `--cache-type-k` in `compile` (`crates/blazar-core/src/profile.rs:601`); session identity `crates/blazar-core/src/session_identity.rs:65`; `/api/explain` `crates/blazar-gateway/src/explain.rs:342` |
| cache_type_v | "f16".to_string() | engine-argv + gateway-http | `crates/blazar-core/src/config.rs:5721` in `effective_cache_type_kv` -> `--cache-type-v` in `compile` (`crates/blazar-core/src/profile.rs:601`) |
| whisper_vad_model | - | runtime/gateway | `crates/blazar-gateway/src/whisper.rs:908` (resolves a spawn-ready VAD path: the knob, else the managed Silero model; teaches the pull command when none exists) |
| whisper_extra_args | - | engine-argv | `crates/blazar-gateway/src/whisper.rs:696` (appended after gateway pins, user wins last); `crates/blazar-runtime/src/whisper.rs:895` (validated against the installed whisper-server --help before spawn - unknown flags are refused, not silently dropped) |
| sdcpp_qwen_prefix_cache_type | - | engine-argv | `crates/blazar-core/src/profile.rs:3393` (composes into model args; teaches on conflict with user extra args) |
| sdcpp_extra_args | - | engine-argv | `crates/blazar-core/src/profile.rs:5579` in `sdcpp_extra_args` (appended at `:3241`, user wins last over profile posture) |
| failover | Vec::new() | gateway-http | `crates/blazar-gateway/src/failover.rs:92` (chains built from `[[failover]]`; first healthy member serves the alias) |
| model_pools | Vec::new() | gateway-http | `crates/blazar-gateway/src/pools.rs` (`[[model_pools]]` expand to the strategy-picked member before any lane decision: ollama chat/generate, openai proxy, responses, anthropic messages/count-tokens; `route_json` serves `/api/route`; `validate_boot` refuses pool/model name collisions) |
| mcp | Vec::new() | gateway-http | `crates/blazar-gateway/src/state.rs:333` in `crate::mcp::Registry::from_config` |
| mcp_default | - | gateway-http | `crates/blazar-core/src/config.rs:3096` in `Config::validate` (must name a configured server or "all"/"none"); consumed via `Registry::from_config` second arg |
| remote_fallback | default_remote_fallback() | gateway-http | `crates/blazar-gateway/src/remotes.rs:680` (kill switch: remote fallback only when remotes exist AND this is on) |
| rope_freq_base | - | engine-argv | `crates/blazar-core/src/profile.rs:277` in `compile` (push_gated `--rope-freq-base`, RoPE theta) |
| rope_freq_scale | - | engine-argv | `crates/blazar-core/src/profile.rs:277` in `compile` (push_gated `--rope-freq-scale`, inverse ctx-expand factor) |
| checkpoint_min_step | - | engine-argv | `crates/blazar-core/src/profile.rs:277` in `compile` (push_gated `--checkpoint-min-step`) |
| preload | Vec::new() | runtime/gateway | `crates/blazar-gateway/src/lib.rs:1281` (F1: listed models spawn at startup, one at a time; TLS branch `:1335`) |
| warm_on_pull | false | runtime/gateway | `crates/blazar-runtime/src/supervisor.rs:6036` in effective `warm_on_pull` (per-model override wins) |
| idle_ram_warm | true | runtime/gateway | `crates/blazar-runtime/src/supervisor.rs:5639` (idle warm to RAM unless `load_mode = "direct-io"`) |
| whisper_beam_size | - | engine-argv + runtime/gateway | `crates/blazar-runtime/src/whisper.rs:1057` (pushed as `--beam-size`); recipe preset `crates/blazar-runtime/src/whisper.rs:1380` |
| whisper_best_of | - | engine-argv + runtime/gateway | `crates/blazar-runtime/src/whisper.rs:1060` (pushed as `--best-of`); recipe preset `:1381` |
| whisper_entropy_thold | - | engine-argv + runtime/gateway | `crates/blazar-runtime/src/whisper.rs:1063` (pushed as `--entropy-thold`); recipe preset `:1382` |
| whisper_logprob_thold | - | engine-argv + runtime/gateway | `crates/blazar-runtime/src/whisper.rs:1066` (pushed as `--logprob-thold`); recipe preset `:1383` |
| whisper_word_thold | - | engine-argv + runtime/gateway | `crates/blazar-runtime/src/whisper.rs:1069` (pushed as `--word-thold`); recipe preset `:1384` |
| whisper_diarize | false | engine-argv + runtime/gateway | `crates/blazar-runtime/src/whisper.rs:1072` (pushes `--diarize`); recipe preset `:1385` |
| whisper_dtw | false | engine-argv + runtime/gateway | `crates/blazar-runtime/src/whisper.rs:1418` `lane_knob_args` (pushes `--dtw <size>` derived from the loaded ggml-<size>.bin; custom model names drop the token with a warning); gateway site `crates/blazar-gateway/src/whisper.rs` `ensure_whisper` |
| whisper_tinydiarize | false | engine-argv + runtime/gateway | `crates/blazar-runtime/src/whisper.rs:1075` (pushes `--tinydiarize`); recipe preset `:1386` |
| whisper_vad_threshold | - | engine-argv + runtime/gateway | `crates/blazar-runtime/src/whisper.rs:1078` (VAD gate threshold); recipe preset `:1387` |
| whisper_vad_min_speech_duration_ms | - | engine-argv + runtime/gateway | `crates/blazar-runtime/src/whisper.rs:1081`; recipe preset `:1388` |
| whisper_vad_min_silence_duration_ms | - | engine-argv + runtime/gateway | `crates/blazar-runtime/src/whisper.rs:1084`; recipe preset `:1389` |
| mlx | MlxTuning::default() | other + engine-argv | `crates/blazar-core/src/profile.rs:5856` in `compile_mlx` (per-model override merged via `MlxTuning::effective`) |
| vllm | VllmTuning::default() | other + engine-argv | `crates/blazar-core/src/profile.rs:6115` in `compile_vllm` (per-model override merged via `VllmTuning::effective`; forked at `:289` in `compile`; `[vllm.kv_offload]` gated emission at `:4957` - `offload` connector = OffloadingConnector CPU+fs tiers, default root `<data_dir>/kv/vllm`; the `lmcache` connector choice is refused in `VllmKvOffload::validate` until upstream ships a cross-layout converter) |
| kv | KvSection::default() | runtime + engine-argv | `crates/blazar-core/src/config.rs` in `Config::validate` (sglang lane opt-in requires `[kv.lmcache] enabled`; `[kv.translation]` gates converter admission via `TranslationSection::validate`); `crates/blazar-runtime/src/lmcache.rs` in `LmcacheRuntime::ensure`/`reap_idle` (lazy `lmcache server` child, fingerprint respawn, idle reap on the reaper loop); `crates/blazar-core/src/profile.rs` in `push_sglang_lmcache` (client YAML path emission); `crates/blazar-runtime/src/kv/translation.rs` in `builtin_registry` (knob off = empty registry, on = admitted `defuse`/`repage` built-ins), `translation_verdict` (hard blocks: geometry/dtype/parallelism) + `kv_translation_rows` surfaced through `blazar doctor` |
| sdcpp_control_net | - | engine-argv | `crates/blazar-core/src/profile.rs:3477` (knob table -> `--control-net`) |
| sdcpp_ip_adapter | - | engine-argv | `crates/blazar-core/src/profile.rs:3482` (-> `--ip-adapters`) |
| sdcpp_clip_vision | - | engine-argv | `crates/blazar-core/src/profile.rs:3487` (-> `--clip-vision`) |
| sdcpp_motion_module | - | engine-argv | `crates/blazar-core/src/profile.rs:3492` (-> `--motion-module`) |
| sdcpp_photo_maker | - | engine-argv | `crates/blazar-core/src/profile.rs:3497` (-> `--photo-maker`) |
| sdcpp_pulid_weights | - | engine-argv | `crates/blazar-core/src/profile.rs:3502` (PuLID identity-preserving weights) |
| sdcpp_upscale_model | - | engine-argv | `crates/blazar-core/src/profile.rs:3507` (-> `--upscale-model`) |
| sdcpp_lora_model_dir | - | engine-argv | `crates/blazar-core/src/profile.rs:3512` (-> `--lora-model-dir`) |
| sdcpp_hires_upscalers_dir | - | engine-argv | `crates/blazar-core/src/profile.rs:3517` (-> `--hires-fix-upscalers-dir`) |
| sdcpp_embd_dir | - | engine-argv | `crates/blazar-core/src/profile.rs:3519` (-> `--embd-dir`) |
| sdcpp_audio_encoder | - | engine-argv | `crates/blazar-core/src/profile.rs:3523` (audio diffusion encoder weights) |
| sdcpp_high_noise_diffusion_model | - | engine-argv | `crates/blazar-core/src/profile.rs:3528` (high-noise MMDiT companion) |
| sdcpp_uncond_diffusion_model | - | engine-argv | `crates/blazar-core/src/profile.rs:3533` (uncond branch for cfg-distilled flows) |
| sdcpp_backend | - | engine-argv | `crates/blazar-core/src/profile.rs:3535` (-> `--backend`, per-device placement map) |
| autotune | None | runtime | `crates/blazar-runtime/src/supervisor.rs` (`autotune_advise_tick` on the reaper tail for the `advise` posture; `autotune_schedule_tick` for `scheduled` - idle-gated spec-race pass landing parity-gated receipts, adoption still resolves at spawn via `best_measured_spec_mode`) |
| fleet_enabled | true | gateway+runtime | `crates/blazar-gateway/src/fleet.rs` (404s join/invite/heartbeat/leave when off); `crates/blazar-runtime/src/supervisor.rs` (spawn planning skips announced-worker merge when off) |
| fleet_heartbeat_secs | 15 | gateway+runtime | `crates/blazar-gateway/src/fleet.rs` (join ack cadence + workers listing echo); `crates/blazar-runtime/src/fleet.rs` (`FleetRegistry::prune` TTL) |
| fleet_ttl_secs | 45 | gateway+runtime | `crates/blazar-gateway/src/fleet.rs` (join ack + workers listing echo); `crates/blazar-runtime/src/fleet.rs` (`FleetRegistry::prune` expiry window) |
| fleet_token | "" | gateway+runtime+cli | `crates/blazar-gateway/src/fleet.rs` (`gate`/`join_gate`/`session_gate` constant-time match, invite mint auth); `crates/blazar-runtime/src/supervisor.rs` (fleet accessors); `crates/blazar-cli/src/main.rs` (`rpc_worker_joined` announce header, `join_cmd`, `adopt_cmd`, `agent_cmd` token policy) |
| fleet_open | false | gateway | `crates/blazar-gateway/src/fleet.rs` (`gate` - non-loopback peers join without a token on trusted LANs) |
| fleet_contribute_join | - | gateway+runtime | `crates/blazar-core/src/config.rs` (validated `host:port` - port required, u16 range); `crates/blazar-gateway/src/fleet.rs` (this box contributes as a worker to that gateway) |
| discovery_enabled | false | runtime+cli | `crates/blazar-runtime/src/discovery.rs` (lifecycle bind/unbind on `ConfigReloaded`; `serve_beacon` per-probe gate); `crates/blazar-cli/src/main.rs` (`join_cmd` gateway scan, `rpc worker --discover`) |
| discovery_port | 11439 | runtime+cli | `crates/blazar-runtime/src/discovery.rs` (beacon bind, `seek_gateways`); `crates/blazar-cli/src/main.rs` (`join_cmd`, worker `--discover`); `crates/blazar-core/src/config.rs` (must differ from HTTP `port`) |
| agent_port | 11440 | runtime+cli | `crates/blazar-runtime/src/adoption.rs` (`run_agent` TCP invite listener + UDP adopt beacon); `crates/blazar-cli/src/main.rs` (`adopt_cmd` `scan_agents`) |
| agent_policy | "ask-owner" | runtime+cli | `crates/blazar-runtime/src/adoption.rs` (`decide_invite` ask-owner queues / token auto-approves); `crates/blazar-cli/src/main.rs` (`agent_cmd` run/list/approve/deny); `crates/blazar-core/src/config.rs` (validator allows only `ask-owner`/`token`) |

## ReasoningPrmConfig - 4 fields, 0 dead

| field | default | lane | consumption site (fn) |
|---|---|---|---|
| url | String::new() | gateway-http | `crates/blazar-gateway/src/reasoning_search.rs` in `HttpProcessRewardModel::new` (HTTPS or loopback HTTP endpoint) |
| api_key_env | None | gateway-http | `crates/blazar-gateway/src/reasoning_search.rs` in `HttpProcessRewardModel::new` (resolves the bearer key from the named environment variable) |
| calibration_id | None | gateway-http | `crates/blazar-gateway/src/reasoning_search.rs` in `HttpProcessRewardModel::new` (only an exact configured ID match marks a value calibrated) |
| timeout_ms | 750 | gateway-http | `crates/blazar-gateway/src/reasoning_search.rs` in `HttpProcessRewardModel::new` (per-evaluation HTTP timeout) |

## ReasoningVerifierConfig ([reasoning_verifier]) - 3 fields, 0 dead

| field | default | lane | consumption site (fn) |
|---|---|---|---|
| url | String::new() | gateway-http | `crates/blazar-gateway/src/adaptive/verifier.rs` in `HttpVerifier::new` (HTTPS or loopback HTTP endpoint) |
| api_key_env | None | gateway-http | `crates/blazar-gateway/src/adaptive/verifier.rs` in `HttpVerifier::new` (resolves the bearer key from the named environment variable) |
| timeout_ms | 750 | gateway-http | `crates/blazar-gateway/src/adaptive/verifier.rs` in `HttpVerifier::new` (per-verification HTTP timeout) |

## AdaptiveConfig ([adaptive]) - 14 fields, 0 dead

| field | default | lane | consumption site (fn) |
|---|---|---|---|
| mode | unset (None) | gateway-http | `crates/blazar-gateway/src/adaptive/router.rs:281` in `effective_mode` (the request header wins when present, else this switch); `crates/blazar-gateway/src/adaptive.rs` in `configured_mode` (an unset switch arms `auto` on local engines, `off` on remotes); `crates/blazar-gateway/src/adaptive.rs` in `default_armed` (the unset default demotes to the legacy path where a lane cannot serve adaptive execution); `crates/blazar-gateway/src/adaptive/router.rs:320` in `legacy_reasons` (`off` keeps the request on its legacy path). Serde enum: `off`, `auto`, `deep`; any other string fails to parse; unset follows the lane default |
| max_extra_calls | 6 | gateway-http | `crates/blazar-gateway/src/adaptive/budget.rs:38` in `from_config` (total calls = one for the first attempt plus this many) |
| max_parallel | 4 | gateway-http | `crates/blazar-gateway/src/adaptive/budget.rs:38` in `from_config` (ceiling on concurrent samples; the request header can only lower it) |
| deadline_secs | 120 | gateway-http | `crates/blazar-gateway/src/adaptive/budget.rs:38` in `from_config` (wall-clock ceiling, in milliseconds) |
| repair | true | gateway-http | `crates/blazar-gateway/src/adaptive/router.rs:405` in `escalation` (`false` removes the Repair stage) |
| parallel | true | gateway-http | `crates/blazar-gateway/src/adaptive/router.rs:405` in `escalation` (`false` removes the Parallel stage) |
| think | true | gateway-http | `crates/blazar-gateway/src/adaptive/router.rs:487` in `thinks` (`false` removes the Think stage) |
| think_max_tokens | 2048 | gateway-http | `crates/blazar-core/src/config.rs` (validator: 64..=32768). `crates/blazar-gateway/src/adaptive/controller.rs:1180` in `run` (the `Think` stage raises the thinking re-ask's generation cap by this allowance; only a cap the request already carries is raised) |
| decompose | true | gateway-http | `crates/blazar-gateway/src/adaptive/router.rs:343` in `decompose_lead` (`false` leaves an input that does not fit to the engine) |
| decompose_mode | DecomposeMode::default() | gateway-http | `crates/blazar-gateway/src/adaptive/router.rs:343` in `decompose_lead` (`auto` fits the input to the call budget and then to the pair's measured gain; `agent` needs a tool-calling model, otherwise `map_reduce` runs). Serde enum: `auto`, `map_reduce`, `agent`; any other string fails to parse |
| reasoning_search | SearchPolicy::Auto | gateway-http | `crates/blazar-gateway/src/adaptive/router.rs:507` in `append_search` (deep mode only: `auto` joins the Search stage when a candidate can be scored - a calibrated `[reasoning_prm]`, a `[reasoning_verifier]`, or a requested JSON Schema - and the pair's measured search gain holds; `on` always; `off` never). Serde enum: `auto`, `on`, `off`; any other string fails to parse |
| escalate_to | None | gateway-http | `crates/blazar-gateway/src/adaptive/controller.rs:2302` in the `Move::Escalate` arm of `run` (the ladder is exhausted and the ask still fails: one hand-off to the warm model named here - a cold target is skipped because spawning it mid-request costs more than the ask; `blazar warm` arms the ladder) |
| decompose_embedder | None | gateway-http | `crates/blazar-gateway/src/adaptive/controller.rs:1180` in `run` (the decompose stage's search may borrow this model for its semantic leg, hybrid-ranked with the lexical one by reciprocal-rank fusion; a cold embedder is skipped rather than spawned mid-request, and the stage then ranks lexically only) |
| optimistic_stream | false | gateway-http | `crates/blazar-gateway/src/adaptive/controller.rs:1027` in `optimistic_stream_applies` (auto mode + this switch: a trusted-checked streaming request starts the lane's live stream at once while the answer content is held from its first token, judged at stream end, then released verbatim or repaired in the tail; `false` answers the round buffered and delivers one synthesized stream); `crates/blazar-gateway/src/ollama.rs:2946` and `crates/blazar-gateway/src/ollama.rs:3445`, `crates/blazar-gateway/src/openai.rs:1012` and `crates/blazar-gateway/src/openai.rs:1543` in the stream lanes |

## MistralrsTuning ([mistralrs]) - 27 fields, 0 dead

| field | default | lane | consumption site (fn) |
|---|---|---|---|
| max_batch_size | - | cli + engine-argv | `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block`; `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs`; `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs` |
| max_prefill_chunk_tokens | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs`; `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| max_decode_steps_before_prefill | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs`; `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| prefix_cache_n | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs`; `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs`; `blazar-cli/src/main.rs:750` in `?`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| pa_block_size | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs`; `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| pa_cache_type | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs`; `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| pa_context_len | - | cli + engine-argv | `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block`; `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs`; `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs` |
| enable_lora | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs`; `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| lora_max_rank | - | cli + engine-argv | `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block`; `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs`; `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs` |
| lora_max_adapters | - | cli + engine-argv | `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block`; `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs`; `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs` |
| lora_max_bytes | - | cli + engine-argv | `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block`; `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs`; `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs` |
| mtp | - | other + engine-argv + runtime/gateway + cli + gateway-http | `crates/blazar-core/src/catalog.rs:152` in `pair_for_spec_mode`; `blazar-core/src/profile.rs:773` in `the`; `blazar-core/src/profile.rs:776` in `the`; `crates/blazar-runtime/src/registry.rs:823` in `registry_model_row`; `crates/blazar-cli/src/main.rs:19888` in `drafts_cmd`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block`; `crates/blazar-gateway/src/ollama.rs:2864` in `apply_spec` |
| mtp_model | - | engine-argv + cli + runtime/gateway | `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs`; `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| mtp_n_predict | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs`; `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| mtp_draft_sampling | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs`; `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| encoder_cache_memory_mb | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs`; `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| max_num_images | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs`; `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| max_image_length | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs`; `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| disable_metrics | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs`; `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| disable_access_log | - | cli + engine-argv | `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block`; `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs`; `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs` |
| device_layers | - | cli + engine-argv | `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block`; `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs`; `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs` |

| pa_memory_mb | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:2518` (per-model override first, global fallback - absolute paged-KV MiB); hint block `crates/blazar-cli/src/main.rs:13886` |
| chat_template | "{{}}".to_string() | engine-argv | `crates/blazar-core/src/profile.rs:2197` (pushed as `--chat-template`; skipped with a teaching warning when the engine manifest lacks the flag) |
| isq | - | engine-argv | `crates/blazar-core/src/profile.rs:3108` (in-memory quantization level, e.g. Q4K) |
| imatrix | - | engine-argv | `crates/blazar-core/src/profile.rs:3118` (importance-matrix file for the isq workflow) |
| calibration_file | - | engine-argv | `crates/blazar-core/src/profile.rs:3128` (calibration prompts feeding imatrix generation); hint block `crates/blazar-cli/src/main.rs:13890` |
| isq_organization | - | engine-argv | `crates/blazar-core/src/profile.rs:3138` (`default` or `moqe` weight organization); hint block `crates/blazar-cli/src/main.rs:13891` |

## SglangTuning ([sglang]) - 93 fields, 0 dead

| field | default | lane | consumption site (fn) |
|---|---|---|---|
| attention_backend | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| sampling_backend | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| tool_call_parser | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| reasoning_parser | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| tokenizer_path | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| dtype | - | other + engine-argv + runtime/gateway + cli | `blazar-core/src/hfmeta.rs:40` in `?`; `crates/blazar-core/src/hfmeta.rs:189` in `read_hf_config`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-runtime/src/hf.rs:249` in `byte_estimate`; `crates/blazar-runtime/src/hf.rs:249` in `byte_estimate`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| quantization | - | cli + engine-argv + runtime/gateway | `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block`; `blazar-core/src/profile.rs:695` in `the`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-runtime/src/supervisor.rs:7500` in `spawn_instance_forced` |
| kv_cache_dtype | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| mem_fraction_static | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| cpu_offload_gb | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| paged_experts | - | engine-argv + runtime/gateway + cli | `crates/blazar-core/src/profile.rs:8953` in `sglang_gpu_fit`; `crates/blazar-runtime/src/supervisor.rs:6870` in `the J3 paged host floor`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| paged_experts_num_resident | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:8953` in `sglang_gpu_fit`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| page_size | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| schedule_policy | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| schedule_conservativeness | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| chunked_prefill_size | - | cli + engine-argv | `crates/blazar-cli/src/main.rs:7845` in `doctor_chunking`; `crates/blazar-cli/src/main.rs:7845` in `doctor_chunking`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang` |
| max_prefill_tokens | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| stream_interval | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block`; `crates/blazar-cli/src/main.rs:31543` in `config_cmd` |
| random_seed | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| cuda_graph_max_bs | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| hicache_enable | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| hicache_ratio | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| hicache_size | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| lmcache | SglangLmcache::default() | engine-argv + runtime | `crates/blazar-core/src/profile.rs:6895` in `push_sglang_lmcache` (emits `--enable-lmcache --lmcache-config-file <data_dir>/kv/lmcache/sglang.yaml`; gates: spec XOR, dp=1, daemon on); `crates/blazar-runtime/src/supervisor.rs` spawn hook dials `argv_dials_lmcache` to ensure the daemon |
| metrics | - | other + runtime/gateway + cli + engine-argv + gateway-http | `crates/blazar-core/examples/slots_probe.rs:64` in `main`; `crates/blazar-runtime/tests/tuner.rs:116` in `all_flags`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block`; `blazar-core/src/profile.rs:499` in `the`; `crates/blazar-core/src/profile.rs:4064` in `ensure_batch_flag`; `crates/blazar-gateway/src/lib.rs:598` in `router`; `crates/blazar-gateway/src/lib.rs:1464` in `well_known` |
| skip_warmup | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| torch_compile | - | cli + engine-argv | `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang` |
| tokenizer_mode | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| tokenizer_backend | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| tokenizer_worker_num | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| detokenizer_worker_num | - | cli + engine-argv | `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang` |
| dynamic_batch_tokenizer | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| dynamic_batch_tokenizer_batch_size | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| dynamic_batch_tokenizer_batch_timeout | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| grammar_backend | - | cli + engine-argv | `blazar-cli/src/main.rs:737` in `?`; `blazar-cli/src/main.rs:738` in `?`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang` |
| radix_eviction_policy | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| session_radix_cache | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| mixed_chunk | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-cli/src/main.rs:7845` in `doctor_chunking`; `crates/blazar-cli/src/main.rs:7845` in `doctor_chunking` |
| sleep_on_idle | - | cli + engine-argv | `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang` |
| memory_saver | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| watchdog_timeout | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| cache_report | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| batch_notify_size | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| scheduler_recv_interval | - | cli + engine-argv | `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang` |
| cuda_graph_bs | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| cuda_graph_backend_prefill | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| max_total_tokens | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| tp_size | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| dp_size | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| pp_size | - | cli + engine-argv | `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang` |
| ep_size | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| max_lora_rank | - | cli + engine-argv | `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang` |
| lora_backend | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| hicache_storage_backend | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:7050` in `push_sglang_hicache_l3`; `crates/blazar-core/src/profile.rs:7050` in `push_sglang_hicache_l3` |
| hicache_write_policy | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:7050` in `push_sglang_hicache_l3`; `crates/blazar-core/src/profile.rs:7050` in `push_sglang_hicache_l3` |
| hicache_io_backend | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:7050` in `push_sglang_hicache_l3`; `crates/blazar-core/src/profile.rs:7050` in `push_sglang_hicache_l3` |
| hicache_host_memory_mode | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:7050` in `push_sglang_hicache_l3`; `crates/blazar-core/src/profile.rs:7050` in `push_sglang_hicache_l3` |
| hicache_storage_extra_config | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:7050` in `push_sglang_hicache_l3`; `crates/blazar-core/src/profile.rs:7050` in `push_sglang_hicache_l3`; `crates/blazar-core/src/config.rs:2840` in `validate_hicache_l3_family` |
| disagg_mode | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:7097` in `push_sglang_disagg`; `crates/blazar-core/src/profile.rs:7097` in `push_sglang_disagg`; `crates/blazar-core/src/profile.rs:7097` in `push_sglang_disagg`; `crates/blazar-core/src/profile.rs:7097` in `push_sglang_disagg` |
| disagg_transfer_backend | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:7097` in `push_sglang_disagg`; `crates/blazar-core/src/profile.rs:7097` in `push_sglang_disagg`; `crates/blazar-core/src/profile.rs:7097` in `push_sglang_disagg` |
| disagg_bootstrap_port | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:7097` in `push_sglang_disagg`; `crates/blazar-core/src/profile.rs:7097` in `push_sglang_disagg`; `crates/blazar-core/src/profile.rs:7097` in `push_sglang_disagg` |
| disagg_decode_allocation_policy | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:7097` in `push_sglang_disagg`; `crates/blazar-core/src/profile.rs:7097` in `push_sglang_disagg`; `crates/blazar-core/src/profile.rs:7097` in `push_sglang_disagg`; `crates/blazar-core/src/profile.rs:7097` in `push_sglang_disagg` |
| disagg_decode_radix_cache | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:7097` in `push_sglang_disagg`; `crates/blazar-core/src/profile.rs:7097` in `push_sglang_disagg`; `crates/blazar-core/src/profile.rs:7204` in `push_sglang_decode_retraction_backup`; `crates/blazar-core/src/profile.rs:7240` in `push_sglang_decode_sub_knobs` |
| disagg_decode_offload_kvcache | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:7240` in `push_sglang_decode_sub_knobs`; `crates/blazar-core/src/profile.rs:7240` in `push_sglang_decode_sub_knobs`; `crates/blazar-cli/src/main.rs:23395` in `sglang_hint_families` |
| disagg_decode_extra_slots | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:7240` in `push_sglang_decode_sub_knobs`; `crates/blazar-core/src/profile.rs:7240` in `push_sglang_decode_sub_knobs`; `crates/blazar-cli/src/main.rs:23395` in `sglang_hint_families` |
| disagg_decode_polling_interval | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:7240` in `push_sglang_decode_sub_knobs`; `crates/blazar-core/src/profile.rs:7240` in `push_sglang_decode_sub_knobs`; `crates/blazar-core/src/config.rs:3038` in `validate_topology_combinations` |
| disagg_pair | - | engine-argv + gateway-http + cli | `crates/blazar-core/src/config.rs:2943` in `validate_disagg_family`; `crates/blazar-core/src/config.rs:2943` in `validate_disagg_family`; `crates/blazar-core/src/config.rs:2943` in `validate_disagg_family`; `crates/blazar-core/src/config.rs:2943` in `validate_disagg_family` |
| pdmux_enable | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:7293` in `push_sglang_pdmux`; `crates/blazar-core/src/profile.rs:7293` in `push_sglang_pdmux`; `crates/blazar-core/src/config.rs:2943` in `validate_disagg_family` |
| pdmux_config_path | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:7293` in `push_sglang_pdmux`; `crates/blazar-core/src/profile.rs:7293` in `push_sglang_pdmux`; `crates/blazar-core/src/config.rs:2943` in `validate_disagg_family` |
| megakernel_enable | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:7327` in `push_sglang_fused_kernels`; `crates/blazar-core/src/profile.rs:7327` in `push_sglang_fused_kernels`; `crates/blazar-core/src/config.rs:3038` in `validate_topology_combinations` |
| monokernel_enable | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:7327` in `push_sglang_fused_kernels`; `crates/blazar-core/src/profile.rs:7327` in `push_sglang_fused_kernels`; `crates/blazar-core/src/config.rs:3038` in `validate_topology_combinations`; `crates/blazar-core/src/config.rs:3038` in `validate_topology_combinations` |
| cuda_graph_backend_decode | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:7464` in `push_sglang_scalar_pins`; `crates/blazar-core/src/profile.rs:7464` in `push_sglang_scalar_pins`; `crates/blazar-core/src/config.rs:3107` in `validate_choice_fields` |
| attn_dp_size | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6501` in `push_sglang_parallel_sizes`; `crates/blazar-core/src/config.rs:3038` in `validate_topology_combinations` |
| cp_size | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6501` in `push_sglang_parallel_sizes`; `crates/blazar-core/src/profile.rs:6501` in `push_sglang_parallel_sizes`; `crates/blazar-core/src/profile.rs:6501` in `push_sglang_parallel_sizes` |
| attn_cp_size | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6501` in `push_sglang_parallel_sizes`; `crates/blazar-core/src/config.rs:3205` in `validate_count_floors`; `crates/blazar-cli/src/main.rs:23395` in `sglang_hint_families` |
| dcp_size | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6501` in `push_sglang_parallel_sizes`; `crates/blazar-core/src/config.rs:3038` in `validate_topology_combinations` |
| cp_strategy | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6501` in `push_sglang_parallel_sizes`; `crates/blazar-core/src/profile.rs:6501` in `push_sglang_parallel_sizes` |
| enable_prefill_cp | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6501` in `push_sglang_parallel_sizes`; `crates/blazar-core/src/profile.rs:6501` in `push_sglang_parallel_sizes`; `crates/blazar-core/src/config.rs:3038` in `validate_topology_combinations` |
| dcp_comm_backend | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6501` in `push_sglang_parallel_sizes`; `crates/blazar-core/src/profile.rs:6501` in `push_sglang_parallel_sizes`; `crates/blazar-core/src/config.rs:3038` in `validate_topology_combinations` |

| is_embedding | - | engine-argv | `crates/blazar-core/src/profile.rs:6363` in `compile_sglang` (Some(true) -> embedding-lane argv posture + teaching at `:4300`) |
| spec_algorithm | "ngram".to_string() | engine-argv | `crates/blazar-core/src/profile.rs:5150` (draft-free self-speculation arm of the speculative ladder; validated against the knob's allowed set) |
| spec_draft_path | - | engine-argv | `crates/blazar-core/src/profile.rs:5497` (safetensors draft dir for `spec_algorithm = "dflash"` or `"dspine"`; required with both - sglang hard-requires `--speculative-draft-model-path`) |
| spec_num_steps | Some(0) | engine-argv | `crates/blazar-core/src/profile.rs:5194` (draft depth; 0 = engine default) |
| spec_num_draft_tokens | Some(0) | engine-argv | `crates/blazar-core/src/profile.rs:5204` (tokens per draft step; 0 = engine default) |
| speculative_eagle_topk | Some(4) | engine-argv | `crates/blazar-core/src/profile.rs:5110` (EAGLE top-k; rides the draft-pair lane) |
| speculative_accept_threshold_single | Some(0.1) | engine-argv | `crates/blazar-core/src/profile.rs:5120` |
| speculative_accept_threshold_acc | Some(0.95) | engine-argv | `crates/blazar-core/src/profile.rs:5130` |
| speculative_dflash_block_size | Some(0) | engine-argv | `crates/blazar-core/src/profile.rs:5652` (DFLASH block size; emitted only when the dflash arm engages - dspine ignores it) |
| mm_attention_backend | - | engine-argv | `crates/blazar-core/src/profile.rs:4762` (multimodal attention override) |
| retraction_policy | - | engine-argv | `crates/blazar-core/src/profile.rs:4767` (decode retraction on preemption) |
| enable_two_batch_overlap | - | engine-argv | `crates/blazar-core/src/profile.rs:4890` (TBO, micro-batch overlap) |
| enable_tf32_matmul | - | engine-argv | `crates/blazar-core/src/profile.rs:4903` (TF32 matmul toggle) |
| enable_priority_scheduling | Some(true) | engine-argv | `crates/blazar-core/src/profile.rs:4916` (request priority scheduling) |

## VllmTuning ([vllm]) - 5 fields, 0 dead

| field | default | surfaces | where |
|---|---|---|---|
| gpu_memory_utilization | 0.85 at compile | engine-argv + cli | `crates/blazar-core/src/profile.rs:6115` in `compile_vllm` (always emitted; an explicit pin wins over the 0.85 compile default; 0.05..=0.95 validated) |
| kv_offload | VllmKvOffload::default() | engine-argv + runtime | `crates/blazar-core/src/profile.rs:6115` in `compile_vllm` (gated emission of `--kv-transfer-config`; `offload` connector = OffloadingConnector CPU+fs tiers, default root `<data_dir>/kv/vllm`; the `lmcache` connector choice is refused in `VllmKvOffload::validate` until upstream ships a cross-layout converter) |
| tool_call_parser | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6115` in `compile_vllm` (explicit pin wins over the family auto-detect; emits the atomic `--enable-auto-tool-choice` + `--tool-call-parser` pair) |
| spec_method | - | engine-argv + cli | `crates/blazar-core/src/profile.rs:6115` in `compile_vllm` (draft-free speculators only - `suffix` or `ngram`; emits `--spec-method` with `--spec-tokens`; manual spec flags in extra_args are refused while the knob is set) |
| spec_num_tokens | 4 at compile | engine-argv + cli | `crates/blazar-core/src/profile.rs:6115` in `compile_vllm` (proposal window; must stay below the compiled `--max-model-len` or compilation refuses pre-load) |

## ModelOverride ([models."name"]) - 49 fields, 0 dead

| field | default | lane | consumption site (fn) |
|---|---|---|---|
| ctx | - | other + gateway-http + runtime/gateway + engine-argv + cli | `crates/blazar-core/examples/slots_probe.rs:64` in `main`; `crates/blazar-core/examples/slots_probe.rs:64` in `main`; `crates/blazar-gateway/src/lib.rs:1464` in `well_known`; `crates/blazar-gateway/src/latechunk.rs:206` in `guard_token_budget`; `crates/blazar-runtime/src/bench.rs:1002` in `tune_search`; `crates/blazar-runtime/src/bench.rs:2089` in `row`; `crates/blazar-gateway/src/failover.rs:68` in `new`; `crates/blazar-gateway/src/failover.rs:68` in `new`; `blazar-cli/src/main.rs:214` in `?`; `crates/blazar-cli/src/main.rs:2624` in `run` |
| slots | - | other + gateway-http + runtime/gateway + engine-argv + cli | `crates/blazar-core/examples/slots_probe.rs:64` in `main`; `blazar-core/src/session_identity.rs:33` in `?`; `crates/blazar-gateway/src/proxy.rs:774` in `supervision_error`; `crates/blazar-gateway/src/lib.rs:598` in `router`; `blazar-runtime/src/events.rs:45` in `?`; `blazar-runtime/src/events.rs:54` in `?`; `blazar-core/src/profile.rs:463` in `the`; `blazar-core/src/profile.rs:475` in `the`; `blazar-cli/src/main.rs:222` in `?`; `blazar-cli/src/main.rs:732` in `?` |
| deterministic | - | engine-argv + cli + runtime/gateway | `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs`; `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block`; `crates/blazar-runtime/src/supervisor.rs:12322` in `adaptive_slots_tick` |
| spec | - | other + runtime/gateway + cli + gateway-http + engine-argv | `crates/blazar-core/examples/slots_probe.rs:64` in `main`; `crates/blazar-runtime/src/bench.rs:379` in `ngram_search`; `crates/blazar-runtime/src/bench.rs:379` in `ngram_search`; `blazar-cli/src/main.rs:217` in `?`; `crates/blazar-cli/src/main.rs:2624` in `run`; `crates/blazar-gateway/src/translate.rs:24` in `apply_ollama_options`; `crates/blazar-gateway/src/translate.rs:24` in `apply_ollama_options`; `blazar-core/src/profile.rs:772` in `the`; `blazar-core/src/profile.rs:775` in `the` |
| lazy_mode | - | engine-argv | `blazar-core/src/profile.rs:1206` in `the`; `blazar-core/src/profile.rs:1207` in `the` |
| loras | - | other + engine-argv + cli + runtime/gateway | `crates/blazar-core/examples/slots_probe.rs:64` in `main`; `blazar-core/src/store.rs:55` in `?`; `crates/blazar-gateway/src/failover.rs:68` in `new`; `blazar-core/src/profile.rs:612` in `the`; `crates/blazar-cli/src/main.rs:18939` in `rm_multi`; `crates/blazar-cli/src/main.rs:18966` in `parse_modelfile`; `crates/blazar-runtime/src/bench.rs:1430` in `build_input`; `crates/blazar-runtime/src/bench.rs:1430` in `build_input` |
| extra_args | - | engine-argv + runtime/gateway | `crates/blazar-core/src/profile.rs:277` in `compile`; `crates/blazar-core/src/profile.rs:277` in `compile`; `crates/blazar-runtime/src/quantize.rs:471` in `quantize_im`; `crates/blazar-runtime/src/quantize.rs:471` in `quantize_im` |
| cache_type | - | other + engine-argv + gateway-http + cli | `blazar-core/src/session_identity.rs:30` in `?`; `crates/blazar-core/src/session_identity.rs:97` in `build`; `blazar-core/src/profile.rs:482` in `the`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `blazar-gateway/src/ollama.rs:1387` in `scale_kv_by_cache_type`; `blazar-gateway/src/ollama.rs:1388` in `scale_kv_by_cache_type`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block`; `crates/blazar-cli/src/main.rs:23486` in `knob_hint_block` |
| prompt_recipe | - | engine-argv + gateway-http | `crates/blazar-core/src/profile.rs:11394` in `input_named_with_spec`; `blazar-gateway/src/lib.rs:18` in `?`; `crates/blazar-gateway/src/ollama.rs:1383` in `chat` |
| decode_policy | - | engine-argv | `crates/blazar-core/src/profile.rs:11394` in `input_named_with_spec` |
| raw_lane_max_tokens | - | engine-argv | `crates/blazar-core/src/profile.rs:11394` in `input_named_with_spec` |
| offline | - | engine-argv | `blazar-core/src/config.rs` in `effective_offline` |
| moe_cache_mib | - | engine-argv | `blazar-core/src/config.rs` in `effective_moe_cache_mib` |
| moe_cache_cpu_share | - | engine-argv | `blazar-core/src/config.rs` in `effective_moe_cache_cpu_share` |
| kv_unified | - | other + engine-argv + cli | `blazar-core/src/session_identity.rs:32` in `?`; `crates/blazar-core/src/session_identity.rs:97` in `build`; `crates/blazar-core/src/profile.rs:277` in `compile`; `blazar-core/src/profile.rs:1288` in `the` |
| ctx_extend | - | engine-argv + cli | `blazar-core/src/profile.rs:1792` in `the`; `blazar-core/src/profile.rs:1793` in `the` |
| cpu_moe_n | - | engine-argv | `blazar-core/src/profile.rs:1829` in `the`; `blazar-core/src/profile.rs:1830` in `the` |
| cpu_ffn_n | - | engine-argv | `blazar-core/src/profile.rs:1834` in `the`; `blazar-core/src/profile.rs:1835` in `the` |
| override_tensor | - | engine-argv | `crates/blazar-core/src/profile.rs:11394` in `input_named_with_spec` |
| devices | - | runtime/gateway + engine-argv + cli | `crates/blazar-runtime/src/engine_impl.rs:148` in `enumerate_devices`; `blazar-core/src/profile.rs:626` in `the`; `blazar-core/src/profile.rs:627` in `the`; `crates/blazar-cli/src/main.rs:10108` in `doctor_engine`; `crates/blazar-cli/src/main.rs:10108` in `doctor_engine` |
| warmup | - | engine-argv + cli + runtime/gateway | `blazar-core/src/profile.rs:1867` in `the`; `blazar-core/src/profile.rs:1870` in `the`; `blazar-cli/src/main.rs:8838` in `tail`; `blazar-cli/src/main.rs:8840` in `tail`; `crates/blazar-runtime/src/bench.rs:152` in `strip_for_load`; `crates/blazar-runtime/src/bench.rs:848` in `load_search` |
| reasoning_budget | - | engine-argv | `blazar-core/src/profile.rs:1408` in `the`; `blazar-core/src/profile.rs:1415` in `the` |
| reasoning_effort | - | engine-argv + gateway-http | `blazar-core/src/profile.rs:1431` in `the`; `blazar-core/src/profile.rs:1440` in `the`; `crates/blazar-gateway/src/openai.rs:591` in `inject_reasoning_effort_kwarg`; `crates/blazar-gateway/src/openai.rs:591` in `inject_reasoning_effort_kwarg` |
| reasoning | - | gateway-http + engine-argv | `crates/blazar-gateway/src/translate.rs:530` in `openai_chat_to_ollama`; `crates/blazar-gateway/src/translate.rs:530` in `openai_chat_to_ollama`; `blazar-core/src/profile.rs:1397` in `the`; `blazar-core/src/profile.rs:1416` in `the` |
| replicas | - | engine-argv + runtime/gateway + cli | `crates/blazar-core/src/profile.rs:11394` in `input_named_with_spec`; `crates/blazar-runtime/tests/replicas.rs:88` in `supervisor`; `crates/blazar-runtime/tests/replicas.rs:88` in `supervisor`; `blazar-cli/src/main.rs:237` in `?`; `crates/blazar-cli/src/main.rs:2624` in `run` |
| pin | - | other + engine-argv + gateway-http + runtime/gateway + cli | `crates/blazar-core/src/dirs.rs:6` in `warn_fallback`; `crates/blazar-core/src/engine_kind.rs:251` in `format_preference_order`; `crates/blazar-core/src/profile.rs:4203` in `derive_pa_fraction`; `crates/blazar-core/src/profile.rs:4203` in `derive_pa_fraction`; `crates/blazar-gateway/src/proxy.rs:454` in `ensure_with_admission`; `crates/blazar-gateway/src/proxy.rs:454` in `ensure_with_admission`; `crates/blazar-runtime/src/piper.rs:66` in `pin_path`; `crates/blazar-runtime/src/piper.rs:115` in `sorted_tag_dirs`; `blazar-cli/src/main.rs:287` in `?`; `blazar-cli/src/main.rs:297` in `?` |
| chat_template | - | engine-argv + other + runtime/gateway + gateway-http | `blazar-core/src/profile.rs:1961` in `the`; `blazar-core/src/profile.rs:1966` in `the`; `blazar-core/src/gguf.rs:75` in `?`; `crates/blazar-core/src/gguf.rs:669` in `parse_metadata`; `crates/blazar-runtime/tests/tuner.rs:28` in `gpu_hw`; `crates/blazar-gateway/tests/support/mod.rs:43` in `write_gguf`; `crates/blazar-gateway/tests/sentinel.rs:46` in `write_gguf` |
| chat_template_file | - | engine-argv | `blazar-core/src/profile.rs:1970` in `the`; `blazar-core/src/profile.rs:1978` in `the` |
| chat_template_kwargs | - | engine-argv | `blazar-core/src/config.rs` `effective_chat_template_kwargs`; `blazar-core/src/profile.rs` compile llama-server knob lane |
| grammar | - | engine-argv | `crates/blazar-core/src/profile.rs:2739` in `the` (--grammar) |
| grammar_file | - | engine-argv | `crates/blazar-core/src/profile.rs:2747` in `the` (--grammar-file) |
| json_schema | - | engine-argv | `crates/blazar-core/src/profile.rs:2755` in `the` (--json-schema) |
| json_schema_file | - | engine-argv | `crates/blazar-core/src/profile.rs:2763` in `the` (--json-schema-file) |
| sampler_defaults | - | engine-argv | `blazar-core/src/profile.rs:1991` in `the`; `blazar-core/src/profile.rs:2031` in `the` |
| spm_infill | - | engine-argv | `blazar-core/src/profile.rs:1984` in `the`; `blazar-core/src/profile.rs:1988` in `the` |
| late_chunking | - | engine-argv + gateway-http | `blazar-core/src/profile.rs:712` in `the`; `blazar-core/src/profile.rs:736` in `the`; `crates/blazar-gateway/src/ollama.rs:4140` in `embeddings`; `crates/blazar-gateway/src/ollama.rs:4293` in `embed` |
| rpc_servers | - | engine-argv + runtime/gateway | `blazar-core/src/profile.rs:607` in `the`; `blazar-core/src/profile.rs:608` in `the`; `crates/blazar-runtime/src/engine_impl.rs:135` in `spawn` |
| mmproj | - | other + runtime/gateway + cli + gateway-http + engine-argv | `crates/blazar-core/examples/slots_probe.rs:64` in `main`; `crates/blazar-core/examples/slots_probe.rs:64` in `main`; `crates/blazar-runtime/tests/tuner.rs:116` in `all_flags`; `crates/blazar-runtime/src/models.rs:288` in `reconcile_models`; `blazar-cli/src/main.rs:146` in `?`; `blazar-cli/src/main.rs:767` in `?`; `crates/blazar-gateway/src/ollama.rs:282` in `tags`; `crates/blazar-gateway/src/images.rs:1135` in `generations`; `blazar-core/src/profile.rs:550` in `the`; `blazar-core/src/profile.rs:1646` in `the` |
| sglang | - | other + engine-argv + runtime/gateway + gateway-http + cli | `crates/blazar-core/src/engine_kind.rs:93` in `as_str`; `crates/blazar-core/src/engine_kind.rs:333` in `fmt`; `crates/blazar-core/src/profile.rs:277` in `compile`; `crates/blazar-core/src/profile.rs:277` in `compile`; `crates/blazar-runtime/src/models.rs:850` in `copy_model`; `blazar-cli/src/main.rs:737` in `?`; `blazar-cli/src/main.rs:738` in `?` |
| mistralrs | - | other + engine-argv + runtime/gateway + gateway-http + cli | `crates/blazar-core/src/engine_kind.rs:93` in `as_str`; `crates/blazar-core/src/engine_kind.rs:333` in `fmt`; `crates/blazar-core/src/profile.rs:277` in `compile`; `crates/blazar-core/src/profile.rs:4440` in `compile_mistralrs`; `crates/blazar-runtime/src/hf.rs:2426` in `pull_locked`; `crates/blazar-runtime/src/engine_impl.rs:135` in `spawn`; `blazar-cli/src/main.rs:750` in `?`; `crates/blazar-cli/src/main.rs:7181` in `doctor_group` |
| engine | - | runtime/gateway + other + engine-argv + gateway-http + cli | `blazar-runtime/src/piper.rs:14` in `?`; `blazar-runtime/src/piper.rs:200` in `install`; `crates/blazar-core/src/session_identity.rs:97` in `build`; `crates/blazar-core/src/session_identity.rs:97` in `build`; `crates/blazar-core/src/profile.rs:277` in `compile`; `crates/blazar-core/src/profile.rs:277` in `compile`; `crates/blazar-gateway/src/preflight.rs:336` in `enforce_prompt_fits`; `crates/blazar-gateway/src/preflight.rs:336` in `enforce_prompt_fits`; `blazar-cli/src/main.rs:17` in `?`; `blazar-cli/src/main.rs:21` in `?` |

| deterministic_isolate | - | runtime/gateway | `crates/blazar-runtime/src/supervisor.rs:13229` in `deterministic_isolate` (per-model wins over global) |
| adaptive_override | - | runtime/gateway | `crates/blazar-runtime/src/supervisor.rs:7391` `pin_only` gate in `adaptive_slots_tick` (lifts the slots-pin adaptation exclusion); `crates/blazar-runtime/src/supervisor.rs:12666` in `pinned_pressure_teach` (SlotsPinnedPressure teach + config-set remedy) |
| cache_type_k | - | engine-argv | `crates/blazar-core/src/config.rs:5721` in `effective_cache_type_kv` (per-model per-phase K type; None inherits global) |
| cache_type_v | - | engine-argv | `crates/blazar-core/src/config.rs:5721` in `effective_cache_type_kv` (V side) |
| warm_on_pull | - | runtime/gateway | `crates/blazar-runtime/src/supervisor.rs:6036` in effective `warm_on_pull` (per-model wins) |
| tensor_split | - | engine-argv + runtime/gateway | `crates/blazar-core/src/config.rs` in `effective_tensor_split` (per-model wins; empty = inherit global; also feeds the auto tensor-split stand-down gates in `crates/blazar-runtime/src/supervisor.rs`) |
| mlx | - | engine-argv | `crates/blazar-core/src/profile.rs:5856` in `compile_mlx` (`MlxTuning::effective(input.overlay.mlx.as_ref(), &input.config.mlx)`) |
| vllm | - | engine-argv | `crates/blazar-core/src/profile.rs:6115` in `compile_vllm` (`VllmTuning::effective(input.overlay.vllm.as_ref(), &input.config.vllm)`; the whole-struct replace carries `kv_offload` with it) |

## SamplerDefaults ([sampler]) - 18 fields, 0 dead

| field | default | lane | consumption site (fn) |
|---|---|---|---|
| temperature | - | gateway-http + engine-argv + runtime/gateway + cli | `crates/blazar-gateway/src/whisper.rs:175` in `field`; `blazar-gateway/src/translate.rs:18` in `?`; `blazar-core/src/profile.rs:1995` in `the`; `crates/blazar-runtime/src/quantize.rs:111` in `find_perplexity_bin` |
| top_k | - | engine-argv + gateway-http | `blazar-core/src/profile.rs:1996` in `the`; `blazar-gateway/src/translate.rs:13` in `?`; `crates/blazar-gateway/src/translate.rs:24` in `apply_ollama_options` |
| top_p | - | gateway-http + engine-argv | `blazar-gateway/src/translate.rs:15` in `?`; `crates/blazar-gateway/src/translate.rs:24` in `apply_ollama_options`; `blazar-core/src/profile.rs:1997` in `the` |
| min_p | - | engine-argv + gateway-http | `blazar-core/src/profile.rs:1998` in `the`; `blazar-gateway/src/translate.rs:16` in `?`; `crates/blazar-gateway/src/translate.rs:24` in `apply_ollama_options` |
| top_n_sigma | - | engine-argv + gateway-http | `blazar-core/src/profile.rs:1999` in `the`; `blazar-gateway/src/translate.rs:12` in `?`; `crates/blazar-gateway/src/translate.rs:24` in `apply_ollama_options` |
| typical_p | - | engine-argv | `blazar-core/src/profile.rs:2000` in `the` |
| repeat_penalty | - | gateway-http + engine-argv | `crates/blazar-gateway/src/translate.rs:24` in `apply_ollama_options`; `crates/blazar-gateway/src/prompt_recipe.rs:386` in `to_completion_request`; `blazar-core/src/profile.rs:2001` in `the` |
| repeat_last_n | - | gateway-http + engine-argv | `crates/blazar-gateway/src/translate.rs:24` in `apply_ollama_options`; `blazar-core/src/profile.rs:2003` in `the` |
| presence_penalty | - | gateway-http + engine-argv | `crates/blazar-gateway/src/translate.rs:24` in `apply_ollama_options`; `crates/blazar-gateway/src/prompt_recipe.rs:386` in `to_completion_request`; `blazar-core/src/profile.rs:2004` in `the` |
| frequency_penalty | - | gateway-http + engine-argv | `crates/blazar-gateway/src/translate.rs:24` in `apply_ollama_options`; `crates/blazar-gateway/src/prompt_recipe.rs:386` in `to_completion_request`; `blazar-core/src/profile.rs:2006` in `the` |
| dry_multiplier | - | gateway-http + engine-argv | `crates/blazar-gateway/src/translate.rs:24` in `apply_ollama_options`; `blazar-core/src/profile.rs:2008` in `the` |
| dry_base | - | gateway-http + engine-argv | `crates/blazar-gateway/src/translate.rs:24` in `apply_ollama_options`; `blazar-core/src/profile.rs:2010` in `the` |
| dry_allowed_length | - | engine-argv + gateway-http | `blazar-core/src/profile.rs:2011` in `the`; `crates/blazar-gateway/src/translate.rs:24` in `apply_ollama_options` |
| dry_penalty_last_n | - | gateway-http + engine-argv | `crates/blazar-gateway/src/translate.rs:24` in `apply_ollama_options`; `blazar-core/src/profile.rs:2013` in `the` |
| xtc_probability | - | engine-argv + gateway-http | `blazar-core/src/profile.rs:2015` in `the`; `crates/blazar-gateway/src/translate.rs:24` in `apply_ollama_options` |
| xtc_threshold | - | gateway-http + engine-argv | `crates/blazar-gateway/src/translate.rs:24` in `apply_ollama_options`; `blazar-core/src/profile.rs:2017` in `the` |
| mirostat | - | gateway-http + engine-argv | `crates/blazar-gateway/src/translate.rs:24` in `apply_ollama_options`; `blazar-core/src/profile.rs:2019` in `the`; `crates/blazar-core/src/profile.rs:10665` in `push_spec_args` |
| seed | - | engine-argv + runtime/gateway + gateway-http + cli | `blazar-core/src/profile.rs:2020` in `the`; `crates/blazar-core/src/profile.rs:5022` in `compile_sdcpp`; `crates/blazar-runtime/src/hf_parallel.rs:223` in `try_parallel`; `crates/blazar-runtime/src/hf_parallel.rs:223` in `try_parallel`; `crates/blazar-gateway/src/translate.rs:24` in `apply_ollama_options`; `crates/blazar-cli/tests/config_set.rs:26` in `seed` |

## Remote ([[remotes]]) - 4 fields, 0 dead

| field | default | lane | consumption site (fn) |
|---|---|---|---|
| name | - | other + gateway-http + engine-argv + runtime/gateway + cli | `crates/blazar-core/benches/micro.rs:15` in `bench_path_safe`; `crates/blazar-core/benches/micro.rs:15` in `bench_path_safe`; `blazar-gateway/src/otlp.rs:16` in `?`; `crates/blazar-gateway/src/otlp.rs:134` in `encode`; `blazar-core/src/profile.rs:2046` in `the`; `blazar-core/src/profile.rs:2047` in `the`; `crates/blazar-runtime/tests/engine_build.rs:47` in `stub_script`; `crates/blazar-runtime/tests/engine_build.rs:47` in `stub_script`; `crates/blazar-cli/tests/upgrade.rs:37` in `release_json`; `blazar-cli/src/main.rs:30` in `?` |
| url | - | runtime/gateway + gateway-http + cli | `crates/blazar-runtime/src/whisper.rs:1073` in `ensure`; `crates/blazar-runtime/src/whisper.rs:1073` in `ensure`; `crates/blazar-gateway/src/otlp.rs:78` in `run`; `crates/blazar-gateway/src/otlp.rs:78` in `run`; `crates/blazar-cli/src/main.rs:9791` in `doctor_remotes`; `crates/blazar-cli/src/main.rs:9791` in `doctor_remotes` |
| key | - | other + gateway-http + runtime/gateway + engine-argv + cli | `crates/blazar-core/examples/slots_probe.rs:64` in `main`; `crates/blazar-core/src/gguf.rs:669` in `parse_metadata`; `crates/blazar-gateway/src/otlp.rs:134` in `encode`; `crates/blazar-gateway/src/otlp.rs:134` in `encode`; `crates/blazar-runtime/src/quantize.rs:111` in `find_perplexity_bin`; `crates/blazar-runtime/src/supervisor.rs:639` in `model_of_key`; `crates/blazar-core/src/profile.rs:5145` in `push_generation_defaults`; `crates/blazar-core/src/profile.rs:5145` in `push_generation_defaults` |

| allow_insecure_http | false | runtime/gateway | `blazar-core/src/config.rs` in `validate` (insecure-cleartext guard at the non-private-address check) |
## ApiKey ([[api_keys]]) - 11 fields, 0 dead

| field | default | lane | consumption site (fn) |
|---|---|---|---|
| name | - | other + runtime/gateway + engine-argv + gateway-http + cli | `crates/blazar-core/benches/micro.rs:15` in `bench_path_safe`; `crates/blazar-core/benches/micro.rs:15` in `bench_path_safe`; `crates/blazar-runtime/src/upgrade.rs:60` in `run_inner`; `crates/blazar-runtime/src/upgrade.rs:60` in `run_inner`; `blazar-core/src/profile.rs:2046` in `the`; `blazar-core/src/profile.rs:2047` in `the`; `crates/blazar-gateway/tests/compat.rs:56` in `client__codex__responses_strict_tools_and_chaining`; `crates/blazar-gateway/tests/compat.rs:142` in `client__remote_instance__routes_by_prefix`; `crates/blazar-cli/tests/upgrade.rs:37` in `release_json`; `blazar-cli/src/main.rs:30` in `?` |
| key | - | other + gateway-http + engine-argv + runtime/gateway + cli | `crates/blazar-core/examples/slots_probe.rs:64` in `main`; `crates/blazar-core/src/hfmeta.rs:144` in `u64_of`; `crates/blazar-gateway/src/otlp.rs:134` in `encode`; `crates/blazar-gateway/src/otlp.rs:134` in `encode`; `crates/blazar-core/src/profile.rs:5145` in `push_generation_defaults`; `crates/blazar-core/src/profile.rs:5145` in `push_generation_defaults`; `crates/blazar-runtime/src/quantize.rs:111` in `find_perplexity_bin` |
| models | - | other + engine-argv + gateway-http + runtime/gateway + cli | `crates/blazar-core/src/dirs.rs:66` in `models_dir`; `crates/blazar-core/src/catalog.rs:84` in `resolve`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-gateway/src/whisper.rs:2193` in `audio_capabilities`; `crates/blazar-gateway/src/whisper.rs:2193` in `audio_capabilities`; `crates/blazar-runtime/src/whisper.rs:46` in `models_dir`; `blazar-cli/src/main.rs:152` in `?`; `crates/blazar-cli/src/main.rs:2624` in `run` |
| rpm | - | gateway-http + cli | `crates/blazar-gateway/src/lib.rs:1166` in `keys_list`; `crates/blazar-gateway/src/lib.rs:1214` in `keys_add`; `crates/blazar-cli/src/main.rs:9752` in `doctor_keys`; `crates/blazar-cli/src/main.rs:19020` in `create_cmd` |
| mcp_access | None | gateway-http | `crates/blazar-gateway/src/keys.rs` in the posture match (`tools`/`catalog`/`off`; unset = tools); `crates/blazar-gateway/src/lib.rs` in `keys_add` (parses `mcp_access` from the request body); `crates/blazar-core/src/config.rs` in `Config::validate` (posture vocabulary check) |
| mcp_servers | Vec::new() | gateway-http | `crates/blazar-gateway/src/keys.rs` in `mcp_server_permits` (per-key MCP server allowlist; empty = all servers); `crates/blazar-gateway/src/lib.rs` in `keys_add` (parses `mcp_servers` from the request body) |
| mcp_tools | Vec::new() | gateway-http | `crates/blazar-gateway/src/keys.rs` in `mcp_tool_permits` (per-key MCP tool allowlist, `<server>:<tool>` selectors; empty = all tools of permitted servers); `crates/blazar-gateway/src/lib.rs` in `keys_add` (parses `mcp_tools` from the request body) |
| tpm | - | gateway-http + cli | `crates/blazar-gateway/src/proxy.rs:1864` in `proxy_request`; `crates/blazar-gateway/src/lib.rs:1166` in `keys_list`; `crates/blazar-cli/src/main.rs:9752` in `doctor_keys`; `crates/blazar-cli/src/main.rs:19020` in `create_cmd` |
| daily_tokens | - | gateway-http + cli | `crates/blazar-gateway/src/ollama.rs:1383` in `chat`; `crates/blazar-gateway/src/ollama.rs:1383` in `chat`; `crates/blazar-cli/src/main.rs:9752` in `doctor_keys`; `crates/blazar-cli/src/main.rs:19020` in `create_cmd` |
| max_concurrent | - | gateway-http + cli | `crates/blazar-gateway/src/lib.rs:116` in `auth`; `crates/blazar-gateway/src/lib.rs:1166` in `keys_list`; `crates/blazar-cli/src/main.rs:19020` in `create_cmd`; `crates/blazar-cli/src/main.rs:19199` in `keys_cmd` |
| weight | - | gateway-http | `crates/blazar-gateway/src/lib.rs:116` in `auth`; `crates/blazar-gateway/src/lib.rs:116` in `auth` |

## WarmPeg ([warm_peg]) - 4 fields, 0 dead

| field | default | lane | consumption site (fn) |
|---|---|---|---|
| default | true | other + gateway-http + engine-argv + runtime/gateway + cli | `crates/blazar-core/examples/slots_probe.rs:64` in `main`; `crates/blazar-core/examples/slots_probe.rs:64` in `main`; `crates/blazar-core/src/profile.rs:4203` in `derive_pa_fraction`; `crates/blazar-core/src/profile.rs:4203` in `derive_pa_fraction`; `crates/blazar-cli/tests/upgrade.rs:17` in `make_tarball`; `blazar-cli/src/main.rs:734` in `?` |
| sglang | None | runtime/gateway + gateway-http + engine-argv + other + cli | `crates/blazar-runtime/src/engine_impl.rs:135` in `spawn`; `crates/blazar-runtime/src/engine_impl.rs:143` in `health_check`; `crates/blazar-core/src/profile.rs:277` in `compile`; `crates/blazar-core/src/profile.rs:277` in `compile`; `crates/blazar-core/src/engine_kind.rs:93` in `as_str`; `crates/blazar-core/src/engine_kind.rs:333` in `fmt`; `blazar-cli/src/main.rs:737` in `?`; `blazar-cli/src/main.rs:738` in `?` |
| mlx | None | runtime/gateway + engine-argv | `blazar-core/src/config.rs` in `WarmPeg::enabled_for` (Mlx arm - JIT venv class, same peg as sglang); threaded via `serving_lane` mlx axis |
| llamacpp | None | other + gateway-http + engine-argv + runtime/gateway + cli | `crates/blazar-core/src/engine_kind.rs:93` in `as_str`; `crates/blazar-core/src/engine_kind.rs:333` in `fmt`; `crates/blazar-gateway/src/lib.rs:1635` in `serve`; `crates/blazar-gateway/src/lib.rs:1635` in `serve`; `crates/blazar-core/src/profile.rs:277` in `compile`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `blazar-cli/src/main.rs:511` in `?`; `crates/blazar-cli/src/main.rs:6270` in `engine_offer_line` |

## EngineRouting ([engine_routing]) - 3 fields, 0 dead

| field | default | lane | consumption site (fn) |
|---|---|---|---|
| mode | RoutingMode::Auto | other + gateway-http + engine-argv + runtime/gateway + cli | `crates/blazar-gateway/src/images.rs:1135` in `generations`; `crates/blazar-gateway/src/images.rs:1135` in `generations`; `blazar-core/src/profile.rs:663` in `the`; `blazar-core/src/profile.rs:664` in `the`; `blazar-runtime/src/diffusion.rs:76` in `?`; `blazar-runtime/src/diffusion.rs:116` in `?`; `crates/blazar-cli/src/main.rs:5987` in `routed_engine_lane`; `crates/blazar-cli/src/main.rs:6344` in `lane_state_for` |
| policy | RoutingPolicy::Quality | other + engine-argv + gateway-http + cli + runtime/gateway | `crates/blazar-core/src/engine_kind.rs:198` in `route_format`; `crates/blazar-core/src/engine_kind.rs:198` in `route_format`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-core/src/profile.rs:6363` in `compile_sglang`; `crates/blazar-gateway/src/proxy.rs:3115` in `resolve_serving`; `crates/blazar-cli/src/main.rs:5987` in `routed_engine_lane`; `crates/blazar-cli/src/main.rs:6344` in `lane_state_for`; `crates/blazar-runtime/src/hf.rs:908` in `with_bases`; `crates/blazar-runtime/src/hf.rs:908` in `with_bases` |
| workload_aware | true | runtime/gateway + cli | `blazar-core/src/routing_policy.rs` in `derive_policy` (evidence gate: false keeps the configured policy verbatim); `crates/blazar-runtime/src/supervisor.rs:7081` in `resolve_routed_engine` (spawn-time derivation from usage_workload rows, 60% dominance + 20-request floor over a 30-day window; supervisor and `blazar plan` share the same derivation so they can never disagree); `crates/blazar-cli/src/main.rs` in `canonical_plan_for` (plan-side derivation feeding serving_lane_typed + ExecutionPlanInputs.policy) |

## SemanticCacheConfig ([semantic_cache]) - 5 fields, 0 dead

| field | default | lane | consumption site (fn) |
|---|---|---|---|
| enabled | false | engine-argv + gateway-http + runtime/gateway + cli | `blazar-core/src/profile.rs:792` in `the`; `blazar-gateway/src/otlp.rs:24` in `?`; `crates/blazar-gateway/src/otlp.rs:44` in `new`; `crates/blazar-runtime/src/supervisor.rs:6191` in `mint_child_auth`; `crates/blazar-runtime/src/supervisor.rs:6191` in `mint_child_auth`; `crates/blazar-cli/src/main.rs:6625` in `doctor`; `crates/blazar-cli/src/main.rs:10026` in `doctor_service` |
| model | None | other + engine-argv + runtime/gateway + gateway-http + cli | `crates/blazar-core/examples/slots_probe.rs:64` in `main`; `crates/blazar-core/examples/slots_probe.rs:64` in `main`; `crates/blazar-core/src/profile.rs:277` in `compile`; `crates/blazar-core/src/profile.rs:277` in `compile`; `crates/blazar-runtime/tests/tuner.rs:116` in `all_flags`; `crates/blazar-gateway/src/whisper.rs:1225` in `forward_local_raw`; `crates/blazar-gateway/src/whisper.rs:2776` in `audio_transcriptions`; `blazar-cli/src/main.rs:33` in `?`; `blazar-cli/src/main.rs:58` in `?` |
| ttl_secs | default_semantic_ttl_secs() | gateway-http | `crates/blazar-gateway/src/ollama.rs:1383` in `chat` |
| threshold | default_semantic_threshold() | gateway-http + engine-argv + runtime/gateway | `crates/blazar-gateway/src/ollama.rs:1383` in `chat`; `crates/blazar-gateway/src/ollama.rs:1383` in `chat`; `blazar-core/src/profile.rs:2018` in `the`; `crates/blazar-core/src/profile.rs:10665` in `push_spec_args` |
| max_entries | default_semantic_max_entries() | gateway-http | `crates/blazar-gateway/src/semcache.rs:128` in `store`; `crates/blazar-gateway/src/semcache.rs:128` in `store` |

## BatchLimits ([batch]) - 5 fields, 0 dead

| field | default | lane | consumption site (fn) |
|---|---|---|---|
| max_store_bytes_per_key | 0 | gateway-http | `crates/blazar-gateway/src/batch.rs:178` in `store_quota_refusal`; `crates/blazar-gateway/src/batch.rs:178` in `store_quota_refusal`; `crates/blazar-gateway/src/batch.rs:178` in `store_quota_refusal` |
| max_store_bytes_total | 0 | gateway-http | `crates/blazar-gateway/src/batch.rs:178` in `store_quota_refusal`; `crates/blazar-gateway/src/batch.rs:178` in `store_quota_refusal`; `crates/blazar-gateway/src/batch.rs:178` in `store_quota_refusal` |
| max_active_batches_per_key | 0 | gateway-http | `crates/blazar-gateway/src/batch.rs:568` in `create_batch`; `crates/blazar-gateway/src/batch.rs:568` in `create_batch`; `crates/blazar-gateway/src/batch.rs:1387` in `anthropic_batches_create`; `crates/blazar-gateway/src/batch.rs:1387` in `anthropic_batches_create` |
| max_output_bytes_per_batch | 0 | gateway-http | `crates/blazar-gateway/src/batch.rs:568` in `create_batch`; `crates/blazar-gateway/src/batch.rs:1387` in `anthropic_batches_create`; enforced in `write_row` (`blazar-gateway/src/batch.rs:789`) and `run_anthropic_batch` (`blazar-gateway/src/batch.rs:1245`) |
| retention_secs | 86400 | gateway-http | `crates/blazar-gateway/src/batch.rs:416` in `upload_file`; `crates/blazar-gateway/src/batch.rs:568` in `create_batch`; `crates/blazar-gateway/src/batch.rs:1387` in `anthropic_batches_create`; sweep body `crates/blazar-gateway/src/batch.rs:277` in `sweep_expired` |

_Total: 0 dead fields across all structs._
