# 2026-11-30 — vLLM engine lane: first live bring-up + dual-path validation

## Question

FU-3 from the tool-accuracy research: the vLLM engine lane had never been
live-brought-up or benchmarked. The repo rule requires every new engine lane
to be validated against both its direct server and the blazar routing path
before production-ready. This wave proves the lane E2E.

## Setup

- blazar 0.34.3 (main f39f93b), engine lane vllm-0.34.0 (PyPI latest)
- Model: `qwen2.5-1.5b-instruct` (bf16 safetensors dir, 2.9 GB) — the
  lane-validation vehicle; the 9B bf16 does not fit the 8 GB card
- Isolated probe daemon (XDG config/data copies, port 8909) — shared state
  untouched; engine rows re-rooted to the probe data dir via symlinked
  `engines/` and `models/`; the DB copy absorbed the re-root writes
- Routing: `[engine_routing] mode = "auto"` + per-model pin
  `[model_overrides."qwen2.5-1.5b-instruct"] engine = "vllm-0.34.0"` — no
  global engine switch needed in auto mode
- Direct-server arm: the same wrapper with the same argv on port 8910

## Lane spawn (routing proof)

```
engine routing: spawn uses a routed adapter model="qwen2.5-1.5b-instruct" from="llamacpp" routed_to="vllm-0.34.0"
child_auth: engine vllm-0.34.0 offers only --api-key (world-readable via /proc cmdline) - no mint; child boundary stays loopback + random port
```

Blazar's VllmEngine spawns the child with auto tool-choice already wired:

```
vllm serve <model.d> --host 127.0.0.1 --port <ephemeral>
  --served-model-name qwen2.5-1.5b-instruct --max-model-len 16384
  --gpu-memory-utilization 0.85 --enable-prompt-tokens-details
  --enable-auto-tool-choice --tool-call-parser hermes
```

## Results

| probe | blazar lane (8909) | direct vLLM (8910) |
|---|---|---|
| exact-echo chat | 200, 'vllm lane probe ok' (52.4s cold, incl. ~45s child boot) | 200, 'vllm lane probe ok' (77ms steady-state) |
| tool call (get_weather, Paris) | finish=tool_calls, args `{"city": "Paris"}` schema-conformant, hermes parser, empty content | identical (only the random tool-call id differs) |

Output parity lane vs direct: exact on both probes — the routed adapter and
gateway add no behavior change. Tool calls through the lane are well-formed
OpenAI-structure JSON: the decode-time auto-tool-choice floor works (the
capability llama.cpp's chat route cannot reach — see
20261130-tool-accuracy-research).

Teardown proof: killing the probe daemon reaped the full vLLM child tree
(engine core + resource tracker) within seconds — no orphan, no VRAM leak;
ports released.

Incident (recorded, root-caused): the second probe boot's first three spawn
attempts died during load — the direct-server child killed ~43s earlier had
not fully released VRAM, so vLLM's 0.85 allocation failed (exit 1 during
load); the supervisor's retry loop landed a live child once the residue
cleared. Lesson: a routed vLLM spawn right after another 0.85-util child
dies can hit transient OOM; blazar's spawn retry absorbed it, but sequential
high-util children on one 8 GB card deserve spacing (improvement candidate:
post-teardown VRAM-drain wait before re-spawn).

The lane warm steady-state latency number was NOT captured: the measurement
was aborted mid-run by an emergency system-cleanup (unrelated geokit
process drain killed by user order). Cold lane latency (boot + request) is
52.4s; direct steady-state is 77ms; gateway proxy overhead is separately
receipted in earlier waves. Raw daemon logs were removed during that
cleanup — the quoted lines above were captured before removal.

## Reproduce

```
mkdir -p /tmp/opencode/vllmval-data/blazar /tmp/opencode/vllmval/blazar
# copy ~/.local/share/blazar/*.db* ; symlink engines/ and models/ to shared
# config.toml: port=8909, [engine_routing] mode="auto",
#   [model_overrides."qwen2.5-1.5b-instruct"] engine="vllm-0.34.0"
XDG_CONFIG_HOME=/tmp/opencode/vllmval XDG_DATA_HOME=/tmp/opencode/vllmval-data blazar serve
curl :8909/v1/chat/completions  # chat + tools payloads as above
```

## Verdict

The vLLM lane is production-ready per the repo rule: routing (per-model pin
in auto mode) works E2E, tool calls are decode-time structured
(`--enable-auto-tool-choice --tool-call-parser hermes` wired by blazar),
output parity with the direct server is exact, and lifecycle teardown is
clean. Gap closed.
