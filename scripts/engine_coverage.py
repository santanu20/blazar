#!/usr/bin/env python3
"""Engine capability coverage audit: one documented disposition for every
engine-advertised flag, anchored to emission truth instead of source-literal
grepping (the old method drifted within one release).

Disposition pipeline (first match wins):
  certified                 first-class AND backed by a live-engine receipt
                            in scripts/certification_receipts.json (a
                            benchmark or end-to-end run against a real
                            model on this hardware). Emission alone proves
                            the argv; the receipt proves the behavior.
  first-class               Blazar pins the flag from config knobs or
                            derivations - it appears in
                            scripts/first_class_flags.json, which is
                            generated from LIVE emission (profile-compiler
                            fixtures + spawn-time argv builders; see
                            crates/blazar-core/src/knob_registry.rs,
                            crates/blazar-runtime/src/knob_registry.rs)
                            and pinned in both directions by
                            crates/blazar-runtime/tests/knob_registry.rs.
  intentionally-unsupported the gateway owns the flag outright: extra_args
                            REFUSES it (reserved sets mirrored below from
                            the Rust gates, which stay the source of
                            truth). Typical: loopback bind, port, model
                            identity, child auth.
  passthrough               no first-class knob, but reachable today via
                            extra_args (verbatim on llamacpp;
                            manifest-gated strict on mistralrs / sglang /
                            sdcpp / mlx; reserved-checked on whisper).
                            Grouped into keyword families for readability
                            only - the disposition is uniform.
  not-applicable            the flag is not a capability Blazar could
                            integrate: CLI ergonomics, alternative input
                            surfaces, or an alias of a flag the lane
                            already emits. Per-flag reasons live in
                            NOT_APPLICABLE below and render in the doc.
  unverified                no verified way to reach the flag through
                            Blazar: either the lane has no
                            emission-truth registry entry yet, or the
                            flag is not first-class AND the lane has no
                            extra_args surface. Said out loud, not
                            guessed.

Policy: promotion from passthrough to a first-class knob requires
workload evidence - a receipt in scripts/certification_receipts.json
linking the flag to a live-engine run. Emission tests gate the "how",
receipts gate the "why".

A flag that is BOTH reserved and in the registry (e.g. mistral.rs
--max-model-len) lands first-class: Blazar derives it; the reserved
aspect only blocks duplicate user overrides.

Non-flag scope dispositions (documented, not flag-level):
  - SGLang router / disaggregated-PD tier: Blazar integrates the server
    launch path; router/disagg flags that the installed server advertises
    are passthrough-reachable where the manifest gates allow. A dedicated
    router tier is a scope decision, not a wiring gap.
  - sdcpp component settings: certification-pending - knob emission is
    pinned by the registry, per-component behavior against real models is
    tracked by the benchmark harness, not this audit.

Capability matrix: alongside per-flag dispositions, the registry's
`capabilities` section (from
crates/blazar-core/src/capability_matrix.rs) dispositions each lane
against the canonical capability families with an evidence status
(probed / first_class / live_certified / passthrough / unsupported) and,
for live_certified rows, a receipt artifact. The --check gate validates
family completeness and ordering, receipt existence, and that matrix
flags are actually reachable (emitted or probed) on their lane.
Receipt paths stay repo-relative in the data; the doc renders them
as links to the published branch, because the site is built from
docs/ and a repo-relative path would not resolve there.

Modes:
  (default)   human-readable matrix to stdout
  --json      machine-readable dump (disposition per flag)
  --markdown  regenerate docs/engine-coverage.md (byte-stable, no
              timestamps - the --check gate compares bytes)
  --refresh   snapshot the live store's engine manifests into
              scripts/manifest_flag_fixtures.json, print a
              capability-difference report (engine churn + disposition
              deltas vs the committed fixtures), then regenerate the
              doc from the new fixtures (commit both together)
  --check     CI gate: fixtures + registry + capabilities + generated
              doc are present, valid, and mutually consistent (doc
              matches regeneration)

Store discovery for --refresh: $BLAZAR_DB, else XDG-style data dir
(XDG_DATA_HOME, falling back to the platform default), matching
crates/blazar-core/src/dirs.rs.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import re
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
REGISTRY = REPO / "scripts" / "first_class_flags.json"
FIXTURES = REPO / "scripts" / "manifest_flag_fixtures.json"
RECEIPTS_FILE = REPO / "scripts" / "certification_receipts.json"
DOC = REPO / "docs" / "engine-coverage.md"
DOC_HEADER = "# Engine capability coverage"
# The doc is published from docs/, where repo-relative receipt paths do not
# resolve, so proof links point at the branch the site is served from.
SITE_CONFIG = REPO / "docs" / "_config.yml"
PUBLISHED_BRANCH = "main"
REPOSITORY_KEY = re.compile(r'^repository:\s*"?([^"\s]+)"?\s*$', re.MULTILINE)

# Reserved sets mirrored from the Rust extra_args gates. The Rust consts
# are the source of truth; update this mirror in the same change that
# touches them (file:line anchors below).
RESERVED: dict[str, list[str]] = {
    # profile.rs, extra_args gate in the mistralrs compile path
    "mistralrs": [
        "--host",
        "--port",
        "-m",
        "-f",
        "--mmproj",
        "--max-model-len",
        "-np",
        "--max-seqs",
        "--max-num-batched-tokens",
        "--paged-attn",
        "--pa-memory-fraction",
        "--no-ui",
    ],
    # profile.rs, SGLANG_RESERVED_FLAGS (child-auth + derived pins)
    "sglang": [
        "--model-path",
        "--host",
        "--port",
        "--api-key",
        "--served-model-name",
        "--context-length",
        "--mem-fraction-static",
        "--cpu-offload-gb",
        "--enable-lora",
        "--lora-paths",
    ],
    # profile.rs, RESERVED in the sdcpp extra_args gate (component set)
    "sdcpp": [
        "--listen-ip",
        "--listen-port",
        "--diffusion-model",
        "--model",
        "--vae",
        "--llm",
        "--llm_vision",
        "--t5xxl",
        "--clip_l",
        "--clip_g",
        "--clip_vision",
        "--qwen2vl_vision",
        "-t",
        "--threads",
    ],
    # profile.rs, mlx_extra_args RESERVED (model + loopback listen pins)
    "mlx": ["--model", "--host", "--port"],
    # whisper.rs, RESERVED_WHISPER_FLAGS (loopback/model/VAD pins)
    "whisper": ["--host", "--port", "--model", "--vad", "--vad-model"],
    # llamacpp: no reserved set - extra_args ride verbatim.
}

# Lanes whose flags cannot earn a disposition from the registry yet.
# knob_registry.rs owns llamacpp/mistralrs/sglang/sdcpp/mlx/vllm;
# whisper, piper and kokoro ride knob_surface(). Speechcpp composes its
# fixed serving argv inside the runtime (serve --host --port 0 <model>),
# outside the registry - its fixture probes the top-level CLI, but
# Blazar emits none of those first-class, and a zero-flag lane is not a
# valid registry entry. Every probed speechcpp flag therefore reports
# unverified, not passthrough.
LANES_DISPOSITION_ONLY: set[str] = {"speechcpp"}
# Lanes with NO extra_args surface: argv is composed per call by Blazar,
# so a non-first-class flag is unreachable, not passthrough. Piper is a
# one-shot synthesizer spawn (no config knob, no user argv tail).
# OpenAiHost spawns one registry-wide shared child (the `_openaihost`
# lane): `OpenAiHostEngine::build_argv` owns the entire launch grammar
# and the synthetic row rides an empty profile, so no user argv tail
# exists on any model either.
LANES_WITHOUT_EXTRA_ARGS: set[str] = {"openaihost", "piper"}

# Census surfaces: user-facing inventories that must name every engine
# lane (EngineKind::ALL in crates/blazar-core/src/engine_kind.rs is the
# census). Bootstrap installers intentionally install only the default
# llama.cpp lane; they are not engine catalogues. The CLI and documentation
# are the authoritative full-lane inventories checked here.
# Token matchers are deliberately loose (name variants, not semantics):
# the gate asks "does this surface acknowledge the lane exists".
CENSUS_LANE_TOKENS: dict[str, str] = {
    "llamacpp": r"llamacpp|llama\.cpp|llama-server",
    "mistralrs": r"mistralrs|mistral\.rs",
    "sglang": r"sglang",
    "vllm": r"\bvllm\b",
    "sdcpp": r"sdcpp|sd\.cpp|stable-diffusion\.cpp",
    "whisper": r"whisper",
    "piper": r"piper",
    "kokoro": r"kokoro",
    "speechcpp": r"speechcpp|speech\.cpp|speech serve",
    "mlx": r"\bmlx\b|mlx-lm",
    "openaihost": r"openaihost|litert",
}
CENSUS_SURFACES: list[str] = [
    "README.md",
    "docs/engines.md",
    "docs/1.SYSTEM_OVERVIEW.md",
    "docs/9.USAGE.md",
    "scripts/validate.py",
    "crates/blazar-cli/src/main.rs",
]
# Files that LOOK like lane enumerations but legitimately carry a
# subset - the reason is the contract; if the reason stops holding,
# move the file to CENSUS_SURFACES.
CENSUS_EXEMPT: dict[str, str] = {
    "scripts/uninstall.sh": (
        "path-level sweep: engines/ holds every lane wholesale; only "
        "whisper/ (bin+models) and voices/ (piper) live outside it"
    ),
    "docs/4.API_SPEC.md": (
        "per-route contract: openaihost serves the shared OpenAI "
        "surface, no lane-specific API row exists by design"
    ),
}

# Flags that are not capabilities Blazar could integrate - CLI ergonomics,
# alternative input surfaces, or long-form aliases of flags the lane
# already emits. The reason is rendered per flag in the doc. Tashkeel is
# the one deliberate hold-out: a real capability, but it needs a separate
# model asset and an Arabic voice, and this lane has no extra_args
# surface - revisit when tashkeel models enter the store.
NOT_APPLICABLE: dict[str, dict[str, str]] = {
    "piper": {
        "--config": ("config-file input competes with Blazar's composed argv"),
        "--debug": "interactive CLI ergonomics, not a synthesis capability",
        "--help": "interactive CLI ergonomics, not a synthesis capability",
        "--json-input": ("stdin JSON request surface; Blazar feeds plain text lines"),
        "--output_dir": (
            "directory batch output; Blazar always names explicit files "
            "(--output_file / --output_raw)"
        ),
        "--quiet": "long-form alias of the first-class -q the lane emits",
        "--tashkeel_model": (
            "Arabic diacritization; needs a separate model asset and an "
            "Arabic voice, and the lane has no extra_args surface"
        ),
    },
    "openaihost": {
        "--config": (
            "config-file input competes with Blazar's composed argv and "
            "the child's own model registry"
        ),
        "--cors-origin": (
            "child binds loopback behind the gateway; the gateway is the "
            "public CORS face"
        ),
        "--verbose": "child-side log verbosity; Blazar owns child log capture",
        "--help": "interactive CLI ergonomics, not a serving capability",
    },
}

# Passthrough readability families (keyword grouping only). Order matters:
# first match wins.
FAMILIES: dict[str, list[tuple[str, str]]] = {
    "sglang": [
        (
            "multi-node/parallelism",
            r"tp-size|dp-size|pp-size|ep-size|-cp-size|dist-init|node-rank|custom-all-reduce|nccl|ptx|gpu-id",
        ),
        (
            "disaggregated/PD serving",
            r"disagg|pd-|prefill-server|decode-server|router|lookup-server|relay",
        ),
        ("MoE backends", r"moe-|deepep|flashinfer-mla|cutlass-"),
        ("RL/rollout tooling", r"rl|rollout|policy|reward|dummy|simpler-"),
        (
            "observability",
            r"metric|trace|otel|log-|bucket-|latency|profile|collect-salyut|telemetry",
        ),
        (
            "per-request/gateway-owned",
            r"api-key|host|port|cors|ssl|schedule-|banned|json|regex|allow-|overflow|reject",
        ),
        ("multimodal/ASR", r"multimodal|image|video|audio|asr|media|vision"),
        ("LoRA advanced", r"lora"),
        (
            "tokenizer/sampler internals",
            r"token|sampl|grammar|detoken|vocab|stop|whitespace",
        ),
        (
            "scheduler/memory detail",
            r"schedule|prefill|decode|batch|cache|kv|memory|graph|quant|offload|attention|chunk|radix|stream|watchdog|timeout|workspace",
        ),
    ],
    "llamacpp": [
        (
            "per-request sampling",
            r"temp|top-|min-|repeat|penalt|presence|frequency|seed|dynatemp|grammar|dry-|xtc|sampl|logit|banned|min-p|typical|mirostat",
        ),
        ("draft/speculative detail", r"draft|spec-|model-draft|beam"),
        ("CPU affinity", r"cpu-mask|cpu-range|poll-|thread|affinity"),
        ("observability", r"metric|log|verbose|debug|trace|props"),
        ("rpc/multi-node", r"rpc"),
        (
            "gateway-owned transport",
            r"api-key|host|port|ssl|cert|cors|prefix|webui|static|proxy|pool|endpoint|listener|unix|tcp",
        ),
        ("multimodal", r"mmproj|image|audio|video"),
        ("LoRA advanced", r"lora"),
        (
            "serving detail",
            r"cache|slot|batch|ctx|n-|keep|par-|flash|kv|prio|queue|cont|defrag|split|rope|yaRN|yarn|embed|rerank|iso|timeout|ping|repack|check|n-predict|escape|chat-template|resource|swap|no-|device|gpu-layer|main-gpu|tensor|override|version|help|apikey",
        ),
    ],
    "mistralrs": [
        (
            "agent family (their product)",
            r"agent|search|shell|code-exec|sandbox|mcp|tool|permission",
        ),
        ("ISQ/quantize tooling", r"calibration|imatrix|isq|quant|uqff|from-"),
        ("observability", r"log|metric|trace|verbose"),
        (
            "gateway-owned",
            r"host|port|api|token|tokeniz|chat-template|fail-on-err|chat",
        ),
        (
            "serving detail",
            r"batch|prefill|decode|cache|seq|ctx|model-len|num-|device|layer|lora|pa-|mtp|encoder|image|vision|prefix|max-|paged|memory|fraction",
        ),
    ],
    "sdcpp": [
        (
            "component set (blazar-owned)",
            r"diffusion-model|vae|llm|clip|t5xxl|qwen2vl|vision|mmproj|te-",
        ),
        (
            "sampling/generation",
            r"cfg|step|seed|sampl|schedul|strength|guidance|shift|img|size|count",
        ),
        (
            "memory/backend placement",
            r"offload|vram|backend|device|thread|fa$|flash|cpu",
        ),
        ("gateway-owned transport", r"listen|host|port|webui|static|api-key"),
        ("input/output files", r"init-img|mask|output|prompt|control|ref|format|type"),
    ],
    "whisper": [
        ("transcription/translation", r"translat|language|detect|prompt"),
        ("decoding quality", r"beam|best|temperature|entropy|logprob|fallback"),
        (
            "segmentation/timing",
            r"timestamp|offset|duration|split|context|max.len|word",
        ),
    ],
    "mlx": [
        ("serving detail", r"cache|batch|concurr|template|adapter|draft|kv|quant"),
    ],
}

SCOPE_NOTES = {
    "sglang": (
        "Scope disposition: Blazar integrates the SGLang server launch path, "
        "not a separate router / disaggregated-PD tier. Router and disagg "
        "flags the installed server advertises are passthrough-reachable "
        "through extra_args where the manifest gate allows; a dedicated "
        "router tier is a documented scope decision, not a wiring gap."
    ),
    "sdcpp": (
        "Scope disposition: knob emission is pinned by the registry; "
        "per-component behavior against real diffusion models is "
        "certification-pending (tracked by the benchmark harness, not this "
        "audit)."
    ),
}


def default_store() -> Path:
    env = os.environ.get("BLAZAR_DB")
    if env:
        return Path(env)
    xdg = os.environ.get("XDG_DATA_HOME")
    if xdg:
        return Path(xdg) / "blazar" / "blazar.db"
    home = Path.home()
    if sys.platform == "darwin":
        return home / "Library/Application Support/blazar/blazar.db"
    if sys.platform == "win32":
        return home / "AppData/Local/blazar/blazar.db"
    return home / ".local/share/blazar/blazar.db"


def load_registry() -> dict[str, list[str]]:
    doc = json.loads(REGISTRY.read_text())
    if doc.get("version") != 3:
        raise SystemExit(f"{REGISTRY}: unsupported schema version")
    lanes = doc["lanes"]
    for lane, flags in lanes.items():
        if not flags:
            raise SystemExit(f"{REGISTRY}: lane {lane} is empty")
        if flags != sorted(set(flags)):
            raise SystemExit(f"{REGISTRY}: lane {lane} is not sorted-unique")
    return lanes


# The ten capability families every lane's matrix must disposition
# exactly once, in this order (mirrors CANONICAL_FAMILIES in
# crates/blazar-core/src/capability_matrix.rs - update both together).
CANONICAL_FAMILIES: list[str] = [
    "batching_scheduling",
    "kv_cache_quantization",
    "prefix_caching",
    "speculative_decoding",
    "multi_gpu_parallelism",
    "memory_offload",
    "structured_output",
    "lora",
    "multimodal",
    "cancellation_streaming",
]
CAPABILITY_EVIDENCE: set[str] = {
    "probed",
    "first_class",
    "live_certified",
    "passthrough",
    "unsupported",
}


def load_capabilities() -> dict[str, list[dict[str, object]]]:
    """Structural parse of the capability matrix riding the registry.

    Semantic checks (receipt existence, family completeness, flag
    reachability) live in check_capabilities so --check can report them
    as gate failures instead of aborts.
    """
    doc = json.loads(REGISTRY.read_text())
    if doc.get("version") != 3:
        raise SystemExit(f"{REGISTRY}: capabilities need schema version 3")
    caps = doc.get("capabilities")
    if not isinstance(caps, dict) or not caps:
        raise SystemExit(f"{REGISTRY}: capabilities section missing")
    for lane, rows in caps.items():
        if not isinstance(rows, list) or not rows:
            raise SystemExit(f"{REGISTRY}: capability lane {lane} is empty")
        for row in rows:
            if not isinstance(row, dict):
                raise SystemExit(f"{REGISTRY}: {lane} capability row not an object")
            if row.get("evidence") not in CAPABILITY_EVIDENCE:
                raise SystemExit(
                    f"{REGISTRY}: {lane} family {row.get('family')!r} has "
                    f"unknown evidence {row.get('evidence')!r}"
                )
    return caps


# Cross-engine KV interop verdicts (mirrors KvCertStatus in
# crates/blazar-runtime/src/kv/certification.rs - update both together).
KV_CERT_STATUSES: set[str] = {
    "exact",
    "live_certified",
    "codec_shipped",
    "unavailable",
}
KV_CERT_ENGINES: list[str] = ["llama.cpp", "vllm", "sglang", "mlx"]


def load_kv_matrix() -> list[dict[str, object]]:
    """Structural parse of the KV certification matrix."""
    doc = json.loads(REGISTRY.read_text())
    rows = doc.get("kv_matrix")
    if not isinstance(rows, list) or not rows:
        raise SystemExit(f"{REGISTRY}: kv_matrix section missing")
    for row in rows:
        if not isinstance(row, dict):
            raise SystemExit(f"{REGISTRY}: kv_matrix row not an object")
        if row.get("status") not in KV_CERT_STATUSES:
            raise SystemExit(
                f"{REGISTRY}: kv pair {row.get('pair')!r} has unknown "
                f"status {row.get('status')!r}"
            )
    return rows


def check_kv_matrix(kv_matrix: list[dict[str, object]], problems: list[str]) -> None:
    """Semantic gate on the KV certification matrix.

    - all 4x4 engine pairs dispositioned exactly once
    - live_certified implies a receipt artifact that exists; no other
      status carries a receipt
    """
    seen: dict[str, int] = {}
    for row in kv_matrix:
        pair = str(row["pair"])
        seen[pair] = seen.get(pair, 0) + 1
        status = str(row["status"])
        receipt = row.get("receipt")
        if status == "live_certified":
            if not isinstance(receipt, str) or not receipt:
                problems.append(f"kv pair {pair}: live_certified without a receipt")
            elif not (REPO / receipt).is_file():
                problems.append(f"kv pair {pair}: receipt artifact missing: {receipt}")
        elif receipt:
            problems.append(
                f"kv pair {pair}: receipt set but status is {status}, not live_certified"
            )
    for src in KV_CERT_ENGINES:
        for dst in KV_CERT_ENGINES:
            pair = f"{src} -> {dst}"
            hits = seen.get(pair, 0)
            if hits != 1:
                problems.append(f"kv pair {pair}: {hits} rows (expected exactly 1)")


def check_capabilities(
    capabilities: dict[str, list[dict[str, object]]],
    lanes: dict[str, list[str]],
    fixtures: list[dict[str, object]],
    problems: list[str],
) -> None:
    """Semantic gate on the capability matrix.

    - every census lane has a matrix
    - canonical families appear exactly once, in canonical order
    - live_certified implies a receipt artifact that exists
    - matrix flags are reachable: emitted by the registry lane or
      advertised by a probed engine manifest on that lane
    """
    for lane in CENSUS_LANE_TOKENS:
        if lane not in capabilities:
            problems.append(f"capability matrix missing census lane {lane}")
    probed: dict[str, set[str]] = {}
    fixture_kinds: set[str] = set()
    for engine in fixtures:
        kind = str(engine["kind"])
        fixture_kinds.add(kind)
        raw_flags = engine["flags"]
        if isinstance(raw_flags, list):
            probed.setdefault(kind, set()).update(str(f) for f in raw_flags)
    for lane, rows in capabilities.items():
        if lane not in fixture_kinds:
            problems.append(f"capability lane {lane} has no engine fixture")
        families = [str(row["family"]) for row in rows]
        canonical = [f for f in families if f in CANONICAL_FAMILIES]
        if sorted(canonical) != sorted(CANONICAL_FAMILIES):
            problems.append(
                f"capability lane {lane}: every canonical family exactly once "
                f"(have {canonical})"
            )
        elif canonical != [f for f in CANONICAL_FAMILIES if f in set(canonical)]:
            problems.append(f"capability lane {lane}: canonical families out of order")
        extras = [f for f in families if f not in CANONICAL_FAMILIES]
        if len(extras) != len(set(extras)):
            problems.append(f"capability lane {lane}: duplicate extra family")
        reachable = set(lanes.get(lane, [])) | probed.get(lane, set())
        for row in rows:
            evidence = str(row["evidence"])
            receipt = row.get("receipt")
            if evidence == "live_certified":
                if not isinstance(receipt, str) or not receipt:
                    problems.append(
                        f"capability {lane}/{row['family']}: live_certified "
                        "without a receipt path"
                    )
                elif not (REPO / receipt).is_file():
                    problems.append(
                        f"capability {lane}/{row['family']}: receipt artifact "
                        f"missing: {receipt}"
                    )
            elif receipt:
                problems.append(
                    f"capability {lane}/{row['family']}: receipt set but "
                    f"evidence is {evidence}, not live_certified"
                )
            raw_flags = row.get("flags")
            if not isinstance(raw_flags, list):
                problems.append(
                    f"capability {lane}/{row['family']}: flags must be a list"
                )
                continue
            for flag in raw_flags:
                if flag not in reachable:
                    problems.append(
                        f"capability {lane}/{row['family']}: flag {flag} is "
                        "neither emitted by the registry lane nor probed in "
                        "any manifest fixture"
                    )


def load_fixtures() -> list[dict[str, object]]:
    doc = json.loads(FIXTURES.read_text())
    if doc.get("version") != 1:
        raise SystemExit(f"{FIXTURES}: unsupported schema version")
    return doc["engines"]


def load_receipts() -> dict[str, dict[str, dict[str, str]]]:
    """Receipt index: lane -> flag -> {receipt, note}.

    A receipt is a repo-relative path to a live-engine run (benchmark
    artifact or research note) that exercised the flag end-to-end. It
    upgrades a first-class flag to certified; it can never upgrade a
    non-emitted flag.
    """
    doc = json.loads(RECEIPTS_FILE.read_text())
    if doc.get("version") != 1:
        raise SystemExit(f"{RECEIPTS_FILE}: unsupported schema version")
    index: dict[str, dict[str, dict[str, str]]] = {}
    for entry in doc["receipts"]:
        lane = str(entry["lane"])
        flag = str(entry["flag"])
        if lane in index and flag in index[lane]:
            raise SystemExit(f"{RECEIPTS_FILE}: duplicate {lane} {flag}")
        index.setdefault(lane, {})[flag] = {
            "receipt": str(entry["receipt"]),
            "note": str(entry.get("note", "")),
        }
    return index


def disposition(
    lane: str,
    flag: str,
    registry: dict[str, list[str]],
    receipts: dict[str, dict[str, dict[str, str]]],
) -> str:
    if lane in LANES_DISPOSITION_ONLY:
        return "unverified"
    if flag in registry.get(lane, []):
        if flag in receipts.get(lane, {}):
            return "certified"
        return "first-class"
    if flag in NOT_APPLICABLE.get(lane, {}):
        return "not-applicable"
    if flag in RESERVED.get(lane, []):
        return "intentionally-unsupported"
    if lane in LANES_WITHOUT_EXTRA_ARGS:
        # No extra_args surface exists on this lane, so the flag is not
        # reachable through Blazar by any means - an honest "unverified",
        # not a phantom "passthrough".
        return "unverified"
    return "passthrough"


def family_of(lane: str, flag: str) -> str:
    for name, pat in FAMILIES.get(lane, []):
        if re.search(pat, flag):
            return name
    return "uncategorized long-tail"


@dataclass
class EngineAudit:
    tag: str
    kind: str
    total: int
    counts: dict[str, int]
    flags: dict[str, str]


def audit(
    registry: dict[str, list[str]],
    receipts: dict[str, dict[str, dict[str, str]]],
    engines: list[dict[str, object]] | None = None,
) -> list[EngineAudit]:
    out: list[EngineAudit] = []
    for engine in engines if engines is not None else load_fixtures():
        lane = str(engine["kind"])
        raw_flags = engine["flags"]
        if not isinstance(raw_flags, list):
            raise SystemExit(f"fixture {engine['tag']}: flags must be a list")
        flags = sorted({str(f) for f in raw_flags})
        rows = {f: disposition(lane, f, registry, receipts) for f in flags}
        counts: dict[str, int] = {}
        for d in rows.values():
            counts[d] = counts.get(d, 0) + 1
        out.append(EngineAudit(str(engine["tag"]), lane, len(flags), counts, rows))
    return out


@functools.cache
def blob_base() -> str:
    """Base URL for repo paths on the published branch.

    The owner/repo is read from the site config, so proof links cannot
    drift from the repository the site itself advertises.
    """
    match = REPOSITORY_KEY.search(SITE_CONFIG.read_text(encoding="utf-8"))
    if not match:
        raise SystemExit(f"{SITE_CONFIG}: `repository:` missing, proof links need it")
    return f"https://github.com/{match.group(1)}/blob/{PUBLISHED_BRANCH}/"


def proof_target(receipt: str) -> str:
    """Link target for a receipt: itself when already a URL, else its blob."""
    if receipt.startswith(("http://", "https://")):
        return receipt
    if any(ch.isspace() for ch in receipt):
        raise SystemExit(f"receipt path {receipt!r} has whitespace; encode it first")
    return blob_base() + receipt


def render_markdown(
    audited: list[EngineAudit],
    registry: dict[str, list[str]],
    receipts: dict[str, dict[str, dict[str, str]]],
    capabilities: dict[str, list[dict[str, object]]],
    kv_matrix: list[dict[str, object]] | None = None,
) -> str:
    lines = [
        DOC_HEADER,
        "",
        "Disposition of every engine-advertised flag against Blazar's",
        "emission-truth registry.",
        "",
        "- fixtures: `scripts/manifest_flag_fixtures.json` (engine manifest",
        "  snapshots, refreshed from a live store via `--refresh`)",
        "- registry: `scripts/first_class_flags.json` (live emission;",
        "  regenerate via `cargo run -p blazar-runtime --example",
        "  knob_registry`)",
        "- capabilities: the registry's `capabilities` section - the per-lane",
        "  capability matrix (family dispositions, evidence status, receipts)",
        "  generated from crates/blazar-core/src/capability_matrix.rs",
        "- receipts: `scripts/certification_receipts.json` (live-engine runs",
        "  that upgrade first-class flags to certified)",
        "- gate: `python3 scripts/engine_coverage.py --check` fails CI when",
        "  the doc drifts from any input. No timestamps - the bytes are",
        "  the contract.",
        "- census: the same gate also fails when a user-facing inventory",
        "  surface (README, engine/usage docs, system overview, validate",
        f"  harness, CLI) stops mentioning any of the {len(CENSUS_LANE_TOKENS)}",
        "  census lanes - exempt files and their reasons live in",
        "  CENSUS_EXEMPT.",
        "",
        "| Disposition | Meaning |",
        "|---|---|",
        "| certified | first-class + live-engine receipt (behavior proven) |",
        "| first-class | Blazar pins it from a config knob or derivation |",
        "| passthrough | reachable via `extra_args`, no first-class knob |",
        "| intentionally-unsupported | gateway-owned; `extra_args` refuses it |",
        "| not-applicable | not a capability Blazar could integrate |",
        "| unverified | no verified reach through Blazar on this lane |",
        "",
        "Capability matrix evidence: `live-certified` (receipt-backed),",
        "`first-class` (typed knob), `probed` (manifest truth only),",
        "`passthrough` (reachable, unmanaged), `unsupported` (refused or",
        "engine-internal).",
        "",
        "Policy: promotion from passthrough to a first-class knob requires",
        "workload evidence - a receipt linking the flag to a live-engine",
        "run. Emission tests gate the *how*; receipts gate the *why*.",
        "",
    ]
    for engine in audited:
        lane = engine.kind
        tag = engine.tag
        counts = engine.counts
        flags = engine.flags
        lines.append(f"## {tag} ({lane}) - {engine.total} flags probed")
        lines.append("")
        summary = " | ".join(
            f"{d}: {counts.get(d, 0)}"
            for d in (
                "certified",
                "first-class",
                "passthrough",
                "intentionally-unsupported",
                "not-applicable",
                "unverified",
            )
        )
        lines.append(f"**{summary}**")
        lines.append("")
        if lane in registry:
            reg_n = len(registry[lane])
            lines.append(
                f"Registry lane `{lane}` pins {reg_n} first-class flags "
                "(compile + spawn-time emission)."
            )
            lines.append("")
        caps = capabilities.get(lane)
        if caps is not None:
            lines.append("### Capability matrix")
            lines.append("")
            lines.append("| Family | Evidence | Flags | Notes |")
            lines.append("|---|---|---|---|")
            for row in caps:
                raw_flags = row.get("flags")
                flag_list = (
                    [str(f) for f in raw_flags] if isinstance(raw_flags, list) else []
                )
                rendered_flags = ", ".join(f"`{f}`" for f in flag_list) or "-"
                note = str(row["note"])
                receipt = row.get("receipt")
                if isinstance(receipt, str) and receipt:
                    note = f"{note} ([proof]({proof_target(receipt)}))"
                evidence = str(row["evidence"]).replace("_", "-")
                lines.append(
                    f"| {row['family']} | {evidence} | {rendered_flags} | {note} |"
                )
            lines.append("")
        certified_hit = {
            f: receipts[lane][f] for f, d in sorted(flags.items()) if d == "certified"
        }
        if certified_hit:
            lines.append("### Certified against a live engine")
            lines.append("")
            for flag, meta in certified_hit.items():
                note = f" - {meta['note']}" if meta["note"] else ""
                lines.append(
                    f"- `{flag}` [`{meta['receipt']}`]({proof_target(meta['receipt'])}){note}"
                )
            lines.append("")
        by_fam: dict[str, list[str]] = {}
        for flag, d in sorted(flags.items()):
            if d == "passthrough":
                by_fam.setdefault(family_of(lane, flag), []).append(flag)
        if by_fam:
            lines.append("### Passthrough families")
            lines.append("")
            for fam in sorted(by_fam, key=lambda f: -len(by_fam[f])):
                members = by_fam[fam]
                preview = ", ".join(members[:6])
                more = "" if len(members) <= 6 else f" (+{len(members) - 6} more)"
                lines.append(f"- **{fam}** ({len(members)}): {preview}{more}")
            lines.append("")
        reserved_hit = [
            f for f, d in sorted(flags.items()) if d == "intentionally-unsupported"
        ]
        if reserved_hit:
            lines.append(
                "Intentionally-unsupported (gateway-owned, refused in "
                "`extra_args`): " + ", ".join(reserved_hit)
            )
            lines.append("")
        na_hit = [f for f, d in sorted(flags.items()) if d == "not-applicable"]
        if na_hit:
            lines.append("### Not applicable (deliberate, per-flag reasons)")
            lines.append("")
            for f in na_hit:
                lines.append(f"- {f}: {NOT_APPLICABLE[lane][f]}")
            lines.append("")
        if lane in LANES_DISPOSITION_ONLY:
            lines.append(
                "Unverified: this lane has no emission-truth registry "
                "entry yet - every flag above is listed as unverified "
                "until it grows one (see knob_registry.rs)."
            )
            lines.append("")
        unverified_hit = [f for f, d in sorted(flags.items()) if d == "unverified"]
        if unverified_hit:
            lines.append(
                "Unverified (no first-class emission and no `extra_args` "
                "path on this lane): " + ", ".join(unverified_hit)
            )
            lines.append("")
        if lane in SCOPE_NOTES:
            lines.append(SCOPE_NOTES[lane])
            lines.append("")
    if kv_matrix is not None:
        lines.append("## Cross-engine KV interoperability")
        lines.append("")
        lines.append(
            "Pair-wise certification verdicts for KV cache interchange "
            "(source -> target). `live-certified` cites a receipt from real "
            "engines proving token reuse; `codec-shipped` means the codec "
            "and its byte-identity unit proofs landed but the live pair "
            "certificate is pending; `unavailable` pairs have no codec "
            "lane. Cross-engine admission stays gated on "
            "`[kv.translation] enabled` (default off) - the matrix tracks "
            "promotion evidence, it never presumes compatibility."
        )
        lines.append("")
        lines.append("| Pair | Verdict | Notes |")
        lines.append("|---|---|---|")
        for row in kv_matrix:
            status = str(row["status"]).replace("_", "-")
            note = str(row["note"])
            receipt = row.get("receipt")
            if isinstance(receipt, str) and receipt:
                note = f"{note} ([proof]({proof_target(receipt)}))"
            lines.append(f"| {row['pair']} | {status} | {note} |")
        lines.append("")
    lines.append(
        "Fixtures refreshed from a live store via `--refresh`; they carry "
        "tag/kind/flags only (no machine paths). Dispositions are derived, "
        "never stored."
    )
    lines.append("")
    return "\n".join(lines)


def cmd_refresh(store: Path) -> int:
    if not store.is_file():
        print(f"no store at {store}", file=sys.stderr)
        return 1
    registry = load_registry()
    receipts = load_receipts()
    old_fixtures = load_fixtures()
    old_audit = audit(registry, receipts)
    db = sqlite3.connect(store)
    rows = db.execute("select tag, kind, manifest from engines").fetchall()
    engines = []
    # Keep only flag-shaped tokens: the help parser occasionally emits
    # separators like "-----" which are not capabilities.
    flag_shape = re.compile(r"^-{1,2}[A-Za-z][\w.-]*$")
    for tag, kind, manifest in sorted(rows):
        try:
            raw = json.loads(manifest).get("flags", [])
        except json.JSONDecodeError:
            continue
        flags = sorted({f for f in raw if flag_shape.match(f)})
        engines.append({"tag": tag, "kind": kind, "flags": flags})
    if not engines:
        print(f"no engine manifests in {store}", file=sys.stderr)
        return 1
    # Capability-difference report: engine churn and disposition deltas
    # between the committed fixtures and this refresh, so a version bump
    # or regression is visible at refresh time instead of lurking in the
    # regenerated doc.
    old_by_tag = {str(e["tag"]): e for e in old_fixtures}
    new_by_tag = {str(e["tag"]): e for e in engines}
    for tag in sorted(set(new_by_tag) - set(old_by_tag)):
        print(f"engine added: {tag} ({new_by_tag[tag]['kind']})")
    for tag in sorted(set(old_by_tag) - set(new_by_tag)):
        print(f"engine removed: {tag} ({old_by_tag[tag]['kind']})")
    old_counts = {a.tag: a.counts for a in old_audit}
    old_totals = {a.tag: a.total for a in old_audit}
    new_audit = audit(registry, receipts, engines)
    new_counts = {a.tag: a.counts for a in new_audit}
    new_totals = {a.tag: a.total for a in new_audit}
    for tag in sorted(set(old_counts) & set(new_counts)):
        if old_totals[tag] != new_totals[tag]:
            print(
                f"engine changed: {tag} {old_totals[tag]} -> {new_totals[tag]} "
                "flags probed"
            )
        deltas = {
            d: new_counts[tag].get(d, 0) - old_counts[tag].get(d, 0)
            for d in set(new_counts[tag]) | set(old_counts[tag])
            if new_counts[tag].get(d, 0) != old_counts[tag].get(d, 0)
        }
        for d, delta in sorted(deltas.items()):
            arrow = "+" if delta > 0 else ""
            print(f"  {tag}: {d} {arrow}{delta}")
    FIXTURES.write_text(json.dumps({"version": 1, "engines": engines}, indent=2) + "\n")
    capabilities = load_capabilities()
    # Same render inputs as --markdown and --check: the doc written here
    # must carry the KV matrix too, or the very next --check flags it stale.
    DOC.write_text(
        render_markdown(
            audit(registry, receipts),
            registry,
            receipts,
            capabilities,
            load_kv_matrix(),
        )
    )
    print(f"{FIXTURES}: {len(engines)} engines")
    print(f"{DOC}: regenerated")
    return 0


def check_census_surfaces(problems: list[str]) -> None:
    """Every census surface must acknowledge every lane in the census."""
    for rel in CENSUS_SURFACES:
        path = REPO / rel
        if not path.is_file():
            problems.append(f"census surface {rel} missing")
            continue
        text = path.read_text(errors="replace")
        for lane, token in CENSUS_LANE_TOKENS.items():
            if not re.search(token, text, re.IGNORECASE):
                problems.append(f"census surface {rel} never mentions lane {lane}")


def cmd_check() -> int:
    problems: list[str] = []
    try:
        registry = load_registry()
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as e:
        print(f"FAIL registry: {e}", file=sys.stderr)
        return 1
    try:
        fixtures = load_fixtures()
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as e:
        print(f"FAIL fixtures: {e}", file=sys.stderr)
        return 1
    if not fixtures:
        problems.append("fixtures hold no engines")
    try:
        receipts = load_receipts()
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as e:
        print(f"FAIL receipts: {e}", file=sys.stderr)
        return 1
    for lane, flags in receipts.items():
        if lane not in registry:
            problems.append(f"receipt lane {lane} missing from registry")
            continue
        for flag, meta in flags.items():
            if flag not in registry[lane]:
                problems.append(
                    f"receipt {lane} {flag} is not emitted by the registry lane"
                )
            if not (REPO / meta["receipt"]).is_file():
                problems.append(
                    f"receipt {lane} {flag}: missing artifact {meta['receipt']}"
                )
    for engine in fixtures:
        lane = str(engine["kind"])
        if lane in LANES_DISPOSITION_ONLY:
            continue
        if lane not in registry:
            problems.append(f"fixture kind {lane} missing from registry")
    try:
        capabilities = load_capabilities()
    except (OSError, ValueError, KeyError, json.JSONDecodeError, SystemExit) as e:
        print(f"FAIL capabilities: {e}", file=sys.stderr)
        return 1
    check_capabilities(capabilities, registry, fixtures, problems)
    try:
        kv_matrix = load_kv_matrix()
    except (OSError, ValueError, KeyError, json.JSONDecodeError, SystemExit) as e:
        print(f"FAIL kv_matrix: {e}", file=sys.stderr)
        return 1
    check_kv_matrix(kv_matrix, problems)
    if not DOC.is_file():
        problems.append(f"{DOC} missing (run --markdown)")
    else:
        want = render_markdown(
            audit(registry, receipts), registry, receipts, capabilities, kv_matrix
        )
        have = DOC.read_text()
        if have != want:
            problems.append(
                f"{DOC} is stale (run: python3 scripts/engine_coverage.py --markdown)"
            )
    if problems:
        for p in problems:
            print(f"FAIL {p}", file=sys.stderr)
        return 1
    check_census_surfaces(problems)
    if problems:
        for p in problems:
            print(f"FAIL {p}", file=sys.stderr)
        return 1
    print("engine coverage: fixtures, registry and doc are consistent")
    print(f"engine census: every surface names all {len(CENSUS_LANE_TOKENS)} lanes")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument(
        "--json", action="store_true", help="machine-readable disposition dump"
    )
    ap.add_argument(
        "--markdown", action="store_true", help="regenerate docs/engine-coverage.md"
    )
    ap.add_argument(
        "--refresh",
        metavar="STORE",
        nargs="?",
        const=default_store(),
        help="snapshot live store manifests into fixtures",
    )
    ap.add_argument(
        "--check",
        action="store_true",
        help="CI gate: fixtures/registry/doc consistency",
    )
    args = ap.parse_args()

    if args.check:
        return cmd_check()
    if args.refresh is not None:
        return cmd_refresh(Path(args.refresh))

    registry = load_registry()
    receipts = load_receipts()
    audited = audit(registry, receipts)
    capabilities = load_capabilities()
    kv_matrix = load_kv_matrix()
    if args.markdown:
        DOC.write_text(
            render_markdown(audited, registry, receipts, capabilities, kv_matrix)
        )
        print(f"{DOC}: regenerated")
        return 0
    if args.json:
        dump = [engine.__dict__ for engine in audited]
        print(json.dumps({"version": 1, "engines": dump}, indent=2))
        return 0
    for engine in audited:
        counts = engine.counts
        print(f"\n== {engine.tag} ({engine.kind}) - {engine.total} flags probed")
        for d in (
            "certified",
            "first-class",
            "passthrough",
            "intentionally-unsupported",
            "not-applicable",
            "unverified",
        ):
            print(f"   {d}: {counts.get(d, 0)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
